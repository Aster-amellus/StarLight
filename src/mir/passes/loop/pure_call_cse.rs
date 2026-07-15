use std::collections::{BTreeSet, HashSet};

use crate::error::CompileError;
use crate::mir::analysis::alias::{AliasFacts, MemoryKey};
use crate::mir::analysis::{DominatorTree, NaturalLoop};
use crate::mir::core::cfg::{EdgeSlot, replace_edge_slot};
use crate::mir::core::loop_facts::{is_innermost_loop, loop_local_def_counts};
use crate::mir::core::loop_shape::unique_goto_preheader;
use crate::mir::core::visit::{statement_reads_local, terminator_reads_local};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::call_cse::pure_function_symbols;
use crate::mir::passes::counters::{PassCounters, RejectClass, RejectReason};
use crate::mir::passes::framework::{
    AnalysisSnapshot, AnalysisUsage, ChangeSet, FunctionPassDriver, PassInfo,
};
use crate::mir::passes::invariant_motion::{loop_written_memory, outside_local_uses};
use crate::mir::{
    BasicBlock, BasicBlockId, LocalId, LocalKind, MirFunction, MirProgram, MirType, Operand, Place,
    Rvalue, Statement, Terminator,
};

/// Reuses an invariant pure-call result after the guarded first loop entry.
///
/// This is deliberately not speculative LICM. The original call remains on
/// the first taken header edge, while a cloned entry header sends only loop
/// backedges through a steady-state header that bypasses the call. Therefore a
/// zero-trip loop still does not call the helper, and a trapping or non-returning
/// pure helper is observed at exactly the same point on the first iteration.
pub struct LoopPureCallCse;

const MAX_CLONED_HEADER_STATEMENTS: usize = 4;
const MAX_CALL_ARGS: usize = 8;

impl MirPass for LoopPureCallCse {
    fn info(&self) -> PassInfo {
        PassInfo::disabled_by("loop-pure-call-cse", "STARLIGHT_DISABLE_LOOP_PURE_CALL_CSE")
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        let pure = pure_function_symbols(program);
        FunctionPassDriver::new(
            self.info(),
            AnalysisUsage {
                alias: true,
                ..AnalysisUsage::loops()
            },
        )
        .run(program, ctx, |function, analyses, counters| {
            optimize_function(function, analyses, &pure, counters)
        })
    }
}

fn optimize_function(
    function: &mut MirFunction,
    analyses: &AnalysisSnapshot,
    pure: &BTreeSet<u32>,
    counters: &mut PassCounters,
) -> Result<ChangeSet, CompileError> {
    for natural_loop in &analyses.loops().loops {
        counters.inc("loops_seen");
        if !is_innermost_loop(analyses.loops(), natural_loop) {
            counters.reject(CallCseReject::NestedLoop);
            continue;
        }
        if analyses
            .loops()
            .loops
            .iter()
            .filter(|candidate| candidate.header == natural_loop.header)
            .count()
            != 1
        {
            counters.reject(CallCseReject::MultipleLatches);
            continue;
        }

        match prove_rewrite(function, analyses, natural_loop, pure) {
            Ok(rewrite) => {
                let cloned_statements = rewrite.entry_header.statements.len();
                apply_rewrite(function, rewrite)?;
                counters.inc("calls_reused");
                counters.add("cloned_header_statements", cloned_statements);
                // The snapshot describes the old CFG. A later fixed-point
                // round can consider another loop after analyses are rebuilt.
                return Ok(ChangeSet::cfg());
            }
            Err(CallCseProofError::Rejected(reason)) => counters.reject(reason),
            Err(CallCseProofError::Internal(err)) => return Err(err),
        }
    }
    Ok(ChangeSet::none())
}

#[derive(Debug, Clone)]
struct CallCseRewrite {
    preheader: BasicBlockId,
    header: BasicBlockId,
    call_target: BasicBlockId,
    call_edge: EdgeSlot,
    entry_header: BasicBlock,
}

fn prove_rewrite(
    function: &MirFunction,
    analyses: &AnalysisSnapshot,
    natural_loop: &NaturalLoop,
    pure: &BTreeSet<u32>,
) -> Result<CallCseRewrite, CallCseProofError> {
    let loop_blocks = natural_loop.blocks.iter().copied().collect::<HashSet<_>>();
    let preheader = unique_goto_preheader(function, analyses.cfg(), natural_loop)
        .ok_or(CallCseReject::MissingPreheader)?;
    let header = function
        .blocks
        .get(natural_loop.header)
        .ok_or(CallCseReject::HeaderShape)?;
    if header.statements.len() > MAX_CLONED_HEADER_STATEMENTS
        || !header_statements_are_scalar(function, header)
        || !cloned_header_terminator_is_bounded(&header.terminator)
    {
        return Err(CallCseReject::HeaderGrowth.into());
    }

    let (call_block_id, call_edge) =
        guarded_loop_entry(&header.terminator, &loop_blocks).ok_or(CallCseReject::HeaderShape)?;
    if analyses.cfg().predecessors(call_block_id) != [natural_loop.header] {
        return Err(CallCseReject::CallBlockShape.into());
    }
    let call_block = function
        .blocks
        .get(call_block_id)
        .ok_or(CallCseReject::CallBlockShape)?;
    if !call_block.statements.is_empty() {
        return Err(CallCseReject::CallBlockShape.into());
    }
    let Terminator::Call {
        callee,
        args,
        destination: Some(Place::Local(result)),
        target: call_target,
    } = &call_block.terminator
    else {
        return Err(CallCseReject::CallBlockShape.into());
    };
    if !pure.contains(&callee.raw()) {
        return Err(CallCseReject::ImpureCall.into());
    }
    if args.len() > MAX_CALL_ARGS || !loop_calls_are_pure_scalar(function, &loop_blocks, pure) {
        return Err(CallCseReject::ImpureLoopCall.into());
    }
    if !loop_blocks.contains(call_target)
        || *call_target == natural_loop.header
        || *call_target == call_block_id
    {
        return Err(CallCseReject::CallBlockShape.into());
    }

    let result_decl = function
        .locals
        .get(*result)
        .ok_or(CallCseReject::ResultShape)?;
    if result_decl.kind != LocalKind::Temp
        || result_decl.object.is_some()
        || !matches!(result_decl.ty, MirType::I32 | MirType::F32)
    {
        return Err(CallCseReject::ResultShape.into());
    }
    let def_counts = loop_local_def_counts(function, &loop_blocks)?;
    let all_blocks = function.blocks.ids().collect::<HashSet<_>>();
    let function_def_counts = loop_local_def_counts(function, &all_blocks)?;
    if !matches!(
        analyses.alias().precise_place_key(&Place::Local(*result)),
        Some(MemoryKey::Local(raw)) if raw == result.raw()
    ) {
        return Err(CallCseReject::ResultAlias.into());
    }
    if def_counts.get(result).copied() != Some(1)
        || function_def_counts.get(result).copied() != Some(1)
    {
        return Err(CallCseReject::ResultDefinition.into());
    }
    if outside_local_uses(function, &loop_blocks).contains(result)
        || !result_uses_are_dominated(
            function,
            &loop_blocks,
            call_block_id,
            natural_loop.header,
            *result,
            analyses.dom(),
        )
    {
        return Err(CallCseReject::ResultUse.into());
    }

    let header_predecessors = analyses.cfg().predecessors(natural_loop.header);
    if header_predecessors.len() != 2
        || !header_predecessors.contains(&preheader)
        || !header_predecessors.contains(&natural_loop.latch)
        || !matches!(
            function.blocks.get(natural_loop.latch),
            Some(BasicBlock {
                terminator: Terminator::Goto(target),
                ..
            }) if *target == natural_loop.header
        )
        || !analyses.dom().dominates(call_block_id, natural_loop.latch)
    {
        return Err(CallCseReject::BackedgeShape.into());
    }

    let (written_memory, has_unknown_write) = loop_written_memory(
        function,
        &loop_blocks,
        analyses.alias(),
        "loop pure-call CSE",
    )?;
    if !args.iter().all(|arg| {
        call_arg_is_loop_invariant(
            function,
            arg,
            &def_counts,
            analyses.alias(),
            &written_memory,
            has_unknown_write,
        )
    }) {
        return Err(CallCseReject::ModifiedArgument.into());
    }

    Ok(CallCseRewrite {
        preheader,
        header: natural_loop.header,
        call_target: *call_target,
        call_edge,
        entry_header: header.clone(),
    })
}

fn guarded_loop_entry(
    terminator: &Terminator,
    loop_blocks: &HashSet<BasicBlockId>,
) -> Option<(BasicBlockId, EdgeSlot)> {
    let Terminator::SwitchBool {
        false_target,
        true_target,
        ..
    } = terminator
    else {
        return None;
    };
    match (
        loop_blocks.contains(false_target),
        loop_blocks.contains(true_target),
    ) {
        (true, false) => Some((*false_target, EdgeSlot::SwitchFalse)),
        (false, true) => Some((*true_target, EdgeSlot::SwitchTrue)),
        (false, false) | (true, true) => None,
    }
}

fn header_statements_are_scalar(function: &MirFunction, header: &BasicBlock) -> bool {
    header.statements.iter().all(|statement| {
        let Statement::Assign {
            place: Place::Local(local),
            rvalue,
        } = statement
        else {
            return false;
        };
        function.locals.get(*local).is_some_and(|decl| {
            decl.object.is_none() && matches!(decl.ty, MirType::I32 | MirType::F32)
        }) && cloned_header_rvalue_is_bounded(rvalue)
    })
}

fn cloned_header_rvalue_is_bounded(rvalue: &Rvalue) -> bool {
    // The cloned entry guard is a static code-size trade. Restrict it to the
    // canonical scalar expressions produced for loop comparisons instead of
    // letting one syntactically small statement hide a deep address tree.
    match rvalue {
        Rvalue::Use(operand)
        | Rvalue::Unary { arg: operand, .. }
        | Rvalue::Cast { arg: operand, .. } => cloned_header_operand_is_scalar(operand),
        Rvalue::Binary { lhs, rhs, .. } => {
            cloned_header_operand_is_scalar(lhs) && cloned_header_operand_is_scalar(rhs)
        }
        Rvalue::AddressOf(_) | Rvalue::Load(_) => false,
    }
}

fn cloned_header_terminator_is_bounded(terminator: &Terminator) -> bool {
    // A branch discriminator can itself contain an indexed place even when
    // the header has no statements. Keep that hidden address tree out of the
    // cloned entry guard so the four-statement growth budget remains honest.
    matches!(
        terminator,
        Terminator::SwitchBool { discr, .. } if cloned_header_operand_is_scalar(discr)
    )
}

fn cloned_header_operand_is_scalar(operand: &Operand) -> bool {
    match operand {
        Operand::Const(_) => true,
        Operand::Copy(place) => matches!(place.as_ref(), Place::Local(_) | Place::Global(_)),
        Operand::Move(_) => false,
    }
}

fn loop_calls_are_pure_scalar(
    function: &MirFunction,
    loop_blocks: &HashSet<BasicBlockId>,
    pure: &BTreeSet<u32>,
) -> bool {
    loop_blocks.iter().all(|block_id| {
        let Some(block) = function.blocks.get(*block_id) else {
            return false;
        };
        let Terminator::Call {
            callee,
            destination,
            ..
        } = &block.terminator
        else {
            return true;
        };
        pure.contains(&callee.raw())
            && destination.as_ref().is_none_or(|place| {
                let Place::Local(local) = place else {
                    return false;
                };
                function.locals.get(*local).is_some_and(|decl| {
                    decl.object.is_none() && matches!(decl.ty, MirType::I32 | MirType::F32)
                })
            })
    })
}

fn result_uses_are_dominated(
    function: &MirFunction,
    loop_blocks: &HashSet<BasicBlockId>,
    call_block: BasicBlockId,
    header: BasicBlockId,
    result: LocalId,
    doms: &DominatorTree,
) -> bool {
    loop_blocks.iter().all(|block_id| {
        let Some(block) = function.blocks.get(*block_id) else {
            return false;
        };
        let reads_result = block
            .statements
            .iter()
            .any(|statement| statement_reads_local(statement, result))
            || terminator_reads_local(&block.terminator, result);
        !reads_result
            || (*block_id != header
                && *block_id != call_block
                && doms.dominates(call_block, *block_id))
    })
}

fn call_arg_is_loop_invariant(
    function: &MirFunction,
    arg: &Operand,
    def_counts: &std::collections::HashMap<LocalId, usize>,
    alias: &AliasFacts,
    written_memory: &HashSet<MemoryKey>,
    has_unknown_write: bool,
) -> bool {
    match arg {
        Operand::Const(_) => true,
        Operand::Copy(place) => match place.as_ref() {
            Place::Local(local) => {
                !def_counts.contains_key(local)
                    && function.locals.get(*local).is_some_and(|decl| {
                        decl.object.is_none() && matches!(decl.ty, MirType::I32 | MirType::F32)
                    })
                    && matches!(
                        alias.precise_place_key(place),
                        Some(MemoryKey::Local(raw)) if raw == local.raw()
                    )
            }
            Place::Global(_) => {
                !has_unknown_write
                    && !written_memory
                        .iter()
                        .any(|key| alias.key_may_alias_place(key, place))
            }
            Place::Deref(_) | Place::Index { .. } => false,
        },
        Operand::Move(_) => false,
    }
}

fn apply_rewrite(function: &mut MirFunction, rewrite: CallCseRewrite) -> Result<(), CompileError> {
    // PERF: Cloning the cheap guard keeps the original call on the first taken
    // edge, while the hot backedge uses the original, layout-friendly header
    // and bypasses an invariant pure call (fft0/1/2 normalization loop).
    let entry_header = function.blocks.next_id();
    let preheader = function
        .blocks
        .get(rewrite.preheader)
        .ok_or_else(|| CompileError::new("internal error: invalid pure-call CSE preheader"))?;
    if !matches!(preheader.terminator, Terminator::Goto(target) if target == rewrite.header) {
        return Err(CompileError::new(
            "internal error: changed pure-call CSE preheader",
        ));
    }
    let header = function
        .blocks
        .get(rewrite.header)
        .ok_or_else(|| CompileError::new("internal error: invalid pure-call CSE header"))?;
    let mut rewritten_header_terminator = header.terminator.clone();
    if !replace_edge_slot(
        &mut rewritten_header_terminator,
        rewrite.call_edge,
        rewrite.call_target,
    ) {
        return Err(CompileError::new(
            "internal error: invalid pure-call CSE header edge",
        ));
    }

    // All validation is complete before mutating the arena. `Arena::push`
    // returns the `next_id` observed above, so the temporary forward edge is
    // resolved before any analysis or verifier can observe the function.
    for (block_id, block) in function.blocks.iter_mut() {
        if block_id == rewrite.preheader {
            block.terminator = Terminator::Goto(entry_header);
        } else if block_id == rewrite.header {
            block.terminator = rewritten_header_terminator.clone();
        }
    }
    function.blocks.push(rewrite.entry_header);
    Ok(())
}

#[derive(Debug)]
enum CallCseProofError {
    Rejected(CallCseReject),
    Internal(CompileError),
}

impl From<CallCseReject> for CallCseProofError {
    fn from(reason: CallCseReject) -> Self {
        Self::Rejected(reason)
    }
}

impl From<CompileError> for CallCseProofError {
    fn from(err: CompileError) -> Self {
        Self::Internal(err)
    }
}

#[derive(Debug, Clone, Copy)]
enum CallCseReject {
    NestedLoop,
    MultipleLatches,
    MissingPreheader,
    HeaderShape,
    HeaderGrowth,
    CallBlockShape,
    ImpureCall,
    ImpureLoopCall,
    ResultShape,
    ResultAlias,
    ResultDefinition,
    ResultUse,
    BackedgeShape,
    ModifiedArgument,
}

impl RejectReason for CallCseReject {
    fn class(self) -> RejectClass {
        match self {
            Self::HeaderGrowth => RejectClass::Profitability,
            Self::NestedLoop
            | Self::MultipleLatches
            | Self::MissingPreheader
            | Self::HeaderShape
            | Self::CallBlockShape
            | Self::ImpureCall
            | Self::ImpureLoopCall
            | Self::ResultShape
            | Self::ResultAlias
            | Self::ResultDefinition
            | Self::ResultUse
            | Self::BackedgeShape
            | Self::ModifiedArgument => RejectClass::Capability,
        }
    }

    fn counter_name(self) -> &'static str {
        match self {
            Self::NestedLoop => "rejected_nested_loop",
            Self::MultipleLatches => "rejected_multiple_latches",
            Self::MissingPreheader => "rejected_missing_preheader",
            Self::HeaderShape => "rejected_header_shape",
            Self::HeaderGrowth => "rejected_header_growth",
            Self::CallBlockShape => "rejected_call_block_shape",
            Self::ImpureCall => "rejected_impure_call",
            Self::ImpureLoopCall => "rejected_impure_loop_call",
            Self::ResultShape => "rejected_result_shape",
            Self::ResultAlias => "rejected_result_alias",
            Self::ResultDefinition => "rejected_result_definition",
            Self::ResultUse => "rejected_result_use",
            Self::BackedgeShape => "rejected_backedge_shape",
            Self::ModifiedArgument => "rejected_modified_argument",
        }
    }
}
