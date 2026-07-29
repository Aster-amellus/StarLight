use std::collections::{HashMap, HashSet};

use crate::error::CompileError;
use crate::hir::{ConstValue, types::ScalarType};
use crate::mir::analysis::alias::{AliasFacts, MemoryKey};
use crate::mir::analysis::{Cfg, DominatorTree, NaturalLoop};
use crate::mir::core::loop_facts::loop_local_def_counts;
use crate::mir::core::loop_shape::unique_goto_preheader;
use crate::mir::core::visit::{statement_reads_local, terminator_reads_local};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::counters::PassCounters;
use crate::mir::passes::framework::{
    AnalysisSnapshot, AnalysisUsage, ChangeSet, FunctionPassDriver, PassInfo,
};
use crate::mir::passes::invariant_motion::{loop_written_memory, outside_local_uses};
use crate::mir::{
    BasicBlockId, LocalId, LocalKind, MirBinaryOp, MirFunction, MirProgram, Operand, Place, Rvalue,
    Statement, Terminator,
};

pub struct LoopInvariantCodeMotion;

struct HoistContext<'a> {
    def_counts: &'a HashMap<LocalId, usize>,
    loop_blocks: &'a HashSet<BasicBlockId>,
    outside_uses: &'a HashSet<LocalId>,
    doms: &'a DominatorTree,
    exit_successors: &'a [BasicBlockId],
    latch: BasicBlockId,
    can_hoist_loads: bool,
    alias: &'a AliasFacts,
    written_memory: &'a HashSet<MemoryKey>,
    has_unknown_write: bool,
}

impl MirPass for LoopInvariantCodeMotion {
    fn info(&self) -> PassInfo {
        PassInfo::disabled_by("licm", "STARLIGHT_DISABLE_LICM")
            .with_legacy_names(&["loop-invariant-code-motion"])
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        FunctionPassDriver::new(
            self.info(),
            AnalysisUsage {
                alias: true,
                ..AnalysisUsage::loops()
            },
        )
        .run(program, ctx, |function, analyses, counters| {
            optimize_function(function, analyses, counters)
        })
    }
}

fn optimize_function(
    function: &mut MirFunction,
    analyses: &AnalysisSnapshot,
    counters: &mut PassCounters,
) -> Result<ChangeSet, CompileError> {
    let mut hoisted = 0usize;
    for natural_loop in &analyses.loops().loops {
        hoisted += hoist_loop(
            function,
            analyses.cfg(),
            analyses.dom(),
            natural_loop,
            analyses.alias(),
        )?;
    }
    counters.add("hoisted_statements", hoisted);
    Ok(if hoisted > 0 {
        ChangeSet::memory()
    } else {
        ChangeSet::none()
    })
}

fn hoist_loop(
    function: &mut MirFunction,
    cfg: &Cfg,
    doms: &DominatorTree,
    natural_loop: &NaturalLoop,
    alias: &AliasFacts,
) -> Result<usize, CompileError> {
    let Some(preheader) = unique_goto_preheader(function, cfg, natural_loop) else {
        return Ok(0);
    };
    let Some(latch) = natural_loop.unique_latch() else {
        return Ok(0);
    };

    let loop_blocks = natural_loop.blocks.iter().copied().collect::<HashSet<_>>();
    let def_counts = loop_local_def_counts(function, &loop_blocks)?;
    let outside_uses = outside_local_uses(function, &loop_blocks);
    let can_hoist_loads = loop_is_read_only(function, &loop_blocks)?;
    let (written_memory, has_unknown_write) =
        loop_written_memory(function, &loop_blocks, alias, "LICM")?;
    let exit_successors = loop_exit_successors(cfg, &loop_blocks);
    let hoist_context = HoistContext {
        def_counts: &def_counts,
        loop_blocks: &loop_blocks,
        outside_uses: &outside_uses,
        doms,
        exit_successors: &exit_successors,
        latch,
        can_hoist_loads,
        alias,
        written_memory: &written_memory,
        has_unknown_write,
    };
    let mut by_block = HashMap::<BasicBlockId, Vec<usize>>::new();
    let mut hoisted = Vec::new();

    for block_id in &natural_loop.blocks {
        let Some(block) = function.blocks.get(*block_id) else {
            continue;
        };
        for (index, statement) in block.statements.iter().enumerate() {
            if is_hoistable_statement(function, *block_id, index, statement, &hoist_context) {
                by_block.entry(*block_id).or_default().push(index);
                hoisted.push(statement.clone());
            }
        }
    }

    if hoisted.is_empty() {
        return Ok(0);
    }

    let hoisted_count = hoisted.len();
    for block_id in natural_loop.blocks.iter().rev() {
        let Some(indices) = by_block.get_mut(block_id) else {
            continue;
        };
        indices.sort_unstable();
        let Some(block) = function.blocks.get_mut(*block_id) else {
            continue;
        };
        for index in indices.iter().rev() {
            block.statements.remove(*index);
        }
    }

    let preheader_block = function
        .blocks
        .get_mut(preheader)
        .ok_or_else(|| CompileError::new("internal error: invalid LICM preheader"))?;
    preheader_block.statements.extend(hoisted);
    Ok(hoisted_count)
}

fn loop_is_read_only(
    function: &MirFunction,
    loop_blocks: &HashSet<BasicBlockId>,
) -> Result<bool, CompileError> {
    for block_id in loop_blocks {
        let block = function
            .blocks
            .get(*block_id)
            .ok_or_else(|| CompileError::new("internal error: invalid LICM loop block"))?;
        for statement in &block.statements {
            match statement {
                Statement::Assign {
                    place: Place::Local(local),
                    ..
                } => {
                    let Some(local) = function.locals.get(*local) else {
                        return Err(CompileError::new("internal error: invalid LICM local"));
                    };
                    if local.object.is_some() {
                        return Ok(false);
                    }
                }
                Statement::Assign { .. } | Statement::Store { .. } | Statement::ZeroInit { .. } => {
                    return Ok(false);
                }
            }
        }
        if matches!(block.terminator, Terminator::Call { .. }) {
            return Ok(false);
        }
    }
    Ok(true)
}

fn loop_exit_successors(cfg: &Cfg, loop_blocks: &HashSet<BasicBlockId>) -> Vec<BasicBlockId> {
    let mut exits = Vec::new();
    for block in loop_blocks {
        for successor in cfg.successors(*block) {
            if !loop_blocks.contains(successor) && !exits.contains(successor) {
                exits.push(*successor);
            }
        }
    }
    exits
}

fn is_hoistable_statement(
    function: &MirFunction,
    block_id: BasicBlockId,
    statement_index: usize,
    statement: &Statement,
    context: &HoistContext<'_>,
) -> bool {
    let Statement::Assign {
        place: Place::Local(dst),
        rvalue,
    } = statement
    else {
        return false;
    };
    let Some(local) = function.locals.get(*dst) else {
        return false;
    };
    if local.kind != LocalKind::Temp || local.object.is_some() {
        return false;
    }
    if context.def_counts.get(dst).copied().unwrap_or(0) != 1 {
        return false;
    }
    if !definition_dominates_loop_uses(function, *dst, block_id, statement_index, context) {
        return false;
    }
    let block_dominates_exits = context
        .exit_successors
        .iter()
        .all(|exit| context.doms.dominates(block_id, *exit));
    if context.outside_uses.contains(dst) && !block_dominates_exits {
        return false;
    }
    if matches!(rvalue, Rvalue::Load(_))
        && (!block_dominates_exits || !context.doms.dominates(block_id, context.latch))
    {
        return false;
    }
    if let Rvalue::Load(_) = rvalue {
        return rvalue_is_loop_invariant_load(
            rvalue,
            context.def_counts,
            context.alias,
            context.written_memory,
            context.has_unknown_write,
        );
    }
    rvalue_is_loop_invariant(rvalue, context.def_counts, context.can_hoist_loads)
}

fn definition_dominates_loop_uses(
    function: &MirFunction,
    dst: LocalId,
    block_id: BasicBlockId,
    statement_index: usize,
    context: &HoistContext<'_>,
) -> bool {
    context.loop_blocks.iter().all(|use_block_id| {
        let Some(block) = function.blocks.get(*use_block_id) else {
            return true;
        };
        let statements_are_dominated =
            block
                .statements
                .iter()
                .enumerate()
                .all(|(use_statement_index, statement)| {
                    !statement_reads_local(statement, dst)
                        || definition_dominates_use(
                            block_id,
                            statement_index,
                            *use_block_id,
                            Some(use_statement_index),
                            context.doms,
                        )
                });
        statements_are_dominated
            && (!terminator_reads_local(&block.terminator, dst)
                || definition_dominates_use(
                    block_id,
                    statement_index,
                    *use_block_id,
                    None,
                    context.doms,
                ))
    })
}

fn definition_dominates_use(
    block_id: BasicBlockId,
    statement_index: usize,
    use_block_id: BasicBlockId,
    use_statement_index: Option<usize>,
    doms: &DominatorTree,
) -> bool {
    if use_block_id != block_id {
        return doms.dominates(block_id, use_block_id);
    }
    match use_statement_index {
        Some(use_index) => statement_index < use_index,
        None => true,
    }
}

fn rvalue_is_loop_invariant(
    rvalue: &Rvalue,
    def_counts: &HashMap<LocalId, usize>,
    can_hoist_loads: bool,
) -> bool {
    match rvalue {
        Rvalue::Use(operand) => operand_is_loop_invariant(operand, def_counts),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => {
            operand_is_loop_invariant(arg, def_counts)
        }
        Rvalue::Binary { op, lhs, rhs, ty } => {
            is_safe_hoist_binary(*op, *ty, rhs)
                && operand_is_loop_invariant(lhs, def_counts)
                && operand_is_loop_invariant(rhs, def_counts)
        }
        Rvalue::Load(place) => can_hoist_loads && load_place_is_loop_invariant(place, def_counts),
        Rvalue::AddressOf(place) => address_of_place_is_loop_invariant(place, def_counts),
    }
}

fn is_safe_hoist_binary(op: MirBinaryOp, ty: ScalarType, rhs: &Operand) -> bool {
    match (op, ty) {
        // PERF: A positive constant i32 divisor cannot divide by zero or trigger
        // the MIN / -1 overflow case, so speculative loop-preheader execution is
        // safe. This removes the repeated n / 2 operation in the FFT split loop.
        (MirBinaryOp::Div | MirBinaryOp::Rem, ScalarType::I32) => {
            matches!(rhs, Operand::Const(ConstValue::I32(divisor)) if *divisor > 0)
        }
        (MirBinaryOp::Div | MirBinaryOp::Rem, ScalarType::F32) => false,
        _ => true,
    }
}

fn operand_is_loop_invariant(operand: &Operand, def_counts: &HashMap<LocalId, usize>) -> bool {
    match operand {
        Operand::Const(_) => true,
        Operand::Copy(place) | Operand::Move(place) => place_is_loop_invariant(place, def_counts),
    }
}

fn place_is_loop_invariant(place: &Place, def_counts: &HashMap<LocalId, usize>) -> bool {
    match place {
        Place::Local(local) => !def_counts.contains_key(local),
        Place::Global(_) | Place::Deref(_) | Place::Index { .. } => false,
    }
}

fn address_of_place_is_loop_invariant(place: &Place, def_counts: &HashMap<LocalId, usize>) -> bool {
    match place {
        Place::Local(local) => !def_counts.contains_key(local),
        Place::Global(_) => true,
        Place::Deref(local) => !def_counts.contains_key(local),
        Place::Index { base, index, .. } => {
            address_of_place_is_loop_invariant(base, def_counts)
                && operand_is_loop_invariant(index, def_counts)
        }
    }
}

fn load_place_is_loop_invariant(place: &Place, def_counts: &HashMap<LocalId, usize>) -> bool {
    match place {
        Place::Local(local) | Place::Deref(local) => !def_counts.contains_key(local),
        Place::Global(_) => true,
        Place::Index { base, index, .. } => {
            load_place_is_loop_invariant(base, def_counts)
                && operand_is_loop_invariant(index, def_counts)
        }
    }
}

fn rvalue_is_loop_invariant_load(
    rvalue: &Rvalue,
    def_counts: &HashMap<LocalId, usize>,
    alias: &AliasFacts,
    written_memory: &HashSet<MemoryKey>,
    has_unknown_write: bool,
) -> bool {
    let Rvalue::Load(place) = rvalue else {
        return false;
    };
    load_place_not_aliased(place, def_counts, alias, written_memory, has_unknown_write)
}

fn load_place_not_aliased(
    place: &Place,
    def_counts: &HashMap<LocalId, usize>,
    alias: &AliasFacts,
    written_memory: &HashSet<MemoryKey>,
    has_unknown_write: bool,
) -> bool {
    if has_unknown_write {
        return false;
    }
    if written_memory
        .iter()
        .any(|key| alias.key_may_alias_place(key, place))
    {
        return false;
    }
    match place {
        Place::Local(local) | Place::Deref(local) => !def_counts.contains_key(local),
        Place::Global(_) => true,
        Place::Index { base, index, .. } => {
            load_place_not_aliased(base, def_counts, alias, written_memory, has_unknown_write)
                && operand_is_loop_invariant(index, def_counts)
        }
    }
}
