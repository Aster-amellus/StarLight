use std::collections::{HashMap, HashSet};

use crate::error::CompileError;
use crate::hir::{ConstValue, types::ScalarType};
use crate::mir::analysis::alias::AliasFacts;
use crate::mir::analysis::memory_effects::RegionMemoryEffects;
use crate::mir::analysis::{Cfg, DominatorTree, NaturalLoop};
use crate::mir::core::expr::{address_taken_plain_locals, binary_operation_is_total};
use crate::mir::core::loop_facts::loop_local_def_counts;
use crate::mir::core::loop_shape::LoopSimplifyForm;
use crate::mir::core::visit::{
    rvalue_contains_move, visit_statement_use_locals, visit_terminator_use_locals,
};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::counters::PassCounters;
use crate::mir::passes::framework::{
    AnalysisSnapshot, AnalysisUsage, ChangeSet, FunctionPassDriver, PassInfo,
};
use crate::mir::{
    BasicBlockId, LocalId, LocalKind, MirBinaryOp, MirFunction, MirProgram, Operand, Place, Rvalue,
    Statement,
};

pub struct LoopInvariantCodeMotion;

struct HoistContext<'a> {
    def_counts: &'a HashMap<LocalId, usize>,
    uses: &'a LoopUseIndex,
    doms: &'a DominatorTree,
    exit_successors: &'a [BasicBlockId],
    latch: BasicBlockId,
    alias: &'a AliasFacts,
    memory_effects: &'a RegionMemoryEffects,
    address_taken: &'a HashSet<LocalId>,
}

#[derive(Clone, Copy)]
struct LoopUse {
    block: BasicBlockId,
    statement_index: Option<usize>,
}

struct LoopUseIndex {
    inside: HashMap<LocalId, Vec<LoopUse>>,
    outside: HashSet<LocalId>,
}

impl LoopUseIndex {
    fn new(function: &MirFunction, loop_blocks: &HashSet<BasicBlockId>) -> Self {
        let mut inside = HashMap::<LocalId, Vec<LoopUse>>::new();
        let mut outside = HashSet::new();
        for (block_id, block) in function.blocks.iter() {
            if loop_blocks.contains(&block_id) {
                for (statement_index, statement) in block.statements.iter().enumerate() {
                    visit_statement_use_locals(statement, &mut |local| {
                        inside.entry(local).or_default().push(LoopUse {
                            block: block_id,
                            statement_index: Some(statement_index),
                        });
                    });
                }
                visit_terminator_use_locals(&block.terminator, &mut |local| {
                    inside.entry(local).or_default().push(LoopUse {
                        block: block_id,
                        statement_index: None,
                    });
                });
            } else {
                for statement in &block.statements {
                    visit_statement_use_locals(statement, &mut |local| {
                        outside.insert(local);
                    });
                }
                visit_terminator_use_locals(&block.terminator, &mut |local| {
                    outside.insert(local);
                });
            }
        }
        Self { inside, outside }
    }

    fn uses_inside(&self, local: LocalId) -> &[LoopUse] {
        self.inside.get(&local).map_or(&[], Vec::as_slice)
    }

    fn is_used_outside(&self, local: LocalId) -> bool {
        self.outside.contains(&local)
    }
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
    let address_taken = address_taken_plain_locals(function);
    for natural_loop in &analyses.loops().loops {
        hoisted += hoist_loop(
            function,
            analyses.cfg(),
            analyses.dom(),
            natural_loop,
            analyses.alias(),
            &address_taken,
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
    address_taken: &HashSet<LocalId>,
) -> Result<usize, CompileError> {
    let Some(form) = LoopSimplifyForm::analyze(function, cfg, natural_loop) else {
        return Ok(0);
    };

    let loop_blocks = form.region().blocks();
    let def_counts = loop_local_def_counts(function, loop_blocks)?;
    // PERF: Index each use once per loop. The previous candidate-by-candidate
    // scan and whole-function liveness rebuild made LICM
    // O(loops * function + candidates * loop), reaching 15.9 s on YARPGen
    // seed 284. Rebuilding this index per loop preserves the freshness needed
    // after an earlier loop moves statements while making candidate queries
    // proportional only to that local's uses.
    let uses = LoopUseIndex::new(function, loop_blocks);
    let memory_effects = RegionMemoryEffects::analyze(function, alias, loop_blocks.iter().copied())
        .ok_or_else(|| CompileError::new("internal error: invalid LICM loop block"))?;
    let hoist_context = HoistContext {
        def_counts: &def_counts,
        uses: &uses,
        doms,
        exit_successors: form.dedicated_exits(),
        latch: form.latch(),
        alias,
        memory_effects: &memory_effects,
        address_taken,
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
        .get_mut(form.preheader())
        .ok_or_else(|| CompileError::new("internal error: invalid LICM preheader"))?;
    preheader_block.statements.extend(hoisted);
    Ok(hoisted_count)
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
    // Hoisting changes both the execution count and the paths on which the
    // expression is evaluated. A `Move` consumes its source, so loop
    // invariance of the stored value does not imply invariance of evaluation.
    if rvalue_contains_move(rvalue) {
        return false;
    }
    if context.def_counts.get(dst).copied().unwrap_or(0) != 1 {
        return false;
    }
    if !definition_dominates_loop_uses(*dst, block_id, statement_index, context) {
        return false;
    }
    let block_dominates_exits = context
        .exit_successors
        .iter()
        .all(|exit| context.doms.dominates(block_id, *exit));
    // Any use outside the loop is a conservative live-out proof. It may reject
    // a value that is redefined before that use, but never turns a non-dominating
    // definition into a legal speculative hoist.
    let crosses_boundary =
        context.address_taken.contains(dst) || context.uses.is_used_outside(*dst);
    if crosses_boundary && !block_dominates_exits {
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
            context.memory_effects,
            context.address_taken,
        );
    }
    rvalue_is_loop_invariant(rvalue, context.def_counts, context.address_taken)
}

fn definition_dominates_loop_uses(
    dst: LocalId,
    block_id: BasicBlockId,
    statement_index: usize,
    context: &HoistContext<'_>,
) -> bool {
    context.uses.uses_inside(dst).iter().all(|use_site| {
        definition_dominates_use(
            block_id,
            statement_index,
            use_site.block,
            use_site.statement_index,
            context.doms,
        )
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
    address_taken: &HashSet<LocalId>,
) -> bool {
    match rvalue {
        Rvalue::Use(operand) => operand_is_loop_invariant(operand, def_counts, address_taken),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => {
            operand_is_loop_invariant(arg, def_counts, address_taken)
        }
        Rvalue::Binary { op, lhs, rhs, ty } => {
            is_safe_hoist_binary(*op, *ty, rhs)
                && operand_is_loop_invariant(lhs, def_counts, address_taken)
                && operand_is_loop_invariant(rhs, def_counts, address_taken)
        }
        Rvalue::Load(_) | Rvalue::LoadPointer { .. } => false,
        Rvalue::AddressOf(place) => {
            address_of_place_is_loop_invariant(place, def_counts, address_taken)
        }
    }
}

fn is_safe_hoist_binary(op: MirBinaryOp, ty: ScalarType, rhs: &Operand) -> bool {
    if !binary_operation_is_total(op, ty, rhs) {
        return false;
    }
    match (op, ty) {
        // PERF: A positive constant i32 divisor cannot divide by zero or trigger
        // the MIN / -1 overflow case, so speculative loop-preheader execution is
        // safe. This removes the repeated n / 2 operation in the FFT split loop.
        (MirBinaryOp::Div | MirBinaryOp::Rem, ScalarType::I32) => {
            matches!(rhs, Operand::Const(ConstValue::I32(divisor)) if *divisor > 0)
        }
        (MirBinaryOp::Div | MirBinaryOp::Rem, ScalarType::F32 | ScalarType::F64) => false,
        _ => true,
    }
}

fn operand_is_loop_invariant(
    operand: &Operand,
    def_counts: &HashMap<LocalId, usize>,
    address_taken: &HashSet<LocalId>,
) -> bool {
    match operand {
        Operand::Const(_) => true,
        Operand::Copy(place) | Operand::Move(place) => {
            place_is_loop_invariant(place, def_counts, address_taken)
        }
    }
}

fn place_is_loop_invariant(
    place: &Place,
    def_counts: &HashMap<LocalId, usize>,
    address_taken: &HashSet<LocalId>,
) -> bool {
    match place {
        Place::Local(local) => !def_counts.contains_key(local) && !address_taken.contains(local),
        Place::Global(_) | Place::Deref(_) | Place::Index { .. } | Place::PointerIndex { .. } => {
            false
        }
    }
}

fn address_of_place_is_loop_invariant(
    place: &Place,
    def_counts: &HashMap<LocalId, usize>,
    address_taken: &HashSet<LocalId>,
) -> bool {
    match place {
        Place::Local(local) => !def_counts.contains_key(local) && !address_taken.contains(local),
        Place::Global(_) => true,
        Place::Deref(local) => !def_counts.contains_key(local) && !address_taken.contains(local),
        Place::Index { base, index, .. } | Place::PointerIndex { base, index, .. } => {
            address_of_place_is_loop_invariant(base, def_counts, address_taken)
                && operand_is_loop_invariant(index, def_counts, address_taken)
        }
    }
}

fn rvalue_is_loop_invariant_load(
    rvalue: &Rvalue,
    def_counts: &HashMap<LocalId, usize>,
    alias: &AliasFacts,
    memory_effects: &RegionMemoryEffects,
    address_taken: &HashSet<LocalId>,
) -> bool {
    let Rvalue::Load(place) = rvalue else {
        return false;
    };
    load_place_not_aliased(place, def_counts, alias, memory_effects, address_taken)
}

fn load_place_not_aliased(
    place: &Place,
    def_counts: &HashMap<LocalId, usize>,
    alias: &AliasFacts,
    memory_effects: &RegionMemoryEffects,
    address_taken: &HashSet<LocalId>,
) -> bool {
    if memory_effects.may_clobber_place(alias, place) {
        return false;
    }
    match place {
        Place::Local(local) | Place::Deref(local) => {
            !def_counts.contains_key(local) && !address_taken.contains(local)
        }
        Place::Global(_) => true,
        Place::Index { base, index, .. } | Place::PointerIndex { base, index, .. } => {
            load_place_not_aliased(base, def_counts, alias, memory_effects, address_taken)
                && operand_is_loop_invariant(index, def_counts, address_taken)
        }
    }
}
