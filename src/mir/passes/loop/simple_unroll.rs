use crate::error::CompileError;
use std::collections::HashSet;

use crate::hir::{ConstValue, ScalarType};
use crate::mir::analysis::alias::{AliasFacts, MemoryBase, StaticObjectFacts};
use crate::mir::analysis::evaluation::{EvaluationFacts, EvaluationProof};
use crate::mir::analysis::memory_ssa::{MemoryLocation, MemorySsaLite};
use crate::mir::analysis::range::{IntRangeFact, RangeFacts, RangeState};
use crate::mir::analysis::reaching_definition::ReachingDefinitionAnalysis;
use crate::mir::analysis::value_stability::{ValueStability, ValueStabilityAnalysis};
use crate::mir::analysis::{
    DominatorTree, NaturalLoop, SmallObjectValueAnalysis, SmallObjectValueQuery,
};
use crate::mir::core::expr::{const_i32, fold_binary_const, fold_unary_const, operand_const};
use crate::mir::core::loop_facts::{LoopEliminationContract, LoopExitFacts, LoopValueContract};
use crate::mir::core::loop_shape::{LoopConditionForm, LoopSimplifyForm};
use crate::mir::core::visit::{
    statement_defines_local, statement_reads_memory, visit_statement_copy_loads,
    visit_statement_use_locals,
};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::counters::PassCounters;
use crate::mir::passes::framework::{
    AnalysisSnapshot, AnalysisUsage, ChangeSet, FunctionPassDriver, PassInfo,
};
use crate::mir::{
    BasicBlockId, LocalId, MirBinaryOp, MirFunction, MirProgram, MirType, MirUnaryOp, Operand,
    Place, Rvalue, Statement, Terminator,
};

/// Fully unrolls a canonical single-block counted loop with a small exact trip count.
pub struct SimpleLoopUnroll;

const MAX_BODY_STATEMENTS: usize = 14;
// PERF: An exact one-trip loop moves its body without duplicating it. Admit a
// larger normalized body so loop control can be deleted with negative code
// growth while retaining a hard compile-time scan bound.
const MAX_SINGLE_TRIP_BODY_STATEMENTS: usize = 128;
const MAX_FULL_UNROLL_TRIP_COUNT: usize = 5;
// PERF: The admitted conv interior is 10 statements x 5 iterations. Capping
// the cloned body at 50 admits that measured hot loop while bounding I-cache
// growth for every other exact-trip candidate.
const MAX_FULL_UNROLL_CLONED_STATEMENTS: usize = 50;
// PERF: Value specialization is admitted only after folding. This larger raw
// scan cap covers a five-tap normalized kernel while the post-fold cap below
// bounds the straight-line code that reaches instruction selection.
const MAX_SPECIALIZED_BODY_STATEMENTS: usize = 64;
// PERF: Normalized affine addresses make a five-iteration table-specialized
// reduction reach 140 MIR statements after dead-scalar pruning even though it
// removes 25 loads and 22 multiplies dynamically. A 160-statement hard cap
// admits that bounded win with modest headroom while the cost gate below still
// requires fewer loads and no extra mul/store/div work.
const MAX_SPECIALIZED_EXPANDED_STATEMENTS: usize = 160;

impl MirPass for SimpleLoopUnroll {
    fn info(&self) -> PassInfo {
        PassInfo::disabled_by("simple-loop-unroll", "STARLIGHT_DISABLE_SIMPLE_LOOP_UNROLL")
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        let objects = StaticObjectFacts::new(program);
        FunctionPassDriver::new(
            self.info(),
            AnalysisUsage {
                cfg: true,
                dom: true,
                loops: true,
                loop_nest: true,
                reaching: true,
                scev: true,
                value_stability: true,
                ..AnalysisUsage::none()
            },
        )
        .run(program, ctx, |function, analyses, counters| {
            optimize_function(function, analyses, &objects, counters)
        })
    }
}

#[derive(Clone)]
struct Candidate {
    header: BasicBlockId,
    latch: BasicBlockId,
    exit: BasicBlockId,
    induction: LocalId,
    condition: LocalId,
    bound: Operand,
    body: Vec<Statement>,
    condition_live_out: bool,
}

fn optimize_function(
    function: &mut MirFunction,
    analyses: &AnalysisSnapshot,
    objects: &StaticObjectFacts,
    counters: &mut PassCounters,
) -> Result<ChangeSet, CompileError> {
    let reaching = analyses.reaching.as_ref().ok_or_else(|| {
        CompileError::new("internal error: simple unroll requires reaching definitions")
    })?;
    let value_stability = analyses.try_value_stability().ok_or_else(|| {
        CompileError::new("internal error: simple unroll requires value stability")
    })?;
    let mut specialization = None;
    let mut exit_facts = None;
    for loop_id in (0..analyses.loops().loops.len()).rev() {
        if !analyses.loop_nest().is_innermost(loop_id) {
            continue;
        }
        let Some(natural_loop) = analyses.loops().loops.get(loop_id) else {
            continue;
        };
        counters.inc("loops_seen");
        let Some((mut candidate, values)) = match_candidate(
            function,
            analyses,
            reaching,
            value_stability,
            natural_loop,
            &mut exit_facts,
        ) else {
            counters.inc("rejected_legality_or_shape");
            continue;
        };
        let Some(trip_count) = exact_constant_trip_count(&candidate) else {
            // PERF: Generic runtime factor unrolling cloned 4/2/1 loop bodies
            // while preserving one serial recurrence, so it reduced only the
            // steady-state backedge and grew final memory-loop assembly. Keep
            // the original scalar loop unless a lane schedule separately
            // proves shared work, independent chains, and bounded pressure.
            counters.inc("rejected_dynamic_trip_count");
            continue;
        };
        if trip_count > MAX_FULL_UNROLL_TRIP_COUNT {
            counters.inc("rejected_full_unroll_trip_count");
        } else if let Some(boundary) =
            prepare_full_unroll_live_outs(&mut candidate, trip_count, &values)
        {
            let cloned_statements = candidate.body.len().checked_mul(trip_count);
            let expanded = if trip_count <= 1
                || cloned_statements.is_some_and(|statements| {
                    candidate.body.len() <= MAX_BODY_STATEMENTS
                        && statements <= MAX_FULL_UNROLL_CLONED_STATEMENTS
                }) {
                None
            } else {
                let specialization = specialization.get_or_insert_with(|| {
                    ValueSpecializationFacts::new(
                        function,
                        objects,
                        analyses,
                        reaching,
                        value_stability,
                    )
                });
                let Some(expansion) = build_value_specialized_expansion(
                    function,
                    analyses,
                    objects,
                    specialization,
                    &candidate,
                    trip_count,
                    &values,
                ) else {
                    counters.inc("rejected_full_unroll_statement_budget");
                    continue;
                };
                counters.add("specialized_loads_folded", expansion.folded_loads);
                counters.add("specialized_muls_removed", expansion.removed_muls);
                counters.inc("value_specialized_unrolls");
                Some(expansion.statements)
            };
            apply_full_unroll_candidate(function, candidate, trip_count, boundary, expanded)?;
            counters.inc("full_unrolls");
            counters.inc("loops_unrolled");
            // The analysis snapshot describes the old CFG. One rewrite per
            // function lets the enclosing loop fixed point rebuild exact facts.
            return Ok(ChangeSet::cfg());
        } else {
            counters.inc("rejected_full_unroll_observable_state");
        }
    }
    Ok(ChangeSet::none())
}

fn exact_constant_trip_count(candidate: &Candidate) -> Option<usize> {
    let Operand::Const(ConstValue::I32(bound)) = &candidate.bound else {
        return None;
    };
    // `match_candidate` already proved the SCEV recurrence `{0,+,1}` and the
    // canonical `i < bound` header. A non-negative constant bound is therefore
    // the exact trip count, not an estimate.
    usize::try_from(*bound).ok()
}

fn prepare_full_unroll_live_outs(
    candidate: &mut Candidate,
    trip_count: usize,
    values: &LoopValueContract,
) -> Option<LoopEliminationContract> {
    // An indirect write through either address would invalidate SCEV's exact
    // induction proof or make the removed per-iteration guard assignments
    // observable. Direct condition users are also rejected because the guard
    // would have supplied `true` before every original body execution.
    if values.is_address_exposed(candidate.induction)
        || values.is_address_exposed(candidate.condition)
        || candidate.body.iter().any(|statement| {
            statement_defines_local(statement, candidate.condition)
                || statement_uses_local(statement, candidate.condition)
        })
    {
        return None;
    }
    // This is the MIR-level LCSSA output mapping for loop elimination.
    // The zero-trip replacement preserves every entry value. Otherwise each
    // loop output must either be the explicitly repaired guard or be produced
    // by every expanded body iteration; an unmapped output makes deleting the
    // loop boundary invalid even when the local is not address-exposed.
    let boundary = values
        .elimination_contract(|local| {
            trip_count == 0
                || local == candidate.condition
                || candidate
                    .body
                    .iter()
                    .any(|statement| statement_defines_local(statement, local))
        })
        .ok()?;
    candidate.condition_live_out = values.is_output_at(candidate.condition, candidate.exit);
    Some(boundary)
}

fn match_candidate(
    function: &MirFunction,
    analyses: &AnalysisSnapshot,
    reaching: &ReachingDefinitionAnalysis,
    value_stability: &ValueStabilityAnalysis,
    natural_loop: &NaturalLoop,
    exit_facts: &mut Option<LoopExitFacts>,
) -> Option<(Candidate, LoopValueContract)> {
    let form = LoopSimplifyForm::analyze(function, analyses.cfg(), natural_loop)?;
    let control = analyses.exact_forward_lt_loop(function, natural_loop)?;
    if control.condition_form != LoopConditionForm::Direct
        || !control.has_single_latch_body(function, natural_loop, &form)
        || !control.has_zero_start_unit_step()
    {
        return None;
    }
    // Invariant: after preheader constant resolution, unrolling snapshots the
    // bound once. Every original header guard must observe that value.
    if !matches!(
        value_stability.is_loop_invariant(function, natural_loop, &control.bound),
        ValueStability::Stable(_)
    ) {
        return None;
    }
    let bound = reaching
        .i32_constant_before_terminator(function, form.preheader(), &control.bound)
        .value()
        .map(const_i32)
        .unwrap_or_else(|| control.bound.clone());

    let values = LoopExitFacts::get_or_compute(exit_facts, function, analyses.cfg())
        .contract(function, form.region(), form.header())
        .ok()?;
    let latch = function.blocks.get(control.latch)?;
    let max_body_statements = if candidate_is_exact_single_trip(&bound) {
        MAX_SINGLE_TRIP_BODY_STATEMENTS
    } else {
        MAX_SPECIALIZED_BODY_STATEMENTS
    };
    if !matches!(latch.terminator, Terminator::Goto(target) if target == natural_loop.header)
        || !(3..=max_body_statements).contains(&latch.statements.len())
        || latch
            .statements
            .iter()
            .filter(|statement| statement_defines_local(statement, control.induction))
            .count()
            != 1
    {
        return None;
    }
    // PERF: Generic memory-loop unrolling previously regressed BOOM by
    // increasing LSU traffic and spill pressure. Admit only a loop that both
    // reads memory and has a non-control scalar carried across the normalized
    // boundary (for example an integer or floating-point reduction). Pure
    // store/copy loops retain the established no-unroll policy.
    if !has_memory_loop_carried_scalar(function, &latch.statements, &values, control.induction) {
        return None;
    }

    if values.is_address_exposed(control.induction) || values.is_address_exposed(control.condition)
    {
        return None;
    }
    let candidate = Candidate {
        header: natural_loop.header,
        latch: control.latch,
        exit: control.exit,
        induction: control.induction,
        condition: control.condition,
        bound,
        body: latch.statements.clone(),
        condition_live_out: values.is_output_at(control.condition, control.exit),
    };
    Some((candidate, values))
}

fn candidate_is_exact_single_trip(bound: &Operand) -> bool {
    matches!(bound, Operand::Const(ConstValue::I32(1)))
}

fn has_memory_loop_carried_scalar(
    function: &MirFunction,
    body: &[Statement],
    values: &LoopValueContract,
    induction: LocalId,
) -> bool {
    body.iter().any(statement_reads_memory)
        && values.carried().iter().copied().any(|local| {
            local != induction
                && function
                    .locals
                    .get(local)
                    .is_some_and(|declaration| declaration.ty.scalar().is_some())
                && body
                    .iter()
                    .any(|statement| statement_defines_local(statement, local))
        })
}

#[derive(Debug)]
struct SpecializedExpansion {
    statements: Vec<Statement>,
    folded_loads: usize,
    removed_muls: usize,
}

struct ValueSpecializationFacts {
    alias: AliasFacts,
    range: RangeFacts,
    memory: MemorySsaLite,
    values: SmallObjectValueAnalysis,
}

impl ValueSpecializationFacts {
    fn new(
        function: &MirFunction,
        objects: &StaticObjectFacts,
        analyses: &AnalysisSnapshot,
        reaching: &ReachingDefinitionAnalysis,
        value_stability: &ValueStabilityAnalysis,
    ) -> Self {
        let alias = AliasFacts::new(function);
        let range = RangeFacts::new(function);
        let memory = MemorySsaLite::new(function, &alias);
        let values = SmallObjectValueAnalysis::new(
            function,
            objects,
            analyses.cfg(),
            analyses.dom(),
            analyses.loops(),
            analyses.scev(),
            reaching,
            &memory,
            value_stability,
        );
        Self {
            alias,
            range,
            memory,
            values,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PointerOrigin {
    base: MemoryBase,
    offset: usize,
}

struct ExpansionFolder<'a> {
    function: &'a MirFunction,
    dom: &'a DominatorTree,
    objects: &'a StaticObjectFacts,
    facts: &'a ValueSpecializationFacts,
    block: BasicBlockId,
    range: RangeState,
    pointer_origins: Vec<Option<PointerOrigin>>,
    constants: Vec<Option<ConstValue>>,
    folded_loads: usize,
}

impl<'a> ExpansionFolder<'a> {
    fn new(
        function: &'a MirFunction,
        dom: &'a DominatorTree,
        objects: &'a StaticObjectFacts,
        facts: &'a ValueSpecializationFacts,
        block: BasicBlockId,
        range: &'a RangeState,
    ) -> Self {
        Self {
            function,
            dom,
            objects,
            facts,
            block,
            range: range.clone(),
            pointer_origins: compute_pointer_origins(function),
            constants: vec![None; function.locals.len()],
            folded_loads: 0,
        }
    }

    fn set_i32(&mut self, local: LocalId, value: i32) -> Option<()> {
        *self.constants.get_mut(local.raw() as usize)? = Some(ConstValue::I32(value));
        Some(())
    }

    fn rewrite_statement(&mut self, original: &Statement, index: usize) -> Statement {
        let location = MemoryLocation::Statement {
            block: self.block.raw(),
            index,
        };
        let mut statement = original.clone();
        match &mut statement {
            Statement::Assign { place, rvalue } => {
                self.rewrite_place(place, location);
                self.rewrite_rvalue(rvalue, location);
                self.fold_rvalue(rvalue);
                self.simplify_i32(rvalue);
                if let Place::Local(local) = place {
                    let value = match rvalue {
                        Rvalue::Use(Operand::Const(value)) => Some(*value),
                        _ => None,
                    };
                    if let Some(slot) = self.constants.get_mut(local.raw() as usize) {
                        *slot = value;
                    }
                    let origin = self.pointer_origin_for_rvalue(rvalue);
                    if let Some(slot) = self.pointer_origins.get_mut(local.raw() as usize) {
                        *slot = origin;
                    }
                }
            }
            Statement::Store { address, value, .. } => {
                self.rewrite_operand(address, location);
                self.rewrite_operand(value, location);
            }
            Statement::StorePointer { place, value, .. } => {
                self.rewrite_place(place, location);
                self.rewrite_operand(value, location);
            }
            Statement::ZeroInit { place, .. } => self.rewrite_place(place, location),
        }
        // Preserve the original statement order in the abstract state. This
        // lets a later folded zero coefficient prove that the discarded load
        // address is in bounds using definitions earlier in the same replay.
        self.range.transfer_statement(&statement);
        statement
    }

    fn rewrite_rvalue(&mut self, rvalue: &mut Rvalue, location: MemoryLocation) {
        if let Rvalue::Load(place) = rvalue {
            let original = place.clone();
            if let Some(value) = self.constant_for_place(&original, location) {
                *rvalue = Rvalue::Use(Operand::Const(ConstValue::I32(value)));
                self.folded_loads += 1;
                return;
            }
        }
        match rvalue {
            Rvalue::Use(operand) => self.rewrite_operand(operand, location),
            Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => {
                self.rewrite_operand(arg, location);
            }
            Rvalue::Binary { lhs, rhs, .. } => {
                self.rewrite_operand(lhs, location);
                self.rewrite_operand(rhs, location);
            }
            Rvalue::AddressOf(place) | Rvalue::Load(place) | Rvalue::LoadPointer { place, .. } => {
                self.rewrite_place(place, location);
            }
        }
    }

    fn rewrite_operand(&mut self, operand: &mut Operand, location: MemoryLocation) {
        if let Operand::Copy(place) = operand {
            if let Place::Local(local) = place.as_ref() {
                if let Some(value) = self.constants.get(local.raw() as usize).copied().flatten() {
                    *operand = Operand::Const(value);
                    return;
                }
            } else {
                let original = place.as_ref().clone();
                if let Some(value) = self.constant_for_place(&original, location) {
                    *operand = Operand::Const(ConstValue::I32(value));
                    self.folded_loads += 1;
                    return;
                }
            }
        }
        match operand {
            Operand::Copy(place) | Operand::Move(place) => self.rewrite_place(place, location),
            Operand::Const(_) => {}
        }
    }

    fn rewrite_place(&mut self, place: &mut Place, location: MemoryLocation) {
        if let Place::Index { base, index, .. } = place {
            self.rewrite_place(base, location);
            self.rewrite_operand(index, location);
        }
    }

    fn constant_for_place(&self, place: &Place, location: MemoryLocation) -> Option<i32> {
        let origin = self.exact_place_origin(place)?;
        let analyzed_base = self.facts.alias.place_base(place);
        if analyzed_base.is_precise() && analyzed_base != origin.base {
            return None;
        }
        match self.facts.values.query_index(
            origin.base,
            origin.offset,
            place,
            location,
            self.block,
            &self.facts.alias,
            &self.facts.memory,
            self.dom,
        ) {
            SmallObjectValueQuery::Constant(value) => Some(value),
            SmallObjectValueQuery::Dynamic
            | SmallObjectValueQuery::NotTracked
            | SmallObjectValueQuery::Clobbered
            | SmallObjectValueQuery::UnknownDomain => None,
        }
    }

    fn exact_place_origin(&self, place: &Place) -> Option<PointerOrigin> {
        match place {
            Place::Local(local) => Some(PointerOrigin {
                base: MemoryBase::Local(local.raw()),
                offset: 0,
            }),
            Place::Global(symbol) => Some(PointerOrigin {
                base: MemoryBase::Global(symbol.raw()),
                offset: 0,
            }),
            Place::Deref(local) => self
                .pointer_origins
                .get(local.raw() as usize)
                .copied()
                .flatten(),
            Place::Index {
                base,
                index,
                stride,
                ..
            }
            | Place::PointerIndex {
                base,
                index,
                stride,
                ..
            } => {
                let mut origin = self.exact_place_origin(base)?;
                let index = self.exact_i32(index)?;
                let index = usize::try_from(index).ok()?;
                origin.offset = origin.offset.checked_add(index.checked_mul(*stride)?)?;
                Some(origin)
            }
        }
    }

    fn pointer_origin_for_rvalue(&self, rvalue: &Rvalue) -> Option<PointerOrigin> {
        match rvalue {
            Rvalue::AddressOf(place) => self.exact_place_origin(place),
            Rvalue::Use(Operand::Copy(place)) => match place.as_ref() {
                Place::Local(local) => self
                    .pointer_origins
                    .get(local.raw() as usize)
                    .copied()
                    .flatten(),
                _ => None,
            },
            Rvalue::Use(Operand::Const(_) | Operand::Move(_))
            | Rvalue::Unary { .. }
            | Rvalue::Binary { .. }
            | Rvalue::Cast { .. }
            | Rvalue::Load(_)
            | Rvalue::LoadPointer { .. } => None,
        }
    }

    fn exact_i32(&self, operand: &Operand) -> Option<i32> {
        match operand {
            Operand::Const(ConstValue::I32(value)) => Some(*value),
            Operand::Copy(place) => match place.as_ref() {
                Place::Local(local) => self
                    .constants
                    .get(local.raw() as usize)
                    .copied()
                    .flatten()
                    .and_then(|value| match value {
                        ConstValue::I32(value) => Some(value),
                        ConstValue::F32(_) | ConstValue::F64(_) | ConstValue::Integer { .. } => {
                            None
                        }
                    }),
                Place::Global(_)
                | Place::Deref(_)
                | Place::Index { .. }
                | Place::PointerIndex { .. } => None,
            },
            Operand::Const(
                ConstValue::F32(_) | ConstValue::F64(_) | ConstValue::Integer { .. },
            )
            | Operand::Move(_) => None,
        }
    }

    fn fold_rvalue(&self, rvalue: &mut Rvalue) {
        let value = match rvalue {
            Rvalue::Use(operand) => operand_const(operand),
            Rvalue::Unary { op, arg, ty } => {
                operand_const(arg).and_then(|value| fold_unary_const(*op, value, *ty))
            }
            Rvalue::Binary { op, lhs, rhs, ty } => operand_const(lhs)
                .zip(operand_const(rhs))
                .and_then(|(lhs, rhs)| fold_binary_const(*op, lhs, rhs, *ty)),
            Rvalue::Cast { arg, to, .. } => operand_const(arg).map(|value| value.cast_to(*to)),
            Rvalue::AddressOf(_) | Rvalue::Load(_) | Rvalue::LoadPointer { .. } => None,
        };
        if let Some(value) = value {
            *rvalue = Rvalue::Use(Operand::Const(value));
        }
    }

    fn simplify_i32(&self, rvalue: &mut Rvalue) {
        let Rvalue::Binary {
            op,
            lhs,
            rhs,
            ty: ScalarType::I32,
        } = rvalue
        else {
            return;
        };
        let lhs = lhs.clone();
        let rhs = rhs.clone();
        *rvalue = match (*op, operand_i32(&lhs), operand_i32(&rhs)) {
            (MirBinaryOp::Add, _, Some(0)) => Rvalue::Use(lhs),
            (MirBinaryOp::Add, Some(0), _) => Rvalue::Use(rhs),
            (MirBinaryOp::Sub, _, Some(0)) => Rvalue::Use(lhs),
            (MirBinaryOp::Mul, _, Some(1)) => Rvalue::Use(lhs),
            (MirBinaryOp::Mul, Some(1), _) => Rvalue::Use(rhs),
            (MirBinaryOp::Mul, _, Some(-1)) => Rvalue::Unary {
                op: MirUnaryOp::Neg,
                arg: lhs,
                ty: ScalarType::I32,
            },
            (MirBinaryOp::Mul, Some(-1), _) => Rvalue::Unary {
                op: MirUnaryOp::Neg,
                arg: rhs,
                ty: ScalarType::I32,
            },
            (MirBinaryOp::Mul, _, Some(0)) if self.operand_is_total(&lhs) => {
                Rvalue::Use(const_i32(0))
            }
            (MirBinaryOp::Mul, Some(0), _) if self.operand_is_total(&rhs) => {
                Rvalue::Use(const_i32(0))
            }
            _ => return,
        };
    }

    fn operand_is_total(&self, operand: &Operand) -> bool {
        match operand {
            Operand::Const(_) => true,
            Operand::Copy(place) => match place.as_ref() {
                Place::Local(_) => true,
                place => self.place_is_in_bounds(place),
            },
            Operand::Move(_) => false,
        }
    }

    fn place_is_in_bounds(&self, place: &Place) -> bool {
        let Some((base, _, max)) = self.place_origin_range(place) else {
            return false;
        };
        self.objects
            .object(self.function, base)
            .is_some_and(|object| max < object.element_count())
    }

    fn place_origin_range(&self, place: &Place) -> Option<(MemoryBase, usize, usize)> {
        match place {
            Place::Local(local) => Some((MemoryBase::Local(local.raw()), 0, 0)),
            Place::Global(symbol) => Some((MemoryBase::Global(symbol.raw()), 0, 0)),
            Place::Deref(local) => self
                .pointer_origins
                .get(local.raw() as usize)
                .copied()
                .flatten()
                .map(|origin| (origin.base, origin.offset, origin.offset))
                .or_else(|| {
                    let base = self.facts.alias.place_base(&Place::Deref(*local));
                    base.is_precise().then_some((base, 0, 0))
                }),
            Place::Index {
                base,
                index,
                stride,
                ..
            }
            | Place::PointerIndex {
                base,
                index,
                stride,
                ..
            } => {
                let (base, base_min, base_max) = self.place_origin_range(base)?;
                let (min, max) = self.i32_range(index)?;
                let min = usize::try_from(min).ok()?;
                let max = usize::try_from(max).ok()?;
                Some((
                    base,
                    base_min.checked_add(min.checked_mul(*stride)?)?,
                    base_max.checked_add(max.checked_mul(*stride)?)?,
                ))
            }
        }
    }

    fn i32_range(&self, operand: &Operand) -> Option<(i32, i32)> {
        if let Some(value) = self.exact_i32(operand) {
            return Some((value, value));
        }
        let Operand::Copy(place) = operand else {
            return None;
        };
        let Place::Local(local) = place.as_ref() else {
            return None;
        };
        match self.range.local_fact(*local) {
            IntRangeFact::Range { min, max } => Some((min, max)),
            IntRangeFact::Unknown => None,
        }
    }
}

fn operand_i32(operand: &Operand) -> Option<i32> {
    match operand {
        Operand::Const(ConstValue::I32(value)) => Some(*value),
        Operand::Const(ConstValue::F32(_) | ConstValue::F64(_) | ConstValue::Integer { .. })
        | Operand::Copy(_)
        | Operand::Move(_) => None,
    }
}

fn compute_pointer_origins(function: &MirFunction) -> Vec<Option<PointerOrigin>> {
    let mut definitions = vec![None::<Rvalue>; function.locals.len()];
    let mut conflicts = vec![false; function.locals.len()];
    for (_, block) in function.blocks.iter() {
        for statement in &block.statements {
            let Statement::Assign {
                place: Place::Local(local),
                rvalue,
            } = statement
            else {
                continue;
            };
            if function
                .locals
                .get(*local)
                .is_none_or(|declaration| !matches!(declaration.ty, MirType::Pointer { .. }))
            {
                continue;
            }
            let index = local.raw() as usize;
            if definitions[index].is_some() {
                conflicts[index] = true;
            } else {
                definitions[index] = Some(rvalue.clone());
            }
        }
    }

    let mut origins = vec![None; function.locals.len()];
    for _ in 0..function.locals.len().saturating_add(1) {
        let mut changed = false;
        for index in 0..definitions.len() {
            if conflicts[index] || origins[index].is_some() {
                continue;
            }
            let Some(rvalue) = definitions[index].as_ref() else {
                continue;
            };
            let origin = match rvalue {
                Rvalue::Use(Operand::Copy(place)) => match place.as_ref() {
                    Place::Local(local) => origins.get(local.raw() as usize).copied().flatten(),
                    _ => None,
                },
                Rvalue::AddressOf(place) => static_place_origin(place, &origins),
                Rvalue::Use(Operand::Const(_) | Operand::Move(_))
                | Rvalue::Unary { .. }
                | Rvalue::Binary { .. }
                | Rvalue::Cast { .. }
                | Rvalue::Load(_)
                | Rvalue::LoadPointer { .. } => None,
            };
            if let Some(origin) = origin {
                origins[index] = Some(origin);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    origins
}

fn static_place_origin(place: &Place, origins: &[Option<PointerOrigin>]) -> Option<PointerOrigin> {
    match place {
        Place::Local(local) => Some(PointerOrigin {
            base: MemoryBase::Local(local.raw()),
            offset: 0,
        }),
        Place::Global(symbol) => Some(PointerOrigin {
            base: MemoryBase::Global(symbol.raw()),
            offset: 0,
        }),
        Place::Deref(local) => origins.get(local.raw() as usize).copied().flatten(),
        Place::Index {
            base,
            index: Operand::Const(ConstValue::I32(index)),
            stride,
            ..
        }
        | Place::PointerIndex {
            base,
            index: Operand::Const(ConstValue::I32(index)),
            stride,
            ..
        } => {
            let mut origin = static_place_origin(base, origins)?;
            let index = usize::try_from(*index).ok()?;
            origin.offset = origin.offset.checked_add(index.checked_mul(*stride)?)?;
            Some(origin)
        }
        Place::Index { .. } | Place::PointerIndex { .. } => None,
    }
}

fn build_value_specialized_expansion(
    function: &MirFunction,
    analyses: &AnalysisSnapshot,
    objects: &StaticObjectFacts,
    specialization: &ValueSpecializationFacts,
    candidate: &Candidate,
    trip_count: usize,
    values: &LoopValueContract,
) -> Option<SpecializedExpansion> {
    if candidate.body.len() > MAX_SPECIALIZED_BODY_STATEMENTS || trip_count == 0 {
        return None;
    }
    let range = specialization.range.in_state(candidate.latch)?;
    let mut folder = ExpansionFolder::new(
        function,
        analyses.dom(),
        objects,
        specialization,
        candidate.latch,
        range,
    );
    let mut expanded = Vec::with_capacity(candidate.body.len().checked_mul(trip_count)?);
    for iteration in 0..trip_count {
        folder.set_i32(candidate.induction, i32::try_from(iteration).ok()?)?;
        for (index, statement) in candidate.body.iter().enumerate() {
            expanded.push(folder.rewrite_statement(statement, index));
        }
    }
    prune_dead_scalar_assignments(&mut expanded, values);

    let before = hot_cost(&candidate.body).checked_mul(trip_count)?;
    let after = hot_cost(&expanded);
    let removed_muls = before.muls.saturating_sub(after.muls);
    // PERF: Full unrolling beyond the normal 50-statement budget is useful
    // only when table specialization removes real dynamic memory work. The
    // sequential expansion reuses the original locals, so it adds no lane
    // pressure; the post-fold statement cap bounds I-cache exposure.
    if folder.folded_loads == 0
        || after.loads >= before.loads
        || after.muls > before.muls
        || after.stores > before.stores
        || after.div_rem > before.div_rem
        || expanded.len() > MAX_SPECIALIZED_EXPANDED_STATEMENTS
    {
        return None;
    }
    Some(SpecializedExpansion {
        statements: expanded,
        folded_loads: folder.folded_loads,
        removed_muls,
    })
}

fn prune_dead_scalar_assignments(statements: &mut Vec<Statement>, values: &LoopValueContract) {
    let mut live = values
        .outputs()
        .iter()
        .map(|output| output.local())
        .collect::<HashSet<_>>();
    let mut kept = Vec::with_capacity(statements.len());
    for statement in statements.iter().rev() {
        let destination = match statement {
            Statement::Assign {
                place: Place::Local(local),
                ..
            } => Some(*local),
            Statement::Assign { .. }
            | Statement::Store { .. }
            | Statement::StorePointer { .. }
            | Statement::ZeroInit { .. } => None,
        };
        let removable = match (destination, statement) {
            (
                Some(local),
                Statement::Assign {
                    rvalue,
                    place: Place::Local(_),
                },
            ) => {
                !values.is_address_exposed(local)
                    && !live.contains(&local)
                    && matches!(
                        EvaluationFacts::new(None).can_discard(rvalue),
                        EvaluationProof::Proven
                    )
            }
            _ => false,
        };
        if removable {
            continue;
        }
        if let Some(destination) = destination {
            live.remove(&destination);
        }
        visit_statement_use_locals(statement, &mut |local| {
            live.insert(local);
        });
        kept.push(statement.clone());
    }
    kept.reverse();
    *statements = kept;
}

#[derive(Debug, Clone, Copy, Default)]
struct HotCost {
    loads: usize,
    muls: usize,
    stores: usize,
    div_rem: usize,
}

impl HotCost {
    fn checked_mul(self, factor: usize) -> Option<Self> {
        Some(Self {
            loads: self.loads.checked_mul(factor)?,
            muls: self.muls.checked_mul(factor)?,
            stores: self.stores.checked_mul(factor)?,
            div_rem: self.div_rem.checked_mul(factor)?,
        })
    }
}

fn hot_cost(statements: &[Statement]) -> HotCost {
    let mut cost = HotCost::default();
    for statement in statements {
        visit_statement_copy_loads(statement, &mut |place, _| {
            let is_memory = !matches!(place, Place::Local(_));
            cost.loads += is_memory as usize;
            is_memory
        });
        match statement {
            Statement::Assign {
                place,
                rvalue: Rvalue::Binary { op, .. },
            } => {
                cost.muls += (*op == MirBinaryOp::Mul) as usize;
                cost.div_rem += matches!(op, MirBinaryOp::Div | MirBinaryOp::Rem) as usize;
                cost.stores += !matches!(place, Place::Local(_)) as usize;
            }
            Statement::Assign { place, .. } => {
                cost.stores += !matches!(place, Place::Local(_)) as usize;
            }
            Statement::Store { .. }
            | Statement::StorePointer { .. }
            | Statement::ZeroInit { .. } => cost.stores += 1,
        }
    }
    cost
}

fn apply_full_unroll_candidate(
    function: &mut MirFunction,
    candidate: Candidate,
    trip_count: usize,
    _boundary: LoopEliminationContract,
    specialized: Option<Vec<Statement>>,
) -> Result<(), CompileError> {
    let cloned_statements = candidate
        .body
        .len()
        .checked_mul(trip_count)
        .ok_or_else(|| CompileError::new("full-unroll statement count overflow"))?;
    let mut expanded = specialized.unwrap_or_else(|| {
        let mut expanded = Vec::with_capacity(cloned_statements.saturating_add(1));
        for _ in 0..trip_count {
            // PERF: Reusing the same locals keeps sequential iterations from
            // becoming simultaneously live. Statement order is unchanged
            // within and between iterations, preserving memory and FP order.
            expanded.extend(candidate.body.iter().cloned());
        }
        expanded
    });
    if candidate.condition_live_out {
        // The original loop reaches its exit only after the final header
        // compare writes false. The loop-value contract makes this repair
        // conditional on an actual loop output instead of pass-local scanning.
        expanded.push(Statement::Assign {
            place: Place::Local(candidate.condition),
            rvalue: Rvalue::Use(const_i32(0)),
        });
    }

    let header = function
        .blocks
        .get_mut(candidate.header)
        .ok_or_else(|| CompileError::new("internal error: missing full-unroll header"))?;
    header.statements = expanded;
    header.terminator = Terminator::Goto(candidate.exit);

    let latch = function
        .blocks
        .get_mut(candidate.latch)
        .ok_or_else(|| CompileError::new("internal error: missing full-unroll body"))?;
    // No predecessor reaches the old latch after the header becomes straight
    // line. Removing its backedge immediately keeps subsequent loop analyses
    // from mistaking unreachable scaffolding for a residual counted loop.
    latch.statements.clear();
    latch.terminator = Terminator::Goto(candidate.exit);
    Ok(())
}

fn statement_uses_local(statement: &Statement, local: LocalId) -> bool {
    let mut used = false;
    visit_statement_use_locals(statement, &mut |used_local| {
        used |= used_local == local;
    });
    used
}
