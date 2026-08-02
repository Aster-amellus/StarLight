use std::collections::HashSet;

use crate::hir::{ConstValue, ScalarType};
use crate::mir::analysis::scev::{ScevAnalysis, ScevValue};
use crate::mir::analysis::{Cfg, NaturalLoop};
use crate::mir::core::expr::{
    assign_copy, assign_i32_add_const, assign_i32_binary, assign_i32_const, assigned_copy,
    assigned_i32_const, const_i32, copied_local, copy_local, operand_const_i32 as operand_i32,
};
use crate::mir::core::loop_facts::{LoopRegion, LoopValueContract, ScalarRemainderContract};
use crate::mir::core::scalar_transfer::ScalarBlockTransfer;
use crate::mir::core::visit::{
    LocalAccessCounts, statement_def_place, statement_defines_local, statement_reads_local,
    terminator_reads_local,
};
use crate::mir::{
    BasicBlock, BasicBlockId, LocalId, MirBinaryOp, MirFunction, MirType, Operand, Place, Rvalue,
    Statement, Terminator,
};

/// Width of an adjacent-iteration lane schedule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LaneFactor(u8);

impl LaneFactor {
    pub(crate) const DESCENDING: [Self; 3] = [Self(8), Self(4), Self(2)];

    pub(crate) const fn width(self) -> usize {
        self.0 as usize
    }

    pub(crate) const fn step(self) -> i32 {
        self.width() as i32
    }

    pub(crate) const fn last_offset(self) -> i32 {
        self.step() - 1
    }
}

#[cfg(test)]
mod lane_factor_tests {
    use super::LaneFactor;

    #[test]
    fn lane_factor_orders_all_supported_widths_by_expected_benefit() {
        assert_eq!(LaneFactor::DESCENDING.map(LaneFactor::width), [8, 4, 2]);
    }
}

/// Structural loop form guaranteed by `loop-simplify`.
///
/// Construction succeeds only for a single-entry loop with a unique goto
/// preheader, a unique structural latch, and dedicated explicit exits. A
/// consumer that needs a plain backedge block must explicitly query
/// [`LoopSimplifyForm::unique_plain_goto_latch`]. `Return` and `Unreachable`
/// remain represented by [`LoopRegion`] because they have no CFG edge to split.
#[derive(Debug, Clone)]
pub struct LoopSimplifyForm {
    region: LoopRegion,
    preheader: BasicBlockId,
    header: BasicBlockId,
    latch: BasicBlockId,
    dedicated_exits: Vec<BasicBlockId>,
}

impl LoopSimplifyForm {
    pub fn analyze(function: &MirFunction, cfg: &Cfg, natural_loop: &NaturalLoop) -> Option<Self> {
        let preheader = unique_goto_preheader(function, cfg, natural_loop)?;
        let latch = natural_loop.unique_latch()?;

        let region = LoopRegion::from_natural_loop(function, cfg, natural_loop)?;
        if !region.has_single_external_entry(natural_loop.header, Some(preheader))
            || !region.explicit_exits_are_dedicated(cfg)
        {
            return None;
        }
        let dedicated_exits = region.exit_successors();

        Some(Self {
            region,
            preheader,
            header: natural_loop.header,
            latch,
            dedicated_exits,
        })
    }

    pub fn region(&self) -> &LoopRegion {
        &self.region
    }

    pub fn preheader(&self) -> BasicBlockId {
        self.preheader
    }

    pub fn header(&self) -> BasicBlockId {
        self.header
    }

    pub fn latch(&self) -> BasicBlockId {
        self.latch
    }

    /// Returns the latch only when it is a plain `goto` to the loop header.
    ///
    /// This keeps exact-shape consumers honest without forcing loop-simplify to
    /// materialize an otherwise useless bridge for every conditional or call
    /// backedge.
    pub fn unique_plain_goto_latch(&self, function: &MirFunction) -> Option<BasicBlockId> {
        function.blocks.get(self.latch).and_then(|block| {
            matches!(
                block.terminator,
                Terminator::Goto(target) if target == self.header
            )
            .then_some(self.latch)
        })
    }

    pub fn dedicated_exits(&self) -> &[BasicBlockId] {
        &self.dedicated_exits
    }
}

/// Normalized scalar control for one natural loop.
///
/// `predicate` compares `induction` against `bound` on the edge entering
/// `body`. `preheader` is the unique external predecessor; unlike
/// [`LoopSimplifyForm`], this analysis does not require that predecessor to end
/// in a plain `goto`. Original operand order and branch polarity are retained
/// so a transform can deliberately require a narrower source shape.
#[derive(Debug, Clone, PartialEq)]
pub struct CountedLoop {
    pub preheader: BasicBlockId,
    pub header: BasicBlockId,
    pub latch: BasicBlockId,
    pub body: BasicBlockId,
    pub exit: BasicBlockId,
    pub induction: LocalId,
    pub comparison: LocalId,
    pub comparison_statement: usize,
    pub condition: LocalId,
    pub condition_form: LoopConditionForm,
    pub guard_suffix_is_exact: bool,
    pub start: ScevValue,
    pub step: i32,
    pub induction_update_statements: Vec<usize>,
    pub predicate: MirBinaryOp,
    pub bound: Operand,
    pub original_predicate: MirBinaryOp,
    pub induction_on_lhs: bool,
    pub body_on_true: bool,
}

/// Two perfectly connected counted loops with stable iteration bounds.
///
/// This proves control connectivity and loop-closed scalar boundaries only;
/// clients still own the exact body shape, iteration-domain relation, and
/// memory-dependence proof for their rewrite.
#[derive(Debug, Clone)]
pub struct PerfectCountedLoopNest {
    pub outer: CountedLoop,
    pub inner: CountedLoop,
    pub outer_blocks: HashSet<BasicBlockId>,
    pub inner_blocks: HashSet<BasicBlockId>,
    pub outer_defs: HashSet<LocalId>,
    pub outer_values: LoopValueContract,
    pub inner_values: LoopValueContract,
}

/// A counted outer loop whose only imperfect region conditionally skips one
/// complete counted inner loop.
///
/// This is the control substrate for predicated strip-mine-and-jam. It proves
/// connectivity and loop-closed scalar boundaries only; the consumer still
/// owns predicate totality, affine memory dependence, and profitability.
#[derive(Debug, Clone)]
pub(crate) struct GuardedCountedLoopNest {
    pub(crate) outer: CountedLoop,
    pub(crate) inner: CountedLoop,
    pub(crate) predicate: BasicBlockId,
    pub(crate) inner_on_true: bool,
    pub(crate) outer_blocks: HashSet<BasicBlockId>,
    pub(crate) outer_defs: HashSet<LocalId>,
    pub(crate) outer_values: LoopValueContract,
}

impl PerfectCountedLoopNest {
    /// Checks that the perfect nest contains exactly the supplied inner-body
    /// region in addition to its canonical guards, preheader, and latches.
    pub fn has_exact_inner_region(&self, region: impl IntoIterator<Item = BasicBlockId>) -> bool {
        let mut inner = HashSet::from([self.inner.header, self.inner.latch]);
        inner.extend(region);
        let mut outer = inner.clone();
        outer.extend([self.outer.header, self.inner.preheader, self.outer.latch]);
        self.inner_blocks == inner && self.outer_blocks == outer
    }
}

/// Loop-closed control state shared by factor-jam rewrites.
///
/// The scalar outer loop remains the remainder path. The cloned inner guard
/// and initializer statements are snapshots from the same simplified counted
/// nest, so a rewrite does not rediscover control or scalar boundary facts
/// after it starts mutating the CFG.
#[derive(Debug, Clone)]
pub(crate) struct JammedLoopControl {
    pub(crate) outer_preheader: BasicBlockId,
    pub(crate) outer_header: BasicBlockId,
    pub(crate) outer_latch: BasicBlockId,
    pub(crate) outer_condition: LocalId,
    pub(crate) outer_induction: LocalId,
    pub(crate) bound: Operand,
    pub(crate) inner_condition_statements: Vec<Statement>,
    pub(crate) inner_condition: LocalId,
    pub(crate) inner_induction: LocalId,
    pub(crate) inner_bound: Operand,
    pub(crate) inner_update_temp: LocalId,
    pub(crate) inner_initializers: Vec<Statement>,
    pub(crate) outer_update_temp: LocalId,
}

/// Inner-loop body selected by one adjacent-lane schedule.
///
/// `Pair` executes two source iterations per steady-state backedge and retains
/// one scalar tail. The caller supplies bodies whose statement order already
/// preserves every lane's sequential semantics.
pub(crate) enum GroupedInnerSchedule {
    Scalar(Vec<Statement>),
    Pair {
        pair_limit: LocalId,
        pair_body: Vec<Statement>,
        tail_body: Vec<Statement>,
    },
}

impl GroupedInnerSchedule {
    const fn block_count(&self) -> usize {
        match self {
            Self::Scalar(_) => 4,
            Self::Pair { .. } => 8,
        }
    }
}

/// Local lanes used by one selected schedule factor.
///
/// A set may retain an existing lane-zero local or allocate every lane fresh.
/// Index sets are materialized only at a transform-selected use point, so a
/// template can keep them out of the hot inner loop when appropriate.
#[derive(Debug, Clone)]
pub(crate) struct LaneLocals(Vec<LocalId>);

impl LaneLocals {
    pub(crate) fn with_first(
        function: &mut MirFunction,
        first: LocalId,
        ty: MirType,
        factor: LaneFactor,
    ) -> Self {
        let mut locals = Vec::with_capacity(factor.width());
        locals.push(first);
        locals.extend((1..factor.width()).map(|_| function.push_temp(ty.clone())));
        Self(locals)
    }

    pub(crate) fn locals(&self) -> &[LocalId] {
        &self.0
    }

    /// Materializes lanes relative to lane zero.
    ///
    /// Callers must establish that evaluating the largest offset cannot
    /// overflow before placing these statements on an unconditional path.
    pub(crate) fn materialize_from_first(&self) -> Vec<Statement> {
        self.0
            .iter()
            .copied()
            .enumerate()
            .skip(1)
            .map(|(lane, destination)| assign_i32_add_const(destination, self.0[0], lane as i32))
            .collect()
    }
}

impl JammedLoopControl {
    pub(crate) fn from_counted_nest(
        function: &MirFunction,
        outer: &CountedLoop,
        inner: &CountedLoop,
        inner_initializers: Vec<Statement>,
        outer_update_temp: LocalId,
        boundary: ScalarRemainderContract,
    ) -> Option<Self> {
        let inner_condition_statements = function.blocks.get(inner.header)?.statements.clone();
        let outer_header = function.blocks.get(outer.header)?;
        // The grouped schedule rejoins the untouched scalar header before it
        // can exit. Consequently every scalar loop output must either be the
        // grouped outer recurrence itself or be recomputed by that mandatory
        // header. Lane-private outputs and all address-exposed definitions were
        // already rejected when the boundary proof was built.
        if boundary.outputs().iter().any(|local| {
            *local != outer.induction
                && *local != outer_update_temp
                && !outer_header
                    .statements
                    .iter()
                    .any(|statement| statement_defines_local(statement, *local))
        }) {
            return None;
        }
        Some(Self {
            outer_preheader: outer.preheader,
            outer_header: outer.header,
            outer_latch: outer.latch,
            outer_condition: outer.condition,
            outer_induction: outer.induction,
            bound: outer.bound.clone(),
            inner_condition_statements,
            inner_condition: inner.condition,
            inner_induction: inner.induction,
            inner_bound: inner.bound.clone(),
            inner_update_temp: inner.induction_update_temp(function)?,
            inner_initializers,
            outer_update_temp,
        })
    }

    /// Redirects the original scalar preheader only if its analyzed edge is
    /// still intact. This is the mutation boundary between the grouped path
    /// and the scalar remainder path.
    pub(crate) fn redirect_preheader(
        &self,
        function: &mut MirFunction,
        grouped_header: BasicBlockId,
    ) -> bool {
        let Some(block) = function.blocks.get_mut(self.outer_preheader) else {
            return false;
        };
        let Terminator::Goto(target) = &mut block.terminator else {
            return false;
        };
        if *target != self.outer_header {
            return false;
        }
        *target = grouped_header;
        true
    }

    pub(crate) fn outer_step(&self, step: i32) -> [Statement; 2] {
        [
            assign_i32_add_const(self.outer_update_temp, self.outer_induction, step),
            assign_copy(self.outer_induction, self.outer_update_temp),
        ]
    }

    /// Emits the canonical guarded grouped-inner-loop skeleton.
    ///
    /// The false grouped guard must enter the untouched scalar outer header,
    /// which is the zero-trip and remainder path. `latch` must reproduce every
    /// changed loop output before advancing the outer induction.
    pub(crate) fn append_grouped_inner_loop(
        &self,
        function: &mut MirFunction,
        group_header: BasicBlockId,
        blocks: &[BasicBlockId],
        initializers: Vec<Statement>,
        schedule: GroupedInnerSchedule,
        latch: Vec<Statement>,
    ) -> bool {
        match schedule {
            GroupedInnerSchedule::Scalar(body) => {
                let [_, group_inner_header, group_body, group_latch] = blocks else {
                    return false;
                };
                function
                    .blocks
                    .push(BasicBlock::goto(initializers, *group_inner_header));
                function.blocks.push(BasicBlock::switch_bool(
                    self.inner_condition_statements.clone(),
                    copy_local(self.inner_condition),
                    *group_latch,
                    *group_body,
                ));
                function
                    .blocks
                    .push(BasicBlock::goto(body, *group_inner_header));
                function.blocks.push(BasicBlock::goto(latch, group_header));
            }
            GroupedInnerSchedule::Pair {
                pair_limit,
                pair_body,
                mut tail_body,
            } => {
                let [
                    _,
                    entry_header,
                    setup,
                    pair_header,
                    pair_body_block,
                    tail_header,
                    tail_body_block,
                    group_latch,
                ] = blocks
                else {
                    return false;
                };
                function
                    .blocks
                    .push(BasicBlock::goto(initializers, *entry_header));
                function.blocks.push(BasicBlock::switch_bool(
                    self.inner_condition_statements.clone(),
                    copy_local(self.inner_condition),
                    *group_latch,
                    *setup,
                ));
                // On the constructed CFG, the accepted zero-based unit-step
                // loop reaches this setup only after proving one iteration
                // exists, so `bound - 1` separates complete pairs from the
                // optional scalar tail. MIR i32 subtraction is wrapping and
                // total, which also makes later hoisting across zero-trip safe.
                function.blocks.push(BasicBlock::goto(
                    vec![assign_i32_binary(
                        pair_limit,
                        MirBinaryOp::Sub,
                        self.inner_bound.clone(),
                        const_i32(1),
                    )],
                    *pair_header,
                ));
                function.blocks.push(BasicBlock::switch_bool(
                    vec![assign_i32_binary(
                        self.inner_condition,
                        MirBinaryOp::Lt,
                        copy_local(self.inner_induction),
                        copy_local(pair_limit),
                    )],
                    copy_local(self.inner_condition),
                    *tail_header,
                    *pair_body_block,
                ));
                function
                    .blocks
                    .push(BasicBlock::goto(pair_body, *pair_header));
                function.blocks.push(BasicBlock::switch_bool(
                    vec![assign_i32_binary(
                        self.inner_condition,
                        MirBinaryOp::Eq,
                        copy_local(self.inner_induction),
                        copy_local(pair_limit),
                    )],
                    copy_local(self.inner_condition),
                    *group_latch,
                    *tail_body_block,
                ));
                // A taken tail leaves the original loop condition false after
                // its final header check. Materialize that observable scalar
                // value before leaving the cloned inner loop.
                tail_body.push(assign_i32_const(self.inner_condition, 0));
                function
                    .blocks
                    .push(BasicBlock::goto(tail_body, *group_latch));
                function.blocks.push(BasicBlock::goto(latch, group_header));
            }
        }
        true
    }

    /// Emits overflow-safe lane guards followed by the grouped inner loop.
    ///
    /// Each successor lane is formed only after the previous lane compares
    /// below the i32 bound, so `lane + 1` cannot overflow. The untouched scalar
    /// header remains the zero-trip and remainder path.
    pub(crate) fn append_staged_grouped_inner_loop(
        &self,
        function: &mut MirFunction,
        factor: LaneFactor,
        indices: LaneLocals,
        initializers: Vec<Statement>,
        body: GroupedInnerSchedule,
        latch: Vec<Statement>,
    ) -> bool {
        let inner_blocks = body.block_count();
        let Some(block_count) = factor.width().checked_add(inner_blocks) else {
            return false;
        };
        let blocks = match function.next_block_ids_vec(block_count) {
            Some(blocks) => blocks,
            None => return false,
        };
        for lane in 0..factor.width() {
            let mut statements = Vec::with_capacity(2);
            if lane != 0 {
                statements.push(assign_i32_add_const(
                    indices.locals()[lane],
                    indices.locals()[lane - 1],
                    1,
                ));
            }
            statements.push(assign_i32_binary(
                self.outer_condition,
                MirBinaryOp::Lt,
                copy_local(indices.locals()[lane]),
                self.bound.clone(),
            ));
            function.blocks.push(BasicBlock::switch_bool(
                statements,
                copy_local(self.outer_condition),
                self.outer_header,
                blocks[lane + 1],
            ));
        }
        self.append_grouped_inner_loop(
            function,
            blocks[0],
            &blocks[factor.width()..],
            initializers,
            body,
            latch,
        ) && self.redirect_preheader(function, blocks[0])
    }

    /// Emits an all-active fast path for a lane predicate outside the inner loop.
    ///
    /// A failed range or predicate guard executes one untouched scalar outer
    /// iteration, whose latch retries this grouped header. Thus sparse active
    /// lanes retain exact behavior without cloning the scalar body, while a
    /// dense run can share the inner-loop load and backedge.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn append_staged_predicated_grouped_inner_loop(
        &self,
        function: &mut MirFunction,
        factor: LaneFactor,
        indices: LaneLocals,
        predicate_statements: Vec<Vec<Statement>>,
        predicate_condition: LocalId,
        active_on_true: bool,
        initializers: Vec<Statement>,
        body: GroupedInnerSchedule,
        latch: Vec<Statement>,
    ) -> bool {
        let width = factor.width();
        if predicate_statements.len() != width {
            return false;
        }
        let inner_blocks = body.block_count();
        let Some(block_count) = width
            .checked_mul(2)
            .and_then(|count| count.checked_add(inner_blocks))
        else {
            return false;
        };
        let blocks = match function.next_block_ids_vec(block_count) {
            Some(blocks) => blocks,
            None => return false,
        };

        for lane in 0..width {
            let mut statements = Vec::with_capacity(2);
            if lane != 0 {
                statements.push(assign_i32_add_const(
                    indices.locals()[lane],
                    indices.locals()[lane - 1],
                    1,
                ));
            }
            statements.push(assign_i32_binary(
                self.outer_condition,
                MirBinaryOp::Lt,
                copy_local(indices.locals()[lane]),
                self.bound.clone(),
            ));
            function.blocks.push(BasicBlock::switch_bool(
                statements,
                copy_local(self.outer_condition),
                self.outer_header,
                blocks[lane + 1],
            ));
        }

        for (lane, statements) in predicate_statements.into_iter().enumerate() {
            let next = blocks[width + lane + 1];
            let (false_target, true_target) = if active_on_true {
                (self.outer_header, next)
            } else {
                (next, self.outer_header)
            };
            function.blocks.push(BasicBlock::switch_bool(
                statements,
                copy_local(predicate_condition),
                false_target,
                true_target,
            ));
        }

        self.append_grouped_inner_loop(
            function,
            blocks[0],
            &blocks[width * 2..],
            initializers,
            body,
            latch,
        ) && self.redirect_predicated_boundaries(function, blocks[0])
    }

    fn redirect_predicated_boundaries(
        &self,
        function: &mut MirFunction,
        grouped_header: BasicBlockId,
    ) -> bool {
        if self.outer_preheader == self.outer_latch
            || ![self.outer_preheader, self.outer_latch]
                .into_iter()
                .all(|block_id| {
                    function.blocks.get(block_id).is_some_and(|block| {
                        matches!(block.terminator, Terminator::Goto(target) if target == self.outer_header)
                    })
                })
        {
            return false;
        }
        for block_id in [self.outer_preheader, self.outer_latch] {
            let Some(block) = function.blocks.get_mut(block_id) else {
                return false;
            };
            block.terminator = Terminator::Goto(grouped_header);
        }
        true
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoopConditionForm {
    Direct,
    Copy,
    NeZero,
}

/// Clones exactly the requested zero initializers from a loop preheader.
///
/// Unused scalar initializers may coexist in the block but are intentionally
/// omitted from the transformed path.
pub fn clone_zero_initializers(
    function: &MirFunction,
    local_counts: &LocalAccessCounts,
    counted: &CountedLoop,
    required: &[LocalId],
) -> Option<Vec<Statement>> {
    let block = function.blocks.get(counted.preheader)?;
    if !counted.has_zero_start_unit_step()
        || !matches!(block.terminator, Terminator::Goto(target) if target == counted.header)
    {
        return None;
    }
    let mut selected = Vec::with_capacity(required.len());
    for local in required {
        let mut matches = block
            .statements
            .iter()
            .enumerate()
            .filter(|(_, statement)| assigned_i32_const(statement) == Some((*local, 0)));
        selected.push(matches.next()?);
        matches.next().is_none().then_some(())?;
    }
    if block
        .statements
        .iter()
        .enumerate()
        .any(|(index, statement)| {
            !selected
                .iter()
                .any(|(selected_index, _)| *selected_index == index)
                && !unobservable_local_initializer(statement, local_counts)
        })
    {
        return None;
    }
    selected.sort_by_key(|(index, _)| *index);
    Some(
        selected
            .into_iter()
            .map(|(_, statement)| statement.clone())
            .collect(),
    )
}

fn unobservable_local_initializer(statement: &Statement, local_counts: &LocalAccessCounts) -> bool {
    assigned_i32_const(statement)
        .map(|(destination, _)| destination)
        .or_else(|| assigned_copy(statement).map(|(destination, _)| destination))
        .is_some_and(|destination| local_counts.is_single_def_unused(destination))
}

#[derive(Debug, Clone)]
pub struct AccumulatorOutputLatch {
    pub output: Statement,
    pub update_temp: LocalId,
}

#[derive(Debug, Clone)]
pub struct MultiplyAddReduction {
    pub accumulator: LocalId,
    pub lhs: Operand,
    pub rhs: Operand,
    pub defined_locals: Vec<LocalId>,
}

/// Recognizes the equation `accumulator' = accumulator + lhs * rhs`.
///
/// Copy depth, temporary identity, and independent total assignments are
/// erased by the scalar equation graph. Consumers still own loop closure,
/// memory dependence, and profitability.
pub fn find_multiply_add_reduction(
    function: &MirFunction,
    statements: &[Statement],
) -> Option<MultiplyAddReduction> {
    let transfer =
        ScalarBlockTransfer::analyze_statements_with_memory_inputs(function, statements)?;
    let mut reductions = transfer
        .defined_locals()
        .filter_map(|accumulator| match_multiply_add_reduction(&transfer, accumulator));
    let reduction = reductions.next()?;
    reductions.next().is_none().then_some(reduction)
}

fn match_multiply_add_reduction(
    transfer: &ScalarBlockTransfer,
    accumulator: LocalId,
) -> Option<MultiplyAddReduction> {
    let output = transfer.output(accumulator)?;
    let (lhs, rhs) = transfer.binary(output, MirBinaryOp::Add)?;
    let product = match (transfer.input(lhs), transfer.input(rhs)) {
        (Some(local), _) if local == accumulator => rhs,
        (_, Some(local)) if local == accumulator => lhs,
        _ => return None,
    };
    let (lhs, rhs) = transfer.binary(product, MirBinaryOp::Mul)?;
    let mut defined_locals = transfer.defined_locals().collect::<Vec<_>>();
    defined_locals.sort_by_key(|local| local.raw());
    if defined_locals.iter().any(|local| {
        transfer
            .output(*local)
            .is_none_or(|value| !transfer.depends_on(output, value))
    }) {
        return None;
    }
    Some(MultiplyAddReduction {
        accumulator,
        lhs: transfer.operand(lhs)?,
        rhs: transfer.operand(rhs)?,
        defined_locals,
    })
}

/// Matches one accumulator output plus the complete SCEV-proven IV update.
///
/// Computing the next IV may precede the output, but committing it may not:
/// an indexed output can still read the current IV directly.
pub fn match_accumulator_output_latch(
    function: &MirFunction,
    counted: &CountedLoop,
    accumulator: LocalId,
) -> Option<AccumulatorOutputLatch> {
    let block = function.blocks.get(counted.latch)?;
    if counted.step != 1
        || counted.induction_update_statements.is_empty()
        || !matches!(block.terminator, Terminator::Goto(target) if target == counted.header)
    {
        return None;
    }
    let mut outputs = block
        .statements
        .iter()
        .enumerate()
        .filter(|(_, statement)| {
            matches!(
                statement,
                Statement::Assign {
                    place: Place::Index { .. },
                    rvalue: Rvalue::Use(value),
                } if copied_local(value) == Some(accumulator)
            )
        });
    let (output_index, output) = outputs.next()?;
    outputs.next().is_none().then_some(())?;
    if block.statements.iter().enumerate().any(|(index, _)| {
        index != output_index && !counted.induction_update_statements.contains(&index)
    }) {
        return None;
    }
    let writeback_index = counted.induction_writeback_index(function)?;
    if output_index >= writeback_index {
        return None;
    }
    Some(AccumulatorOutputLatch {
        output: output.clone(),
        update_temp: counted.induction_update_temp(function)?,
    })
}

impl CountedLoop {
    /// Returns whether this control is the complete body of a two-block
    /// loop-simplify region whose body and structural latch are the same block.
    ///
    /// This is the common boundary required by transforms that summarize or
    /// rotate one straight-line iteration. It proves no predicate, scalar, or
    /// memory semantics beyond the counted control itself.
    pub fn has_single_latch_body(
        &self,
        function: &MirFunction,
        natural_loop: &NaturalLoop,
        form: &LoopSimplifyForm,
    ) -> bool {
        natural_loop.blocks.len() == 2
            && self.header != self.latch
            && self.body == self.latch
            && form.preheader() == self.preheader
            && form.header() == self.header
            && form.unique_plain_goto_latch(function) == Some(self.latch)
            && form.dedicated_exits() == [self.exit]
    }

    pub fn has_forward_lt_guard(&self) -> bool {
        self.original_predicate == MirBinaryOp::Lt && self.induction_on_lhs && self.body_on_true
    }

    pub fn has_exact_forward_lt_guard(&self) -> bool {
        self.comparison_statement == 0 && self.guard_suffix_is_exact && self.has_forward_lt_guard()
    }

    pub fn has_zero_start_unit_step(&self) -> bool {
        self.step == 1 && self.start == ScevValue::ConstI32(0)
    }

    pub fn has_zero_start_unit_step_from(&self, preheader: BasicBlockId) -> bool {
        self.preheader == preheader && self.has_zero_start_unit_step()
    }

    /// Proves that every temporary in the SCEV-recognized IV update is private
    /// to that update chain.
    pub fn has_closed_induction_update(
        &self,
        function: &MirFunction,
        local_counts: &LocalAccessCounts,
    ) -> bool {
        let Some(latch) = function.blocks.get(self.latch) else {
            return false;
        };
        matches!(latch.terminator, Terminator::Goto(_))
            && !self.induction_update_statements.is_empty()
            && self
                .induction_update_statements
                .windows(2)
                .all(|pair| pair[0] < pair[1])
            && self.induction_update_statements.iter().all(|index| {
                matches!(
                    latch.statements.get(*index).and_then(statement_def_place),
                    Some(Place::Local(local))
                        if *local == self.induction
                            || local_counts.is_single_def_single_use(*local)
                )
            })
    }

    /// Returns whether the IV is read only by its normalized comparison and
    /// update chain inside `blocks`.
    pub fn induction_is_control_only(
        &self,
        function: &MirFunction,
        blocks: &HashSet<BasicBlockId>,
    ) -> bool {
        blocks.iter().all(|block_id| {
            function.blocks.get(*block_id).is_some_and(|block| {
                block
                    .statements
                    .iter()
                    .enumerate()
                    .all(|(index, statement)| {
                        (*block_id == self.header && index == self.comparison_statement)
                            || (*block_id == self.latch
                                && self.induction_update_statements.contains(&index))
                            || !statement_reads_local(statement, self.induction)
                    })
                    && !terminator_reads_local(&block.terminator, self.induction)
            })
        })
    }

    pub fn induction_update_temp(&self, function: &MirFunction) -> Option<LocalId> {
        let block = function.blocks.get(self.latch)?;
        let Place::Local(local) = statement_def_place(
            block
                .statements
                .get(*self.induction_update_statements.first()?)?,
        )?
        else {
            return None;
        };
        Some(*local)
    }

    /// Locates the SCEV update statement that commits the next induction value.
    pub fn induction_writeback_index(&self, function: &MirFunction) -> Option<usize> {
        let block = function.blocks.get(self.latch)?;
        self.induction_update_statements
            .iter()
            .copied()
            .find(|index| {
                block
                    .statements
                    .get(*index)
                    .is_some_and(|statement| statement_defines_local(statement, self.induction))
            })
    }

    /// Returns the update temporary when the latch contains no loop work
    /// other than the SCEV-proven recurrence.
    pub fn exclusive_induction_update_temp(&self, function: &MirFunction) -> Option<LocalId> {
        let block = function.blocks.get(self.latch)?;
        if self.step != 1
            || block.statements.len() != self.induction_update_statements.len()
            || !matches!(block.terminator, Terminator::Goto(target) if target == self.header)
        {
            return None;
        }
        self.induction_update_temp(function)
    }

    /// Clones the complete SCEV-proven recurrence update, including any
    /// block-local copy chain between the arithmetic result and the IV.
    pub fn clone_induction_update(&self, function: &MirFunction) -> Option<Vec<Statement>> {
        let block = function.blocks.get(self.latch)?;
        self.induction_update_statements
            .iter()
            .map(|index| block.statements.get(*index).cloned())
            .collect()
    }
}

/// Recognizes normalized counted control for exactly one requested loop.
///
/// SCEV owns recurrence facts; this query combines them with CFG shape only
/// when a transform actually needs counted-loop legality.
pub fn analyze_counted_loop(
    function: &MirFunction,
    cfg: &Cfg,
    natural_loop: &NaturalLoop,
    scev: &ScevAnalysis,
) -> Option<CountedLoop> {
    let latch = natural_loop.unique_latch()?;
    let loop_blocks = loop_block_set(natural_loop);
    let preheader = unique_external_predecessor(cfg, natural_loop)?;
    let block = function.blocks.get(natural_loop.header)?;
    let Terminator::SwitchBool {
        discr,
        false_target,
        true_target,
    } = &block.terminator
    else {
        return None;
    };
    let branch_condition = copied_local(discr)?;

    let (body, exit, body_on_true) = match (
        loop_blocks.contains(true_target),
        loop_blocks.contains(false_target),
    ) {
        (true, false) => (*true_target, *false_target, true),
        (false, true) => (*false_target, *true_target, false),
        _ => return None,
    };

    let (
        comparison_statement,
        comparison_result,
        condition,
        condition_form,
        guard_suffix_is_exact,
        original_predicate,
        induction,
        bound,
        induction_on_lhs,
    ) = block
        .statements
        .iter()
        .enumerate()
        .rev()
        .find_map(|(index, statement)| {
            let Statement::Assign {
                place: Place::Local(comparison_result),
                rvalue:
                    Rvalue::Binary {
                        op,
                        lhs,
                        rhs,
                        ty: ScalarType::I32,
                    },
            } = statement
            else {
                return None;
            };
            if !is_comparison(*op) {
                return None;
            }
            let (condition_form, guard_suffix_is_exact) = normalized_condition(
                &block.statements[index + 1..],
                *comparison_result,
                branch_condition,
            )?;
            let lhs_induction = copied_local(lhs)
                .filter(|local| scev.add_rec(natural_loop.header, *local).is_some());
            let rhs_induction = copied_local(rhs)
                .filter(|local| scev.add_rec(natural_loop.header, *local).is_some());
            let (induction, bound, induction_on_lhs) = match (lhs_induction, rhs_induction) {
                (Some(induction), None) => (induction, rhs.clone(), true),
                (None, Some(induction)) => (induction, lhs.clone(), false),
                _ => return None,
            };
            matches!(bound, Operand::Const(ConstValue::I32(_)) | Operand::Copy(_)).then_some((
                index,
                *comparison_result,
                branch_condition,
                condition_form,
                guard_suffix_is_exact,
                *op,
                induction,
                bound,
                induction_on_lhs,
            ))
        })?;

    let add_rec = scev.add_rec(natural_loop.header, induction)?;
    if add_rec.latch != latch || add_rec.step == 0 {
        return None;
    }
    let mut predicate = if induction_on_lhs {
        original_predicate
    } else {
        swap_comparison(original_predicate)?
    };
    if !body_on_true {
        predicate = invert_comparison(predicate)?;
    }

    Some(CountedLoop {
        preheader,
        header: natural_loop.header,
        latch,
        body,
        exit,
        induction,
        comparison: comparison_result,
        comparison_statement,
        condition,
        condition_form,
        guard_suffix_is_exact,
        start: add_rec.start.clone(),
        step: add_rec.step,
        induction_update_statements: add_rec.update_statements.clone(),
        predicate,
        bound,
        original_predicate,
        induction_on_lhs,
        body_on_true,
    })
}

pub fn analyze_square_counted_loop_nest(
    function: &MirFunction,
    cfg: &Cfg,
    scev: &ScevAnalysis,
    outer_loop: &NaturalLoop,
    inner_loop: &NaturalLoop,
) -> Option<PerfectCountedLoopNest> {
    let nest = analyze_perfect_counted_loop_nest(function, cfg, scev, outer_loop, inner_loop)?;
    if nest.outer.bound != nest.inner.bound
        || !nest
            .outer
            .has_zero_start_unit_step_from(nest.outer.preheader)
        || !nest
            .inner
            .has_zero_start_unit_step_from(nest.inner.preheader)
    {
        return None;
    }
    Some(nest)
}

pub fn analyze_perfect_counted_loop_nest(
    function: &MirFunction,
    cfg: &Cfg,
    scev: &ScevAnalysis,
    outer_loop: &NaturalLoop,
    inner_loop: &NaturalLoop,
) -> Option<PerfectCountedLoopNest> {
    let outer = analyze_counted_loop(function, cfg, outer_loop, scev)?;
    let inner = analyze_counted_loop(function, cfg, inner_loop, scev)?;
    if !outer.has_exact_forward_lt_guard()
        || !inner.has_exact_forward_lt_guard()
        || outer.body != inner.preheader
        || inner.exit != outer.latch
        || !is_plain_backedge(function, outer.latch, outer.header)
        || !is_plain_backedge(function, inner.latch, inner.header)
    {
        return None;
    }

    let outer_blocks = loop_block_set(outer_loop);
    let inner_blocks = loop_block_set(inner_loop);
    let outer_defs =
        crate::mir::core::loop_facts::assigned_locals_in_blocks(function, &outer_blocks)?;
    let inner_defs =
        crate::mir::core::loop_facts::assigned_locals_in_blocks(function, &inner_blocks)?;
    if !crate::mir::core::loop_facts::i32_operand_is_loop_invariant(&outer.bound, &outer_defs)
        || !crate::mir::core::loop_facts::i32_operand_is_loop_invariant(&inner.bound, &inner_defs)
    {
        return None;
    }
    let outer_form = LoopSimplifyForm::analyze(function, cfg, outer_loop)?;
    let inner_form = LoopSimplifyForm::analyze(function, cfg, inner_loop)?;
    let outer_values = LoopValueContract::analyze(function, cfg, &outer_form).ok()?;
    let inner_values = LoopValueContract::analyze(function, cfg, &inner_form).ok()?;

    Some(PerfectCountedLoopNest {
        outer,
        inner,
        outer_blocks,
        inner_blocks,
        outer_defs,
        outer_values,
        inner_values,
    })
}

pub(crate) fn analyze_guarded_counted_loop_nest(
    function: &MirFunction,
    cfg: &Cfg,
    scev: &ScevAnalysis,
    outer_loop: &NaturalLoop,
    inner_loop: &NaturalLoop,
) -> Option<GuardedCountedLoopNest> {
    let outer = analyze_counted_loop(function, cfg, outer_loop, scev)?;
    let inner = analyze_counted_loop(function, cfg, inner_loop, scev)?;
    if !outer.has_exact_forward_lt_guard()
        || !inner.has_exact_forward_lt_guard()
        || !is_plain_backedge(function, outer.latch, outer.header)
        || !is_plain_backedge(function, inner.latch, inner.header)
    {
        return None;
    }

    let predicate = outer.body;
    let Terminator::SwitchBool {
        false_target,
        true_target,
        ..
    } = &function.blocks.get(predicate)?.terminator
    else {
        return None;
    };
    let (inner_on_true, inactive_target) = if *true_target == inner.preheader {
        (true, *false_target)
    } else if *false_target == inner.preheader {
        (false, *true_target)
    } else {
        return None;
    };
    let bridge_to_outer_latch = |block_id: BasicBlockId| {
        function.blocks.get(block_id).is_some_and(|block| {
            block.statements.is_empty()
                && matches!(block.terminator, Terminator::Goto(target) if target == outer.latch)
        })
    };
    let inactive_bridge = if inactive_target == outer.latch {
        None
    } else if bridge_to_outer_latch(inactive_target) {
        Some(inactive_target)
    } else {
        return None;
    };
    let inner_exit_bridge = if inner.exit == outer.latch {
        None
    } else if bridge_to_outer_latch(inner.exit) {
        Some(inner.exit)
    } else {
        return None;
    };

    let inner_blocks = loop_block_set(inner_loop);
    if inner_blocks != HashSet::from([inner.header, inner.latch]) {
        return None;
    }
    let outer_blocks = loop_block_set(outer_loop);
    let mut expected_outer = HashSet::from([
        outer.header,
        predicate,
        inner.preheader,
        inner.header,
        inner.latch,
        outer.latch,
    ]);
    expected_outer.extend(inner_exit_bridge);
    expected_outer.extend(inactive_bridge);
    if outer_blocks != expected_outer {
        return None;
    }

    let outer_defs =
        crate::mir::core::loop_facts::assigned_locals_in_blocks(function, &outer_blocks)?;
    let inner_defs =
        crate::mir::core::loop_facts::assigned_locals_in_blocks(function, &inner_blocks)?;
    if !crate::mir::core::loop_facts::i32_operand_is_loop_invariant(&outer.bound, &outer_defs)
        || !crate::mir::core::loop_facts::i32_operand_is_loop_invariant(&inner.bound, &inner_defs)
    {
        return None;
    }
    let outer_form = LoopSimplifyForm::analyze(function, cfg, outer_loop)?;
    let inner_form = LoopSimplifyForm::analyze(function, cfg, inner_loop)?;
    let outer_values = LoopValueContract::analyze(function, cfg, &outer_form).ok()?;
    LoopValueContract::analyze(function, cfg, &inner_form).ok()?;

    Some(GuardedCountedLoopNest {
        outer,
        inner,
        predicate,
        inner_on_true,
        outer_blocks,
        outer_defs,
        outer_values,
    })
}

pub fn unique_goto_preheader(
    function: &MirFunction,
    cfg: &Cfg,
    natural_loop: &NaturalLoop,
) -> Option<BasicBlockId> {
    // Loop transforms rely on a single non-loop predecessor that falls through
    // with a plain goto; other outside entries make rewriting ambiguous.
    let preheader = unique_external_predecessor(cfg, natural_loop)?;
    let block = function.blocks.get(preheader)?;
    matches!(block.terminator, Terminator::Goto(target) if target == natural_loop.header)
        .then_some(preheader)
}

pub fn unique_external_predecessor(cfg: &Cfg, natural_loop: &NaturalLoop) -> Option<BasicBlockId> {
    let mut predecessors = cfg
        .predecessors(natural_loop.header)
        .iter()
        .copied()
        .filter(|block| !natural_loop.blocks.contains(block));
    let predecessor = predecessors.next()?;
    predecessors.next().is_none().then_some(predecessor)
}

pub fn loop_block_set(natural_loop: &NaturalLoop) -> HashSet<BasicBlockId> {
    natural_loop.blocks.iter().copied().collect()
}

fn is_plain_backedge(function: &MirFunction, latch: BasicBlockId, header: BasicBlockId) -> bool {
    function
        .blocks
        .get(latch)
        .is_some_and(|block| block.terminator == Terminator::Goto(header))
}

pub fn induction_step(local: LocalId, rvalue: &Rvalue) -> Option<i32> {
    match rvalue {
        Rvalue::Binary {
            op: MirBinaryOp::Add,
            lhs,
            rhs,
            ..
        } if operand_local(lhs) == Some(local) => operand_i32(rhs),
        Rvalue::Binary {
            op: MirBinaryOp::Add,
            lhs,
            rhs,
            ..
        } if operand_local(rhs) == Some(local) => operand_i32(lhs),
        Rvalue::Binary {
            op: MirBinaryOp::Sub,
            lhs,
            rhs,
            ..
        } if operand_local(lhs) == Some(local) => operand_i32(rhs).map(i32::wrapping_neg),
        _ => None,
    }
}

fn operand_local(operand: &Operand) -> Option<LocalId> {
    let Operand::Copy(place) = operand else {
        return None;
    };
    let Place::Local(local) = place.as_ref() else {
        return None;
    };
    Some(*local)
}

fn normalized_condition(
    tail: &[Statement],
    comparison: LocalId,
    branch_condition: LocalId,
) -> Option<(LoopConditionForm, bool)> {
    if branch_condition == comparison {
        return (!tail
            .iter()
            .any(|statement| statement_defines_local(statement, comparison)))
        .then_some((LoopConditionForm::Direct, tail.is_empty()));
    }
    match tail {
        [
            Statement::Assign {
                place: Place::Local(condition),
                rvalue: Rvalue::Use(source),
            },
        ] if *condition == branch_condition && copied_local(source) == Some(comparison) => {
            Some((LoopConditionForm::Copy, true))
        }
        [
            Statement::Assign {
                place: Place::Local(condition),
                rvalue:
                    Rvalue::Binary {
                        op: MirBinaryOp::Ne,
                        lhs,
                        rhs,
                        ty: ScalarType::I32,
                    },
            },
        ] if *condition == branch_condition
            && ((copied_local(lhs) == Some(comparison) && operand_i32(rhs) == Some(0))
                || (copied_local(rhs) == Some(comparison) && operand_i32(lhs) == Some(0))) =>
        {
            Some((LoopConditionForm::NeZero, true))
        }
        _ => None,
    }
}

const fn is_comparison(op: MirBinaryOp) -> bool {
    matches!(
        op,
        MirBinaryOp::Eq
            | MirBinaryOp::Ne
            | MirBinaryOp::Lt
            | MirBinaryOp::Le
            | MirBinaryOp::Gt
            | MirBinaryOp::Ge
    )
}

const fn swap_comparison(op: MirBinaryOp) -> Option<MirBinaryOp> {
    match op {
        MirBinaryOp::Eq => Some(MirBinaryOp::Eq),
        MirBinaryOp::Ne => Some(MirBinaryOp::Ne),
        MirBinaryOp::Lt => Some(MirBinaryOp::Gt),
        MirBinaryOp::Le => Some(MirBinaryOp::Ge),
        MirBinaryOp::Gt => Some(MirBinaryOp::Lt),
        MirBinaryOp::Ge => Some(MirBinaryOp::Le),
        _ => None,
    }
}

const fn invert_comparison(op: MirBinaryOp) -> Option<MirBinaryOp> {
    match op {
        MirBinaryOp::Eq => Some(MirBinaryOp::Ne),
        MirBinaryOp::Ne => Some(MirBinaryOp::Eq),
        MirBinaryOp::Lt => Some(MirBinaryOp::Ge),
        MirBinaryOp::Le => Some(MirBinaryOp::Gt),
        MirBinaryOp::Gt => Some(MirBinaryOp::Le),
        MirBinaryOp::Ge => Some(MirBinaryOp::Lt),
        _ => None,
    }
}
