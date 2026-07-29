use std::collections::{HashMap, HashSet};

use crate::error::CompileError;
use crate::hir::{ConstValue, ScalarType};
use crate::mir::analysis::scev::{ScevAnalysis, ScevValue};
use crate::mir::analysis::{Cfg, NaturalLoop};
use crate::mir::core::expr::{
    assigned_copy, assigned_i32_const, copied_local, operand_const_i32 as operand_i32,
};
use crate::mir::core::loop_facts::{LoopRegion, LoopValueContract, loop_assigned_local_counts};
use crate::mir::core::visit::{
    LocalAccessCounts, reaching_local_rvalue, statement_def_place, statement_defines_local,
};
use crate::mir::{
    BasicBlock, BasicBlockId, LocalId, MirBinaryOp, MirFunction, Operand, Place, Rvalue, Statement,
    Terminator,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BasicInduction {
    pub local: LocalId,
    pub step: i32,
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
    pub product: LocalId,
    pub product_lhs: Operand,
    pub product_rhs: Operand,
    pub accumulate_temp: LocalId,
    pub statement_indices: [usize; 3],
}

/// Resolves `accumulator += lhs * rhs` through block-local temporaries.
///
/// Each use is tied to the nearest preceding definition, so independent
/// statements may be reordered without accepting a stale or cyclic value.
pub fn find_multiply_add_reduction(block: &BasicBlock) -> Option<MultiplyAddReduction> {
    let mut reductions = block.statements.iter().filter_map(|statement| {
        let (accumulator, _) = assigned_copy(statement)?;
        match_multiply_add_reduction(block, accumulator)
    });
    let reduction = reductions.next()?;
    reductions.next().is_none().then_some(reduction)
}

fn match_multiply_add_reduction(
    block: &BasicBlock,
    accumulator: LocalId,
) -> Option<MultiplyAddReduction> {
    let mut writebacks = block
        .statements
        .iter()
        .enumerate()
        .filter_map(|(index, statement)| {
            assigned_copy(statement)
                .filter(|(destination, _)| *destination == accumulator)
                .map(|(_, source)| (index, source))
        });
    let (writeback_index, accumulate_temp) = writebacks.next()?;
    writebacks.next().is_none().then_some(())?;
    let (add_index, add) = reaching_local_rvalue(block, accumulate_temp, writeback_index)?;
    let (lhs, rhs) = i32_binary_operands(add, MirBinaryOp::Add)?;
    let product = match (copied_local(lhs), copied_local(rhs)) {
        (Some(local), Some(product)) if local == accumulator && product != accumulator => product,
        (Some(product), Some(local)) if local == accumulator && product != accumulator => product,
        _ => return None,
    };
    let (product_index, product_rvalue) = reaching_local_rvalue(block, product, add_index)?;
    let (product_lhs, product_rhs) = i32_binary_operands(product_rvalue, MirBinaryOp::Mul)?;
    Some(MultiplyAddReduction {
        accumulator,
        product,
        product_lhs: product_lhs.clone(),
        product_rhs: product_rhs.clone(),
        accumulate_temp,
        statement_indices: [product_index, add_index, writeback_index],
    })
}

fn i32_binary_operands(rvalue: &Rvalue, expected: MirBinaryOp) -> Option<(&Operand, &Operand)> {
    let Rvalue::Binary {
        op, lhs, rhs, ty, ..
    } = rvalue
    else {
        return None;
    };
    (*op == expected && *ty == ScalarType::I32).then_some((lhs, rhs))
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

pub fn loop_backedge(function: &MirFunction, natural_loop: &NaturalLoop) -> Option<BasicBlockId> {
    let latch = function.blocks.get(natural_loop.unique_latch()?)?;
    match &latch.terminator {
        Terminator::Goto(target) if *target == natural_loop.header => Some(*target),
        Terminator::SwitchBool { false_target, .. } if *false_target == natural_loop.header => {
            Some(*false_target)
        }
        Terminator::SwitchBool { true_target, .. } if *true_target == natural_loop.header => {
            Some(*true_target)
        }
        Terminator::Goto(_)
        | Terminator::SwitchBool { .. }
        | Terminator::SwitchInt { .. }
        | Terminator::Call { .. }
        | Terminator::Return(_)
        | Terminator::Unreachable => None,
    }
}

fn is_plain_backedge(function: &MirFunction, latch: BasicBlockId, header: BasicBlockId) -> bool {
    function
        .blocks
        .get(latch)
        .is_some_and(|block| block.terminator == Terminator::Goto(header))
}

pub fn find_latch_induction(
    function: &MirFunction,
    natural_loop: &NaturalLoop,
    allowed_steps: impl Fn(i32) -> bool,
) -> Option<BasicInduction> {
    let latch = function.blocks.get(natural_loop.unique_latch()?)?;
    for (index, statement) in latch.statements.iter().enumerate() {
        if let Some(induction) =
            temp_induction(latch.statements.get(index), latch.statements.get(index + 1))
        {
            if allowed_steps(induction.step) {
                return Some(induction);
            }
        }

        let Statement::Assign {
            place: Place::Local(local),
            rvalue,
        } = statement
        else {
            continue;
        };
        if let Some(step) = induction_step(*local, rvalue) {
            if allowed_steps(step) {
                return Some(BasicInduction {
                    local: *local,
                    step,
                });
            }
        }
    }
    None
}

pub fn find_unique_latch_induction(
    function: &MirFunction,
    natural_loop: &NaturalLoop,
    loop_blocks: &HashSet<BasicBlockId>,
    allowed_steps: impl Fn(i32) -> bool,
) -> Result<BasicInduction, CompileError> {
    let def_counts = loop_assigned_local_counts(function, loop_blocks)?;
    let latch_id = natural_loop
        .unique_latch()
        .ok_or_else(|| CompileError::new("loop does not have a unique latch"))?;
    let latch = function
        .blocks
        .get(latch_id)
        .ok_or_else(|| CompileError::new("missing latch"))?;

    for (index, statement) in latch.statements.iter().enumerate() {
        if let Statement::Assign {
            place: Place::Local(local),
            rvalue,
        } = statement
        {
            if def_counts.get(local).copied().unwrap_or(0) == 1 {
                if let Some(step) = induction_step(*local, rvalue) {
                    if allowed_steps(step) {
                        return Ok(BasicInduction {
                            local: *local,
                            step,
                        });
                    }
                }
            }
        }

        if let Some(induction) = unique_temp_induction(
            latch.statements.get(index),
            latch.statements.get(index + 1),
            &def_counts,
        ) {
            if allowed_steps(induction.step) {
                return Ok(induction);
            }
        }
    }

    Err(CompileError::new("no matching latch induction"))
}

fn temp_induction(current: Option<&Statement>, next: Option<&Statement>) -> Option<BasicInduction> {
    let Statement::Assign {
        place: Place::Local(temp),
        rvalue,
    } = current?
    else {
        return None;
    };
    let Statement::Assign {
        place: Place::Local(local),
        rvalue: Rvalue::Use(Operand::Copy(place)),
    } = next?
    else {
        return None;
    };
    if !matches!(place.as_ref(), Place::Local(copy) if copy == temp) {
        return None;
    }
    let step = induction_step(*local, rvalue)?;
    Some(BasicInduction {
        local: *local,
        step,
    })
}

fn unique_temp_induction(
    current: Option<&Statement>,
    next: Option<&Statement>,
    def_counts: &HashMap<LocalId, usize>,
) -> Option<BasicInduction> {
    let induction = temp_induction(current, next)?;
    (def_counts.get(&induction.local).copied().unwrap_or(0) == 1).then_some(induction)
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
