use std::collections::HashSet;

use crate::hir::ScalarType;
use crate::mir::analysis::range::{IntRangeFact, RangeFacts};
use crate::mir::analysis::scev::{ScevAnalysis, ScevValue};
use crate::mir::analysis::{Cfg, NaturalLoop};
use crate::mir::core::expr::{operand_const_i32, operand_local};
use crate::mir::{
    BasicBlock, BasicBlockId, LocalId, MirBinaryOp, MirFunction, Operand, Place, Rvalue, Statement,
    Terminator,
};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct LoopExitReentry {
    pub reaches_loop_without_preheader: bool,
    pub reaches_preheader: bool,
}

pub(super) fn loop_exit_reentry(
    cfg: &Cfg,
    loop_blocks: &HashSet<BasicBlockId>,
    preheader: BasicBlockId,
) -> LoopExitReentry {
    let mut reentry = LoopExitReentry::default();
    for block in loop_blocks {
        for successor in cfg.successors(*block) {
            if loop_blocks.contains(successor) {
                continue;
            }
            let reachability = outside_loop_reachability(cfg, *successor, loop_blocks, preheader);
            reentry.reaches_preheader |= reachability.reaches_preheader;
            if reachability.reaches_loop_without_preheader {
                reentry.reaches_loop_without_preheader = true;
                return reentry;
            }
        }
    }
    reentry
}

fn outside_loop_reachability(
    cfg: &Cfg,
    start: BasicBlockId,
    loop_blocks: &HashSet<BasicBlockId>,
    preheader: BasicBlockId,
) -> LoopExitReentry {
    let mut reentry = LoopExitReentry::default();
    let mut stack = vec![start];
    let mut visited = HashSet::new();
    while let Some(block) = stack.pop() {
        if !visited.insert(block) {
            continue;
        }
        if block == preheader {
            reentry.reaches_preheader = true;
            continue;
        }
        if loop_blocks.contains(&block) {
            reentry.reaches_loop_without_preheader = true;
            return reentry;
        }
        stack.extend(cfg.successors(block).iter().copied());
    }
    reentry
}

pub(super) fn is_supported_latch(function: &MirFunction, natural_loop: &NaturalLoop) -> bool {
    let Some(latch) = natural_loop.unique_latch() else {
        return false;
    };
    function
        .blocks
        .get(latch)
        .map(|block| match &block.terminator {
            Terminator::Goto(target) => *target == natural_loop.header,
            Terminator::SwitchBool {
                false_target,
                true_target,
                ..
            } => *false_target == natural_loop.header || *true_target == natural_loop.header,
            Terminator::SwitchInt {
                cases,
                default_target,
                ..
            } => {
                *default_target == natural_loop.header
                    || cases.iter().any(|case| case.target == natural_loop.header)
            }
            Terminator::Call { .. } | Terminator::Return(_) | Terminator::Unreachable => false,
        })
        .unwrap_or(false)
}

/// Proves a lower bound for the common signed `i < bound` unit-step domains.
///
/// Header-tested loops compare the current induction value. Rotated loops such
/// as crypto's buffer fill compare the `i + 1` value on the latch. Restricting
/// the proof to these two exact forms keeps the one-time cursor seed from being
/// admitted for zero-, one-, or two-trip loops.
#[allow(clippy::too_many_arguments)]
pub(super) fn proves_minimum_unit_trip_count(
    function: &MirFunction,
    cfg: &Cfg,
    range: &RangeFacts,
    scev: &ScevAnalysis,
    natural_loop: &NaturalLoop,
    preheader: BasicBlockId,
    induction: LocalId,
    minimum_trips: usize,
) -> bool {
    let Some(latch) = natural_loop.unique_latch() else {
        return false;
    };
    let Some(add_rec) = scev.add_rec(natural_loop.header, induction) else {
        return false;
    };
    let ScevValue::ConstI32(start) = add_rec.start else {
        return false;
    };
    if add_rec.latch != latch || add_rec.step != 1 {
        return false;
    }
    let Some(preheader_block) = function.blocks.get(preheader) else {
        return false;
    };
    let Some((_, reaching_start)) =
        reaching_local_definition(preheader_block, induction, preheader_block.statements.len())
    else {
        return false;
    };
    // SCEV-lite deliberately recognizes only supported definitions and can
    // skip a later non-affine assignment while searching the preheader. The
    // profitability proof needs the real reaching start, so independently
    // require that final definition to be the same exact constant.
    if !matches!(
        reaching_start,
        Rvalue::Use(operand) if operand_const_i32(operand) == Some(start)
    ) {
        return false;
    }

    if natural_loop.header != latch
        && guard_proves_minimum_trips(
            function,
            cfg,
            range,
            natural_loop,
            natural_loop.header,
            induction,
            start,
            0,
            minimum_trips,
            false,
        )
    {
        return true;
    }

    guard_proves_minimum_trips(
        function,
        cfg,
        range,
        natural_loop,
        latch,
        induction,
        start,
        1,
        minimum_trips,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn guard_proves_minimum_trips(
    function: &MirFunction,
    cfg: &Cfg,
    range: &RangeFacts,
    natural_loop: &NaturalLoop,
    block_id: BasicBlockId,
    induction: LocalId,
    start: i32,
    expected_offset: i32,
    minimum_trips: usize,
    require_true_backedge: bool,
) -> bool {
    let Some(block) = function.blocks.get(block_id) else {
        return false;
    };
    let Terminator::SwitchBool {
        discr,
        false_target,
        true_target,
    } = &block.terminator
    else {
        return false;
    };
    if !natural_loop.blocks.contains(true_target)
        || natural_loop.blocks.contains(false_target)
        || (require_true_backedge && *true_target != natural_loop.header)
    {
        return false;
    }
    if !has_unique_exit(function, cfg, natural_loop, block_id, *false_target) {
        return false;
    }
    let address_taken = address_taken_locals(function);
    if address_taken.contains(&induction) {
        return false;
    }
    let Some((comparison_index, comparison)) =
        resolve_switch_comparison(block, discr, &address_taken)
    else {
        return false;
    };
    let Some(state) = range.in_state(block_id) else {
        return false;
    };
    comparison_proves_minimum_trips(
        block,
        comparison,
        comparison_index,
        state,
        induction,
        &address_taken,
        start,
        expected_offset,
        minimum_trips,
    )
}

fn comparison_proves_minimum_trips(
    block: &BasicBlock,
    rvalue: &Rvalue,
    comparison_index: usize,
    state: &crate::mir::analysis::range::RangeState,
    induction: LocalId,
    address_taken: &HashSet<LocalId>,
    start: i32,
    expected_offset: i32,
    minimum_trips: usize,
) -> bool {
    let Rvalue::Binary {
        op: MirBinaryOp::Lt,
        lhs,
        rhs,
        ty: ScalarType::I32,
    } = rvalue
    else {
        return false;
    };
    let Some(lhs_offset) = guard_affine_offset_at(
        block,
        lhs,
        induction,
        comparison_index,
        address_taken,
        MAX_BOOLEAN_WRAPPER_DEPTH,
    ) else {
        return false;
    };
    if lhs_offset != expected_offset {
        return false;
    }
    if operand_local(rhs).is_some_and(|bound| {
        address_taken.contains(&bound)
            || block
                .statements
                .iter()
                .any(|statement| statement_defines_local(statement, bound))
    }) {
        return false;
    }
    let IntRangeFact::Range { min: bound_min, .. } = state.operand_fact(rhs) else {
        return false;
    };
    let minimum_trips = match i32::try_from(minimum_trips) {
        Ok(minimum_trips) => minimum_trips,
        Err(_) => return false,
    };
    start
        .checked_add(minimum_trips)
        .is_some_and(|required_bound| bound_min >= required_bound)
}

fn has_unique_exit(
    function: &MirFunction,
    cfg: &Cfg,
    natural_loop: &NaturalLoop,
    guard: BasicBlockId,
    exit: BasicBlockId,
) -> bool {
    let mut exits = Vec::new();
    for block_id in &natural_loop.blocks {
        let Some(block) = function.blocks.get(*block_id) else {
            return false;
        };
        if matches!(
            block.terminator,
            Terminator::Return(_) | Terminator::Unreachable
        ) {
            return false;
        }
        exits.extend(
            cfg.successors(*block_id)
                .iter()
                .copied()
                .filter(|successor| !natural_loop.blocks.contains(successor))
                .map(|successor| (*block_id, successor)),
        );
    }
    exits == [(guard, exit)]
}

const MAX_BOOLEAN_WRAPPER_DEPTH: usize = 8;

/// Resolves the canonical `cmp; ne cmp, 0; switch` chain without accepting an
/// inverted condition. Definitions are followed backwards from each use, so a
/// later reassignment cannot be mistaken for the value consumed by the guard.
fn resolve_switch_comparison<'a>(
    block: &'a BasicBlock,
    discr: &Operand,
    address_taken: &HashSet<LocalId>,
) -> Option<(usize, &'a Rvalue)> {
    let Operand::Copy(place) = discr else {
        return None;
    };
    let Place::Local(local) = place.as_ref() else {
        return None;
    };
    resolve_comparison_local(
        block,
        *local,
        block.statements.len(),
        address_taken,
        MAX_BOOLEAN_WRAPPER_DEPTH,
    )
}

fn resolve_comparison_local<'a>(
    block: &'a BasicBlock,
    local: LocalId,
    before: usize,
    address_taken: &HashSet<LocalId>,
    remaining: usize,
) -> Option<(usize, &'a Rvalue)> {
    if remaining == 0 || address_taken.contains(&local) {
        return None;
    }
    let (definition_index, rvalue) = reaching_local_definition(block, local, before)?;

    if matches!(
        rvalue,
        Rvalue::Binary {
            op: MirBinaryOp::Lt,
            ty: ScalarType::I32,
            ..
        }
    ) {
        return Some((definition_index, rvalue));
    }
    if let Rvalue::Use(Operand::Copy(source)) = rvalue {
        let Place::Local(source) = source.as_ref() else {
            return None;
        };
        return resolve_comparison_local(
            block,
            *source,
            definition_index,
            address_taken,
            remaining - 1,
        );
    }
    let Rvalue::Binary {
        op: MirBinaryOp::Ne,
        lhs,
        rhs,
        ty: ScalarType::I32,
    } = rvalue
    else {
        return None;
    };
    let source = if operand_const_i32(rhs) == Some(0) {
        operand_local(lhs)
    } else if operand_const_i32(lhs) == Some(0) {
        operand_local(rhs)
    } else {
        None
    }?;
    resolve_comparison_local(
        block,
        source,
        definition_index,
        address_taken,
        remaining - 1,
    )
}

/// Resolves only definitions that execute before the comparison in the guard
/// block. This is deliberately narrower than the loop-wide affine candidate
/// map: a later `next = i + 1` describes the next iteration, not the value
/// already consumed by an earlier guard.
fn guard_affine_offset_at(
    block: &BasicBlock,
    operand: &Operand,
    induction: LocalId,
    before: usize,
    address_taken: &HashSet<LocalId>,
    remaining: usize,
) -> Option<i32> {
    if remaining == 0 {
        return None;
    }
    let Operand::Copy(place) = operand else {
        return None;
    };
    let Place::Local(local) = place.as_ref() else {
        return None;
    };
    if address_taken.contains(local) {
        return None;
    }
    if *local == induction {
        return (!block.statements[..before]
            .iter()
            .any(|statement| statement_defines_local(statement, induction)))
        .then_some(0);
    }

    let (definition_index, rvalue) = reaching_local_definition(block, *local, before)?;
    match rvalue {
        Rvalue::Use(source) => guard_affine_offset_at(
            block,
            source,
            induction,
            definition_index,
            address_taken,
            remaining - 1,
        ),
        Rvalue::Binary {
            op: MirBinaryOp::Add,
            lhs,
            rhs,
            ty: ScalarType::I32,
        } => {
            if let Some(constant) = operand_const_i32(rhs) {
                guard_affine_offset_at(
                    block,
                    lhs,
                    induction,
                    definition_index,
                    address_taken,
                    remaining - 1,
                )?
                .checked_add(constant)
            } else {
                let constant = operand_const_i32(lhs)?;
                guard_affine_offset_at(
                    block,
                    rhs,
                    induction,
                    definition_index,
                    address_taken,
                    remaining - 1,
                )?
                .checked_add(constant)
            }
        }
        Rvalue::Binary {
            op: MirBinaryOp::Sub,
            lhs,
            rhs,
            ty: ScalarType::I32,
        } => guard_affine_offset_at(
            block,
            lhs,
            induction,
            definition_index,
            address_taken,
            remaining - 1,
        )?
        .checked_sub(operand_const_i32(rhs)?),
        Rvalue::Binary { .. }
        | Rvalue::Unary { .. }
        | Rvalue::Cast { .. }
        | Rvalue::AddressOf(_)
        | Rvalue::Load(_) => None,
    }
}

fn reaching_local_definition(
    block: &BasicBlock,
    local: LocalId,
    before: usize,
) -> Option<(usize, &Rvalue)> {
    for (index, statement) in block.statements[..before].iter().enumerate().rev() {
        match statement {
            Statement::Assign {
                place: Place::Local(destination),
                rvalue,
            } if *destination == local => return Some((index, rvalue)),
            Statement::ZeroInit {
                place: Place::Local(destination),
                ..
            } if *destination == local => return None,
            Statement::Assign { .. } | Statement::Store { .. } | Statement::ZeroInit { .. } => {}
        }
    }
    None
}

fn address_taken_locals(function: &MirFunction) -> HashSet<LocalId> {
    let mut address_taken = HashSet::new();
    for (_, block) in function.blocks.iter() {
        for statement in &block.statements {
            if let Statement::Assign {
                rvalue: Rvalue::AddressOf(place),
                ..
            } = statement
            {
                collect_address_taken_place(place, &mut address_taken);
            }
        }
    }
    address_taken
}

fn collect_address_taken_place(place: &Place, address_taken: &mut HashSet<LocalId>) {
    match place {
        Place::Local(local) => {
            address_taken.insert(*local);
        }
        Place::Index { base, .. } => collect_address_taken_place(base, address_taken),
        Place::Global(_) | Place::Deref(_) => {}
    }
}

fn statement_defines_local(statement: &Statement, local: LocalId) -> bool {
    matches!(
        statement,
        Statement::Assign {
            place: Place::Local(destination),
            ..
        } | Statement::ZeroInit {
            place: Place::Local(destination),
            ..
        } if *destination == local
    )
}
