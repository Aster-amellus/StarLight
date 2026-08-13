use std::collections::HashSet;

use crate::hir::ScalarType;
use crate::mir::analysis::alias::explicitly_addressed_locals;
use crate::mir::analysis::range::{IntRangeFact, RangeFacts};
use crate::mir::analysis::reaching_definition::{
    DefLocation, DefSite, ProgramPoint, ReachingDefinitionAnalysis, ReachingOrigin,
};
use crate::mir::analysis::scev::{ScevAnalysis, ScevValue};
use crate::mir::analysis::{Cfg, NaturalLoop};
use crate::mir::core::expr::{operand_const_i32, operand_local, resolve_i32_comparison};
use crate::mir::{
    BasicBlock, BasicBlockId, LocalId, MirBinaryOp, MirFunction, Operand, Place, Rvalue, Terminator,
};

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
    reaching: &ReachingDefinitionAnalysis,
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
    let Some((_, reaching_start)) = reaching_local_rvalue_at_point(
        function,
        reaching,
        induction,
        ProgramPoint::before_terminator(preheader, preheader_block.statements.len()),
    )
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
            reaching,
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
        reaching,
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
    reaching: &ReachingDefinitionAnalysis,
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
    let address_taken = explicitly_addressed_locals(function);
    if address_taken.contains(&induction) {
        return false;
    }
    let Some(comparison) =
        resolve_i32_comparison(block, discr, |local| !address_taken.contains(&local))
            .filter(|comparison| !comparison.has_inverting_wrapper)
    else {
        return false;
    };
    let Some(state) = range.in_state(block_id) else {
        return false;
    };
    comparison_proves_minimum_trips(
        function,
        reaching,
        block_id,
        block,
        comparison.rvalue,
        comparison.statement_index,
        state,
        induction,
        &address_taken,
        start,
        expected_offset,
        minimum_trips,
    )
}

fn comparison_proves_minimum_trips(
    function: &MirFunction,
    reaching: &ReachingDefinitionAnalysis,
    block_id: BasicBlockId,
    _block: &BasicBlock,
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
    let Some(lhs_offset) =
        guard_affine_offset_at(
            function,
            reaching,
            block_id,
            lhs,
            induction,
            comparison_index,
            address_taken,
        )
    else {
        return false;
    };
    if lhs_offset != expected_offset {
        return false;
    }
    if operand_local(rhs).is_some_and(|bound| {
        address_taken.contains(&bound)
            || !matches!(
                reaching.origin_at(
                    function,
                    bound,
                    ProgramPoint::before_statement(block_id, comparison_index)
                ),
                    ReachingOrigin::EntryParam(_)
                    | ReachingOrigin::InitialZero(_)
                    | ReachingOrigin::Unique(DefSite {
                        location: DefLocation::Statement { .. },
                        ..
                    })
            )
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

/// Resolves only definitions that execute before the comparison in the guard
/// block. This is deliberately narrower than the loop-wide affine candidate
/// map: a later `next = i + 1` describes the next iteration, not the value
/// already consumed by an earlier guard.
fn guard_affine_offset_at(
    function: &MirFunction,
    reaching: &ReachingDefinitionAnalysis,
    block_id: BasicBlockId,
    operand: &Operand,
    induction: LocalId,
    before: usize,
    address_taken: &HashSet<LocalId>,
) -> Option<i32> {
    let point = ProgramPoint::before_statement(block_id, before);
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
        return match reaching.origin_at(function, induction, point) {
            ReachingOrigin::EntryParam(_) | ReachingOrigin::InitialZero(_) => Some(0),
            ReachingOrigin::Unique(DefSite {
                location: DefLocation::Statement { block, statement },
                ..
            }) if block != block_id || statement >= before => Some(0),
            _ => None,
        };
    }

    let (definition, rvalue) = reaching_local_rvalue_at_point(function, reaching, *local, point)?;
    let DefLocation::Statement {
        statement: definition_index,
        ..
    } = definition.location
    else {
        return None;
    };
    match rvalue {
        Rvalue::Use(source) => guard_affine_offset_at(
            function,
            reaching,
            block_id,
            source,
            induction,
            definition_index,
            address_taken,
        ),
        Rvalue::Binary {
            op: MirBinaryOp::Add,
            lhs,
            rhs,
            ty: ScalarType::I32,
        } => {
            if let Some(constant) = operand_const_i32(rhs) {
                guard_affine_offset_at(
                    function,
                    reaching,
                    block_id,
                    lhs,
                    induction,
                    definition_index,
                    address_taken,
                )?
                    .checked_add(constant)
            } else {
                let constant = operand_const_i32(lhs)?;
                guard_affine_offset_at(
                    function,
                    reaching,
                    block_id,
                    rhs,
                    induction,
                    definition_index,
                    address_taken,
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
            function,
            reaching,
            block_id,
            lhs,
            induction,
            definition_index,
            address_taken,
        )?
        .checked_sub(operand_const_i32(rhs)?),
        Rvalue::Binary { .. }
        | Rvalue::Unary { .. }
        | Rvalue::Cast { .. }
        | Rvalue::AddressOf(_)
        | Rvalue::Load(_) => None,
    }
}

fn reaching_local_rvalue_at_point<'a>(
    function: &'a MirFunction,
    reaching: &'a ReachingDefinitionAnalysis,
    local: LocalId,
    point: ProgramPoint,
) -> Option<(DefSite, &'a Rvalue)> {
    let ReachingOrigin::Unique(definition) = reaching.origin_at(function, local, point) else {
        return None;
    };
    let rvalue = reaching.definition_rvalue(function, definition)?;
    Some((definition, rvalue))
}
