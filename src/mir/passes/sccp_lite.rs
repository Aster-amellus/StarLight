use crate::error::CompileError;
use crate::hir::{ConstValue, ScalarType};
use crate::mir::analysis::range::{RangeFacts, RangeState};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::{
    BasicBlockId, LocalId, LocalKind, MirBinaryOp, MirFunction, MirProgram, MirUnaryOp, Operand,
    Place, Rvalue, Statement, Terminator,
};

pub struct SccpLite;

#[derive(Debug, Clone, Copy, PartialEq)]
enum ValueState {
    Unknown,
    Const(ConstValue),
    Overdefined,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct SccpStats {
    range_branches_folded: usize,
}

impl MirPass for SccpLite {
    fn name(&self) -> &'static str {
        "sccp-lite"
    }

    fn run(&mut self, program: &mut MirProgram) -> Result<(), CompileError> {
        for function in &mut program.functions {
            let range_facts = RangeFacts::new(function);
            propagate_function(function, &range_facts)?;
        }
        Ok(())
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        let range_facts = program
            .functions
            .iter()
            .map(|function| (function.symbol, ctx.analyses.range_facts(function).clone()))
            .collect::<Vec<_>>();
        let mut total = SccpStats::default();
        for function in &mut program.functions {
            let Some((_, facts)) = range_facts
                .iter()
                .find(|(symbol, _)| *symbol == function.symbol)
            else {
                unreachable!("range facts were built for every function");
            };
            let stats = propagate_function(function, facts)?;
            total.range_branches_folded += stats.range_branches_folded;
        }
        if total.range_branches_folded > 0 {
            ctx.stats.inc(
                self.name(),
                "range_branches_folded",
                total.range_branches_folded,
            );
        }
        Ok(PreservedAnalyses::None)
    }
}

fn propagate_function(
    function: &mut MirFunction,
    range_facts: &RangeFacts,
) -> Result<SccpStats, CompileError> {
    let in_states = analyze_constants(function)?;
    rewrite_function(function, &in_states, range_facts)
}

fn analyze_constants(function: &MirFunction) -> Result<Vec<Option<Vec<ValueState>>>, CompileError> {
    let mut in_states = vec![None; function.blocks.len()];
    let entry_index = block_index(function, function.entry)?;
    in_states[entry_index] = Some(initial_state(function));
    let mut worklist = vec![function.entry];

    while let Some(block_id) = worklist.pop() {
        let index = block_index(function, block_id)?;
        let Some(mut state) = in_states[index].clone() else {
            continue;
        };
        let Some(block) = function.blocks.get(block_id) else {
            return Err(CompileError::new("internal error: missing MIR block"));
        };

        for statement in &block.statements {
            transfer_statement(statement, &mut state)?;
        }
        for successor in terminator_successors(&block.terminator, &mut state)? {
            let successor_index = block_index(function, successor)?;
            let changed = merge_into(&mut in_states[successor_index], &state);
            if changed {
                worklist.push(successor);
            }
        }
    }

    Ok(in_states)
}

fn initial_state(function: &MirFunction) -> Vec<ValueState> {
    function
        .locals
        .iter()
        .map(|(_, local)| {
            if matches!(local.kind, LocalKind::Param | LocalKind::ReturnSlot)
                || local.object.is_some()
            {
                ValueState::Overdefined
            } else {
                ValueState::Unknown
            }
        })
        .collect()
}

fn merge_into(slot: &mut Option<Vec<ValueState>>, incoming: &[ValueState]) -> bool {
    let Some(current) = slot else {
        *slot = Some(incoming.to_vec());
        return true;
    };
    let mut changed = false;
    for (current, incoming) in current.iter_mut().zip(incoming.iter().copied()) {
        let merged = merge_value(*current, incoming);
        if merged != *current {
            *current = merged;
            changed = true;
        }
    }
    changed
}

fn merge_value(lhs: ValueState, rhs: ValueState) -> ValueState {
    match (lhs, rhs) {
        (ValueState::Unknown, value) | (value, ValueState::Unknown) => value,
        (ValueState::Const(lhs), ValueState::Const(rhs)) if lhs == rhs => ValueState::Const(lhs),
        (ValueState::Const(_), ValueState::Const(_))
        | (ValueState::Overdefined, _)
        | (_, ValueState::Overdefined) => ValueState::Overdefined,
    }
}

fn transfer_statement(statement: &Statement, state: &mut [ValueState]) -> Result<(), CompileError> {
    match statement {
        Statement::Assign { place, rvalue } => {
            let value = eval_rvalue(rvalue, state);
            update_place(place, value, state)
        }
        Statement::Store { .. } | Statement::ZeroInit { .. } => Ok(()),
    }
}

fn terminator_successors(
    terminator: &Terminator,
    state: &mut [ValueState],
) -> Result<Vec<BasicBlockId>, CompileError> {
    match terminator {
        Terminator::Goto(target) => Ok(vec![*target]),
        Terminator::SwitchBool {
            discr,
            false_target,
            true_target,
        } => {
            if let Some(value) = eval_operand(discr, state) {
                Ok(vec![if value.is_true() {
                    *true_target
                } else {
                    *false_target
                }])
            } else {
                Ok(vec![*false_target, *true_target])
            }
        }
        Terminator::Call {
            destination,
            target,
            ..
        } => {
            if let Some(destination) = destination {
                update_place(destination, None, state)?;
            }
            Ok(vec![*target])
        }
        Terminator::Return(_) | Terminator::Unreachable => Ok(Vec::new()),
    }
}

fn rewrite_function(
    function: &mut MirFunction,
    in_states: &[Option<Vec<ValueState>>],
    range_facts: &RangeFacts,
) -> Result<SccpStats, CompileError> {
    let mut stats = SccpStats::default();
    let block_ids = function.blocks.ids().collect::<Vec<_>>();
    for block_id in block_ids {
        let index = block_index(function, block_id)?;
        let Some(mut state) = in_states[index].clone() else {
            continue;
        };
        let mut range_state = range_facts.in_state(function, block_id).cloned();
        let Some(block) = function.blocks.get_mut(block_id) else {
            return Err(CompileError::new("internal error: missing MIR block"));
        };
        for statement in &mut block.statements {
            rewrite_statement(statement, &mut state)?;
            if let Some(range_state) = &mut range_state {
                range_state.transfer_statement(statement);
            }
        }
        rewrite_terminator(
            &mut block.terminator,
            &mut state,
            range_state.as_ref(),
            &mut stats,
        )?;
    }
    Ok(stats)
}

fn rewrite_statement(
    statement: &mut Statement,
    state: &mut [ValueState],
) -> Result<(), CompileError> {
    match statement {
        Statement::Assign { place, rvalue } => {
            rewrite_place_operands(place, state);
            rewrite_rvalue_operands(rvalue, state);
            let value = eval_rvalue(rvalue, state);
            if let Some(value) = value {
                *rvalue = Rvalue::Use(Operand::Const(value));
            }
            update_place(place, value, state)
        }
        Statement::Store { address, value, .. } => {
            rewrite_operand(address, state);
            rewrite_operand(value, state);
            Ok(())
        }
        Statement::ZeroInit { place, .. } => {
            rewrite_place_operands(place, state);
            Ok(())
        }
    }
}

fn rewrite_terminator(
    terminator: &mut Terminator,
    state: &mut [ValueState],
    range_state: Option<&RangeState>,
    stats: &mut SccpStats,
) -> Result<(), CompileError> {
    match terminator {
        Terminator::Goto(_) | Terminator::Unreachable => Ok(()),
        Terminator::SwitchBool { discr, .. } => {
            rewrite_operand(discr, state);
            if let Terminator::SwitchBool {
                discr: Operand::Const(value),
                false_target,
                true_target,
            } = terminator
            {
                let target = if value.is_true() {
                    *true_target
                } else {
                    *false_target
                };
                *terminator = Terminator::Goto(target);
            } else if let Some(target) = range_branch_target(terminator, range_state) {
                *terminator = Terminator::Goto(target);
                stats.range_branches_folded += 1;
            }
            Ok(())
        }
        Terminator::Call {
            args, destination, ..
        } => {
            for arg in args {
                rewrite_operand(arg, state);
            }
            if let Some(destination) = destination {
                rewrite_place_operands(destination, state);
                update_place(destination, None, state)?;
            }
            Ok(())
        }
        Terminator::Return(value) => {
            if let Some(value) = value {
                rewrite_operand(value, state);
            }
            Ok(())
        }
    }
}

fn range_branch_target(
    terminator: &Terminator,
    range_state: Option<&RangeState>,
) -> Option<BasicBlockId> {
    let range_state = range_state?;
    let Terminator::SwitchBool {
        discr,
        false_target,
        true_target,
    } = terminator
    else {
        return None;
    };
    range_state
        .operand_fact(discr)
        .as_bool_const()
        .map(|value| if value { *true_target } else { *false_target })
}

fn rewrite_rvalue_operands(rvalue: &mut Rvalue, state: &[ValueState]) {
    match rvalue {
        Rvalue::Use(operand) => rewrite_operand(operand, state),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => rewrite_operand(arg, state),
        Rvalue::Binary { lhs, rhs, .. } => {
            rewrite_operand(lhs, state);
            rewrite_operand(rhs, state);
        }
        Rvalue::AddressOf(place) | Rvalue::Load(place) => rewrite_place_operands(place, state),
    }
}

fn rewrite_operand(operand: &mut Operand, state: &[ValueState]) {
    let Some(value) = eval_operand(operand, state) else {
        if let Operand::Copy(place) | Operand::Move(place) = operand {
            rewrite_place_operands(place, state);
        }
        return;
    };
    *operand = Operand::Const(value);
}

fn rewrite_place_operands(place: &mut Place, state: &[ValueState]) {
    match place {
        Place::Local(_) | Place::Global(_) | Place::Deref(_) => {}
        Place::Index { base, index, .. } => {
            rewrite_place_operands(base, state);
            rewrite_operand(index, state);
        }
    }
}

fn update_place(
    place: &Place,
    value: Option<ConstValue>,
    state: &mut [ValueState],
) -> Result<(), CompileError> {
    let Place::Local(local) = place else {
        return Ok(());
    };
    let Some(slot) = state.get_mut(local.raw() as usize) else {
        return Err(CompileError::new("internal error: MIR local out of range"));
    };
    *slot = match value {
        Some(value) => ValueState::Const(value),
        None => ValueState::Overdefined,
    };
    Ok(())
}

fn eval_rvalue(rvalue: &Rvalue, state: &[ValueState]) -> Option<ConstValue> {
    match rvalue {
        Rvalue::Use(operand) => eval_operand(operand, state),
        Rvalue::Unary { op, arg, ty } => eval_unary(*op, eval_operand(arg, state)?, *ty),
        Rvalue::Binary { op, lhs, rhs, ty } => eval_binary(
            *op,
            eval_operand(lhs, state)?,
            eval_operand(rhs, state)?,
            *ty,
        ),
        Rvalue::Cast { arg, to, .. } => Some(eval_operand(arg, state)?.cast_to(*to)),
        Rvalue::AddressOf(_) | Rvalue::Load(_) => None,
    }
}

fn eval_operand(operand: &Operand, state: &[ValueState]) -> Option<ConstValue> {
    match operand {
        Operand::Const(value) => Some(*value),
        Operand::Copy(place) => match place.as_ref() {
            Place::Local(local) => local_const(state, *local),
            Place::Global(_) | Place::Deref(_) | Place::Index { .. } => None,
        },
        Operand::Move(_) => None,
    }
}

fn local_const(state: &[ValueState], local: LocalId) -> Option<ConstValue> {
    match state.get(local.raw() as usize).copied()? {
        ValueState::Const(value) => Some(value),
        ValueState::Unknown | ValueState::Overdefined => None,
    }
}

fn eval_unary(op: MirUnaryOp, value: ConstValue, ty: ScalarType) -> Option<ConstValue> {
    match (op, ty) {
        (MirUnaryOp::Pos, _) => Some(value),
        (MirUnaryOp::Neg, ScalarType::I32) => Some(ConstValue::I32(value.to_i32().wrapping_neg())),
        (MirUnaryOp::Neg, ScalarType::F32) => Some(ConstValue::F32((-value.to_f32()).to_bits())),
        (MirUnaryOp::Not, _) => Some(ConstValue::I32(i32::from(!value.is_true()))),
    }
}

fn eval_binary(
    op: MirBinaryOp,
    lhs: ConstValue,
    rhs: ConstValue,
    ty: ScalarType,
) -> Option<ConstValue> {
    let use_float = ty == ScalarType::F32;
    match op {
        MirBinaryOp::Or => Some(ConstValue::I32(i32::from(lhs.is_true() || rhs.is_true()))),
        MirBinaryOp::And => Some(ConstValue::I32(i32::from(lhs.is_true() && rhs.is_true()))),
        MirBinaryOp::Eq if use_float => {
            Some(ConstValue::I32(i32::from(lhs.to_f32() == rhs.to_f32())))
        }
        MirBinaryOp::Ne if use_float => {
            Some(ConstValue::I32(i32::from(lhs.to_f32() != rhs.to_f32())))
        }
        MirBinaryOp::Lt if use_float => {
            Some(ConstValue::I32(i32::from(lhs.to_f32() < rhs.to_f32())))
        }
        MirBinaryOp::Le if use_float => {
            Some(ConstValue::I32(i32::from(lhs.to_f32() <= rhs.to_f32())))
        }
        MirBinaryOp::Gt if use_float => {
            Some(ConstValue::I32(i32::from(lhs.to_f32() > rhs.to_f32())))
        }
        MirBinaryOp::Ge if use_float => {
            Some(ConstValue::I32(i32::from(lhs.to_f32() >= rhs.to_f32())))
        }
        MirBinaryOp::Add if use_float => {
            Some(ConstValue::F32((lhs.to_f32() + rhs.to_f32()).to_bits()))
        }
        MirBinaryOp::Sub if use_float => {
            Some(ConstValue::F32((lhs.to_f32() - rhs.to_f32()).to_bits()))
        }
        MirBinaryOp::Mul if use_float => {
            Some(ConstValue::F32((lhs.to_f32() * rhs.to_f32()).to_bits()))
        }
        MirBinaryOp::Div if use_float => {
            Some(ConstValue::F32((lhs.to_f32() / rhs.to_f32()).to_bits()))
        }
        MirBinaryOp::Eq => Some(ConstValue::I32(i32::from(lhs.to_i32() == rhs.to_i32()))),
        MirBinaryOp::Ne => Some(ConstValue::I32(i32::from(lhs.to_i32() != rhs.to_i32()))),
        MirBinaryOp::Lt => Some(ConstValue::I32(i32::from(lhs.to_i32() < rhs.to_i32()))),
        MirBinaryOp::Le => Some(ConstValue::I32(i32::from(lhs.to_i32() <= rhs.to_i32()))),
        MirBinaryOp::Gt => Some(ConstValue::I32(i32::from(lhs.to_i32() > rhs.to_i32()))),
        MirBinaryOp::Ge => Some(ConstValue::I32(i32::from(lhs.to_i32() >= rhs.to_i32()))),
        MirBinaryOp::Add => Some(ConstValue::I32(lhs.to_i32().wrapping_add(rhs.to_i32()))),
        MirBinaryOp::Sub => Some(ConstValue::I32(lhs.to_i32().wrapping_sub(rhs.to_i32()))),
        MirBinaryOp::Mul => Some(ConstValue::I32(lhs.to_i32().wrapping_mul(rhs.to_i32()))),
        MirBinaryOp::Div => lhs.to_i32().checked_div(rhs.to_i32()).map(ConstValue::I32),
        MirBinaryOp::Rem => lhs.to_i32().checked_rem(rhs.to_i32()).map(ConstValue::I32),
        MirBinaryOp::BitAnd => Some(ConstValue::I32(lhs.to_i32() & rhs.to_i32())),
        MirBinaryOp::BitOr => Some(ConstValue::I32(lhs.to_i32() | rhs.to_i32())),
        MirBinaryOp::BitXor => Some(ConstValue::I32(lhs.to_i32() ^ rhs.to_i32())),
        MirBinaryOp::Shl => eval_shift(lhs.to_i32(), rhs.to_i32(), i32::wrapping_shl),
        MirBinaryOp::Shr => eval_shift(lhs.to_i32(), rhs.to_i32(), |value, shift| value >> shift),
    }
}

fn eval_shift(value: i32, shift: i32, op: impl FnOnce(i32, u32) -> i32) -> Option<ConstValue> {
    if !(0..32).contains(&shift) {
        return None;
    }
    Some(ConstValue::I32(op(value, shift as u32)))
}

fn block_index(function: &MirFunction, block_id: BasicBlockId) -> Result<usize, CompileError> {
    let index = block_id.raw() as usize;
    if index < function.blocks.len() {
        Ok(index)
    } else {
        Err(CompileError::new(format!(
            "internal error: MIR block bb{} is out of range",
            block_id.raw()
        )))
    }
}
