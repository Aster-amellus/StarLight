use crate::hir::{ConstValue, ScalarType};
use crate::mir::{
    BasicBlock, BasicBlockId, LocalId, MirBinaryOp, MirFunction, MirUnaryOp, Operand, Place,
    Rvalue, Statement, Terminator,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntRangeFact {
    Unknown,
    Range { min: i32, max: i32 },
}

impl IntRangeFact {
    pub fn exact(value: i32) -> Self {
        Self::Range {
            min: value,
            max: value,
        }
    }

    pub fn bool() -> Self {
        Self::Range { min: 0, max: 1 }
    }

    pub fn is_nonnegative(self) -> bool {
        matches!(self, Self::Range { min, .. } if min >= 0)
    }

    pub fn contains_zero(self) -> bool {
        match self {
            Self::Unknown => true,
            Self::Range { min, max } => min <= 0 && 0 <= max,
        }
    }

    fn intersect(self, min: i32, max: i32) -> Self {
        if min > max {
            return Self::Unknown;
        }
        match self {
            Self::Unknown => Self::Range { min, max },
            Self::Range {
                min: current_min,
                max: current_max,
            } => {
                let min = current_min.max(min);
                let max = current_max.min(max);
                if min <= max {
                    Self::Range { min, max }
                } else {
                    Self::Unknown
                }
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RangeState {
    locals: Vec<IntRangeFact>,
}

impl RangeState {
    pub fn unknown(local_count: usize) -> Self {
        Self {
            locals: vec![IntRangeFact::Unknown; local_count],
        }
    }

    pub fn local_fact(&self, local: LocalId) -> IntRangeFact {
        self.locals
            .get(local.raw() as usize)
            .copied()
            .unwrap_or(IntRangeFact::Unknown)
    }

    pub fn operand_fact(&self, operand: &Operand) -> IntRangeFact {
        match operand {
            Operand::Const(ConstValue::I32(value)) => IntRangeFact::exact(*value),
            Operand::Const(ConstValue::F32(_)) => IntRangeFact::Unknown,
            Operand::Copy(place) | Operand::Move(place) => match place.as_ref() {
                Place::Local(local) => self.local_fact(*local),
                Place::Global(_) | Place::Deref(_) | Place::Index { .. } => IntRangeFact::Unknown,
            },
        }
    }

    pub fn operand_is_nonnegative(&self, operand: &Operand) -> bool {
        self.operand_fact(operand).is_nonnegative()
    }

    pub fn rvalue_fact(&self, rvalue: &Rvalue) -> IntRangeFact {
        match rvalue {
            Rvalue::Use(operand) => self.operand_fact(operand),
            Rvalue::Unary { op, arg, ty } => {
                if *ty != ScalarType::I32 && !matches!(op, MirUnaryOp::Not) {
                    return IntRangeFact::Unknown;
                }
                eval_unary(*op, self.operand_fact(arg))
            }
            Rvalue::Binary { op, lhs, rhs, ty } => {
                if *ty != ScalarType::I32 {
                    return IntRangeFact::Unknown;
                }
                eval_binary(*op, self.operand_fact(lhs), self.operand_fact(rhs))
            }
            Rvalue::Cast { arg, from, to } => {
                if *from == ScalarType::I32 && *to == ScalarType::I32 {
                    self.operand_fact(arg)
                } else {
                    IntRangeFact::Unknown
                }
            }
            Rvalue::AddressOf(_) | Rvalue::Load(_) => IntRangeFact::Unknown,
        }
    }

    pub fn rvalue_is_nonnegative(&self, rvalue: &Rvalue) -> bool {
        self.rvalue_fact(rvalue).is_nonnegative()
    }

    pub fn mark_local_nonnegative(&mut self, local: LocalId) {
        if let Some(slot) = self.locals.get_mut(local.raw() as usize) {
            *slot = IntRangeFact::Range {
                min: 0,
                max: i32::MAX,
            };
        }
    }

    pub fn transfer_statement(&mut self, statement: &Statement) {
        match statement {
            Statement::Assign { place, rvalue } => {
                self.update_place(place, self.rvalue_fact(rvalue));
            }
            Statement::Store { .. } => {}
            Statement::ZeroInit { place, .. } => self.update_place(place, IntRangeFact::exact(0)),
        }
    }

    pub fn apply_call_destination(&mut self, destination: Option<&Place>) {
        if let Some(destination) = destination {
            self.update_place(destination, IntRangeFact::Unknown);
        }
    }

    fn join_into(&mut self, incoming: &Self) -> bool {
        let mut changed = false;
        for (current, incoming) in self.locals.iter_mut().zip(incoming.locals.iter().copied()) {
            let next = join_local_fact(*current, incoming);
            if next != *current {
                *current = next;
                changed = true;
            }
        }
        changed
    }

    fn update_place(&mut self, place: &Place, fact: IntRangeFact) {
        let Place::Local(local) = place else {
            return;
        };
        if let Some(slot) = self.locals.get_mut(local.raw() as usize) {
            *slot = fact;
        }
    }

    fn intersect_local(&mut self, local: LocalId, min: i32, max: i32) {
        if let Some(slot) = self.locals.get_mut(local.raw() as usize) {
            *slot = slot.intersect(min, max);
        }
    }
}

fn join_local_fact(current: IntRangeFact, incoming: IntRangeFact) -> IntRangeFact {
    match (current, incoming) {
        (IntRangeFact::Unknown, _) | (_, IntRangeFact::Unknown) => IntRangeFact::Unknown,
        (
            IntRangeFact::Range { min, max },
            IntRangeFact::Range {
                min: incoming_min,
                max: incoming_max,
            },
        ) if min <= incoming_min && incoming_max <= max => current,
        (IntRangeFact::Range { .. }, IntRangeFact::Range { .. }) => IntRangeFact::Unknown,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RangeFacts {
    in_states: Vec<Option<RangeState>>,
}

const MAX_RANGE_STATE_CELLS: usize = 1_000_000;

impl RangeFacts {
    pub fn new(function: &MirFunction) -> Self {
        let state_cells = function.blocks.len().checked_mul(function.locals.len());
        // Range facts store one fact per local for each reachable block state.
        // Very large generated functions are better handled conservatively than
        // spending seconds building a mostly-unknown state matrix.
        if state_cells.is_none_or(|cells| cells > MAX_RANGE_STATE_CELLS) {
            return Self {
                in_states: vec![None; function.blocks.len()],
            };
        }

        let mut in_states = vec![None; function.blocks.len()];
        let entry_index = function.entry.raw() as usize;
        if entry_index >= in_states.len() {
            return Self { in_states };
        }
        in_states[entry_index] = Some(RangeState::unknown(function.locals.len()));
        let mut worklist = vec![function.entry];

        while let Some(block_id) = worklist.pop() {
            let index = block_id.raw() as usize;
            let Some(mut state) = in_states.get(index).and_then(Clone::clone) else {
                continue;
            };
            let Some(block) = function.blocks.get(block_id) else {
                continue;
            };
            for statement in &block.statements {
                state.transfer_statement(statement);
            }

            for (successor, successor_state) in successor_states(block, &state) {
                let successor_index = successor.raw() as usize;
                if successor_index >= in_states.len() {
                    continue;
                }
                let changed = match &mut in_states[successor_index] {
                    Some(current) => current.join_into(&successor_state),
                    slot @ None => {
                        *slot = Some(successor_state);
                        true
                    }
                };
                if changed {
                    worklist.push(successor);
                }
            }
        }

        Self { in_states }
    }

    pub fn in_state(&self, block: BasicBlockId) -> Option<&RangeState> {
        let index = block.raw() as usize;
        self.in_states.get(index).and_then(Option::as_ref)
    }
}

fn successor_states(block: &BasicBlock, state: &RangeState) -> Vec<(BasicBlockId, RangeState)> {
    match &block.terminator {
        Terminator::Goto(target) => vec![(*target, state.clone())],
        Terminator::SwitchBool {
            discr,
            false_target,
            true_target,
        } => {
            let discr_fact = state.operand_fact(discr);
            if matches!(discr_fact, IntRangeFact::Range { min: 0, max: 0 }) {
                return vec![(*false_target, state.clone())];
            }
            if !discr_fact.contains_zero() {
                return vec![(*true_target, state.clone())];
            }
            let mut false_state = state.clone();
            let mut true_state = state.clone();
            if let Some(rvalue) = switch_discr_def(block, discr) {
                refine_comparison(rvalue, &mut false_state, &mut true_state);
            }
            vec![(*false_target, false_state), (*true_target, true_state)]
        }
        Terminator::SwitchInt {
            cases,
            default_target,
            ..
        } => {
            let mut out = Vec::with_capacity(cases.len() + 1);
            out.push((*default_target, state.clone()));
            out.extend(cases.iter().map(|case| (case.target, state.clone())));
            out
        }
        Terminator::Call {
            destination,
            target,
            ..
        } => {
            let mut next = state.clone();
            next.apply_call_destination(destination.as_ref());
            vec![(*target, next)]
        }
        Terminator::Return(_) | Terminator::Unreachable => Vec::new(),
    }
}

fn switch_discr_def<'a>(block: &'a BasicBlock, discr: &Operand) -> Option<&'a Rvalue> {
    let (Operand::Copy(place) | Operand::Move(place)) = discr else {
        return None;
    };
    let Place::Local(discr_local) = place.as_ref() else {
        return None;
    };
    block.statements.iter().rev().find_map(|statement| {
        let Statement::Assign {
            place: Place::Local(dst),
            rvalue,
        } = statement
        else {
            return None;
        };
        (*dst == *discr_local).then_some(rvalue)
    })
}

fn refine_comparison(rvalue: &Rvalue, false_state: &mut RangeState, true_state: &mut RangeState) {
    let Rvalue::Binary {
        op,
        lhs,
        rhs,
        ty: ScalarType::I32,
    } = rvalue
    else {
        return;
    };

    if let (Some(local), Some(constant)) = (operand_local(lhs), operand_const_i32(rhs)) {
        refine_local_const(*op, local, constant, false_state, true_state);
    } else if let (Some(constant), Some(local)) = (operand_const_i32(lhs), operand_local(rhs)) {
        refine_local_const(
            invert_comparison(*op),
            local,
            constant,
            false_state,
            true_state,
        );
    }
}

fn refine_local_const(
    op: MirBinaryOp,
    local: LocalId,
    constant: i32,
    false_state: &mut RangeState,
    true_state: &mut RangeState,
) {
    match op {
        MirBinaryOp::Eq => true_state.intersect_local(local, constant, constant),
        MirBinaryOp::Ne => false_state.intersect_local(local, constant, constant),
        MirBinaryOp::Lt => {
            if let Some(max) = constant.checked_sub(1) {
                true_state.intersect_local(local, i32::MIN, max);
            }
            false_state.intersect_local(local, constant, i32::MAX);
        }
        MirBinaryOp::Le => {
            true_state.intersect_local(local, i32::MIN, constant);
            if let Some(min) = constant.checked_add(1) {
                false_state.intersect_local(local, min, i32::MAX);
            }
        }
        MirBinaryOp::Gt => {
            if let Some(min) = constant.checked_add(1) {
                true_state.intersect_local(local, min, i32::MAX);
            }
            false_state.intersect_local(local, i32::MIN, constant);
        }
        MirBinaryOp::Ge => {
            true_state.intersect_local(local, constant, i32::MAX);
            if let Some(max) = constant.checked_sub(1) {
                false_state.intersect_local(local, i32::MIN, max);
            }
        }
        _ => {}
    }
}

fn invert_comparison(op: MirBinaryOp) -> MirBinaryOp {
    match op {
        MirBinaryOp::Lt => MirBinaryOp::Gt,
        MirBinaryOp::Le => MirBinaryOp::Ge,
        MirBinaryOp::Gt => MirBinaryOp::Lt,
        MirBinaryOp::Ge => MirBinaryOp::Le,
        other => other,
    }
}

fn eval_unary(op: MirUnaryOp, value: IntRangeFact) -> IntRangeFact {
    match op {
        MirUnaryOp::Pos => value,
        MirUnaryOp::Not => IntRangeFact::bool(),
        MirUnaryOp::Neg => match value {
            IntRangeFact::Range { min, max } => {
                let Some(next_min) = max.checked_neg() else {
                    return IntRangeFact::Unknown;
                };
                let Some(next_max) = min.checked_neg() else {
                    return IntRangeFact::Unknown;
                };
                IntRangeFact::Range {
                    min: next_min,
                    max: next_max,
                }
            }
            IntRangeFact::Unknown => IntRangeFact::Unknown,
        },
    }
}

fn eval_binary(op: MirBinaryOp, lhs: IntRangeFact, rhs: IntRangeFact) -> IntRangeFact {
    match op {
        MirBinaryOp::Or | MirBinaryOp::And => IntRangeFact::bool(),
        MirBinaryOp::Eq
        | MirBinaryOp::Ne
        | MirBinaryOp::Lt
        | MirBinaryOp::Le
        | MirBinaryOp::Gt
        | MirBinaryOp::Ge => eval_comparison(op, lhs, rhs),
        MirBinaryOp::Add => eval_arithmetic(lhs, rhs, |a, b| a + b),
        MirBinaryOp::Sub => eval_arithmetic(lhs, rhs, |a, b| a - b),
        MirBinaryOp::Mul => eval_arithmetic(lhs, rhs, |a, b| a * b),
        MirBinaryOp::Div => eval_div(lhs, rhs),
        MirBinaryOp::Rem => eval_rem(lhs, rhs),
        MirBinaryOp::BitAnd => eval_bitand(lhs, rhs),
        MirBinaryOp::BitOr | MirBinaryOp::BitXor => {
            if lhs.is_nonnegative() && rhs.is_nonnegative() {
                IntRangeFact::Range {
                    min: 0,
                    max: i32::MAX,
                }
            } else {
                IntRangeFact::Unknown
            }
        }
        MirBinaryOp::Shr => eval_shr(lhs, rhs),
        MirBinaryOp::Shl => IntRangeFact::Unknown,
    }
}

fn eval_comparison(op: MirBinaryOp, lhs: IntRangeFact, rhs: IntRangeFact) -> IntRangeFact {
    let Some((lhs_min, lhs_max)) = range_bounds(lhs) else {
        return IntRangeFact::bool();
    };
    let Some((rhs_min, rhs_max)) = range_bounds(rhs) else {
        return IntRangeFact::bool();
    };
    let result = match op {
        MirBinaryOp::Eq => {
            if lhs_min == lhs_max && rhs_min == rhs_max && lhs_min == rhs_min {
                Some(true)
            } else if lhs_max < rhs_min || rhs_max < lhs_min {
                Some(false)
            } else {
                None
            }
        }
        MirBinaryOp::Ne => {
            if lhs_max < rhs_min || rhs_max < lhs_min {
                Some(true)
            } else if lhs_min == lhs_max && rhs_min == rhs_max && lhs_min == rhs_min {
                Some(false)
            } else {
                None
            }
        }
        MirBinaryOp::Lt => {
            if lhs_max < rhs_min {
                Some(true)
            } else if lhs_min >= rhs_max {
                Some(false)
            } else {
                None
            }
        }
        MirBinaryOp::Le => {
            if lhs_max <= rhs_min {
                Some(true)
            } else if lhs_min > rhs_max {
                Some(false)
            } else {
                None
            }
        }
        MirBinaryOp::Gt => {
            if lhs_min > rhs_max {
                Some(true)
            } else if lhs_max <= rhs_min {
                Some(false)
            } else {
                None
            }
        }
        MirBinaryOp::Ge => {
            if lhs_min >= rhs_max {
                Some(true)
            } else if lhs_max < rhs_min {
                Some(false)
            } else {
                None
            }
        }
        _ => None,
    };
    match result {
        Some(true) => IntRangeFact::exact(1),
        Some(false) => IntRangeFact::exact(0),
        None => IntRangeFact::bool(),
    }
}

fn eval_arithmetic(
    lhs: IntRangeFact,
    rhs: IntRangeFact,
    op: impl Fn(i64, i64) -> i64,
) -> IntRangeFact {
    let Some((lhs_min, lhs_max)) = range_bounds(lhs) else {
        return IntRangeFact::Unknown;
    };
    let Some((rhs_min, rhs_max)) = range_bounds(rhs) else {
        return IntRangeFact::Unknown;
    };
    let candidates = [
        op(lhs_min as i64, rhs_min as i64),
        op(lhs_min as i64, rhs_max as i64),
        op(lhs_max as i64, rhs_min as i64),
        op(lhs_max as i64, rhs_max as i64),
    ];
    range_from_candidates(&candidates)
}

fn eval_div(lhs: IntRangeFact, rhs: IntRangeFact) -> IntRangeFact {
    let Some((lhs_min, lhs_max)) = range_bounds(lhs) else {
        return IntRangeFact::Unknown;
    };
    let Some((rhs_min, rhs_max)) = range_bounds(rhs) else {
        return IntRangeFact::Unknown;
    };
    if rhs_min <= 0 && 0 <= rhs_max {
        return IntRangeFact::Unknown;
    }
    let mut values = [0i64; 4];
    let mut index = 0usize;
    for lhs in [lhs_min, lhs_max] {
        for rhs in [rhs_min, rhs_max] {
            if lhs == i32::MIN && rhs == -1 {
                return IntRangeFact::Unknown;
            }
            values[index] = (lhs as i64) / (rhs as i64);
            index += 1;
        }
    }
    range_from_candidates(&values)
}

fn eval_rem(lhs: IntRangeFact, rhs: IntRangeFact) -> IntRangeFact {
    let (_, rhs_max) = match rhs {
        IntRangeFact::Range { min, max } if min > 0 => (min, max),
        _ => return IntRangeFact::Unknown,
    };
    if lhs.is_nonnegative() {
        IntRangeFact::Range {
            min: 0,
            max: rhs_max.saturating_sub(1),
        }
    } else {
        IntRangeFact::Unknown
    }
}

fn eval_bitand(lhs: IntRangeFact, rhs: IntRangeFact) -> IntRangeFact {
    match (lhs, rhs) {
        (_, IntRangeFact::Range { min, max }) if min == max && max >= 0 => {
            IntRangeFact::Range { min: 0, max }
        }
        (IntRangeFact::Range { min, max }, _) if min == max && max >= 0 => {
            IntRangeFact::Range { min: 0, max }
        }
        (IntRangeFact::Range { min, max }, _) if min >= 0 => IntRangeFact::Range { min: 0, max },
        (_, IntRangeFact::Range { min, max }) if min >= 0 => IntRangeFact::Range { min: 0, max },
        _ if lhs.is_nonnegative() && rhs.is_nonnegative() => IntRangeFact::Range {
            min: 0,
            max: i32::MAX,
        },
        _ => IntRangeFact::Unknown,
    }
}

fn eval_shr(lhs: IntRangeFact, rhs: IntRangeFact) -> IntRangeFact {
    let shift = match rhs {
        IntRangeFact::Range { min, max } if min == max && (0..32).contains(&min) => min as u32,
        _ => {
            return if lhs.is_nonnegative() {
                IntRangeFact::Range {
                    min: 0,
                    max: i32::MAX,
                }
            } else {
                IntRangeFact::Unknown
            };
        }
    };
    match lhs {
        IntRangeFact::Range { min, max } if min >= 0 => IntRangeFact::Range {
            min: min >> shift,
            max: max >> shift,
        },
        _ => IntRangeFact::Unknown,
    }
}

fn range_bounds(fact: IntRangeFact) -> Option<(i32, i32)> {
    match fact {
        IntRangeFact::Range { min, max } => Some((min, max)),
        IntRangeFact::Unknown => None,
    }
}

fn range_from_i64(min: i64, max: i64) -> IntRangeFact {
    if min < i32::MIN as i64 || max > i32::MAX as i64 {
        IntRangeFact::Unknown
    } else {
        IntRangeFact::Range {
            min: min as i32,
            max: max as i32,
        }
    }
}

fn range_from_candidates(values: &[i64]) -> IntRangeFact {
    let min = values.iter().copied().min().unwrap_or(i64::MIN);
    let max = values.iter().copied().max().unwrap_or(i64::MAX);
    range_from_i64(min, max)
}

fn operand_local(operand: &Operand) -> Option<LocalId> {
    match operand {
        Operand::Copy(place) | Operand::Move(place) => match place.as_ref() {
            Place::Local(local) => Some(*local),
            _ => None,
        },
        Operand::Const(_) => None,
    }
}

fn operand_const_i32(operand: &Operand) -> Option<i32> {
    match operand {
        Operand::Const(ConstValue::I32(value)) => Some(*value),
        _ => None,
    }
}
