use crate::hir::{ConstValue, ScalarType};
use crate::mir::analysis::reaching_definition::ProgramPoint;
use crate::mir::analysis::{Cfg, DominatorTree};
use crate::mir::core::expr::resolve_i32_comparison;
use crate::mir::core::visit::reaching_local_rvalue;
use crate::mir::{
    BasicBlock, BasicBlockId, LocalId, MirBinaryOp, MirFunction, MirUnaryOp, Operand, Place,
    Rvalue, Statement, Terminator,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntRangeFact {
    Unknown,
    Range { min: i32, max: i32 },
}

/// Proof that one MIR i32 arithmetic operation is equal to its mathematical
/// result for every value admitted by the input ranges.
///
/// `Unknown` covers both unavailable operand ranges and a result that can leave
/// the i32 domain. Consumers must not infer which of those reasons occurred.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum I32NoWrapFact {
    Proven(IntRangeFact),
    Unknown,
}

impl I32NoWrapFact {
    pub const fn result(self) -> Option<IntRangeFact> {
        match self {
            Self::Proven(result) => Some(result),
            Self::Unknown => None,
        }
    }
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

    pub fn is_boolean(self) -> bool {
        matches!(self, Self::Range { min, max } if min >= 0 && max <= 1)
    }

    pub fn excludes(self, value: i32) -> bool {
        matches!(self, Self::Range { min, max } if value < min || value > max)
    }

    pub fn is_within(self, lower: i32, upper: i32) -> bool {
        matches!(self, Self::Range { min, max } if lower <= min && max <= upper)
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
    // `k` means every value reaching this program point is divisible by
    // `2^k`. Zero is the conservative unknown fact; 32 is reserved for the
    // exact i32 zero. Keeping this lattice separate from interval ranges lets
    // branch facts prove exact signed division without pretending the value is
    // nonnegative.
    guaranteed_low_zero_bits: Vec<u8>,
    // A local whose address is materialized may be changed by an indirect
    // store or call without a direct MIR definition. Such locals are never
    // assigned scalar facts, which keeps both lattices sound without killing
    // every unrelated local at each memory write.
    trackable_locals: Vec<bool>,
    // Independent nonzero lattice. Interval join deliberately drops
    // disjoint ranges, but totality still needs to know that zero is excluded
    // on every incoming path (for example, exact 1 versus exact 2).
    known_nonzero: Vec<bool>,
    // Independent canonical-boolean lattice. Keeping this separate from the
    // interval join preserves loop-range convergence while still proving that
    // every incoming value is in `{0, 1}`.
    known_boolean: Vec<bool>,
    // `copy_sources[x] = Some(y)` proves that the current scalar values of x
    // and y are equal. Definitions break every relation that reaches the
    // redefined local; CFG joins retain a relation only when every incoming
    // state proves the same source.
    copy_sources: Vec<Option<LocalId>>,
}

impl RangeState {
    pub fn unknown(local_count: usize) -> Self {
        Self::with_trackable_locals(vec![true; local_count])
    }

    fn with_trackable_locals(trackable_locals: Vec<bool>) -> Self {
        let local_count = trackable_locals.len();
        Self {
            locals: vec![IntRangeFact::Unknown; local_count],
            guaranteed_low_zero_bits: vec![0; local_count],
            trackable_locals,
            known_nonzero: vec![false; local_count],
            known_boolean: vec![false; local_count],
            copy_sources: vec![None; local_count],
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
            Operand::Const(
                ConstValue::F32(_) | ConstValue::F64(_) | ConstValue::Integer { .. },
            ) => IntRangeFact::Unknown,
            Operand::Copy(place) | Operand::Move(place) => match place.as_ref() {
                Place::Local(local) if self.local_is_trackable(*local) => self.local_fact(*local),
                Place::Global(_)
                | Place::Deref(_)
                | Place::Index { .. }
                | Place::PointerIndex { .. } => IntRangeFact::Unknown,
                Place::Local(_) => IntRangeFact::Unknown,
            },
        }
    }

    pub fn operand_is_nonnegative(&self, operand: &Operand) -> bool {
        self.operand_fact(operand).is_nonnegative()
    }

    /// Proves that every value reaching this point belongs to the canonical
    /// MIR boolean domain `{0, 1}`. Consuming operands are never reusable facts.
    pub fn proves_boolean(&self, operand: &Operand) -> bool {
        if matches!(operand, Operand::Move(_)) {
            return false;
        }
        match operand {
            Operand::Const(ConstValue::I32(value)) => matches!(value, 0 | 1),
            Operand::Copy(place) => match place.as_ref() {
                Place::Local(local) if self.local_is_trackable(*local) => {
                    self.known_boolean
                        .get(local.raw() as usize)
                        .copied()
                        .unwrap_or(false)
                        || self.local_fact(*local).is_boolean()
                }
                Place::Local(_)
                | Place::Global(_)
                | Place::Deref(_)
                | Place::Index { .. }
                | Place::PointerIndex { .. } => false,
            },
            Operand::Const(
                ConstValue::F32(_) | ConstValue::F64(_) | ConstValue::Integer { .. },
            )
            | Operand::Move(_) => false,
        }
    }

    /// Proves that evaluating an i32 divisor cannot encounter zero.
    pub fn proves_nonzero(&self, operand: &Operand) -> bool {
        if matches!(operand, Operand::Move(_)) {
            return false;
        }
        match operand {
            Operand::Const(ConstValue::I32(value)) => *value != 0,
            Operand::Copy(place) => match place.as_ref() {
                Place::Local(local) if self.local_is_trackable(*local) => {
                    self.known_nonzero
                        .get(local.raw() as usize)
                        .copied()
                        .unwrap_or(false)
                        || self.local_fact(*local).excludes(0)
                }
                Place::Local(_)
                | Place::Global(_)
                | Place::Deref(_)
                | Place::Index { .. }
                | Place::PointerIndex { .. } => false,
            },
            Operand::Const(
                ConstValue::F32(_) | ConstValue::F64(_) | ConstValue::Integer { .. },
            )
            | Operand::Move(_) => false,
        }
    }

    /// Proves that every dynamic i32 shift amount is accepted by MIR's scalar
    /// execution contract rather than relying on target instruction masking.
    pub fn proves_valid_shift(&self, operand: &Operand) -> bool {
        !matches!(operand, Operand::Move(_)) && self.operand_fact(operand).is_within(0, 31)
    }

    /// Proves totality for one partial i32 binary operation at this point.
    ///
    /// Division and remainder reject zero and also reject the sole signed
    /// overflow pair `i32::MIN / -1`. Shifts require the complete RHS range to
    /// lie in `0..32`. All unsupported or Move-bearing inputs are Unknown.
    pub fn proves_i32_operation_total(
        &self,
        op: MirBinaryOp,
        lhs: &Operand,
        rhs: &Operand,
    ) -> bool {
        if matches!(lhs, Operand::Move(_)) || matches!(rhs, Operand::Move(_)) {
            return false;
        }
        match op {
            MirBinaryOp::Div | MirBinaryOp::Rem => {
                self.proves_nonzero(rhs)
                    && (self.operand_fact(rhs).excludes(-1)
                        || self.operand_fact(lhs).excludes(i32::MIN))
            }
            MirBinaryOp::Shl | MirBinaryOp::Shr => self.proves_valid_shift(rhs),
            MirBinaryOp::Or
            | MirBinaryOp::And
            | MirBinaryOp::Eq
            | MirBinaryOp::Ne
            | MirBinaryOp::Lt
            | MirBinaryOp::Le
            | MirBinaryOp::Gt
            | MirBinaryOp::Ge
            | MirBinaryOp::Add
            | MirBinaryOp::Sub
            | MirBinaryOp::Mul
            | MirBinaryOp::BitAnd
            | MirBinaryOp::BitOr
            | MirBinaryOp::BitXor => true,
        }
    }

    /// Proves one exact i32 add, subtract, or multiply at this state.
    ///
    /// The returned range is also the mathematical result range. Unsupported
    /// operators, `Move`, unknown inputs, and any possible wrap are `Unknown`.
    pub fn prove_i32_binary_no_wrap(
        &self,
        op: MirBinaryOp,
        lhs: &Operand,
        rhs: &Operand,
    ) -> I32NoWrapFact {
        if matches!(lhs, Operand::Move(_)) || matches!(rhs, Operand::Move(_)) {
            return I32NoWrapFact::Unknown;
        }
        prove_i32_binary_no_wrap_facts(op, self.operand_fact(lhs), self.operand_fact(rhs))
    }

    /// Returns whether every value represented by `operand` has at least
    /// `required_bits` trailing zero bits.
    ///
    /// `Move` is deliberately rejected: scalar canonicalization must not use a
    /// consumed value as a reusable path fact. Definitions kill the fact and
    /// CFG joins retain only bits guaranteed by every incoming edge.
    pub fn operand_has_guaranteed_low_zero_bits(
        &self,
        operand: &Operand,
        required_bits: u32,
    ) -> bool {
        !matches!(operand, Operand::Move(_))
            && required_bits <= 32
            && u32::from(self.operand_guaranteed_low_zero_bits(operand)) >= required_bits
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
            Rvalue::AddressOf(_) | Rvalue::Load(_) | Rvalue::LoadPointer { .. } => {
                IntRangeFact::Unknown
            }
        }
    }

    pub fn transfer_statement(&mut self, statement: &Statement) {
        match statement {
            Statement::Assign { place, rvalue } => {
                self.retire_projected_write_base(place);
                if let Rvalue::AddressOf(addressed) = rvalue {
                    self.retire_address_taken_place(addressed);
                }
                let copy_source = match rvalue {
                    Rvalue::Use(Operand::Copy(source)) => match source.as_ref() {
                        Place::Local(source) if self.local_is_trackable(*source) => Some(*source),
                        Place::Local(_)
                        | Place::Global(_)
                        | Place::Deref(_)
                        | Place::Index { .. }
                        | Place::PointerIndex { .. } => None,
                    },
                    Rvalue::Use(Operand::Const(_) | Operand::Move(_))
                    | Rvalue::Unary { .. }
                    | Rvalue::Binary { .. }
                    | Rvalue::Cast { .. }
                    | Rvalue::AddressOf(_)
                    | Rvalue::Load(_)
                    | Rvalue::LoadPointer { .. } => None,
                };
                let low_zero_bits = self.rvalue_guaranteed_low_zero_bits(rvalue);
                let fact = self.rvalue_fact(rvalue);
                let nonzero = match rvalue {
                    Rvalue::Use(operand) => self.proves_nonzero(operand),
                    Rvalue::Unary { .. }
                    | Rvalue::Binary { .. }
                    | Rvalue::Cast { .. }
                    | Rvalue::AddressOf(_)
                    | Rvalue::Load(_)
                    | Rvalue::LoadPointer { .. } => fact.excludes(0),
                };
                let boolean = self.rvalue_is_boolean(rvalue, fact);
                self.update_place(place, fact);
                self.update_low_zero_bits(place, low_zero_bits);
                self.update_nonzero(place, nonzero);
                self.update_boolean(place, boolean);
                if let (Place::Local(local), Some(source)) = (place, copy_source) {
                    if local != &source && self.local_is_trackable(*local) {
                        self.copy_sources[local.raw() as usize] = Some(source);
                    }
                }
            }
            Statement::Store { .. } | Statement::StorePointer { .. } => {}
            Statement::ZeroInit { place, .. } => {
                self.retire_projected_write_base(place);
                self.update_place(place, IntRangeFact::exact(0));
                self.update_low_zero_bits(place, 32);
                self.update_nonzero(place, false);
                self.update_boolean(place, true);
            }
        }
    }

    pub fn apply_call_destination(&mut self, destination: Option<&Place>) {
        // Any local that an unknown callee can reach through a pointer is
        // already untrackable for this function. The direct ABI destination
        // is the only scalar definition that remains to apply here.
        if let Some(destination) = destination {
            self.retire_projected_write_base(destination);
            self.update_place(destination, IntRangeFact::Unknown);
            self.update_low_zero_bits(destination, 0);
            self.update_nonzero(destination, false);
            self.update_boolean(destination, false);
        }
    }

    fn join_into(&mut self, incoming: &Self) -> bool {
        self.merge_into(incoming, false)
    }

    fn widen_into(&mut self, incoming: &Self) -> bool {
        self.merge_into(incoming, true)
    }

    fn merge_into(&mut self, incoming: &Self, widen: bool) -> bool {
        let mut changed = false;
        for (current, incoming) in self.locals.iter_mut().zip(incoming.locals.iter().copied()) {
            let next = if widen {
                widen_local_fact(*current, incoming)
            } else {
                join_local_fact(*current, incoming)
            };
            if next != *current {
                *current = next;
                changed = true;
            }
        }
        for (current, incoming) in self
            .guaranteed_low_zero_bits
            .iter_mut()
            .zip(incoming.guaranteed_low_zero_bits.iter().copied())
        {
            // A bit is guaranteed at a join only when every incoming path
            // guarantees it. Trailing-zero counts form a min meet lattice.
            let next = (*current).min(incoming);
            if next != *current {
                *current = next;
                changed = true;
            }
        }
        for (current, incoming) in self
            .known_nonzero
            .iter_mut()
            .zip(incoming.known_nonzero.iter().copied())
        {
            // Nonzero is proved at a join only when every incoming path
            // excludes zero.
            let next = *current && incoming;
            if next != *current {
                *current = next;
                changed = true;
            }
        }
        for (current, incoming) in self
            .known_boolean
            .iter_mut()
            .zip(incoming.known_boolean.iter().copied())
        {
            // Boolean is a must fact: every incoming path must prove it.
            let next = *current && incoming;
            if next != *current {
                *current = next;
                changed = true;
            }
        }
        for index in 0..self.trackable_locals.len() {
            let incoming_trackable = incoming
                .trackable_locals
                .get(index)
                .copied()
                .unwrap_or(false);
            let next = self.trackable_locals[index] && incoming_trackable;
            if next != self.trackable_locals[index] {
                self.trackable_locals[index] = next;
                if let Some(fact) = self.locals.get_mut(index) {
                    *fact = IntRangeFact::Unknown;
                }
                if let Some(low_zero_bits) = self.guaranteed_low_zero_bits.get_mut(index) {
                    *low_zero_bits = 0;
                }
                if let Some(nonzero) = self.known_nonzero.get_mut(index) {
                    *nonzero = false;
                }
                if let Some(boolean) = self.known_boolean.get_mut(index) {
                    *boolean = false;
                }
                changed = true;
            }
        }
        let trackable_locals = &self.trackable_locals;
        let incoming_trackable_locals = &incoming.trackable_locals;
        for (index, current_source) in self.copy_sources.iter_mut().enumerate() {
            let incoming_source = incoming.copy_sources.get(index).copied().flatten();
            let next = if *current_source == incoming_source
                && incoming_source.is_none_or(|source| {
                    trackable_locals
                        .get(source.raw() as usize)
                        .copied()
                        .unwrap_or(false)
                        && incoming_trackable_locals
                            .get(source.raw() as usize)
                            .copied()
                            .unwrap_or(false)
                }) {
                *current_source
            } else {
                None
            };
            if next != *current_source {
                *current_source = next;
                changed = true;
            }
        }
        changed
    }

    fn operand_guaranteed_low_zero_bits(&self, operand: &Operand) -> u8 {
        match operand {
            Operand::Const(ConstValue::I32(value)) => value.trailing_zeros() as u8,
            Operand::Copy(place) => match place.as_ref() {
                Place::Local(local) => self
                    .guaranteed_low_zero_bits
                    .get(local.raw() as usize)
                    .copied()
                    .unwrap_or(0),
                Place::Global(_)
                | Place::Deref(_)
                | Place::Index { .. }
                | Place::PointerIndex { .. } => 0,
            },
            Operand::Const(
                ConstValue::F32(_) | ConstValue::F64(_) | ConstValue::Integer { .. },
            )
            | Operand::Move(_) => 0,
        }
    }

    fn rvalue_guaranteed_low_zero_bits(&self, rvalue: &Rvalue) -> u8 {
        // Keep transfer intentionally minimal: constants and scalar copies are
        // exact, while every other definition kills the fact. Additional
        // arithmetic transfer needs its own proof and focused tests.
        match rvalue {
            Rvalue::Use(operand @ (Operand::Const(ConstValue::I32(_)) | Operand::Copy(_))) => {
                self.operand_guaranteed_low_zero_bits(operand)
            }
            Rvalue::Use(
                Operand::Const(
                    ConstValue::F32(_) | ConstValue::F64(_) | ConstValue::Integer { .. },
                )
                | Operand::Move(_),
            )
            | Rvalue::Unary { .. }
            | Rvalue::Binary { .. }
            | Rvalue::Cast { .. }
            | Rvalue::AddressOf(_)
            | Rvalue::Load(_)
            | Rvalue::LoadPointer { .. } => 0,
        }
    }

    fn rvalue_is_boolean(&self, rvalue: &Rvalue, fact: IntRangeFact) -> bool {
        if fact.is_boolean() {
            return true;
        }
        match rvalue {
            Rvalue::Use(operand) => self.proves_boolean(operand),
            Rvalue::Unary {
                op: MirUnaryOp::Not,
                ..
            }
            | Rvalue::Binary {
                op:
                    MirBinaryOp::Or
                    | MirBinaryOp::And
                    | MirBinaryOp::Eq
                    | MirBinaryOp::Ne
                    | MirBinaryOp::Lt
                    | MirBinaryOp::Le
                    | MirBinaryOp::Gt
                    | MirBinaryOp::Ge,
                ..
            } => true,
            Rvalue::Binary {
                op: MirBinaryOp::BitAnd | MirBinaryOp::BitOr | MirBinaryOp::BitXor,
                lhs,
                rhs,
                ..
            } => self.proves_boolean(lhs) && self.proves_boolean(rhs),
            Rvalue::Unary { .. }
            | Rvalue::Binary { .. }
            | Rvalue::Cast { .. }
            | Rvalue::AddressOf(_)
            | Rvalue::Load(_)
            | Rvalue::LoadPointer { .. } => false,
        }
    }

    fn update_place(&mut self, place: &Place, fact: IntRangeFact) {
        let Place::Local(local) = place else {
            return;
        };
        // Every direct local definition, including ZeroInit and call
        // destinations, reaches this single equality-kill boundary.
        self.break_copy_relations_for_definition(*local);
        if !self.local_is_trackable(*local) {
            return;
        }
        if let Some(slot) = self.locals.get_mut(local.raw() as usize) {
            *slot = fact;
        }
    }

    fn update_low_zero_bits(&mut self, place: &Place, low_zero_bits: u8) {
        let Place::Local(local) = place else {
            return;
        };
        if !self.local_is_trackable(*local) {
            return;
        }
        if let Some(slot) = self.guaranteed_low_zero_bits.get_mut(local.raw() as usize) {
            *slot = low_zero_bits.min(32);
        }
    }

    fn update_nonzero(&mut self, place: &Place, nonzero: bool) {
        let Place::Local(local) = place else {
            return;
        };
        if !self.local_is_trackable(*local) {
            return;
        }
        if let Some(slot) = self.known_nonzero.get_mut(local.raw() as usize) {
            *slot = nonzero;
        }
    }

    fn update_boolean(&mut self, place: &Place, boolean: bool) {
        let Place::Local(local) = place else {
            return;
        };
        if !self.local_is_trackable(*local) {
            return;
        }
        if let Some(slot) = self.known_boolean.get_mut(local.raw() as usize) {
            *slot = boolean;
        }
    }

    fn mark_local_low_zero_bits(&mut self, local: LocalId, low_zero_bits: u8) {
        if !self.local_is_trackable(local) {
            return;
        }
        if let Some(slot) = self.guaranteed_low_zero_bits.get_mut(local.raw() as usize) {
            *slot = (*slot).max(low_zero_bits.min(32));
        }
    }

    fn mark_local_nonzero(&mut self, local: LocalId) {
        let Some(root) = self.copy_root(local) else {
            return;
        };
        for index in 0..self.known_nonzero.len() {
            let candidate = LocalId::from_raw(index as u32);
            if self.copy_root(candidate) == Some(root) {
                self.known_nonzero[index] = true;
            }
        }
    }

    fn intersect_local(&mut self, local: LocalId, min: i32, max: i32) {
        if !self.local_is_trackable(local) {
            return;
        }
        let Some(root) = self.copy_root(local) else {
            return;
        };
        for index in 0..self.locals.len() {
            let candidate = LocalId::from_raw(index as u32);
            if self.copy_root(candidate) == Some(root) {
                self.locals[index] = self.locals[index].intersect(min, max);
                self.known_nonzero[index] = self.locals[index].excludes(0);
            }
        }
    }

    fn local_is_trackable(&self, local: LocalId) -> bool {
        self.trackable_locals
            .get(local.raw() as usize)
            .copied()
            .unwrap_or(false)
    }

    fn retire_address_taken_place(&mut self, place: &Place) {
        match place {
            Place::Local(local) => self.retire_local(*local),
            Place::Index { base, .. } | Place::PointerIndex { base, .. } => {
                self.retire_address_taken_place(base)
            }
            Place::Global(_) | Place::Deref(_) => {}
        }
    }

    fn retire_projected_write_base(&mut self, place: &Place) {
        if let Place::Index { base, .. } | Place::PointerIndex { base, .. } = place {
            self.retire_address_taken_place(base);
        }
    }

    fn retire_local(&mut self, local: LocalId) {
        self.break_copy_relations_for_definition(local);
        let index = local.raw() as usize;
        if let Some(trackable) = self.trackable_locals.get_mut(index) {
            *trackable = false;
        }
        if let Some(fact) = self.locals.get_mut(index) {
            *fact = IntRangeFact::Unknown;
        }
        if let Some(low_zero_bits) = self.guaranteed_low_zero_bits.get_mut(index) {
            *low_zero_bits = 0;
        }
        if let Some(nonzero) = self.known_nonzero.get_mut(index) {
            *nonzero = false;
        }
        if let Some(boolean) = self.known_boolean.get_mut(index) {
            *boolean = false;
        }
    }

    fn copy_root(&self, local: LocalId) -> Option<LocalId> {
        if !self.local_is_trackable(local) {
            return None;
        }
        let mut current = local;
        for _ in 0..=self.copy_sources.len() {
            let source = self
                .copy_sources
                .get(current.raw() as usize)
                .copied()
                .flatten();
            let Some(source) = source else {
                return Some(current);
            };
            if !self.local_is_trackable(source) {
                return None;
            }
            current = source;
        }
        None
    }

    fn copy_chain_contains(&self, local: LocalId, target: LocalId) -> bool {
        let mut current = local;
        for _ in 0..self.copy_sources.len() {
            let Some(source) = self
                .copy_sources
                .get(current.raw() as usize)
                .copied()
                .flatten()
            else {
                return false;
            };
            if source == target {
                return true;
            }
            current = source;
        }
        false
    }

    fn break_copy_relations_for_definition(&mut self, local: LocalId) {
        for index in 0..self.copy_sources.len() {
            let candidate = LocalId::from_raw(index as u32);
            if candidate == local || self.copy_chain_contains(candidate, local) {
                self.copy_sources[index] = None;
            }
        }
    }
}

fn join_local_fact(current: IntRangeFact, incoming: IntRangeFact) -> IntRangeFact {
    // PERF: Keep the wider fact when one range contains the other. This lets a loop
    // header widen from an exact entry value to a branch-bounded recurrence in one
    // step, without the iteration-proportional convergence cost of a general hull.
    match (current, incoming) {
        (IntRangeFact::Unknown, _) | (_, IntRangeFact::Unknown) => IntRangeFact::Unknown,
        (
            IntRangeFact::Range { min, max },
            IntRangeFact::Range {
                min: incoming_min,
                max: incoming_max,
            },
        ) if min <= incoming_min && incoming_max <= max => current,
        (
            IntRangeFact::Range { min, max },
            incoming @ IntRangeFact::Range {
                min: incoming_min,
                max: incoming_max,
            },
        ) if incoming_min <= min && max <= incoming_max => incoming,
        (IntRangeFact::Range { .. }, IntRangeFact::Range { .. }) => IntRangeFact::Unknown,
    }
}

fn widen_local_fact(current: IntRangeFact, incoming: IntRangeFact) -> IntRangeFact {
    match (current, incoming) {
        (IntRangeFact::Unknown, _) | (_, IntRangeFact::Unknown) => IntRangeFact::Unknown,
        (
            IntRangeFact::Range { min, max },
            IntRangeFact::Range {
                min: incoming_min,
                max: incoming_max,
            },
        ) => IntRangeFact::Range {
            min: if incoming_min < min { i32::MIN } else { min },
            max: if incoming_max > max { i32::MAX } else { max },
        },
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
        // Range facts store a bounded composite state per local and reachable
        // block. Keep the existing cell cap because every added lattice remains
        // bounded by the same block-by-local product.
        // Very large generated functions are better handled conservatively
        // than spending seconds building a mostly-unknown state matrix.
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
        in_states[entry_index] = Some(RangeState::with_trackable_locals(
            function_trackable_locals(function),
        ));
        let cfg = Cfg::new(function);
        let dominators = DominatorTree::new(function, &cfg);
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
                    // PERF: A monotone recurrence such as `x += [0, 1]`
                    // otherwise expands its interval one value per worklist
                    // visit. Widen only dominance backedges; acyclic joins
                    // retain the existing precise containment behavior.
                    Some(current) if dominators.dominates(successor, block_id) => {
                        current.widen_into(&successor_state)
                    }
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

    /// Materializes range facts at one exact statement boundary.
    ///
    /// `statement_boundary` is the number of statements already executed in
    /// the block, matching [`ProgramPoint`]. A call terminator has not executed
    /// at `before_terminator`, so its destination is intentionally not applied.
    pub fn state_at(&self, function: &MirFunction, point: ProgramPoint) -> Option<RangeState> {
        let block = function.blocks.get(point.block)?;
        if point.statement_boundary > block.statements.len() {
            return None;
        }
        let mut state = self.in_state(point.block)?.clone();
        for statement in block.statements.iter().take(point.statement_boundary) {
            state.transfer_statement(statement);
        }
        Some(state)
    }
}

/// Proves one i32 add, subtract, or multiply from already-computed operand
/// ranges. This is the shared arithmetic primitive for point-sensitive affine
/// proofs and consumers that synthesize an equivalent arithmetic sequence.
pub fn prove_i32_binary_no_wrap_facts(
    op: MirBinaryOp,
    lhs: IntRangeFact,
    rhs: IntRangeFact,
) -> I32NoWrapFact {
    // These identities are exact over the entire i32 domain, including the
    // lattice top. Keeping them here avoids consumer-side special cases and
    // preserves proof power when a loop variable has no narrower interval.
    match (op, lhs, rhs) {
        (MirBinaryOp::Add, value, IntRangeFact::Range { min: 0, max: 0 })
        | (MirBinaryOp::Add, IntRangeFact::Range { min: 0, max: 0 }, value)
        | (MirBinaryOp::Sub, value, IntRangeFact::Range { min: 0, max: 0 })
        | (MirBinaryOp::Mul, value, IntRangeFact::Range { min: 1, max: 1 })
        | (MirBinaryOp::Mul, IntRangeFact::Range { min: 1, max: 1 }, value) => {
            return I32NoWrapFact::Proven(value);
        }
        (MirBinaryOp::Mul, _, IntRangeFact::Range { min: 0, max: 0 })
        | (MirBinaryOp::Mul, IntRangeFact::Range { min: 0, max: 0 }, _) => {
            return I32NoWrapFact::Proven(IntRangeFact::exact(0));
        }
        _ => {}
    }
    let result = match op {
        MirBinaryOp::Add | MirBinaryOp::Sub | MirBinaryOp::Mul => eval_binary(op, lhs, rhs),
        MirBinaryOp::Or
        | MirBinaryOp::And
        | MirBinaryOp::Eq
        | MirBinaryOp::Ne
        | MirBinaryOp::Lt
        | MirBinaryOp::Le
        | MirBinaryOp::Gt
        | MirBinaryOp::Ge
        | MirBinaryOp::Div
        | MirBinaryOp::Rem
        | MirBinaryOp::BitAnd
        | MirBinaryOp::BitOr
        | MirBinaryOp::BitXor
        | MirBinaryOp::Shl
        | MirBinaryOp::Shr => return I32NoWrapFact::Unknown,
    };
    match result {
        IntRangeFact::Range { .. } => I32NoWrapFact::Proven(result),
        IntRangeFact::Unknown => I32NoWrapFact::Unknown,
    }
}

fn function_trackable_locals(function: &MirFunction) -> Vec<bool> {
    let mut trackable = vec![true; function.locals.len()];
    for (_, block) in function.blocks.iter() {
        for statement in &block.statements {
            match statement {
                Statement::Assign { place, rvalue } => {
                    mark_projected_write_base(place, &mut trackable);
                    if let Rvalue::AddressOf(addressed) = rvalue {
                        mark_address_taken_place(addressed, &mut trackable);
                    }
                }
                Statement::ZeroInit { place, .. } => {
                    mark_projected_write_base(place, &mut trackable);
                }
                Statement::Store { .. } => {}
                Statement::StorePointer { place, .. } => {
                    mark_projected_write_base(place, &mut trackable);
                }
            }
        }
        if let Terminator::Call {
            destination: Some(destination),
            ..
        } = &block.terminator
        {
            mark_projected_write_base(destination, &mut trackable);
        }
    }
    trackable
}

fn mark_address_taken_place(place: &Place, trackable: &mut [bool]) {
    match place {
        Place::Local(local) => {
            if let Some(slot) = trackable.get_mut(local.raw() as usize) {
                *slot = false;
            }
        }
        Place::Index { base, .. } | Place::PointerIndex { base, .. } => {
            mark_address_taken_place(base, trackable)
        }
        Place::Global(_) | Place::Deref(_) => {}
    }
}

fn mark_projected_write_base(place: &Place, trackable: &mut [bool]) {
    if let Place::Index { base, .. } | Place::PointerIndex { base, .. } = place {
        mark_address_taken_place(base, trackable);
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
            if let Some(condition) =
                resolve_i32_comparison(block, discr, |local| state.local_is_trackable(local))
                    .filter(|condition| {
                        comparison_inputs_stable(
                            block,
                            condition.statement_index,
                            condition.destination,
                            condition.rvalue,
                            state,
                        )
                    })
            {
                let (comparison_false_state, comparison_true_state) = if condition.inverted {
                    (&mut true_state, &mut false_state)
                } else {
                    (&mut false_state, &mut true_state)
                };
                refine_comparison(
                    condition.rvalue,
                    &mut *comparison_false_state,
                    &mut *comparison_true_state,
                );
                refine_power_of_two_divisibility(
                    block,
                    condition.statement_index,
                    condition.rvalue,
                    &mut *comparison_false_state,
                    &mut *comparison_true_state,
                );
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

fn comparison_inputs_stable(
    block: &BasicBlock,
    definition_index: usize,
    definition_local: LocalId,
    rvalue: &Rvalue,
    state: &RangeState,
) -> bool {
    let Rvalue::Binary { lhs, rhs, .. } = rvalue else {
        return false;
    };
    [lhs, rhs]
        .into_iter()
        .filter_map(|operand| copy_local_operand(operand))
        .all(|local| {
            state.local_is_trackable(local)
                && local != definition_local
                && !block.statements[definition_index + 1..]
                    .iter()
                    .any(|statement| {
                        crate::mir::core::visit::statement_defines_local(statement, local)
                    })
        })
}

fn copy_local_operand(operand: &Operand) -> Option<LocalId> {
    let Operand::Copy(place) = operand else {
        return None;
    };
    let Place::Local(local) = place.as_ref() else {
        return None;
    };
    Some(*local)
}

/// Adds an exact divisibility fact only to the edge where a stable signed
/// remainder is known to be zero.
///
/// For two's-complement i32, `x % 2^k == 0` proves the low `k` bits of `x`
/// are zero even when `x` is negative. The dividend must retain the value used
/// by the remainder through the terminator; otherwise the branch describes an
/// old value and cannot justify a later division of the redefined local.
fn refine_power_of_two_divisibility(
    block: &BasicBlock,
    comparison_index: usize,
    comparison: &Rvalue,
    false_state: &mut RangeState,
    true_state: &mut RangeState,
) {
    let Rvalue::Binary {
        op,
        lhs,
        rhs,
        ty: ScalarType::I32,
    } = comparison
    else {
        return;
    };
    if !matches!(op, MirBinaryOp::Eq | MirBinaryOp::Ne) {
        return;
    }
    let remainder = match (copy_local_operand(lhs), operand_const_i32(rhs)) {
        (Some(remainder), Some(0)) => remainder,
        _ => match (operand_const_i32(lhs), copy_local_operand(rhs)) {
            (Some(0), Some(remainder)) => remainder,
            _ => return,
        },
    };
    let Some((remainder_index, remainder_rvalue)) =
        reaching_local_rvalue(block, remainder, comparison_index)
    else {
        return;
    };
    let Rvalue::Binary {
        op: MirBinaryOp::Rem,
        lhs: Operand::Copy(dividend_place),
        rhs: Operand::Const(ConstValue::I32(divisor)),
        ty: ScalarType::I32,
    } = remainder_rvalue
    else {
        return;
    };
    let Place::Local(dividend) = dividend_place.as_ref() else {
        return;
    };
    if *divisor <= 1 || (*divisor & (*divisor - 1)) != 0 {
        return;
    }
    if block.statements[remainder_index + 1..]
        .iter()
        .any(|statement| crate::mir::core::visit::statement_defines_local(statement, *dividend))
    {
        return;
    }

    let exact_state = if *op == MirBinaryOp::Eq {
        true_state
    } else {
        false_state
    };
    // PERF: This edge fact lets the scalar divisor rule replace the hot
    // four-instruction signed power-of-two bias sequence with one arithmetic
    // shift. Join=min and definition kills prevent the proof from leaking to
    // paths or values not controlled by this zero-remainder edge.
    exact_state.mark_local_low_zero_bits(*dividend, divisor.trailing_zeros() as u8);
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
        MirBinaryOp::Eq => {
            true_state.intersect_local(local, constant, constant);
            if constant == 0 {
                false_state.mark_local_nonzero(local);
            }
        }
        MirBinaryOp::Ne => {
            false_state.intersect_local(local, constant, constant);
            if constant == 0 {
                true_state.mark_local_nonzero(local);
            }
        }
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
        MirBinaryOp::BitAnd => {
            if lhs.is_boolean() && rhs.is_boolean() {
                IntRangeFact::bool()
            } else {
                eval_bitand(lhs, rhs)
            }
        }
        MirBinaryOp::BitOr | MirBinaryOp::BitXor => {
            if lhs.is_boolean() && rhs.is_boolean() {
                IntRangeFact::bool()
            } else if lhs.is_nonnegative() && rhs.is_nonnegative() {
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
        IntRangeFact::Range {
            min: rhs_max.saturating_sub(1).saturating_neg(),
            max: rhs_max.saturating_sub(1),
        }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn range_state_widens_monotone_backedge_recurrence() {
        let local = LocalId::from_raw(0);
        let mut header = RangeState::unknown(1);
        header.locals[0] = IntRangeFact::Range { min: 0, max: 0 };
        let mut backedge = RangeState::unknown(1);
        backedge.locals[0] = IntRangeFact::Range { min: 0, max: 1 };

        assert!(header.widen_into(&backedge));
        assert_eq!(
            header.local_fact(local),
            IntRangeFact::Range {
                min: 0,
                max: i32::MAX,
            }
        );
        assert!(!header.widen_into(&backedge));
    }

    #[test]
    fn range_state_join_preserves_pathwise_address_exposure() {
        let x = LocalId::from_raw(0);
        let pointer = LocalId::from_raw(1);
        let mut tracked = RangeState::unknown(2);
        tracked.transfer_statement(&Statement::Assign {
            place: Place::Local(x),
            rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(8))),
        });
        let mut exposed = RangeState::unknown(2);
        exposed.transfer_statement(&Statement::Assign {
            place: Place::Local(pointer),
            rvalue: Rvalue::AddressOf(Place::Local(x)),
        });

        assert!(tracked.join_into(&exposed));
        // Once either predecessor exposes x, later direct definitions must not
        // make it trackable again: a joined pointer may still store through it.
        tracked.transfer_statement(&Statement::Assign {
            place: Place::Local(x),
            rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(8))),
        });
        assert_eq!(tracked.local_fact(x), IntRangeFact::Unknown);
        assert!(!tracked.operand_has_guaranteed_low_zero_bits(
            &Operand::Copy(Box::new(Place::Local(x))),
            1,
        ));
    }
}
