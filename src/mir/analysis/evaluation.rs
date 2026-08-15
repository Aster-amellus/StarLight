use crate::hir::ScalarType;
use crate::mir::Rvalue;
use crate::mir::analysis::range::RangeState;
use crate::mir::core::expr::{
    binary_operation_is_total, operand_evaluation_is_discardable,
    place_address_evaluation_is_discardable,
};
use crate::mir::core::visit::{rvalue_contains_move, rvalue_reads_memory};

/// Proof result required before MIR evaluation may be discarded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvaluationProof {
    Proven,
    Unknown,
}

/// Observable effects of evaluating one MIR rvalue at a program point.
///
/// `may_trap` remains true unless static or range facts prove totality; every
/// consumer must reject that state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct EvalEffects {
    reads_memory: bool,
    consumes_storage: bool,
    may_trap: bool,
}

impl EvalEffects {
    pub const fn is_unobservable(self) -> bool {
        !self.reads_memory && !self.consumes_storage && !self.may_trap
    }
}

/// Point-sensitive evaluation facts backed by the shared scalar range state.
///
/// This is an ephemeral facade, not a second data-flow solver: range cache
/// invalidation and statement-boundary semantics remain owned by `RangeFacts`.
#[derive(Debug, Clone, Copy)]
pub struct EvaluationFacts<'a> {
    range: Option<&'a RangeState>,
}

impl<'a> EvaluationFacts<'a> {
    pub const fn new(range: Option<&'a RangeState>) -> Self {
        Self { range }
    }

    fn rvalue_effects(self, rvalue: &Rvalue) -> EvalEffects {
        EvalEffects {
            reads_memory: rvalue_reads_memory(rvalue),
            consumes_storage: rvalue_contains_move(rvalue),
            may_trap: !matches!(self.rvalue_is_total(rvalue), EvaluationProof::Proven),
        }
    }

    pub fn can_discard(self, rvalue: &Rvalue) -> EvaluationProof {
        if self.rvalue_effects(rvalue).is_unobservable() {
            // PERF: A range-proved total dynamic div/rem/shift whose result is
            // dead can be deleted before lowering, removing the corresponding
            // high-latency RV64GC instruction without extending any live range.
            EvaluationProof::Proven
        } else {
            EvaluationProof::Unknown
        }
    }

    fn rvalue_is_total(self, rvalue: &Rvalue) -> EvaluationProof {
        let operands_are_total = match rvalue {
            Rvalue::Use(operand) => operand_evaluation_is_discardable(operand),
            Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => {
                operand_evaluation_is_discardable(arg)
            }
            Rvalue::Binary { lhs, rhs, .. } => {
                operand_evaluation_is_discardable(lhs) && operand_evaluation_is_discardable(rhs)
            }
            Rvalue::AddressOf(place) => place_address_evaluation_is_discardable(place),
            Rvalue::Load(_) | Rvalue::LoadPointer { .. } => false,
        };
        if !operands_are_total {
            return EvaluationProof::Unknown;
        }

        match rvalue {
            Rvalue::Binary { op, lhs, rhs, ty } => {
                if binary_operation_is_total(*op, *ty, rhs)
                    || (*ty == ScalarType::I32
                        && self
                            .range
                            .is_some_and(|range| range.proves_i32_operation_total(*op, lhs, rhs)))
                {
                    EvaluationProof::Proven
                } else {
                    EvaluationProof::Unknown
                }
            }
            Rvalue::Use(_) | Rvalue::Unary { .. } | Rvalue::Cast { .. } | Rvalue::AddressOf(_) => {
                EvaluationProof::Proven
            }
            Rvalue::Load(_) | Rvalue::LoadPointer { .. } => EvaluationProof::Unknown,
        }
    }
}
