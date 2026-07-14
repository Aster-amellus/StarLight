use crate::mir::analysis::alias::MemoryBase;
use crate::mir::analysis::loop_access::{AccessKind, LoopAccess};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DependenceDecision {
    Reorderable,
    Rejected(DependenceReject),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DependenceReject {
    DifferentLoops,
    UnknownBase,
    UnknownOffset,
    OffsetOverflow,
    SameConstantOffset,
    SymbolicWriteOverlap,
}

pub struct DependenceAnalysis;

impl DependenceAnalysis {
    pub fn can_reorder_pair(left: &LoopAccess, right: &LoopAccess) -> bool {
        matches!(
            Self::decision_for_pair(left, right),
            DependenceDecision::Reorderable
        )
    }

    pub fn decision_for_pair(left: &LoopAccess, right: &LoopAccess) -> DependenceDecision {
        if left.loop_header != right.loop_header {
            return DependenceDecision::Rejected(DependenceReject::DifferentLoops);
        }
        if left.kind == AccessKind::Read && right.kind == AccessKind::Read {
            return DependenceDecision::Reorderable;
        }
        if memory_bases_do_not_alias(left.memory_base, right.memory_base) {
            return DependenceDecision::Reorderable;
        }
        if !base_is_precise(left.memory_base) || !base_is_precise(right.memory_base) {
            return DependenceDecision::Rejected(DependenceReject::UnknownBase);
        }

        let Some(left_offset) = &left.offset else {
            return DependenceDecision::Rejected(DependenceReject::UnknownOffset);
        };
        let Some(right_offset) = &right.offset else {
            return DependenceDecision::Rejected(DependenceReject::UnknownOffset);
        };
        if left_offset.overflowed() || right_offset.overflowed() {
            return DependenceDecision::Rejected(DependenceReject::OffsetOverflow);
        }

        let Some(constant_difference) = left_offset
            .constant_value()
            .checked_sub(right_offset.constant_value())
        else {
            return DependenceDecision::Rejected(DependenceReject::OffsetOverflow);
        };
        // PERF: Each side may execute in a different dynamic loop iteration, so even
        // an identical LocalId denotes two independent integer values here.
        // Cancelling same-named terms would unsafely classify A[i] and A[i+1]
        // as disjoint. For f(x) = g(y), a solution can exist only when the GCD
        // of every coefficient on both sides divides the constant difference.
        // Failure is an exact, one-sided no-intersection proof; divisibility is
        // deliberately left as unknown because it says nothing about order or
        // finite iteration domains.
        let coefficient_gcd = independent_coefficient_gcd(left_offset, right_offset);
        if coefficient_gcd == 0 {
            return if constant_difference == 0 {
                DependenceDecision::Rejected(DependenceReject::SameConstantOffset)
            } else {
                DependenceDecision::Reorderable
            };
        }
        if constant_difference.unsigned_abs() % coefficient_gcd != 0 {
            return DependenceDecision::Reorderable;
        }
        DependenceDecision::Rejected(DependenceReject::SymbolicWriteOverlap)
    }
}

fn independent_coefficient_gcd(
    left: &crate::mir::analysis::affine::AffineExpr,
    right: &crate::mir::analysis::affine::AffineExpr,
) -> u64 {
    left.locals()
        .into_iter()
        .map(|local| left.coeff(local).unsigned_abs())
        .chain(
            right
                .locals()
                .into_iter()
                .map(|local| right.coeff(local).unsigned_abs()),
        )
        .fold(0, gcd)
}

fn gcd(mut lhs: u64, mut rhs: u64) -> u64 {
    while rhs != 0 {
        let remainder = lhs % rhs;
        lhs = rhs;
        rhs = remainder;
    }
    lhs
}

fn memory_bases_do_not_alias(left: MemoryBase, right: MemoryBase) -> bool {
    match (left, right) {
        (MemoryBase::Local(left), MemoryBase::Local(right)) => left != right,
        (MemoryBase::Global(left), MemoryBase::Global(right)) => left != right,
        (MemoryBase::Local(_), MemoryBase::Global(_))
        | (MemoryBase::Global(_), MemoryBase::Local(_)) => true,
        (MemoryBase::Unknown, _)
        | (_, MemoryBase::Unknown)
        | (MemoryBase::DerefLocal(_), _)
        | (_, MemoryBase::DerefLocal(_)) => false,
    }
}

fn base_is_precise(base: MemoryBase) -> bool {
    matches!(base, MemoryBase::Local(_) | MemoryBase::Global(_))
}
