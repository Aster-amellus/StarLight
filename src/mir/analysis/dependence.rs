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

        // Until the project has a GCD/Banerjee or Presburger-backed check,
        // symbolic overlap with a write is a legality failure. Constant,
        // unequal offsets are the only same-base disjoint proof accepted here.
        if !left_offset.locals().is_empty() || !right_offset.locals().is_empty() {
            return DependenceDecision::Rejected(DependenceReject::SymbolicWriteOverlap);
        }
        if left_offset.constant_value() == right_offset.constant_value() {
            return DependenceDecision::Rejected(DependenceReject::SameConstantOffset);
        }
        DependenceDecision::Reorderable
    }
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
