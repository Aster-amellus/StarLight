use std::cmp::Ordering;

use super::MachineBlockId;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SlotPhase {
    Early,
    Late,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SlotIndex {
    pub block: MachineBlockId,
    pub inst: u32,
    pub phase: SlotPhase,
}

impl SlotIndex {
    pub fn early(block: MachineBlockId, inst: usize) -> Self {
        Self {
            block,
            inst: inst as u32,
            phase: SlotPhase::Early,
        }
    }

    pub fn late(block: MachineBlockId, inst: usize) -> Self {
        Self {
            block,
            inst: inst as u32,
            phase: SlotPhase::Late,
        }
    }

    pub fn block_start(block: MachineBlockId) -> Self {
        Self::early(block, 0)
    }

    pub fn block_end(block: MachineBlockId, inst_count: usize) -> Self {
        Self::late(block, inst_count)
    }

    fn phase_order(self) -> u8 {
        match self.phase {
            SlotPhase::Early => 0,
            SlotPhase::Late => 1,
        }
    }
}

impl Ord for SlotIndex {
    fn cmp(&self, other: &Self) -> Ordering {
        (self.block.raw(), self.inst, self.phase_order()).cmp(&(
            other.block.raw(),
            other.inst,
            other.phase_order(),
        ))
    }
}

impl PartialOrd for SlotIndex {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
