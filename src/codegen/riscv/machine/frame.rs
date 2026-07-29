use std::collections::{BTreeMap, BTreeSet, VecDeque};

use super::target::{S0, SP};
use super::{
    MachineBlock, MachineBlockId, MachineFrameObjectId, MachineFunction, MachineOpcode,
    MachineOperand, MachineReg, PhysReg, PseudoOpcode, RegClass, RvOpcode, is_callee_saved,
};
use crate::codegen::riscv::asm::align_to;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MachineFrameLayout {
    pub frame_size: i64,
    pub frame_offsets: BTreeMap<u32, i64>,
    pub saved_int_offsets: Vec<(PhysReg, i64)>,
    pub saved_float_offsets: Vec<(PhysReg, i64)>,
}

impl MachineFrameLayout {
    pub fn frame_offset(&self, frame: MachineFrameObjectId) -> Option<i64> {
        self.frame_offsets.get(&frame.raw()).copied()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MachineFramePlan {
    Entry,
    ShrinkWrapped {
        prologue_block: MachineBlockId,
        framed_blocks: BTreeSet<MachineBlockId>,
        direct_return_blocks: BTreeSet<MachineBlockId>,
    },
}

impl MachineFramePlan {
    pub fn prologue_block(&self) -> Option<MachineBlockId> {
        match self {
            Self::Entry => None,
            Self::ShrinkWrapped { prologue_block, .. } => Some(*prologue_block),
        }
    }

    pub fn return_is_unframed(&self, block: MachineBlockId) -> bool {
        match self {
            Self::Entry => false,
            Self::ShrinkWrapped {
                direct_return_blocks,
                ..
            } => direct_return_blocks.contains(&block),
        }
    }
}

const MAX_SHRINK_WRAP_BLOCKS: usize = 256;

pub fn layout_machine_frame(
    function: &MachineFunction,
    saved_regs: &[PhysReg],
) -> MachineFrameLayout {
    let mut used = 16i64;
    let mut saved_int_offsets = Vec::new();
    let mut saved_float_offsets = Vec::new();
    for reg in saved_regs {
        used += 8;
        match reg.class() {
            RegClass::Int => saved_int_offsets.push((*reg, -used)),
            RegClass::Float => saved_float_offsets.push((*reg, -used)),
        }
    }

    let mut frame_offsets = BTreeMap::new();
    for (id, object) in function.frame_objects.iter() {
        used = align_to(used, object.align.max(1));
        used += align_to(object.bytes.max(1), object.align.max(1));
        frame_offsets.insert(id.raw(), -used);
    }

    let outgoing = align_to(function.max_outgoing_arg_bytes.max(0), 16);
    MachineFrameLayout {
        frame_size: align_to(used + outgoing, 16),
        frame_offsets,
        saved_int_offsets,
        saved_float_offsets,
    }
}

/// Places the frame prologue at the deepest block that dominates every
/// frame-requiring operation when the resulting framed region is closed.
pub fn plan_machine_frame(function: &MachineFunction) -> MachineFramePlan {
    if function.blocks.len() > MAX_SHRINK_WRAP_BLOCKS {
        return MachineFramePlan::Entry;
    }
    let Some(cfg) = MachineCfgFacts::new(function) else {
        return MachineFramePlan::Entry;
    };
    // Raw indirect transfers have no explicit Machine CFG successor. A framed
    // path could otherwise leave the function without running the epilogue.
    // Current lowering uses Return/Call pseudos, so keep shrink wrapping closed
    // until an indirect-exit representation carries explicit unwind semantics.
    if cfg
        .reachable
        .iter()
        .copied()
        .any(|block| block_has_indirect_exit(function, block))
    {
        return MachineFramePlan::Entry;
    }
    if function
        .blocks
        .ids()
        .any(|block| !cfg.reachable.contains(&block) && block_requires_frame(function, block))
    {
        return MachineFramePlan::Entry;
    }
    let required = cfg
        .reachable
        .iter()
        .copied()
        .filter(|block| block_requires_frame(function, *block))
        .collect::<Vec<_>>();
    let Some(prologue_block) = cfg.deepest_common_dominator(&required) else {
        return MachineFramePlan::Entry;
    };
    if prologue_block == function.entry {
        return MachineFramePlan::Entry;
    }

    let framed_blocks = cfg.dominated_by(prologue_block);
    if required.iter().any(|block| !framed_blocks.contains(block))
        || !frame_region_is_closed(&cfg, prologue_block, &framed_blocks)
        || cfg
            .reachable
            .iter()
            .copied()
            .any(|block| !framed_blocks.contains(&block) && block_requires_frame(function, block))
    {
        return MachineFramePlan::Entry;
    }

    let direct_return_blocks = cfg
        .reachable
        .iter()
        .copied()
        .filter(|block| !framed_blocks.contains(block) && block_has_return(function, *block))
        .collect::<BTreeSet<_>>();
    if direct_return_blocks.is_empty() {
        return MachineFramePlan::Entry;
    }

    MachineFramePlan::ShrinkWrapped {
        prologue_block,
        framed_blocks,
        direct_return_blocks,
    }
}

fn block_has_return(function: &MachineFunction, block: MachineBlockId) -> bool {
    function.blocks.get(block).is_some_and(|block| {
        block
            .insts
            .iter()
            .any(|inst| inst.opcode == MachineOpcode::Pseudo(PseudoOpcode::Return))
    })
}

fn block_has_indirect_exit(function: &MachineFunction, block: MachineBlockId) -> bool {
    function.blocks.get(block).is_some_and(|block| {
        block
            .insts
            .iter()
            .any(|inst| inst.opcode == MachineOpcode::Rv(RvOpcode::Jalr))
    })
}

fn block_requires_frame(function: &MachineFunction, block: MachineBlockId) -> bool {
    function.blocks.get(block).is_none_or(|block| {
        block.insts.iter().any(|inst| {
            inst.is_call()
                || inst.operands.iter().any(machine_operand_requires_frame)
                || inst
                    .implicit_uses
                    .iter()
                    .chain(&inst.implicit_defs)
                    .any(|reg| *reg == SP || *reg == S0 || is_callee_saved(*reg))
        })
    })
}

fn machine_operand_requires_frame(operand: &MachineOperand) -> bool {
    match operand {
        MachineOperand::FrameIndex(_) | MachineOperand::Reg(MachineReg::Virt(_)) => true,
        MachineOperand::Reg(MachineReg::Phys(reg)) => {
            *reg == SP || *reg == S0 || is_callee_saved(*reg)
        }
        MachineOperand::Imm(_)
        | MachineOperand::Block(_)
        | MachineOperand::Symbol(_)
        | MachineOperand::Label(_) => false,
    }
}

fn frame_region_is_closed(
    cfg: &MachineCfgFacts,
    prologue_block: MachineBlockId,
    framed_blocks: &BTreeSet<MachineBlockId>,
) -> bool {
    !cfg.predecessors(prologue_block)
        .iter()
        .any(|predecessor| framed_blocks.contains(predecessor))
        && framed_blocks.iter().copied().all(|block| {
            cfg.successors(block)
                .iter()
                .all(|successor| framed_blocks.contains(successor))
        })
}

#[derive(Debug, Clone)]
pub(super) struct MachineCfgFacts {
    reachable: BTreeSet<MachineBlockId>,
    successors: BTreeMap<MachineBlockId, Vec<MachineBlockId>>,
    predecessors: BTreeMap<MachineBlockId, Vec<MachineBlockId>>,
    dominators: BTreeMap<MachineBlockId, BTreeSet<MachineBlockId>>,
}

impl MachineCfgFacts {
    pub(super) fn new(function: &MachineFunction) -> Option<Self> {
        // `block_successors` intentionally models only a contiguous trailing
        // terminator bundle, while sparse SwitchInt lowering can interleave
        // earlier branches with constant materialization. Liveness and RA use
        // that same bounded CFG, so consuming the extra edges only here would
        // make their live-range proofs disagree. Conservatively reject such a
        // function until all Machine CFG consumers share the complete model.
        if !machine_cfg_matches_explicit_successors(function) {
            return None;
        }
        let mut reachable = BTreeSet::new();
        let mut successors = BTreeMap::new();
        let mut worklist = VecDeque::from([function.entry]);
        while let Some(block) = worklist.pop_front() {
            if !reachable.insert(block) {
                continue;
            }
            let block_data = function.blocks.get(block)?;
            let block_successors = function.block_successors(block_data);
            for successor in &block_successors {
                if function.blocks.get(*successor).is_none() {
                    return None;
                }
                if !reachable.contains(successor) {
                    worklist.push_back(*successor);
                }
            }
            successors.insert(block, block_successors);
        }

        let mut predecessors = reachable
            .iter()
            .copied()
            .map(|block| (block, Vec::new()))
            .collect::<BTreeMap<_, _>>();
        for (block, block_successors) in &successors {
            for successor in block_successors {
                if let Some(entries) = predecessors.get_mut(successor) {
                    if !entries.contains(block) {
                        entries.push(*block);
                    }
                }
            }
        }
        for entries in predecessors.values_mut() {
            entries.sort_by_key(|block| block.raw());
        }

        let mut dominators = reachable
            .iter()
            .copied()
            .map(|block| {
                let initial = if block == function.entry {
                    BTreeSet::from([function.entry])
                } else {
                    reachable.clone()
                };
                (block, initial)
            })
            .collect::<BTreeMap<_, _>>();
        loop {
            let mut changed = false;
            for block in reachable
                .iter()
                .copied()
                .filter(|block| *block != function.entry)
            {
                let block_predecessors = predecessors.get(&block)?;
                let mut next = if let Some(first) = block_predecessors.first() {
                    dominators.get(first)?.clone()
                } else {
                    BTreeSet::new()
                };
                for predecessor in block_predecessors.iter().skip(1) {
                    let predecessor_dominators = dominators.get(predecessor)?;
                    next.retain(|candidate| predecessor_dominators.contains(candidate));
                }
                next.insert(block);
                if dominators.get(&block) != Some(&next) {
                    dominators.insert(block, next);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        Some(Self {
            reachable,
            successors,
            predecessors,
            dominators,
        })
    }

    pub(super) fn successors(&self, block: MachineBlockId) -> &[MachineBlockId] {
        self.successors.get(&block).map_or(&[], Vec::as_slice)
    }

    pub(super) fn predecessors(&self, block: MachineBlockId) -> &[MachineBlockId] {
        self.predecessors.get(&block).map_or(&[], Vec::as_slice)
    }

    pub(super) fn dominates(&self, dominator: MachineBlockId, block: MachineBlockId) -> bool {
        self.dominators
            .get(&block)
            .is_some_and(|dominators| dominators.contains(&dominator))
    }

    /// Reachable blocks in deterministic identifier order.
    ///
    /// Machine transforms share this set with the successor and dominator
    /// facts above so they cannot accidentally reason about unreachable CFG.
    pub(super) fn reachable_blocks(&self) -> impl Iterator<Item = MachineBlockId> + '_ {
        self.reachable.iter().copied()
    }

    pub(super) fn deepest_common_dominator(
        &self,
        blocks: &[MachineBlockId],
    ) -> Option<MachineBlockId> {
        self.common_dominators_deepest_first(blocks)
            .into_iter()
            .next()
    }

    fn common_dominators_deepest_first(&self, blocks: &[MachineBlockId]) -> Vec<MachineBlockId> {
        let Some(first) = blocks.first().copied() else {
            return Vec::new();
        };
        let Some(mut common) = self.dominators.get(&first).cloned() else {
            return Vec::new();
        };
        for block in blocks.iter().copied().skip(1) {
            let Some(dominators) = self.dominators.get(&block) else {
                return Vec::new();
            };
            common.retain(|candidate| dominators.contains(candidate));
        }
        let mut common = common.into_iter().collect::<Vec<_>>();
        common.sort_by_key(|candidate| {
            (
                std::cmp::Reverse(self.dominators.get(candidate).map_or(0, BTreeSet::len)),
                candidate.raw(),
            )
        });
        common
    }

    fn dominated_by(&self, dominator: MachineBlockId) -> BTreeSet<MachineBlockId> {
        self.reachable
            .iter()
            .copied()
            .filter(|block| self.dominates(dominator, *block))
            .collect()
    }
}

/// Whether every explicit Machine branch edge is represented by the bounded
/// successor model used by liveness and register allocation.
pub(super) fn machine_cfg_matches_explicit_successors(function: &MachineFunction) -> bool {
    function.blocks.get(function.entry).is_some()
        && function.blocks.iter().all(|(_, block)| {
            let explicit = explicit_block_successors(block);
            explicit
                .iter()
                .all(|target| function.blocks.get(*target).is_some())
                && same_block_successors(explicit, function.block_successors(block))
        })
}

fn explicit_block_successors(block: &MachineBlock) -> Vec<MachineBlockId> {
    let mut successors = Vec::new();
    for inst in &block.insts {
        let has_block_targets = match inst.opcode {
            MachineOpcode::Rv(opcode) => opcode.is_branch(),
            MachineOpcode::Pseudo(PseudoOpcode::JumpTable) => true,
            MachineOpcode::Pseudo(_) => false,
        };
        if !has_block_targets {
            continue;
        }
        for operand in &inst.operands {
            let MachineOperand::Block(target) = operand else {
                continue;
            };
            if !successors.contains(target) {
                successors.push(*target);
            }
        }
    }
    successors
}

fn same_block_successors(mut lhs: Vec<MachineBlockId>, mut rhs: Vec<MachineBlockId>) -> bool {
    lhs.sort_unstable();
    rhs.sort_unstable();
    lhs == rhs
}
