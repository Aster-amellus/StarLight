use std::collections::{BTreeMap, BTreeSet};

use super::cfg::MachineCfgFacts;
use super::target::{S0, SP};
use super::{
    MachineBlockId, MachineFrameObjectId, MachineFunction, MachineOpcode, MachineOperand,
    MachineReg, PhysReg, PseudoOpcode, RegClass, RvOpcode, is_callee_saved,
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

/// Resolves frame references that fit native RV64 load/store immediates after
/// register allocation has fixed the saved-register area.
// PERF: Making encodable frame offsets explicit lets the post-schedule Machine
// combiner remove address materializations without parsing emitted assembly.
pub fn finalize_machine_frame_operands(function: &mut MachineFunction) -> usize {
    let saved_regs = used_callee_saved_regs(function);
    let frame = layout_machine_frame(function, &saved_regs);
    let mut resolved = 0usize;

    for (_, block) in function.blocks.iter_mut() {
        for inst in &mut block.insts {
            match resolved_frame_inst(inst, &frame) {
                Some(ResolvedFrameInst::MemoryOffset(offset)) => {
                    inst.operands[2] = MachineOperand::imm(offset);
                    resolved += 1;
                }
                Some(ResolvedFrameInst::Address {
                    destination,
                    offset,
                }) => {
                    inst.opcode = MachineOpcode::Rv(RvOpcode::Addi);
                    inst.operands = vec![
                        MachineOperand::reg(destination),
                        MachineOperand::reg(MachineReg::phys(S0)),
                        MachineOperand::imm(offset),
                    ];
                    resolved += 1;
                }
                None => {}
            }
        }
    }

    resolved
}

enum ResolvedFrameInst {
    MemoryOffset(i64),
    Address {
        destination: MachineReg,
        offset: i64,
    },
}

fn resolved_frame_inst(
    inst: &super::MachineInst,
    frame: &MachineFrameLayout,
) -> Option<ResolvedFrameInst> {
    if let MachineOpcode::Rv(opcode) = inst.opcode {
        if matches!(
            opcode.profile(),
            super::OperandProfile::Load { .. } | super::OperandProfile::Store { .. }
        ) {
            let MachineOperand::FrameIndex(frame_index) = inst.operands.get(2)? else {
                return None;
            };
            let offset = frame.frame_offset(*frame_index)?;
            if (-2048..=2047).contains(&offset) {
                return Some(ResolvedFrameInst::MemoryOffset(offset));
            }
        }
        return None;
    }

    if inst.opcode != MachineOpcode::Pseudo(PseudoOpcode::FrameAddress)
        || !inst.implicit_uses.is_empty()
        || !inst.implicit_defs.is_empty()
    {
        return None;
    }
    let [
        MachineOperand::Reg(destination @ MachineReg::Phys(_)),
        MachineOperand::FrameIndex(frame_index),
    ] = inst.operands.as_slice()
    else {
        return None;
    };
    let offset = frame.frame_offset(*frame_index)?;
    if !(-2048..=2047).contains(&offset) {
        return None;
    }
    Some(ResolvedFrameInst::Address {
        destination: *destination,
        offset,
    })
}

pub(crate) fn used_callee_saved_regs(function: &MachineFunction) -> Vec<PhysReg> {
    let mut regs = Vec::new();
    let mut seen = BTreeSet::new();
    for (_, block) in function.blocks.iter() {
        for inst in &block.insts {
            for operand in &inst.operands {
                let MachineOperand::Reg(MachineReg::Phys(reg)) = operand else {
                    continue;
                };
                if is_callee_saved(*reg) && seen.insert(reg.name()) {
                    regs.push(*reg);
                }
            }
            for reg in inst.implicit_uses.iter().chain(&inst.implicit_defs) {
                if is_callee_saved(*reg) && seen.insert(reg.name()) {
                    regs.push(*reg);
                }
            }
        }
    }
    regs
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
        .reachable_blocks()
        .any(|block| block_has_indirect_exit(function, block))
    {
        return MachineFramePlan::Entry;
    }
    if function
        .blocks
        .ids()
        .any(|block| !cfg.is_reachable(block) && block_requires_frame(function, block))
    {
        return MachineFramePlan::Entry;
    }
    let required = cfg
        .reachable_blocks()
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
            .reachable_blocks()
            .any(|block| !framed_blocks.contains(&block) && block_requires_frame(function, block))
    {
        return MachineFramePlan::Entry;
    }

    let direct_return_blocks = cfg
        .reachable_blocks()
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
