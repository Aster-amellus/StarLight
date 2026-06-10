use super::{
    MachineFunction, MachineInst, MachineOpcode, MachineOperand, MachineReg, PhysReg, PseudoOpcode,
    RegClass, RvOpcode,
};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MachineCombineStats {
    pub producer_copies_folded: usize,
    pub physical_producer_copies_folded: usize,
    pub compare_branches_fused: usize,
}

pub fn combine_machine_producer_copies(function: &mut MachineFunction) -> MachineCombineStats {
    let uses = count_vreg_uses(function);
    let defs = count_vreg_defs(function);
    let classes = function
        .vregs
        .iter()
        .map(|(_, decl)| decl.class)
        .collect::<Vec<_>>();
    let mut stats = MachineCombineStats::default();

    for (_, block) in function.blocks.iter_mut() {
        let mut index = 0usize;
        while index + 1 < block.insts.len() {
            if let Some(dst) = foldable_producer_copy(&classes, &block.insts, index, &uses, &defs) {
                if let Some(operand) = block.insts[index].operands.first_mut() {
                    *operand = MachineOperand::reg(dst);
                }
                block.insts.remove(index + 1);
                stats.producer_copies_folded += 1;
                continue;
            }
            index += 1;
        }
    }

    stats
}

pub fn fuse_machine_compare_branches(function: &mut MachineFunction) -> MachineCombineStats {
    let uses = count_vreg_uses(function);
    let defs = count_vreg_defs(function);
    let mut stats = MachineCombineStats::default();

    for (_, block) in function.blocks.iter_mut() {
        let mut index = 0usize;
        while index + 1 < block.insts.len() {
            if let Some(branch) = fused_compare_branch(&block.insts, index, &uses, &defs) {
                block.insts[index + 1] = branch;
                block.insts.remove(index);
                stats.compare_branches_fused += 1;
                continue;
            }
            index += 1;
        }
    }

    stats
}

pub fn fold_physical_producer_copies(function: &mut MachineFunction) -> MachineCombineStats {
    let mut stats = MachineCombineStats::default();

    for (_, block) in function.blocks.iter_mut() {
        let mut index = 0usize;
        while index + 1 < block.insts.len() {
            if let Some(copy_index) = foldable_physical_producer_copy(&block.insts, index) {
                let copy_dst = physical_copy_dst(&block.insts[copy_index])
                    .expect("foldable physical producer copy has a destination");
                if let Some(operand) = block.insts[index].operands.first_mut() {
                    *operand = MachineOperand::reg(MachineReg::phys(copy_dst));
                }
                block.insts.remove(copy_index);
                stats.physical_producer_copies_folded += 1;
                continue;
            }
            index += 1;
        }
    }

    stats
}

fn fused_compare_branch(
    insts: &[MachineInst],
    index: usize,
    uses: &[usize],
    defs: &[usize],
) -> Option<MachineInst> {
    let compare = insts.get(index)?;
    let branch = insts.get(index + 1)?;
    let (unsigned, predicate, lhs, rhs) = parse_slt_compare(compare)?;
    let MachineReg::Virt(predicate_vreg) = predicate else {
        return None;
    };
    if defs
        .get(predicate_vreg.raw() as usize)
        .copied()
        .unwrap_or(0)
        != 1
        || uses
            .get(predicate_vreg.raw() as usize)
            .copied()
            .unwrap_or(0)
            != 1
    {
        return None;
    }
    let (branch_opcode, target) = parse_zero_predicate_branch(branch, predicate)?;
    let fused_opcode = match (branch_opcode, unsigned) {
        (RvOpcode::Bne, false) => RvOpcode::Blt,
        (RvOpcode::Beq, false) => RvOpcode::Bge,
        (RvOpcode::Bne, true) => RvOpcode::Bltu,
        (RvOpcode::Beq, true) => RvOpcode::Bgeu,
        _ => return None,
    };
    Some(MachineInst::new(
        MachineOpcode::Rv(fused_opcode),
        vec![MachineOperand::reg(lhs), MachineOperand::reg(rhs), target],
    ))
}

fn parse_slt_compare(inst: &MachineInst) -> Option<(bool, MachineReg, MachineReg, MachineReg)> {
    let unsigned = match inst.opcode {
        MachineOpcode::Rv(RvOpcode::Slt) => false,
        MachineOpcode::Rv(RvOpcode::Sltu) => true,
        _ => return None,
    };
    let [
        MachineOperand::Reg(dst),
        MachineOperand::Reg(lhs),
        MachineOperand::Reg(rhs),
    ] = inst.operands.as_slice()
    else {
        return None;
    };
    Some((unsigned, *dst, *lhs, *rhs))
}

fn parse_zero_predicate_branch(
    inst: &MachineInst,
    predicate: MachineReg,
) -> Option<(RvOpcode, MachineOperand)> {
    let opcode = match inst.opcode {
        MachineOpcode::Rv(RvOpcode::Beq) => RvOpcode::Beq,
        MachineOpcode::Rv(RvOpcode::Bne) => RvOpcode::Bne,
        _ => return None,
    };
    let [
        MachineOperand::Reg(lhs),
        MachineOperand::Reg(rhs),
        target @ MachineOperand::Block(_),
    ] = inst.operands.as_slice()
    else {
        return None;
    };
    if (*lhs == predicate && *rhs == MachineReg::Phys(super::target::ZERO))
        || (*rhs == predicate && *lhs == MachineReg::Phys(super::target::ZERO))
    {
        Some((opcode, target.clone()))
    } else {
        None
    }
}

fn foldable_producer_copy(
    classes: &[RegClass],
    insts: &[MachineInst],
    index: usize,
    uses: &[usize],
    defs: &[usize],
) -> Option<MachineReg> {
    let producer = insts.get(index)?;
    let copy = insts.get(index + 1)?;
    let producer_class = rewritable_producer_class(producer)?;
    let [MachineOperand::Reg(copy_dst), MachineOperand::Reg(copy_src)] = copy.operands.as_slice()
    else {
        return None;
    };
    if copy.opcode != MachineOpcode::Pseudo(PseudoOpcode::Copy)
        || copy_dst == copy_src
        || *copy_dst == MachineReg::Phys(super::target::ZERO)
    {
        return None;
    }

    let producer_dst = producer.operands.first()?;
    if producer_dst != &MachineOperand::reg(*copy_src) {
        return None;
    }
    let MachineReg::Virt(src_vreg) = copy_src else {
        return None;
    };
    if defs.get(src_vreg.raw() as usize).copied().unwrap_or(0) != 1
        || uses.get(src_vreg.raw() as usize).copied().unwrap_or(0) != 1
        || reg_class(classes, *copy_dst)? != producer_class
        || !copy_destination_is_single_def_vreg_or_phys(*copy_dst, defs)
    {
        return None;
    }

    Some(*copy_dst)
}

const MAX_PHYSICAL_COPY_FOLD_DISTANCE: usize = 4;

fn foldable_physical_producer_copy(insts: &[MachineInst], index: usize) -> Option<usize> {
    let producer = insts.get(index)?;
    let producer_dst = physical_copy_rewritable_producer_dst(producer)?;
    let scan_end = insts.len().min(index + MAX_PHYSICAL_COPY_FOLD_DISTANCE + 1);

    for copy_index in index + 1..scan_end {
        let copy = insts.get(copy_index)?;
        if let Some((copy_dst, copy_src)) = physical_copy_regs(copy) {
            if copy_src == producer_dst
                && copy_dst != producer_dst
                && copy_dst.class() == producer_dst.class()
                && copy_dst != super::target::ZERO
                && !physical_copy_fold_clobbers_live_reg(
                    &insts[index + 1..copy_index],
                    producer_dst,
                    copy_dst,
                )
            {
                return Some(copy_index);
            }
        }
        if inst_mentions_phys_reg(copy, producer_dst) || copy.is_branch() || copy.is_call() {
            return None;
        }
    }
    None
}

fn physical_copy_rewritable_producer_dst(inst: &MachineInst) -> Option<PhysReg> {
    if !inst.implicit_uses.is_empty() || !inst.implicit_defs.is_empty() {
        return None;
    }
    match inst.opcode {
        MachineOpcode::Pseudo(PseudoOpcode::LoadImm)
        | MachineOpcode::Rv(RvOpcode::Addi | RvOpcode::Addiw) => {
            let MachineOperand::Reg(MachineReg::Phys(dst)) = inst.operands.first()? else {
                return None;
            };
            Some(*dst)
        }
        _ => None,
    }
}

fn physical_copy_dst(inst: &MachineInst) -> Option<PhysReg> {
    physical_copy_regs(inst).map(|(dst, _)| dst)
}

fn physical_copy_regs(inst: &MachineInst) -> Option<(PhysReg, PhysReg)> {
    if inst.opcode != MachineOpcode::Pseudo(PseudoOpcode::Copy)
        || !inst.implicit_uses.is_empty()
        || !inst.implicit_defs.is_empty()
    {
        return None;
    }
    let [
        MachineOperand::Reg(MachineReg::Phys(dst)),
        MachineOperand::Reg(MachineReg::Phys(src)),
    ] = inst.operands.as_slice()
    else {
        return None;
    };
    Some((*dst, *src))
}

fn physical_copy_fold_clobbers_live_reg(
    insts: &[MachineInst],
    producer_dst: PhysReg,
    copy_dst: PhysReg,
) -> bool {
    insts.iter().any(|inst| {
        inst.is_branch()
            || inst.is_call()
            || !inst.implicit_uses.is_empty()
            || !inst.implicit_defs.is_empty()
            || inst_mentions_phys_reg(inst, producer_dst)
            || inst_mentions_phys_reg(inst, copy_dst)
    })
}

fn inst_mentions_phys_reg(inst: &MachineInst, reg: PhysReg) -> bool {
    inst.implicit_uses.contains(&reg)
        || inst.implicit_defs.contains(&reg)
        || inst.operands.iter().any(|operand| {
            matches!(operand, MachineOperand::Reg(MachineReg::Phys(phys)) if *phys == reg)
        })
}

fn copy_destination_is_single_def_vreg_or_phys(reg: MachineReg, defs: &[usize]) -> bool {
    match reg {
        MachineReg::Phys(_) => true,
        MachineReg::Virt(vreg) => defs.get(vreg.raw() as usize).copied().unwrap_or(0) == 1,
    }
}

fn count_vreg_uses(function: &MachineFunction) -> Vec<usize> {
    let mut uses = vec![0usize; function.vregs.len()];
    for (_, block) in function.blocks.iter() {
        for inst in &block.insts {
            for operand in use_operands(inst) {
                if let MachineOperand::Reg(MachineReg::Virt(vreg)) = operand {
                    uses[vreg.raw() as usize] += 1;
                }
            }
        }
    }
    uses
}

fn count_vreg_defs(function: &MachineFunction) -> Vec<usize> {
    let mut defs = vec![0usize; function.vregs.len()];
    for (_, block) in function.blocks.iter() {
        for inst in &block.insts {
            for operand in def_operands(inst) {
                if let MachineOperand::Reg(MachineReg::Virt(vreg)) = operand {
                    defs[vreg.raw() as usize] += 1;
                }
            }
        }
    }
    defs
}

fn rewritable_producer_class(inst: &MachineInst) -> Option<RegClass> {
    match inst.opcode {
        MachineOpcode::Pseudo(PseudoOpcode::LoadImm)
        | MachineOpcode::Pseudo(PseudoOpcode::LoadAddress)
        | MachineOpcode::Pseudo(PseudoOpcode::FrameAddress) => Some(RegClass::Int),
        MachineOpcode::Rv(opcode) => rv_def_class(opcode),
        MachineOpcode::Pseudo(_) => None,
    }
}

fn rv_def_class(opcode: RvOpcode) -> Option<RegClass> {
    match opcode {
        RvOpcode::Lw
        | RvOpcode::Ld
        | RvOpcode::Addi
        | RvOpcode::Slti
        | RvOpcode::Sltiu
        | RvOpcode::Xori
        | RvOpcode::Ori
        | RvOpcode::Andi
        | RvOpcode::Slli
        | RvOpcode::Srli
        | RvOpcode::Srai
        | RvOpcode::Addiw
        | RvOpcode::Slliw
        | RvOpcode::Srliw
        | RvOpcode::Sraiw
        | RvOpcode::Add
        | RvOpcode::Sub
        | RvOpcode::Sll
        | RvOpcode::Slt
        | RvOpcode::Sltu
        | RvOpcode::Xor
        | RvOpcode::Srl
        | RvOpcode::Sra
        | RvOpcode::Or
        | RvOpcode::And
        | RvOpcode::Addw
        | RvOpcode::Subw
        | RvOpcode::Sllw
        | RvOpcode::Srlw
        | RvOpcode::Sraw
        | RvOpcode::Mul
        | RvOpcode::Div
        | RvOpcode::Rem
        | RvOpcode::Mulw
        | RvOpcode::Divw
        | RvOpcode::Remw
        | RvOpcode::FmvXW
        | RvOpcode::FeqS
        | RvOpcode::FltS
        | RvOpcode::FleS => Some(RegClass::Int),
        RvOpcode::Flw
        | RvOpcode::Fld
        | RvOpcode::FaddS
        | RvOpcode::FsubS
        | RvOpcode::FmulS
        | RvOpcode::FdivS
        | RvOpcode::FsgnjS
        | RvOpcode::FsgnjnS
        | RvOpcode::FsgnjxS
        | RvOpcode::FcvtSW
        | RvOpcode::FmvWX => Some(RegClass::Float),
        _ => None,
    }
}

fn def_operand(inst: &MachineInst) -> Option<&MachineOperand> {
    rewritable_producer_class(inst)?;
    inst.operands.first()
}

fn def_operands(inst: &MachineInst) -> Vec<&MachineOperand> {
    match inst.opcode {
        MachineOpcode::Pseudo(PseudoOpcode::Copy)
        | MachineOpcode::Pseudo(PseudoOpcode::LoadImm)
        | MachineOpcode::Pseudo(PseudoOpcode::LoadAddress)
        | MachineOpcode::Pseudo(PseudoOpcode::FrameAddress)
        | MachineOpcode::Pseudo(PseudoOpcode::SpillLoad) => {
            inst.operands.first().into_iter().collect()
        }
        MachineOpcode::Pseudo(PseudoOpcode::ParallelCopy) => inst
            .operands
            .chunks(2)
            .filter_map(|pair| pair.first())
            .collect(),
        MachineOpcode::Rv(_) => def_operand(inst).into_iter().collect(),
        MachineOpcode::Pseudo(PseudoOpcode::SpillStore)
        | MachineOpcode::Pseudo(PseudoOpcode::Call)
        | MachineOpcode::Pseudo(PseudoOpcode::Return)
        | MachineOpcode::Pseudo(PseudoOpcode::JumpTable) => Vec::new(),
    }
}

fn use_operands(inst: &MachineInst) -> &[MachineOperand] {
    match inst.opcode {
        MachineOpcode::Pseudo(PseudoOpcode::Copy) => inst.operands.get(1..).unwrap_or(&[]),
        MachineOpcode::Pseudo(PseudoOpcode::ParallelCopy) => &inst.operands,
        MachineOpcode::Pseudo(PseudoOpcode::Call) | MachineOpcode::Pseudo(PseudoOpcode::Return) => {
            &[]
        }
        MachineOpcode::Pseudo(PseudoOpcode::JumpTable) => inst.operands.get(0..1).unwrap_or(&[]),
        MachineOpcode::Pseudo(PseudoOpcode::LoadImm)
        | MachineOpcode::Pseudo(PseudoOpcode::LoadAddress)
        | MachineOpcode::Pseudo(PseudoOpcode::FrameAddress) => &[],
        MachineOpcode::Pseudo(PseudoOpcode::SpillLoad) => inst.operands.get(1..).unwrap_or(&[]),
        MachineOpcode::Pseudo(PseudoOpcode::SpillStore) => &inst.operands,
        MachineOpcode::Rv(_) if rewritable_producer_class(inst).is_some() => {
            inst.operands.get(1..).unwrap_or(&[])
        }
        MachineOpcode::Rv(_) => &inst.operands,
    }
}

fn reg_class(classes: &[RegClass], reg: MachineReg) -> Option<RegClass> {
    match reg {
        MachineReg::Phys(reg) => Some(reg.class()),
        MachineReg::Virt(vreg) => classes.get(vreg.raw() as usize).copied(),
    }
}
