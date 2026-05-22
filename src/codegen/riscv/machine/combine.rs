use super::{
    MachineFunction, MachineInst, MachineOpcode, MachineOperand, MachineReg, PseudoOpcode,
    RegClass, RvOpcode,
};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MachineCombineStats {
    pub producer_copies_folded: usize,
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
        | MachineOpcode::Pseudo(PseudoOpcode::Return) => Vec::new(),
    }
}

fn use_operands(inst: &MachineInst) -> &[MachineOperand] {
    match inst.opcode {
        MachineOpcode::Pseudo(PseudoOpcode::Copy) => inst.operands.get(1..).unwrap_or(&[]),
        MachineOpcode::Pseudo(PseudoOpcode::ParallelCopy) => &inst.operands,
        MachineOpcode::Pseudo(PseudoOpcode::Call) | MachineOpcode::Pseudo(PseudoOpcode::Return) => {
            &[]
        }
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

#[cfg(test)]
mod tests {
    use crate::codegen::riscv::machine::target::{A0, ZERO};
    use crate::codegen::riscv::machine::{
        MachineFunction, MachineInst, MachineOpcode, MachineOperand, MachineReg, PseudoOpcode,
        RegClass, RvOpcode, verify_machine_function,
    };
    use crate::hir::symbol::SymbolId;

    use super::{combine_machine_producer_copies, fuse_machine_compare_branches};

    fn vreg(reg: crate::codegen::riscv::machine::MachineVRegId) -> MachineOperand {
        MachineOperand::reg(MachineReg::virt(reg))
    }

    fn phys(reg: crate::codegen::riscv::machine::PhysReg) -> MachineOperand {
        MachineOperand::reg(MachineReg::phys(reg))
    }

    #[test]
    fn folds_load_imm_into_following_vreg_copy() {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "combine");
        let entry = function.entry;
        let tmp = function.add_vreg(RegClass::Int, None, Some("tmp".to_string()));
        let dst = function.add_vreg(RegClass::Int, None, Some("dst".to_string()));
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                vec![vreg(tmp), MachineOperand::imm(7)],
            ),
        );
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::Copy),
                vec![vreg(dst), vreg(tmp)],
            ),
        );

        let stats = combine_machine_producer_copies(&mut function);

        assert_eq!(stats.producer_copies_folded, 1);
        let block = function.blocks.get(entry).expect("entry");
        assert_eq!(block.insts.len(), 1);
        assert_eq!(block.insts[0].operands[0], vreg(dst));
        verify_machine_function(&function).expect("machine verifies");
    }

    #[test]
    fn folds_float_producer_into_following_phys_copy() {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "combine");
        let entry = function.entry;
        let lhs = function.add_vreg(RegClass::Float, None, Some("lhs".to_string()));
        let rhs = function.add_vreg(RegClass::Float, None, Some("rhs".to_string()));
        let tmp = function.add_vreg(RegClass::Float, None, Some("tmp".to_string()));
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::FaddS),
                vec![vreg(tmp), vreg(lhs), vreg(rhs)],
            ),
        );
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::Copy),
                vec![phys(crate::codegen::riscv::machine::target::FA0), vreg(tmp)],
            ),
        );

        let stats = combine_machine_producer_copies(&mut function);

        assert_eq!(stats.producer_copies_folded, 1);
        let block = function.blocks.get(entry).expect("entry");
        assert_eq!(block.insts.len(), 1);
        assert_eq!(
            block.insts[0].operands[0],
            phys(crate::codegen::riscv::machine::target::FA0)
        );
        verify_machine_function(&function).expect("machine verifies");
    }

    #[test]
    fn keeps_copy_when_producer_result_is_used_later() {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "combine");
        let entry = function.entry;
        let tmp = function.add_vreg(RegClass::Int, None, Some("tmp".to_string()));
        let dst = function.add_vreg(RegClass::Int, None, Some("dst".to_string()));
        let sink = function.add_vreg(RegClass::Int, None, Some("sink".to_string()));
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                vec![vreg(tmp), MachineOperand::imm(7)],
            ),
        );
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::Copy),
                vec![vreg(dst), vreg(tmp)],
            ),
        );
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Addw),
                vec![vreg(sink), vreg(tmp), vreg(dst)],
            ),
        );

        let stats = combine_machine_producer_copies(&mut function);

        assert_eq!(stats.producer_copies_folded, 0);
        let block = function.blocks.get(entry).expect("entry");
        assert_eq!(block.insts.len(), 3);
        verify_machine_function(&function).expect("machine verifies");
    }

    #[test]
    fn keeps_copy_into_multi_def_destination() {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "combine");
        let entry = function.entry;
        let dst = function.add_vreg(RegClass::Int, None, Some("dst".to_string()));
        let tmp = function.add_vreg(RegClass::Int, None, Some("tmp".to_string()));
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                vec![vreg(dst), MachineOperand::imm(1)],
            ),
        );
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                vec![vreg(tmp), MachineOperand::imm(7)],
            ),
        );
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::Copy),
                vec![vreg(dst), vreg(tmp)],
            ),
        );

        let stats = combine_machine_producer_copies(&mut function);

        assert_eq!(stats.producer_copies_folded, 0);
        let block = function.blocks.get(entry).expect("entry");
        assert_eq!(block.insts.len(), 3);
        verify_machine_function(&function).expect("machine verifies");
    }

    #[test]
    fn keeps_copy_to_zero_register() {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "combine");
        let entry = function.entry;
        let tmp = function.add_vreg(RegClass::Int, None, Some("tmp".to_string()));
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                vec![vreg(tmp), MachineOperand::imm(7)],
            ),
        );
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::Copy),
                vec![phys(ZERO), vreg(tmp)],
            ),
        );

        let stats = combine_machine_producer_copies(&mut function);

        assert_eq!(stats.producer_copies_folded, 0);
        let block = function.blocks.get(entry).expect("entry");
        assert_eq!(block.insts.len(), 2);
    }

    #[test]
    fn folds_load_imm_into_following_arg_copy() {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "combine");
        let entry = function.entry;
        let tmp = function.add_vreg(RegClass::Int, None, Some("tmp".to_string()));
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                vec![vreg(tmp), MachineOperand::imm(7)],
            ),
        );
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::Copy),
                vec![phys(A0), vreg(tmp)],
            ),
        );

        let stats = combine_machine_producer_copies(&mut function);

        assert_eq!(stats.producer_copies_folded, 1);
        let block = function.blocks.get(entry).expect("entry");
        assert_eq!(block.insts.len(), 1);
        assert_eq!(block.insts[0].operands[0], phys(A0));
        verify_machine_function(&function).expect("machine verifies");
    }

    #[test]
    fn fuses_single_use_slt_zero_branch() {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "combine_branch");
        let entry = function.entry;
        let lhs = function.add_vreg(RegClass::Int, None, Some("lhs".to_string()));
        let rhs = function.add_vreg(RegClass::Int, None, Some("rhs".to_string()));
        let pred = function.add_vreg(RegClass::Int, None, Some("pred".to_string()));
        let target = function.append_block(Some("target".to_string()));
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Slt),
                vec![vreg(pred), vreg(lhs), vreg(rhs)],
            ),
        );
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Beq),
                vec![vreg(pred), phys(ZERO), MachineOperand::block(target)],
            ),
        );

        let stats = fuse_machine_compare_branches(&mut function);

        assert_eq!(stats.compare_branches_fused, 1);
        let block = function.blocks.get(entry).expect("entry");
        assert_eq!(block.insts.len(), 1);
        assert_eq!(block.insts[0].opcode, MachineOpcode::Rv(RvOpcode::Bge));
        assert_eq!(
            block.insts[0].operands,
            vec![vreg(lhs), vreg(rhs), MachineOperand::block(target)]
        );
        verify_machine_function(&function).expect("machine verifies");
    }

    #[test]
    fn keeps_multi_use_slt_branch_separate() {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "combine_branch");
        let entry = function.entry;
        let lhs = function.add_vreg(RegClass::Int, None, Some("lhs".to_string()));
        let rhs = function.add_vreg(RegClass::Int, None, Some("rhs".to_string()));
        let pred = function.add_vreg(RegClass::Int, None, Some("pred".to_string()));
        let sink = function.add_vreg(RegClass::Int, None, Some("sink".to_string()));
        let target = function.append_block(Some("target".to_string()));
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Slt),
                vec![vreg(pred), vreg(lhs), vreg(rhs)],
            ),
        );
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Beq),
                vec![phys(ZERO), vreg(pred), MachineOperand::block(target)],
            ),
        );
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::Copy),
                vec![vreg(sink), vreg(pred)],
            ),
        );

        let stats = fuse_machine_compare_branches(&mut function);

        assert_eq!(stats.compare_branches_fused, 0);
        let block = function.blocks.get(entry).expect("entry");
        assert_eq!(block.insts.len(), 3);
        verify_machine_function(&function).expect("machine verifies");
    }
}
