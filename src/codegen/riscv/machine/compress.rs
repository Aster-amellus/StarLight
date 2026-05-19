use super::target::{A0, A1, A2, A3, A4, A5, S0, S1, SP, ZERO};
use super::{MachineInst, MachineOpcode, MachineOperand, MachineReg, PhysReg, RvOpcode};

pub fn compress_machine_inst(inst: &mut MachineInst) {
    let MachineOpcode::Rv(opcode) = inst.opcode else {
        compress_pseudo(inst);
        return;
    };
    match opcode {
        RvOpcode::Addi => compress_addi(inst),
        RvOpcode::Addiw => compress_addiw(inst),
        RvOpcode::Lw => compress_lw(inst),
        RvOpcode::Ld => compress_ld(inst),
        RvOpcode::Sw => compress_sw(inst),
        RvOpcode::Sd => compress_sd(inst),
        RvOpcode::Jal => compress_jal(inst),
        RvOpcode::Beq => compress_beq(inst),
        RvOpcode::Bne => compress_bne(inst),
        _ => {}
    }
}

fn compress_pseudo(inst: &mut MachineInst) {
    let MachineOpcode::Pseudo(super::PseudoOpcode::Copy) = inst.opcode else {
        return;
    };
    let (Some(dst), Some(src)) = (
        phys_reg(inst.operands.first()),
        phys_reg(inst.operands.get(1)),
    ) else {
        return;
    };
    if dst.class() == super::RegClass::Int
        && src.class() == super::RegClass::Int
        && dst != ZERO
        && src != ZERO
        && dst != src
    {
        inst.opcode = MachineOpcode::Rv(RvOpcode::CMv);
    }
}

fn compress_addi(inst: &mut MachineInst) {
    let (Some(dst), Some(src), Some(imm)) = (
        phys_reg(inst.operands.first()),
        phys_reg(inst.operands.get(1)),
        imm(inst.operands.get(2)),
    ) else {
        return;
    };
    if dst == src && dst != ZERO && c_imm6(imm) && imm != 0 {
        inst.opcode = MachineOpcode::Rv(RvOpcode::CAddi);
        inst.operands = vec![reg(dst), MachineOperand::imm(imm)];
    } else if src == ZERO && dst != ZERO && c_imm6(imm) {
        inst.opcode = MachineOpcode::Rv(RvOpcode::CLi);
        inst.operands = vec![reg(dst), MachineOperand::imm(imm)];
    }
}

fn compress_addiw(inst: &mut MachineInst) {
    let (Some(dst), Some(src), Some(imm)) = (
        phys_reg(inst.operands.first()),
        phys_reg(inst.operands.get(1)),
        imm(inst.operands.get(2)),
    ) else {
        return;
    };
    if dst == src && dst != ZERO && c_imm6(imm) {
        inst.opcode = MachineOpcode::Rv(RvOpcode::CAddiw);
        inst.operands = vec![reg(dst), MachineOperand::imm(imm)];
    }
}

fn compress_lw(inst: &mut MachineInst) {
    let (Some(dst), Some(base), Some(offset)) = (
        phys_reg(inst.operands.first()),
        phys_reg(inst.operands.get(1)),
        imm(inst.operands.get(2)),
    ) else {
        return;
    };
    if compact(dst) && compact(base) && offset >= 0 && offset % 4 == 0 && offset <= 124 {
        inst.opcode = MachineOpcode::Rv(RvOpcode::CLw);
    } else if base == SP && dst != ZERO && offset >= 0 && offset % 4 == 0 && offset <= 252 {
        inst.opcode = MachineOpcode::Rv(RvOpcode::CLwsp);
    }
}

fn compress_ld(inst: &mut MachineInst) {
    let (Some(dst), Some(base), Some(offset)) = (
        phys_reg(inst.operands.first()),
        phys_reg(inst.operands.get(1)),
        imm(inst.operands.get(2)),
    ) else {
        return;
    };
    if compact(dst) && compact(base) && offset >= 0 && offset % 8 == 0 && offset <= 248 {
        inst.opcode = MachineOpcode::Rv(RvOpcode::CLd);
    } else if base == SP && dst != ZERO && offset >= 0 && offset % 8 == 0 && offset <= 504 {
        inst.opcode = MachineOpcode::Rv(RvOpcode::CLdsp);
    }
}

fn compress_sw(inst: &mut MachineInst) {
    let (Some(src), Some(base), Some(offset)) = (
        phys_reg(inst.operands.first()),
        phys_reg(inst.operands.get(1)),
        imm(inst.operands.get(2)),
    ) else {
        return;
    };
    if compact(src) && compact(base) && offset >= 0 && offset % 4 == 0 && offset <= 124 {
        inst.opcode = MachineOpcode::Rv(RvOpcode::CSw);
    } else if base == SP && offset >= 0 && offset % 4 == 0 && offset <= 252 {
        inst.opcode = MachineOpcode::Rv(RvOpcode::CSwsp);
    }
}

fn compress_sd(inst: &mut MachineInst) {
    let (Some(src), Some(base), Some(offset)) = (
        phys_reg(inst.operands.first()),
        phys_reg(inst.operands.get(1)),
        imm(inst.operands.get(2)),
    ) else {
        return;
    };
    if compact(src) && compact(base) && offset >= 0 && offset % 8 == 0 && offset <= 248 {
        inst.opcode = MachineOpcode::Rv(RvOpcode::CSd);
    } else if base == SP && offset >= 0 && offset % 8 == 0 && offset <= 504 {
        inst.opcode = MachineOpcode::Rv(RvOpcode::CSdsp);
    }
}

fn compress_jal(inst: &mut MachineInst) {
    let Some(dst) = phys_reg(inst.operands.first()) else {
        return;
    };
    if dst == ZERO {
        inst.opcode = MachineOpcode::Rv(RvOpcode::CJ);
        if let Some(target) = inst.operands.get(1).cloned() {
            inst.operands = vec![target];
        }
    }
}

fn compress_beq(inst: &mut MachineInst) {
    compress_zero_branch(inst, RvOpcode::CBeqz);
}

fn compress_bne(inst: &mut MachineInst) {
    compress_zero_branch(inst, RvOpcode::CBnez);
}

fn compress_zero_branch(inst: &mut MachineInst, compressed: RvOpcode) {
    let (Some(lhs), Some(rhs)) = (
        phys_reg(inst.operands.first()),
        phys_reg(inst.operands.get(1)),
    ) else {
        return;
    };
    let Some(target) = inst.operands.get(2).cloned() else {
        return;
    };
    if rhs == ZERO && compact(lhs) {
        inst.opcode = MachineOpcode::Rv(compressed);
        inst.operands = vec![reg(lhs), target];
    } else if lhs == ZERO && compact(rhs) {
        inst.opcode = MachineOpcode::Rv(compressed);
        inst.operands = vec![reg(rhs), target];
    }
}

fn phys_reg(operand: Option<&MachineOperand>) -> Option<PhysReg> {
    match operand {
        Some(MachineOperand::Reg(MachineReg::Phys(reg))) => Some(*reg),
        _ => None,
    }
}

fn imm(operand: Option<&MachineOperand>) -> Option<i64> {
    match operand {
        Some(MachineOperand::Imm(value)) => Some(*value),
        _ => None,
    }
}

fn reg(reg_value: PhysReg) -> MachineOperand {
    MachineOperand::reg(MachineReg::phys(reg_value))
}

fn compact(reg: PhysReg) -> bool {
    matches!(reg, S0 | S1 | A0 | A1 | A2 | A3 | A4 | A5)
}

fn c_imm6(value: i64) -> bool {
    (-32..=31).contains(&value)
}

#[cfg(test)]
mod tests {
    use super::super::target::{A0, A1, A2, A6, S1, SP, ZERO};
    use super::super::{
        MachineBlockId, MachineInst, MachineOpcode, MachineOperand, MachineReg, PseudoOpcode,
        RvOpcode,
    };
    use super::*;

    #[test]
    fn pseudo_copy_to_same_register_is_not_compressed() {
        let mut inst = MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::Copy),
            vec![
                MachineOperand::reg(MachineReg::phys(A0)),
                MachineOperand::reg(MachineReg::phys(A0)),
            ],
        );

        compress_machine_inst(&mut inst);

        assert_eq!(inst.opcode, MachineOpcode::Pseudo(PseudoOpcode::Copy));
    }

    #[test]
    fn pseudo_copy_between_gprs_becomes_c_mv() {
        let mut inst = MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::Copy),
            vec![
                MachineOperand::reg(MachineReg::phys(A0)),
                MachineOperand::reg(MachineReg::phys(A1)),
            ],
        );

        compress_machine_inst(&mut inst);

        assert_eq!(inst.opcode, MachineOpcode::Rv(RvOpcode::CMv));
    }

    #[test]
    fn addi_self_with_small_nonzero_imm_becomes_c_addi() {
        let mut inst = MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Addi),
            vec![
                MachineOperand::reg(MachineReg::phys(A0)),
                MachineOperand::reg(MachineReg::phys(A0)),
                MachineOperand::imm(4),
            ],
        );

        compress_machine_inst(&mut inst);

        assert_eq!(inst.opcode, MachineOpcode::Rv(RvOpcode::CAddi));
        assert_eq!(
            inst.operands,
            vec![
                MachineOperand::reg(MachineReg::phys(A0)),
                MachineOperand::imm(4),
            ]
        );
    }

    #[test]
    fn addi_from_zero_with_small_imm_becomes_c_li() {
        let mut inst = MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Addi),
            vec![
                MachineOperand::reg(MachineReg::phys(A6)),
                MachineOperand::reg(MachineReg::phys(ZERO)),
                MachineOperand::imm(31),
            ],
        );

        compress_machine_inst(&mut inst);

        assert_eq!(inst.opcode, MachineOpcode::Rv(RvOpcode::CLi));
        assert_eq!(
            inst.operands,
            vec![
                MachineOperand::reg(MachineReg::phys(A6)),
                MachineOperand::imm(31),
            ]
        );
    }

    #[test]
    fn compact_lw_and_sp_lw_use_different_compressed_forms() {
        let mut compact = MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Lw),
            vec![
                MachineOperand::reg(MachineReg::phys(A0)),
                MachineOperand::reg(MachineReg::phys(S1)),
                MachineOperand::imm(16),
            ],
        );
        let mut stack = MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Lw),
            vec![
                MachineOperand::reg(MachineReg::phys(A6)),
                MachineOperand::reg(MachineReg::phys(SP)),
                MachineOperand::imm(252),
            ],
        );

        compress_machine_inst(&mut compact);
        compress_machine_inst(&mut stack);

        assert_eq!(compact.opcode, MachineOpcode::Rv(RvOpcode::CLw));
        assert_eq!(stack.opcode, MachineOpcode::Rv(RvOpcode::CLwsp));
    }

    #[test]
    fn zero_branch_with_compact_register_becomes_compressed_branch() {
        let target = MachineBlockId::from_raw(1);
        let mut inst = MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Bne),
            vec![
                MachineOperand::reg(MachineReg::phys(A2)),
                MachineOperand::reg(MachineReg::phys(ZERO)),
                MachineOperand::block(target),
            ],
        );

        compress_machine_inst(&mut inst);

        assert_eq!(inst.opcode, MachineOpcode::Rv(RvOpcode::CBnez));
        assert_eq!(
            inst.operands,
            vec![
                MachineOperand::reg(MachineReg::phys(A2)),
                MachineOperand::block(target),
            ]
        );
    }

    #[test]
    fn jal_zero_becomes_c_j() {
        let target = MachineBlockId::from_raw(1);
        let mut inst = MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Jal),
            vec![
                MachineOperand::reg(MachineReg::phys(ZERO)),
                MachineOperand::block(target),
            ],
        );

        compress_machine_inst(&mut inst);

        assert_eq!(inst.opcode, MachineOpcode::Rv(RvOpcode::CJ));
        assert_eq!(inst.operands, vec![MachineOperand::block(target)]);
    }

    #[test]
    fn non_compact_base_does_not_use_register_compressed_load() {
        let mut inst = MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Lw),
            vec![
                MachineOperand::reg(MachineReg::phys(A0)),
                MachineOperand::reg(MachineReg::phys(A6)),
                MachineOperand::imm(16),
            ],
        );

        compress_machine_inst(&mut inst);

        assert_eq!(inst.opcode, MachineOpcode::Rv(RvOpcode::Lw));
    }
}
