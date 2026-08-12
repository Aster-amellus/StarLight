use crate::error::CompileError;

use super::opcode::{OperandProfile, RegConstraint};
use super::target::{T4, T5};
use super::{MachineFunction, MachineOpcode, MachineOperand, PseudoOpcode, RegClass};

pub fn verify_machine_function(function: &MachineFunction) -> Result<(), CompileError> {
    MachineVerifier { function }.verify()
}

struct MachineVerifier<'a> {
    function: &'a MachineFunction,
}

impl MachineVerifier<'_> {
    fn verify(&self) -> Result<(), CompileError> {
        if self.function.blocks.get(self.function.entry).is_none() {
            return Err(self.error("entry block is missing"));
        }
        for (block_id, block) in self.function.blocks.iter() {
            for (inst_index, inst) in block.insts.iter().enumerate() {
                self.verify_inst(block_id.raw(), inst_index, inst)?;
            }
        }
        Ok(())
    }

    fn verify_inst(
        &self,
        block_raw: u32,
        inst_index: usize,
        inst: &super::MachineInst,
    ) -> Result<(), CompileError> {
        match inst.opcode {
            MachineOpcode::Rv(opcode) => self.verify_profile(
                block_raw,
                inst_index,
                opcode.profile(),
                &inst.operands,
                opcode.mnemonic(),
            ),
            MachineOpcode::Pseudo(opcode) => {
                self.verify_pseudo(block_raw, inst_index, opcode, inst)
            }
        }
    }

    fn verify_pseudo(
        &self,
        block_raw: u32,
        inst_index: usize,
        opcode: PseudoOpcode,
        inst: &super::MachineInst,
    ) -> Result<(), CompileError> {
        let operands = inst.operands.as_slice();
        match opcode {
            PseudoOpcode::Copy => {
                self.expect_len(block_raw, inst_index, opcode.mnemonic(), operands, 2)?;
                let dst =
                    self.reg_operand(block_raw, inst_index, opcode.mnemonic(), operands, 0)?;
                let src =
                    self.reg_operand(block_raw, inst_index, opcode.mnemonic(), operands, 1)?;
                if dst != src {
                    return Err(self.error_at(
                        block_raw,
                        inst_index,
                        "copy source and destination must have the same register class",
                    ));
                }
                Ok(())
            }
            PseudoOpcode::LoadImm => {
                self.expect_len(block_raw, inst_index, opcode.mnemonic(), operands, 2)?;
                self.expect_reg_class(
                    block_raw,
                    inst_index,
                    opcode.mnemonic(),
                    operands,
                    0,
                    RegConstraint::Int,
                )?;
                self.expect_imm(block_raw, inst_index, opcode.mnemonic(), operands, 1)?;
                Ok(())
            }
            PseudoOpcode::LoadAddress => {
                self.expect_len(block_raw, inst_index, opcode.mnemonic(), operands, 2)?;
                self.expect_reg_class(
                    block_raw,
                    inst_index,
                    opcode.mnemonic(),
                    operands,
                    0,
                    RegConstraint::Int,
                )?;
                match operands.get(1) {
                    Some(MachineOperand::Symbol(_) | MachineOperand::Label(_)) => Ok(()),
                    _ => Err(self.error_at(
                        block_raw,
                        inst_index,
                        "load-address pseudo expects symbol or local label operand",
                    )),
                }
            }
            PseudoOpcode::FrameAddress => {
                self.expect_len(block_raw, inst_index, opcode.mnemonic(), operands, 2)?;
                self.expect_reg_class(
                    block_raw,
                    inst_index,
                    opcode.mnemonic(),
                    operands,
                    0,
                    RegConstraint::Int,
                )?;
                match operands.get(1) {
                    Some(MachineOperand::FrameIndex(_)) => Ok(()),
                    _ => Err(self.error_at(
                        block_raw,
                        inst_index,
                        "frame-address pseudo expects frame index operand",
                    )),
                }
            }
            PseudoOpcode::SpillLoad => {
                self.expect_len(block_raw, inst_index, opcode.mnemonic(), operands, 2)?;
                self.expect_reg(block_raw, inst_index, opcode.mnemonic(), operands, 0)?;
                self.expect_frame_index(block_raw, inst_index, opcode.mnemonic(), operands, 1)
            }
            PseudoOpcode::SpillStore => {
                self.expect_len(block_raw, inst_index, opcode.mnemonic(), operands, 2)?;
                self.expect_reg(block_raw, inst_index, opcode.mnemonic(), operands, 0)?;
                self.expect_frame_index(block_raw, inst_index, opcode.mnemonic(), operands, 1)
            }
            PseudoOpcode::Call => {
                if operands.len() != 1 {
                    return Err(self.error_at(
                        block_raw,
                        inst_index,
                        "call pseudo expects one symbol operand",
                    ));
                }
                match operands.first() {
                    Some(MachineOperand::Symbol(_)) => Ok(()),
                    _ => Err(self.error_at(
                        block_raw,
                        inst_index,
                        "call pseudo expects symbol operand",
                    )),
                }
            }
            PseudoOpcode::Return => {
                if operands.is_empty() {
                    Ok(())
                } else {
                    Err(self.error_at(
                        block_raw,
                        inst_index,
                        "return pseudo does not carry explicit operands",
                    ))
                }
            }
            PseudoOpcode::ParallelCopy => {
                if operands.len() % 2 != 0 {
                    return Err(self.error_at(
                        block_raw,
                        inst_index,
                        "parallel copy expects destination/source pairs",
                    ));
                }
                for pair in operands.chunks(2) {
                    let [dst, src] = pair else {
                        continue;
                    };
                    let dst =
                        self.reg_class_from_operand(block_raw, inst_index, "parallelcopy", dst)?;
                    let src =
                        self.reg_class_from_operand(block_raw, inst_index, "parallelcopy", src)?;
                    if dst != src {
                        return Err(self.error_at(
                            block_raw,
                            inst_index,
                            "parallel copy pair has mismatched register classes",
                        ));
                    }
                }
                Ok(())
            }
            PseudoOpcode::JumpTable => {
                if !inst.implicit_uses.is_empty() {
                    return Err(self.error_at(
                        block_raw,
                        inst_index,
                        "jump table pseudo expects no implicit uses",
                    ));
                }
                if inst.implicit_defs.as_slice() != [T4, T5] {
                    return Err(self.error_at(
                        block_raw,
                        inst_index,
                        format!(
                            "jump table pseudo expects implicit definitions [t4, t5], got {:?}",
                            inst.implicit_defs
                        ),
                    ));
                }
                if operands.len() < 6 {
                    return Err(self.error_at(
                        block_raw,
                        inst_index,
                        "jump table pseudo expects discr, min, span, default, label, and slots",
                    ));
                }
                self.expect_reg_class(
                    block_raw,
                    inst_index,
                    opcode.mnemonic(),
                    operands,
                    0,
                    RegConstraint::Int,
                )?;
                self.expect_imm(block_raw, inst_index, opcode.mnemonic(), operands, 1)?;
                self.expect_imm(block_raw, inst_index, opcode.mnemonic(), operands, 2)?;
                self.expect_block(block_raw, inst_index, opcode.mnemonic(), operands, 3)?;
                match operands.get(4) {
                    Some(MachineOperand::Label(_)) => {}
                    _ => {
                        return Err(self.error_at(
                            block_raw,
                            inst_index,
                            "jump table pseudo expects a label operand",
                        ));
                    }
                }
                for index in 5..operands.len() {
                    self.expect_block(block_raw, inst_index, opcode.mnemonic(), operands, index)?;
                }
                Ok(())
            }
        }
    }

    fn verify_profile(
        &self,
        block_raw: u32,
        inst_index: usize,
        profile: OperandProfile,
        operands: &[MachineOperand],
        mnemonic: &'static str,
    ) -> Result<(), CompileError> {
        match profile {
            OperandProfile::None | OperandProfile::Fence => {
                self.expect_len(block_raw, inst_index, mnemonic, operands, 0)
            }
            OperandProfile::R { rd, rs1, rs2 } => {
                self.expect_len(block_raw, inst_index, mnemonic, operands, 3)?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 0, rd)?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 1, rs1)?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 2, rs2)
            }
            OperandProfile::R4 { rd, rs1, rs2, rs3 } => {
                self.expect_len(block_raw, inst_index, mnemonic, operands, 4)?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 0, rd)?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 1, rs1)?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 2, rs2)?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 3, rs3)
            }
            OperandProfile::I { rd, rs1, imm } => {
                self.expect_len(block_raw, inst_index, mnemonic, operands, 3)?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 0, rd)?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 1, rs1)?;
                self.expect_imm_constraint(block_raw, inst_index, mnemonic, operands, 2, imm)
            }
            OperandProfile::Unary { rd, rs1 } => {
                self.expect_len(block_raw, inst_index, mnemonic, operands, 2)?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 0, rd)?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 1, rs1)
            }
            OperandProfile::Load { rd, base, offset } => {
                self.expect_len(block_raw, inst_index, mnemonic, operands, 3)?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 0, rd)?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 1, base)?;
                if matches!(operands.get(2), Some(MachineOperand::FrameIndex(_))) {
                    Ok(())
                } else {
                    let _ = offset;
                    self.expect_imm(block_raw, inst_index, mnemonic, operands, 2)
                }
            }
            OperandProfile::Store { src, base, offset } => {
                self.expect_len(block_raw, inst_index, mnemonic, operands, 3)?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 0, src)?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 1, base)?;
                if matches!(operands.get(2), Some(MachineOperand::FrameIndex(_))) {
                    Ok(())
                } else {
                    let _ = offset;
                    self.expect_imm(block_raw, inst_index, mnemonic, operands, 2)
                }
            }
            OperandProfile::Branch { rs1, rs2 } => {
                self.expect_len(block_raw, inst_index, mnemonic, operands, 3)?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 0, rs1)?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 1, rs2)?;
                self.expect_block(block_raw, inst_index, mnemonic, operands, 2)
            }
            OperandProfile::U { rd, imm } => {
                self.expect_len(block_raw, inst_index, mnemonic, operands, 2)?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 0, rd)?;
                self.expect_imm_constraint(block_raw, inst_index, mnemonic, operands, 1, imm)
            }
            OperandProfile::J { rd } => {
                self.expect_len(block_raw, inst_index, mnemonic, operands, 2)?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 0, rd)?;
                self.expect_block(block_raw, inst_index, mnemonic, operands, 1)
            }
            OperandProfile::Jalr { rd, base, offset } => {
                self.expect_len(block_raw, inst_index, mnemonic, operands, 3)?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 0, rd)?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 1, base)?;
                self.expect_imm_constraint(block_raw, inst_index, mnemonic, operands, 2, offset)
            }
            OperandProfile::Csr { rd, rs1 } => {
                self.expect_len(block_raw, inst_index, mnemonic, operands, 3)?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 0, rd)?;
                self.expect_imm_constraint(
                    block_raw,
                    inst_index,
                    mnemonic,
                    operands,
                    1,
                    super::opcode::ImmConstraint::Csr,
                )?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 2, rs1)
            }
            OperandProfile::CsrImm { rd, imm } => {
                self.expect_len(block_raw, inst_index, mnemonic, operands, 3)?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 0, rd)?;
                self.expect_imm_constraint(
                    block_raw,
                    inst_index,
                    mnemonic,
                    operands,
                    1,
                    super::opcode::ImmConstraint::Csr,
                )?;
                self.expect_imm_constraint(block_raw, inst_index, mnemonic, operands, 2, imm)
            }
            OperandProfile::AtomicLoad { rd, base } => {
                self.expect_len(block_raw, inst_index, mnemonic, operands, 2)?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 0, rd)?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 1, base)
            }
            OperandProfile::AtomicStore { rd, src, base } => {
                self.expect_len(block_raw, inst_index, mnemonic, operands, 3)?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 0, rd)?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 1, src)?;
                self.expect_reg_class(block_raw, inst_index, mnemonic, operands, 2, base)
            }
        }
    }

    fn expect_len(
        &self,
        block_raw: u32,
        inst_index: usize,
        mnemonic: &str,
        operands: &[MachineOperand],
        expected: usize,
    ) -> Result<(), CompileError> {
        if operands.len() == expected {
            Ok(())
        } else {
            Err(self.error_at(
                block_raw,
                inst_index,
                format!(
                    "{mnemonic} expects {expected} operands, got {}",
                    operands.len()
                ),
            ))
        }
    }

    fn expect_reg_class(
        &self,
        block_raw: u32,
        inst_index: usize,
        mnemonic: &str,
        operands: &[MachineOperand],
        index: usize,
        class: RegConstraint,
    ) -> Result<(), CompileError> {
        let reg = self.reg_operand(block_raw, inst_index, mnemonic, operands, index)?;
        if class.matches(reg) {
            Ok(())
        } else {
            Err(self.error_at(
                block_raw,
                inst_index,
                format!("{mnemonic} operand {index} has wrong register class"),
            ))
        }
    }

    fn expect_reg(
        &self,
        block_raw: u32,
        inst_index: usize,
        mnemonic: &str,
        operands: &[MachineOperand],
        index: usize,
    ) -> Result<(), CompileError> {
        self.reg_operand(block_raw, inst_index, mnemonic, operands, index)
            .map(|_| ())
    }

    fn reg_operand(
        &self,
        block_raw: u32,
        inst_index: usize,
        mnemonic: &str,
        operands: &[MachineOperand],
        index: usize,
    ) -> Result<RegClass, CompileError> {
        let Some(operand) = operands.get(index) else {
            return Err(self.error_at(
                block_raw,
                inst_index,
                format!("{mnemonic} missing register operand {index}"),
            ));
        };
        match operand {
            MachineOperand::Reg(super::MachineReg::Phys(reg)) => Ok(reg.class()),
            MachineOperand::Reg(super::MachineReg::Virt(vreg)) => {
                let Some(decl) = self.function.vregs.get(*vreg) else {
                    return Err(self.error_at(
                        block_raw,
                        inst_index,
                        format!("{mnemonic} references missing vreg {}", vreg.raw()),
                    ));
                };
                Ok(decl.class)
            }
            _ => Err(self.error_at(
                block_raw,
                inst_index,
                format!("{mnemonic} expects register operand"),
            )),
        }
    }

    fn reg_class_from_operand(
        &self,
        block_raw: u32,
        inst_index: usize,
        mnemonic: &str,
        operand: &MachineOperand,
    ) -> Result<RegClass, CompileError> {
        match operand {
            MachineOperand::Reg(super::MachineReg::Phys(reg)) => Ok(reg.class()),
            MachineOperand::Reg(super::MachineReg::Virt(vreg)) => {
                let Some(decl) = self.function.vregs.get(*vreg) else {
                    return Err(self.error_at(
                        block_raw,
                        inst_index,
                        format!("{mnemonic} references missing vreg {}", vreg.raw()),
                    ));
                };
                Ok(decl.class)
            }
            _ => Err(self.error_at(
                block_raw,
                inst_index,
                format!("{mnemonic} expects register operand"),
            )),
        }
    }

    fn expect_imm_constraint(
        &self,
        block_raw: u32,
        inst_index: usize,
        mnemonic: &str,
        operands: &[MachineOperand],
        index: usize,
        constraint: super::opcode::ImmConstraint,
    ) -> Result<(), CompileError> {
        let Some(MachineOperand::Imm(value)) = operands.get(index) else {
            return Err(self.error_at(
                block_raw,
                inst_index,
                format!("{mnemonic} expects immediate operand {index}"),
            ));
        };
        if constraint.contains(*value) {
            Ok(())
        } else {
            Err(self.error_at(
                block_raw,
                inst_index,
                format!("{mnemonic} immediate {value} does not satisfy {constraint:?}"),
            ))
        }
    }

    fn expect_imm(
        &self,
        block_raw: u32,
        inst_index: usize,
        mnemonic: &str,
        operands: &[MachineOperand],
        index: usize,
    ) -> Result<(), CompileError> {
        if matches!(operands.get(index), Some(MachineOperand::Imm(_))) {
            Ok(())
        } else {
            Err(self.error_at(
                block_raw,
                inst_index,
                format!("{mnemonic} expects immediate operand {index}"),
            ))
        }
    }

    fn expect_block(
        &self,
        block_raw: u32,
        inst_index: usize,
        mnemonic: &str,
        operands: &[MachineOperand],
        index: usize,
    ) -> Result<(), CompileError> {
        let Some(MachineOperand::Block(block)) = operands.get(index) else {
            return Err(self.error_at(
                block_raw,
                inst_index,
                format!("{mnemonic} expects block operand {index}"),
            ));
        };
        if self.function.blocks.get(*block).is_some() {
            Ok(())
        } else {
            Err(self.error_at(
                block_raw,
                inst_index,
                format!("{mnemonic} references missing block {}", block.raw()),
            ))
        }
    }

    fn expect_frame_index(
        &self,
        block_raw: u32,
        inst_index: usize,
        mnemonic: &str,
        operands: &[MachineOperand],
        index: usize,
    ) -> Result<(), CompileError> {
        let Some(MachineOperand::FrameIndex(frame)) = operands.get(index) else {
            return Err(self.error_at(
                block_raw,
                inst_index,
                format!("{mnemonic} expects frame index operand {index}"),
            ));
        };
        if self.function.frame_objects.get(*frame).is_some() {
            Ok(())
        } else {
            Err(self.error_at(
                block_raw,
                inst_index,
                format!("{mnemonic} references missing frame object {}", frame.raw()),
            ))
        }
    }

    fn error(&self, message: impl Into<String>) -> CompileError {
        CompileError::new(format!(
            "machine verifier error in {}: {}",
            self.function.name,
            message.into()
        ))
    }

    fn error_at(
        &self,
        block_raw: u32,
        inst_index: usize,
        message: impl Into<String>,
    ) -> CompileError {
        self.error(format!("bb{block_raw}:{inst_index}: {}", message.into()))
    }
}
