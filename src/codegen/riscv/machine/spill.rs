use std::collections::{BTreeMap, BTreeSet};

use super::{
    MachineFrameObjectId, MachineFunction, MachineInst, MachineOperand, MachineReg, MachineVRegId,
    PseudoOpcode,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MachineSpillRewriteResult {
    pub frame_slots: BTreeMap<u32, MachineFrameObjectId>,
    pub new_vregs: Vec<MachineVRegId>,
    pub loads_inserted: usize,
    pub stores_inserted: usize,
}

pub fn rewrite_machine_spills(
    function: &mut MachineFunction,
    spilled: &[MachineVRegId],
) -> MachineSpillRewriteResult {
    let spilled_set = spilled
        .iter()
        .map(|vreg| vreg.raw())
        .collect::<BTreeSet<_>>();
    let mut frame_slots = BTreeMap::new();
    for raw in &spilled_set {
        let Some(decl) = function.vregs.get(MachineVRegId::from_raw(*raw)) else {
            continue;
        };
        let slot = function.add_frame_object(
            spill_bytes(decl.ty),
            spill_align(decl.ty),
            Some(format!("spill_v{raw}")),
        );
        frame_slots.insert(*raw, slot);
    }

    let mut rewriter = SpillRewriter {
        spilled: spilled_set,
        frame_slots: frame_slots.clone(),
        new_vregs: Vec::new(),
        loads_inserted: 0,
        stores_inserted: 0,
    };
    let block_ids = function.blocks.ids().collect::<Vec<_>>();
    for block_id in block_ids {
        let Some(block) = function.blocks.get(block_id) else {
            continue;
        };
        let old_insts = block.insts.clone();
        let mut new_insts = Vec::new();
        for inst in old_insts {
            rewriter.rewrite_inst(function, inst, &mut new_insts);
        }
        if let Some(block) = function.blocks.get_mut(block_id) {
            block.insts = new_insts;
        }
    }

    MachineSpillRewriteResult {
        frame_slots,
        new_vregs: rewriter.new_vregs,
        loads_inserted: rewriter.loads_inserted,
        stores_inserted: rewriter.stores_inserted,
    }
}

struct SpillRewriter {
    spilled: BTreeSet<u32>,
    frame_slots: BTreeMap<u32, MachineFrameObjectId>,
    new_vregs: Vec<MachineVRegId>,
    loads_inserted: usize,
    stores_inserted: usize,
}

impl SpillRewriter {
    fn rewrite_inst(
        &mut self,
        function: &mut MachineFunction,
        inst: MachineInst,
        out: &mut Vec<MachineInst>,
    ) {
        if matches!(
            inst.opcode,
            super::MachineOpcode::Pseudo(PseudoOpcode::SpillLoad | PseudoOpcode::SpillStore)
        ) {
            out.push(inst);
            return;
        }

        let mut operands = inst.operands.clone();
        let mut stores = Vec::new();
        for (index, role) in operand_roles(&inst).into_iter().enumerate() {
            let Some(MachineOperand::Reg(MachineReg::Virt(vreg))) = operands.get(index) else {
                continue;
            };
            let vreg = *vreg;
            if !self.spilled.contains(&vreg.raw()) {
                continue;
            }
            let Some(slot) = self.frame_slots.get(&vreg.raw()).copied() else {
                continue;
            };
            match role {
                OperandRole::Use => {
                    let reload = self.clone_vreg(function, vreg, "reload");
                    out.push(MachineInst::new(
                        super::MachineOpcode::Pseudo(PseudoOpcode::SpillLoad),
                        vec![
                            MachineOperand::reg(MachineReg::virt(reload)),
                            MachineOperand::FrameIndex(slot),
                        ],
                    ));
                    self.loads_inserted += 1;
                    operands[index] = MachineOperand::reg(MachineReg::virt(reload));
                }
                OperandRole::Def => {
                    let def = self.clone_vreg(function, vreg, "spill_def");
                    operands[index] = MachineOperand::reg(MachineReg::virt(def));
                    stores.push((def, slot));
                }
            }
        }

        let rewritten = MachineInst { operands, ..inst };
        out.push(rewritten);
        for (vreg, slot) in stores {
            out.push(MachineInst::new(
                super::MachineOpcode::Pseudo(PseudoOpcode::SpillStore),
                vec![
                    MachineOperand::reg(MachineReg::virt(vreg)),
                    MachineOperand::FrameIndex(slot),
                ],
            ));
            self.stores_inserted += 1;
        }
    }

    fn clone_vreg(
        &mut self,
        function: &mut MachineFunction,
        source: MachineVRegId,
        prefix: &str,
    ) -> MachineVRegId {
        let Some(decl) = function.vregs.get(source).cloned() else {
            return source;
        };
        let name = decl
            .name
            .as_deref()
            .map(|name| format!("{prefix}_{name}"))
            .unwrap_or_else(|| format!("{prefix}_v{}", source.raw()));
        let new_vreg = function.add_vreg(decl.class, decl.ty, Some(name));
        self.new_vregs.push(new_vreg);
        new_vreg
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OperandRole {
    Use,
    Def,
}

fn operand_roles(inst: &MachineInst) -> Vec<OperandRole> {
    match inst.opcode {
        super::MachineOpcode::Rv(opcode) => rv_operand_roles(opcode.profile()),
        super::MachineOpcode::Pseudo(opcode) => pseudo_operand_roles(opcode, inst.operands.len()),
    }
}

fn rv_operand_roles(profile: super::OperandProfile) -> Vec<OperandRole> {
    use super::OperandProfile;
    match profile {
        OperandProfile::R { .. } => vec![OperandRole::Def, OperandRole::Use, OperandRole::Use],
        OperandProfile::R4 { .. } => vec![
            OperandRole::Def,
            OperandRole::Use,
            OperandRole::Use,
            OperandRole::Use,
        ],
        OperandProfile::I { .. }
        | OperandProfile::Unary { .. }
        | OperandProfile::Load { .. }
        | OperandProfile::Jalr { .. } => vec![OperandRole::Def, OperandRole::Use],
        OperandProfile::Store { .. } | OperandProfile::Branch { .. } => {
            vec![OperandRole::Use, OperandRole::Use]
        }
        OperandProfile::U { .. } | OperandProfile::J { .. } => vec![OperandRole::Def],
        OperandProfile::Csr { .. } => vec![OperandRole::Def, OperandRole::Use, OperandRole::Use],
        OperandProfile::CsrImm { .. } => vec![OperandRole::Def],
        OperandProfile::AtomicLoad { .. } => vec![OperandRole::Def, OperandRole::Use],
        OperandProfile::AtomicStore { .. } => {
            vec![OperandRole::Def, OperandRole::Use, OperandRole::Use]
        }
        OperandProfile::None | OperandProfile::Fence | OperandProfile::Compressed(_) => Vec::new(),
    }
}

fn pseudo_operand_roles(opcode: PseudoOpcode, operand_count: usize) -> Vec<OperandRole> {
    match opcode {
        PseudoOpcode::Copy => vec![OperandRole::Def, OperandRole::Use],
        PseudoOpcode::LoadImm | PseudoOpcode::LoadAddress | PseudoOpcode::FrameAddress => {
            vec![OperandRole::Def]
        }
        PseudoOpcode::SpillLoad => vec![OperandRole::Def],
        PseudoOpcode::SpillStore => vec![OperandRole::Use],
        PseudoOpcode::Call | PseudoOpcode::Return => Vec::new(),
        PseudoOpcode::ParallelCopy => (0..operand_count)
            .map(|index| {
                if index % 2 == 0 {
                    OperandRole::Def
                } else {
                    OperandRole::Use
                }
            })
            .collect(),
    }
}

fn spill_bytes(ty: Option<crate::mir::MirType>) -> i64 {
    match ty {
        Some(crate::mir::MirType::F32) | Some(crate::mir::MirType::I32) => 4,
        Some(crate::mir::MirType::Pointer { .. }) => 8,
        Some(crate::mir::MirType::Void) | None => 8,
    }
}

fn spill_align(ty: Option<crate::mir::MirType>) -> i64 {
    spill_bytes(ty).min(8)
}

#[cfg(test)]
mod tests {
    use crate::hir::symbol::SymbolId;

    use super::super::{
        MachineFunction, MachineInst, MachineOpcode, MachineOperand, MachineReg, PseudoOpcode,
        RegClass, RvOpcode, verify_machine_function,
    };
    use super::*;

    #[test]
    fn rewrites_spilled_use_and_def_through_frame_slot() {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "spill");
        let entry = function.entry;
        let value = function.add_vreg(RegClass::Int, None, Some("value".to_string()));
        let rhs = function.add_vreg(RegClass::Int, None, Some("rhs".to_string()));
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Addw),
                vec![
                    MachineOperand::reg(MachineReg::virt(value)),
                    MachineOperand::reg(MachineReg::virt(value)),
                    MachineOperand::reg(MachineReg::virt(rhs)),
                ],
            ),
        );

        let result = rewrite_machine_spills(&mut function, &[value]);
        let block = function.blocks.get(entry).expect("entry");

        assert_eq!(result.frame_slots.len(), 1);
        assert_eq!(result.loads_inserted, 1);
        assert_eq!(result.stores_inserted, 1);
        assert_eq!(block.insts.len(), 3);
        assert!(matches!(
            block.insts[0].opcode,
            MachineOpcode::Pseudo(PseudoOpcode::SpillLoad)
        ));
        assert!(matches!(
            block.insts[1].opcode,
            MachineOpcode::Rv(RvOpcode::Addw)
        ));
        assert!(matches!(
            block.insts[2].opcode,
            MachineOpcode::Pseudo(PseudoOpcode::SpillStore)
        ));
        assert!(verify_machine_function(&function).is_ok());
    }

    #[test]
    fn does_not_rewrite_existing_spill_pseudos() {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "existing_spill");
        let entry = function.entry;
        let value = function.add_vreg(RegClass::Int, None, Some("value".to_string()));
        let slot = function.add_frame_object(4, 4, Some("slot".to_string()));
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::SpillLoad),
                vec![
                    MachineOperand::reg(MachineReg::virt(value)),
                    MachineOperand::FrameIndex(slot),
                ],
            ),
        );

        let result = rewrite_machine_spills(&mut function, &[value]);
        let block = function.blocks.get(entry).expect("entry");

        assert_eq!(block.insts.len(), 1);
        assert_eq!(result.loads_inserted, 0);
        assert_eq!(result.stores_inserted, 0);
    }
}
