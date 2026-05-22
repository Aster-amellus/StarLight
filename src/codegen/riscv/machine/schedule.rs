use super::{
    MachineFunction, MachineInst, MachineOpcode, MachineOperand, MachineReg, OperandProfile,
    PseudoOpcode,
};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MachineScheduleStats {
    pub loads_hoisted: usize,
}

pub fn schedule_machine_function(function: &mut MachineFunction) -> MachineScheduleStats {
    let mut stats = MachineScheduleStats::default();
    for (_, block) in function.blocks.iter_mut() {
        let mut index = 0usize;
        while index < block.insts.len() {
            if !is_schedulable_load(&block.insts[index]) {
                index += 1;
                continue;
            }
            let mut current = index;
            while current > 0
                && can_swap_load_before(&block.insts[current], &block.insts[current - 1])
            {
                block.insts.swap(current - 1, current);
                stats.loads_hoisted += 1;
                current -= 1;
            }
            index += 1;
        }
    }
    stats
}

fn is_schedulable_load(inst: &MachineInst) -> bool {
    inst.may_load() && !inst.may_store() && !inst.is_branch() && !inst.is_call()
}

fn can_swap_load_before(load: &MachineInst, previous: &MachineInst) -> bool {
    if !is_schedulable_load(load) || !is_simple_reorderable_inst(previous) {
        return false;
    }
    let load_access = reg_access(load);
    let prev_access = reg_access(previous);
    disjoint(&load_access.defs, &prev_access.uses)
        && disjoint(&prev_access.defs, &load_access.uses)
        && disjoint(&prev_access.defs, &load_access.defs)
}

fn is_simple_reorderable_inst(inst: &MachineInst) -> bool {
    if inst.may_load()
        || inst.may_store()
        || inst.is_branch()
        || inst.is_call()
        || !inst.implicit_uses.is_empty()
        || !inst.implicit_defs.is_empty()
    {
        return false;
    }
    !matches!(
        inst.opcode,
        MachineOpcode::Pseudo(PseudoOpcode::ParallelCopy | PseudoOpcode::Return)
            | MachineOpcode::Rv(super::RvOpcode::Fence | super::RvOpcode::FenceI)
    )
}

#[derive(Default)]
struct RegAccess {
    uses: Vec<MachineReg>,
    defs: Vec<MachineReg>,
}

fn reg_access(inst: &MachineInst) -> RegAccess {
    let mut access = RegAccess::default();
    match inst.opcode {
        MachineOpcode::Rv(opcode) => collect_rv_accesses(opcode.profile(), inst, &mut access),
        MachineOpcode::Pseudo(opcode) => collect_pseudo_accesses(opcode, inst, &mut access),
    }
    for reg in &inst.implicit_uses {
        push_reg(&mut access.uses, MachineReg::phys(*reg));
    }
    for reg in &inst.implicit_defs {
        push_reg(&mut access.defs, MachineReg::phys(*reg));
    }
    access
}

fn collect_rv_accesses(profile: OperandProfile, inst: &MachineInst, access: &mut RegAccess) {
    match profile {
        OperandProfile::R { .. } => {
            push_def_operand(inst, 0, access);
            push_use_operand(inst, 1, access);
            push_use_operand(inst, 2, access);
        }
        OperandProfile::R4 { .. } => {
            push_def_operand(inst, 0, access);
            push_use_operand(inst, 1, access);
            push_use_operand(inst, 2, access);
            push_use_operand(inst, 3, access);
        }
        OperandProfile::I { .. } | OperandProfile::Unary { .. } => {
            push_def_operand(inst, 0, access);
            push_use_operand(inst, 1, access);
        }
        OperandProfile::Load { .. } => {
            push_def_operand(inst, 0, access);
            push_use_operand(inst, 1, access);
        }
        OperandProfile::Store { .. } | OperandProfile::Branch { .. } => {
            push_use_operand(inst, 0, access);
            push_use_operand(inst, 1, access);
        }
        OperandProfile::U { .. } | OperandProfile::J { .. } => {
            push_def_operand(inst, 0, access);
        }
        OperandProfile::Jalr { .. } => {
            push_def_operand(inst, 0, access);
            push_use_operand(inst, 1, access);
        }
        OperandProfile::Csr { .. } => {
            push_def_operand(inst, 0, access);
            push_use_operand(inst, 2, access);
        }
        OperandProfile::AtomicLoad { .. } => {
            push_def_operand(inst, 0, access);
            push_use_operand(inst, 1, access);
        }
        OperandProfile::AtomicStore { .. } => {
            push_def_operand(inst, 0, access);
            push_use_operand(inst, 1, access);
            push_use_operand(inst, 2, access);
        }
        OperandProfile::CsrImm { .. } => push_def_operand(inst, 0, access),
        OperandProfile::None | OperandProfile::Fence | OperandProfile::Compressed(_) => {
            for operand in &inst.operands {
                if let MachineOperand::Reg(reg) = operand {
                    push_reg(&mut access.uses, *reg);
                }
            }
        }
    }
}

fn collect_pseudo_accesses(opcode: PseudoOpcode, inst: &MachineInst, access: &mut RegAccess) {
    match opcode {
        PseudoOpcode::Copy => {
            push_def_operand(inst, 0, access);
            push_use_operand(inst, 1, access);
        }
        PseudoOpcode::LoadImm | PseudoOpcode::LoadAddress | PseudoOpcode::FrameAddress => {
            push_def_operand(inst, 0, access);
        }
        PseudoOpcode::SpillLoad => push_def_operand(inst, 0, access),
        PseudoOpcode::SpillStore => push_use_operand(inst, 0, access),
        PseudoOpcode::Call | PseudoOpcode::Return => {}
        PseudoOpcode::ParallelCopy => {
            for pair in inst.operands.chunks(2) {
                let [dst, src] = pair else {
                    continue;
                };
                if let MachineOperand::Reg(reg) = dst {
                    push_reg(&mut access.defs, *reg);
                }
                if let MachineOperand::Reg(reg) = src {
                    push_reg(&mut access.uses, *reg);
                }
            }
        }
    }
}

fn push_def_operand(inst: &MachineInst, index: usize, access: &mut RegAccess) {
    if let Some(MachineOperand::Reg(reg)) = inst.operands.get(index) {
        push_reg(&mut access.defs, *reg);
    }
}

fn push_use_operand(inst: &MachineInst, index: usize, access: &mut RegAccess) {
    if let Some(MachineOperand::Reg(reg)) = inst.operands.get(index) {
        push_reg(&mut access.uses, *reg);
    }
}

fn push_reg(regs: &mut Vec<MachineReg>, reg: MachineReg) {
    if !regs.contains(&reg) {
        regs.push(reg);
    }
}

fn disjoint(lhs: &[MachineReg], rhs: &[MachineReg]) -> bool {
    lhs.iter().all(|reg| !rhs.contains(reg))
}

#[cfg(test)]
mod tests {
    use crate::codegen::riscv::machine::{
        MachineFunction, MachineInst, MachineOpcode, MachineOperand, MachineReg, MachineVRegId,
        RegClass, RvOpcode,
    };
    use crate::hir::symbol::SymbolId;

    use super::*;

    #[test]
    fn hoists_load_above_independent_alu_instruction() {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "schedule");
        let entry = function.entry;
        let acc = function.add_vreg(RegClass::Int, None, Some("acc".to_string()));
        let rhs = function.add_vreg(RegClass::Int, None, Some("rhs".to_string()));
        let addr = function.add_vreg(RegClass::Int, None, Some("addr".to_string()));
        let loaded = function.add_vreg(RegClass::Int, None, Some("loaded".to_string()));
        function.append_inst(entry, addw(acc, acc, rhs));
        function.append_inst(entry, load_word(loaded, addr));

        let stats = schedule_machine_function(&mut function);
        let block = function.blocks.get(entry).expect("entry block");

        assert_eq!(stats.loads_hoisted, 1);
        assert_eq!(block.insts[0].opcode, MachineOpcode::Rv(RvOpcode::Lw));
        assert_eq!(block.insts[1].opcode, MachineOpcode::Rv(RvOpcode::Addw));
    }

    #[test]
    fn keeps_load_after_base_definition() {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "base_dep");
        let entry = function.entry;
        let addr = function.add_vreg(RegClass::Int, None, Some("addr".to_string()));
        let rhs = function.add_vreg(RegClass::Int, None, Some("rhs".to_string()));
        let loaded = function.add_vreg(RegClass::Int, None, Some("loaded".to_string()));
        function.append_inst(entry, addw(addr, addr, rhs));
        function.append_inst(entry, load_word(loaded, addr));

        let stats = schedule_machine_function(&mut function);
        let block = function.blocks.get(entry).expect("entry block");

        assert_eq!(stats.loads_hoisted, 0);
        assert_eq!(block.insts[0].opcode, MachineOpcode::Rv(RvOpcode::Addw));
        assert_eq!(block.insts[1].opcode, MachineOpcode::Rv(RvOpcode::Lw));
    }

    #[test]
    fn keeps_load_after_store_barrier() {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "store_barrier");
        let entry = function.entry;
        let value = function.add_vreg(RegClass::Int, None, Some("value".to_string()));
        let addr = function.add_vreg(RegClass::Int, None, Some("addr".to_string()));
        let loaded = function.add_vreg(RegClass::Int, None, Some("loaded".to_string()));
        function.append_inst(entry, store_word(value, addr));
        function.append_inst(entry, load_word(loaded, addr));

        let stats = schedule_machine_function(&mut function);
        let block = function.blocks.get(entry).expect("entry block");

        assert_eq!(stats.loads_hoisted, 0);
        assert_eq!(block.insts[0].opcode, MachineOpcode::Rv(RvOpcode::Sw));
        assert_eq!(block.insts[1].opcode, MachineOpcode::Rv(RvOpcode::Lw));
    }

    fn addw(dst: MachineVRegId, lhs: MachineVRegId, rhs: MachineVRegId) -> MachineInst {
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Addw),
            vec![
                MachineOperand::reg(MachineReg::virt(dst)),
                MachineOperand::reg(MachineReg::virt(lhs)),
                MachineOperand::reg(MachineReg::virt(rhs)),
            ],
        )
    }

    fn load_word(dst: MachineVRegId, base: MachineVRegId) -> MachineInst {
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Lw),
            vec![
                MachineOperand::reg(MachineReg::virt(dst)),
                MachineOperand::reg(MachineReg::virt(base)),
                MachineOperand::imm(0),
            ],
        )
    }

    fn store_word(src: MachineVRegId, base: MachineVRegId) -> MachineInst {
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Sw),
            vec![
                MachineOperand::reg(MachineReg::virt(src)),
                MachineOperand::reg(MachineReg::virt(base)),
                MachineOperand::imm(0),
            ],
        )
    }
}
