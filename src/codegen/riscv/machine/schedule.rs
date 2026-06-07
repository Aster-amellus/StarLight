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
        OperandProfile::None | OperandProfile::Fence => {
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
        PseudoOpcode::JumpTable => push_use_operand(inst, 0, access),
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
