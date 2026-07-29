use super::liveness::collect_inst_accesses;
use super::{
    MachineFunction, MachineInst, MachineOpcode, MachineOperand, MachineReg, MachineRegAccess,
    OperandProfile, PseudoOpcode,
};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MachineScheduleStats {
    pub loads_hoisted: usize,
    pub load_use_gaps_filled: usize,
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

        let mut index = 0usize;
        while index + 2 < block.insts.len() {
            if can_fill_load_use_gap(
                &block.insts[index],
                &block.insts[index + 1],
                &block.insts[index + 2],
            ) {
                // PERF: Pull one independent integer instruction into an
                // immediate load-use gap. On BOOM this gives the load one more
                // issue slot to complete without changing instruction count;
                // the one-instruction bound limits live-range growth.
                block.insts.swap(index + 1, index + 2);
                stats.load_use_gaps_filled += 1;
                index += 3;
            } else {
                index += 1;
            }
        }
    }
    stats
}

fn can_fill_load_use_gap(
    load: &MachineInst,
    use_inst: &MachineInst,
    candidate: &MachineInst,
) -> bool {
    if !is_schedulable_load(load)
        || !is_simple_reorderable_inst(use_inst)
        || !is_simple_reorderable_inst(candidate)
    {
        return false;
    }
    let load_access = reg_access(load);
    let use_access = reg_access(use_inst);
    if disjoint(&load_access.defs, &use_access.uses) {
        return false;
    }

    can_swap_independent(candidate, use_inst)
}

fn can_swap_independent(later: &MachineInst, earlier: &MachineInst) -> bool {
    let later_access = reg_access(later);
    let earlier_access = reg_access(earlier);
    disjoint(&earlier_access.defs, &later_access.uses)
        && disjoint(&later_access.defs, &earlier_access.uses)
        && disjoint(&earlier_access.defs, &later_access.defs)
}

fn is_schedulable_load(inst: &MachineInst) -> bool {
    is_ordinary_load(inst) || matches!(inst.opcode, MachineOpcode::Pseudo(PseudoOpcode::SpillLoad))
}

fn is_ordinary_load(inst: &MachineInst) -> bool {
    matches!(
        inst.opcode,
        MachineOpcode::Rv(opcode) if matches!(opcode.profile(), OperandProfile::Load { .. })
    )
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
    if !inst.implicit_uses.is_empty() || !inst.implicit_defs.is_empty() {
        return false;
    }

    if has_pre_ra_fixed_register_boundary(inst) {
        return false;
    }

    // Keep this as a whitelist: CSR/system and floating-point status effects
    // are not described by ordinary register dependencies, and AUIPC is
    // position-dependent. A load may cross only integer operations whose
    // complete effect is their explicit register definition.
    matches!(
        inst.opcode,
        MachineOpcode::Rv(opcode)
            if matches!(opcode.extension(), super::RvExtension::I | super::RvExtension::M)
            && matches!(
                opcode.profile(),
                OperandProfile::R { .. }
                    | OperandProfile::R4 { .. }
                    | OperandProfile::I { .. }
                    | OperandProfile::Unary { .. }
            )
    ) || matches!(
        inst.opcode,
        MachineOpcode::Pseudo(
            PseudoOpcode::Copy
                | PseudoOpcode::LoadImm
                | PseudoOpcode::LoadAddress
                | PseudoOpcode::FrameAddress
        )
    )
}

fn has_pre_ra_fixed_register_boundary(inst: &MachineInst) -> bool {
    let mut has_virtual = false;
    let mut has_nonzero_physical = false;
    for operand in &inst.operands {
        let MachineOperand::Reg(reg) = operand else {
            continue;
        };
        match reg {
            MachineReg::Virt(_) => has_virtual = true,
            MachineReg::Phys(reg) if *reg != super::target::ZERO => {
                has_nonzero_physical = true;
            }
            MachineReg::Phys(_) => {}
        }
    }

    // A mixed virtual/physical instruction is a fixed-register boundary in
    // pre-RA Machine IR. In particular, an ABI capture such as `%arg = a0`
    // must execute before any movable virtual-register load: moving the load
    // earlier lets GreedyRA assign its short live range to a0 and overwrite
    // the incoming value before it is captured. Fully physical post-RA
    // instructions remain schedulable, and zero needs no protection because
    // it is immutable and never allocatable.
    has_virtual && has_nonzero_physical
}

#[derive(Debug, Clone, Default)]
struct RegAccess {
    uses: Vec<MachineReg>,
    defs: Vec<MachineReg>,
}

fn reg_access(inst: &MachineInst) -> RegAccess {
    let mut access = RegAccess::default();
    for reg_access in collect_inst_accesses(inst) {
        match reg_access {
            MachineRegAccess::Use(vreg) => {
                push_reg(&mut access.uses, MachineReg::virt(vreg));
            }
            MachineRegAccess::Def(vreg) => {
                push_reg(&mut access.defs, MachineReg::virt(vreg));
            }
            MachineRegAccess::FixedUse(reg) => {
                push_reg(&mut access.uses, MachineReg::phys(reg));
            }
            MachineRegAccess::FixedDef(reg) => {
                push_reg(&mut access.defs, MachineReg::phys(reg));
            }
        }
    }
    access
}

fn push_reg(regs: &mut Vec<MachineReg>, reg: MachineReg) {
    if !regs.contains(&reg) {
        regs.push(reg);
    }
}

fn disjoint(lhs: &[MachineReg], rhs: &[MachineReg]) -> bool {
    lhs.iter().all(|reg| !rhs.contains(reg))
}
