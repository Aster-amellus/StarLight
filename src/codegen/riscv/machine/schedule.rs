use super::liveness::collect_inst_accesses;
use super::{
    MachineFunction, MachineInst, MachineOpcode, MachineOperand, MachineReg, MachineRegAccess,
    OperandProfile, PseudoOpcode,
};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MachineScheduleStats {
    pub loads_hoisted: usize,
    pub load_use_gaps_filled: usize,
    pub late_load_use_gaps_filled: usize,
}

// PERF: The target cost model values two independent integer issue slots
// between a load and its first consumer. Keep this target-wide and bounded:
// moving farther grows live ranges without another modeled latency benefit.
const MAX_LOAD_USE_GAP: usize = 2;

// PERF: Keep the post-RA search bounded. The longest admitted steady-state
// shape has one pointer update behind four independent FP lanes and stores.
const MAX_LATE_FILLER_LOOKAHEAD: usize = 24;

pub fn schedule_machine_function(function: &mut MachineFunction) -> MachineScheduleStats {
    let mut stats = MachineScheduleStats::default();
    let locked = function
        .blocks
        .ids()
        .filter(|block| function.block_schedule_is_locked(*block))
        .collect::<Vec<_>>();
    for (block_id, block) in function.blocks.iter_mut() {
        if locked.contains(&block_id) {
            continue;
        }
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
            let filled = fill_load_use_gap(&mut block.insts, index);
            stats.load_use_gaps_filled += filled;
            let late_filled = fill_late_physical_integer_work(&mut block.insts, index);
            stats.late_load_use_gaps_filled += late_filled;
            index += filled.saturating_add(late_filled).saturating_add(1);
        }
    }
    stats
}

fn fill_late_physical_integer_work(insts: &mut [MachineInst], load_index: usize) -> usize {
    let Some(load) = insts.get(load_index) else {
        return 0;
    };
    if !is_ordinary_load(load) || !has_only_physical_registers(load) {
        return 0;
    }
    let load_access = reg_access(load);
    let Some(mut use_index) = first_dependent_use(insts, load_index, &load_access.defs) else {
        return 0;
    };
    let mut filled = 0usize;
    while use_index.saturating_sub(load_index + 1) < MAX_LOAD_USE_GAP {
        let search_end = insts
            .len()
            .min(use_index.saturating_add(MAX_LATE_FILLER_LOOKAHEAD + 1));
        let mut candidates = (use_index + 1)..search_end;
        let legal_candidate = |candidate_index: usize| {
            let candidate = &insts[candidate_index];
            independent_of_load_result(candidate, &load_access)
                && inputs_ready_before_load(insts, load_index, candidate_index)
                && insts[use_index..candidate_index]
                    .iter()
                    .all(|crossed| can_cross_late_filler(crossed, candidate))
        };
        let preferred = candidates.clone().find(|candidate_index| {
            is_physical_self_update(&insts[*candidate_index]) && legal_candidate(*candidate_index)
        });
        let Some(candidate_index) = preferred.or_else(|| {
            candidates.find(|candidate_index| {
                is_late_physical_integer_work(&insts[*candidate_index])
                    && legal_candidate(*candidate_index)
            })
        }) else {
            break;
        };

        // PERF: Post-RA register assignments are fixed, so moving independent
        // single-issue integer work cannot create spills. It fills an exposed
        // load-use slot while preserving every memory/FP instruction's relative
        // order. Full typed RAW/WAR/WAW checks reject fixed-register hazards.
        insts[use_index..=candidate_index].rotate_right(1);
        filled += 1;
        use_index += 1;
    }
    filled
}

fn first_dependent_use(
    insts: &[MachineInst],
    load_index: usize,
    load_defs: &[MachineReg],
) -> Option<usize> {
    let search_end = insts.len().min(load_index + MAX_LOAD_USE_GAP + 2);
    for (index, inst) in insts
        .iter()
        .enumerate()
        .take(search_end)
        .skip(load_index + 1)
    {
        if !can_be_in_late_filler_region(inst) {
            return None;
        }
        let access = reg_access(inst);
        if !disjoint(load_defs, &access.uses) {
            return Some(index);
        }
        if !disjoint(load_defs, &access.defs) {
            return None;
        }
    }
    None
}

fn independent_of_load_result(candidate: &MachineInst, load_access: &RegAccess) -> bool {
    let candidate_access = reg_access(candidate);
    disjoint(&load_access.defs, &candidate_access.uses)
        && disjoint(&load_access.defs, &candidate_access.defs)
}

fn inputs_ready_before_load(
    insts: &[MachineInst],
    load_index: usize,
    candidate_index: usize,
) -> bool {
    let Some(candidate) = insts.get(candidate_index) else {
        return false;
    };
    let Some(inflight) = insts.get(load_index + 1..candidate_index) else {
        return false;
    };
    let candidate_access = reg_access(candidate);
    // PERF: A filler must already be ready when the load issues. Otherwise
    // hiding load latency can shorten a different producer-consumer chain.
    inflight.iter().all(|inst| {
        let access = reg_access(inst);
        disjoint(&access.defs, &candidate_access.uses)
    })
}

fn is_late_physical_integer_work(inst: &MachineInst) -> bool {
    if !inst.implicit_uses.is_empty() || !inst.implicit_defs.is_empty() {
        return false;
    }

    has_only_physical_registers(inst)
        && (matches!(
            inst.opcode,
            MachineOpcode::Rv(opcode)
                if opcode.extension() == super::RvExtension::I
                    && matches!(
                        opcode.profile(),
                        OperandProfile::R { .. }
                            | OperandProfile::I { .. }
                            | OperandProfile::Unary { .. }
                    )
        ) || (matches!(inst.opcode, MachineOpcode::Pseudo(PseudoOpcode::Copy))
            && matches!(
                inst.operands.as_slice(),
                [
                    MachineOperand::Reg(MachineReg::Phys(destination)),
                    MachineOperand::Reg(MachineReg::Phys(source)),
                ] if destination.class() == super::RegClass::Int
                    && source.class() == super::RegClass::Int
                    && destination.bank() == super::MachineRegBank::Scalar
                    && source.bank() == super::MachineRegBank::Scalar
            )))
}

fn is_physical_self_update(inst: &MachineInst) -> bool {
    if !inst.implicit_uses.is_empty() || !inst.implicit_defs.is_empty() {
        return false;
    }
    if !matches!(
        inst.opcode,
        MachineOpcode::Rv(super::RvOpcode::Addi | super::RvOpcode::Addiw)
    ) {
        return false;
    }
    let [
        MachineOperand::Reg(MachineReg::Phys(destination)),
        MachineOperand::Reg(MachineReg::Phys(source)),
        MachineOperand::Imm(_),
    ] = inst.operands.as_slice()
    else {
        return false;
    };
    destination == source && super::target::INT_ALLOCATABLE_GREEDY.contains(destination)
}

fn can_cross_late_filler(crossed: &MachineInst, candidate: &MachineInst) -> bool {
    can_be_in_late_filler_region(crossed) && can_swap_independent(candidate, crossed)
}

fn can_be_in_late_filler_region(inst: &MachineInst) -> bool {
    if !inst.implicit_uses.is_empty()
        || !inst.implicit_defs.is_empty()
        || !has_only_physical_registers(inst)
        || is_vector_effect_barrier(inst)
    {
        return false;
    }

    matches!(
        inst.opcode,
        MachineOpcode::Rv(opcode)
            if matches!(
                opcode.profile(),
                OperandProfile::R { .. }
                    | OperandProfile::R4 { .. }
                    | OperandProfile::I { .. }
                    | OperandProfile::Unary { .. }
                    | OperandProfile::Load { .. }
                    | OperandProfile::Store { .. }
            )
    ) || matches!(
        inst.opcode,
        MachineOpcode::Pseudo(
            PseudoOpcode::Copy
                | PseudoOpcode::LoadImm
                | PseudoOpcode::LoadAddress
                | PseudoOpcode::FrameAddress
                | PseudoOpcode::SpillLoad
                | PseudoOpcode::SpillStore
        )
    )
}

fn has_only_physical_registers(inst: &MachineInst) -> bool {
    inst.operands
        .iter()
        .all(|operand| !matches!(operand, MachineOperand::Reg(MachineReg::Virt(_))))
}

fn fill_load_use_gap(insts: &mut [MachineInst], load_index: usize) -> usize {
    let (load_access, use_access) = {
        let Some(use_inst) = insts.get(load_index + 1) else {
            return 0;
        };
        let Some(load) = insts.get(load_index) else {
            return 0;
        };
        if !is_schedulable_load(load) || !is_simple_reorderable_inst(use_inst) {
            return 0;
        }
        (reg_access(load), reg_access(use_inst))
    };
    if disjoint(&load_access.defs, &use_access.uses) {
        return 0;
    }

    let mut filled = 0usize;
    while filled < MAX_LOAD_USE_GAP {
        let current_use = load_index + 1 + filled;
        let candidate_index = current_use + 1;
        let can_move = {
            let Some(candidate) = insts.get(candidate_index) else {
                break;
            };
            let candidate_access = reg_access(candidate);
            // Another consumer of the load is legal to move, but it cannot
            // hide that load's latency and therefore fails profitability.
            disjoint(&load_access.defs, &candidate_access.uses)
                && can_fill_load_use_gap(&insts[load_index], &insts[current_use], candidate)
        };
        if !can_move {
            break;
        }
        insts.swap(current_use, candidate_index);
        filled += 1;
    }
    filled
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

    if has_pre_ra_fixed_register_boundary(inst) || is_vector_effect_barrier(inst) {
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

fn is_vector_effect_barrier(inst: &MachineInst) -> bool {
    matches!(
        inst.opcode,
        MachineOpcode::Rv(opcode) if opcode.extension() == super::RvExtension::V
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
