use std::collections::{BTreeMap, BTreeSet};

use super::liveness::{analyze_machine_liveness, collect_inst_accesses};
use super::{
    MachineFunction, MachineInst, MachineOpcode, MachineOperand, MachineReg, MachineRegAccess,
    OperandProfile, PseudoOpcode, RegClass, RvOpcode,
};

const MAX_DAG_REGION_INSTRUCTIONS: usize = 256;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MachineScheduleStats {
    pub loads_hoisted: usize,
    pub load_use_gaps_filled: usize,
    pub dag_regions_seen: usize,
    pub dag_regions_reordered: usize,
    pub dag_blocks_reordered: usize,
    pub dag_instructions_moved: usize,
    pub latency_slots_gained: usize,
    pub pressure_rejected_int: usize,
    pub pressure_rejected_float: usize,
    pub liveness_rejected: usize,
    pub large_regions_rejected: usize,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct RegisterPressure {
    int: usize,
    float: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DependencyKind {
    True,
    Anti,
    Output,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ScheduleEdge {
    successor: usize,
    separation: usize,
}

#[derive(Debug, Clone)]
struct ScheduleNode {
    access: RegAccess,
    successors: Vec<ScheduleEdge>,
    predecessor_count: usize,
    height: usize,
    priority: usize,
}

#[derive(Debug, Clone)]
struct RegisterState {
    reg: MachineReg,
    last_def: Option<usize>,
    pending_uses: Vec<usize>,
}

#[derive(Debug, Clone)]
struct RegionSchedule {
    order: Vec<usize>,
    moved: usize,
    latency_slots_gained: usize,
}

/// Schedule virtual-register Machine IR before GreedyRA.
///
/// The scheduler is deliberately separate from the post-RA adjacent cleanup:
/// it can expose independent work to allocation, but it must not increase the
/// peak number of simultaneously live virtual registers in either register
/// file.
pub fn schedule_machine_function_pre_ra(function: &mut MachineFunction) -> MachineScheduleStats {
    let liveness = analyze_machine_liveness(function);
    let vreg_classes = function
        .vregs
        .iter()
        .map(|(vreg, decl)| (vreg.raw(), decl.class))
        .collect::<BTreeMap<_, _>>();
    let mut stats = MachineScheduleStats::default();

    for (block_id, block) in function.blocks.iter_mut() {
        let Some(block_liveness) = liveness.block_liveness.get(&block_id.raw()) else {
            stats.liveness_rejected += 1;
            continue;
        };
        let (original_pressure, original_live_in) =
            block_register_pressure(&block.insts, &block_liveness.live_out, &vreg_classes);
        if original_live_in != block_liveness.live_in {
            stats.liveness_rejected += 1;
            continue;
        }

        let mut candidate = block.insts.clone();
        let mut block_regions_reordered = 0usize;
        let mut block_instructions_moved = 0usize;
        let mut block_latency_slots_gained = 0usize;
        let mut start = 0usize;
        while start < candidate.len() {
            if !is_pre_ra_dag_instruction(&candidate[start]) {
                start += 1;
                continue;
            }
            let mut end = start + 1;
            while end < candidate.len() && is_pre_ra_dag_instruction(&candidate[end]) {
                end += 1;
            }
            let region_len = end - start;
            stats.dag_regions_seen += 1;
            if region_len > MAX_DAG_REGION_INSTRUCTIONS {
                // PERF: DAG construction is quadratic in a scheduling region.
                // Keep generated long-expression blocks bounded rather than
                // trading target runtime for unbounded compiler latency.
                stats.large_regions_rejected += 1;
                start = end;
                continue;
            }
            if region_len >= 2 {
                let region = &candidate[start..end];
                if let Some(region_schedule) = schedule_region(region) {
                    if region_schedule.moved != 0 && region_schedule.latency_slots_gained != 0 {
                        let mut reordered = Vec::with_capacity(region_len);
                        for original_index in &region_schedule.order {
                            let Some(inst) = region.get(*original_index) else {
                                reordered.clear();
                                break;
                            };
                            reordered.push(inst.clone());
                        }
                        if reordered.len() == region_len {
                            candidate[start..end].clone_from_slice(&reordered);
                            block_regions_reordered += 1;
                            block_instructions_moved += region_schedule.moved;
                            block_latency_slots_gained += region_schedule.latency_slots_gained;
                        }
                    }
                }
            }
            start = end;
        }

        if block_regions_reordered == 0 {
            continue;
        }

        let (candidate_pressure, candidate_live_in) =
            block_register_pressure(&candidate, &block_liveness.live_out, &vreg_classes);
        if candidate_live_in != original_live_in {
            stats.liveness_rejected += 1;
            continue;
        }
        let rejects_int = candidate_pressure.int > original_pressure.int;
        let rejects_float = candidate_pressure.float > original_pressure.float;
        if rejects_int || rejects_float {
            stats.pressure_rejected_int += usize::from(rejects_int);
            stats.pressure_rejected_float += usize::from(rejects_float);
            continue;
        }

        // PERF: Commit the whole block transaction only when critical producer
        // gaps increase and Int/Float peak liveness does not. Equal peak counts
        // only limit allocation risk; frozen-sample RA metrics remain the gate
        // for interference/coalescing changes that this local check cannot see.
        block.insts = candidate;
        stats.dag_regions_reordered += block_regions_reordered;
        stats.dag_blocks_reordered += 1;
        stats.dag_instructions_moved += block_instructions_moved;
        stats.latency_slots_gained += block_latency_slots_gained;
    }

    stats
}

/// Schedule assigned Machine IR after physical copy folding.
///
/// Physical assignment exposes in-place loop updates that can cover producer
/// latency without lengthening a virtual live range. Register anti/output
/// dependencies still prevent the scheduler from crossing an assigned
/// register reuse, and all memory-writing or architectural-state operations
/// remain hard region boundaries.
pub fn schedule_machine_function_post_ra(function: &mut MachineFunction) -> MachineScheduleStats {
    let mut stats = MachineScheduleStats::default();

    for (_, block) in function.blocks.iter_mut() {
        let mut block_reordered = false;
        let mut start = 0usize;
        while start < block.insts.len() {
            if !is_post_ra_dag_instruction(&block.insts[start]) {
                start += 1;
                continue;
            }
            let mut end = start + 1;
            while end < block.insts.len() && is_post_ra_dag_instruction(&block.insts[end]) {
                end += 1;
            }
            let region_len = end - start;
            stats.dag_regions_seen += 1;
            if region_len > MAX_DAG_REGION_INSTRUCTIONS {
                stats.large_regions_rejected += 1;
                start = end;
                continue;
            }
            if region_len >= 2 {
                let region = &block.insts[start..end];
                if let Some(region_schedule) = schedule_region(region) {
                    if region_schedule.moved != 0 && region_schedule.latency_slots_gained != 0 {
                        let mut reordered = Vec::with_capacity(region_len);
                        for original_index in &region_schedule.order {
                            let Some(inst) = region.get(*original_index) else {
                                reordered.clear();
                                break;
                            };
                            reordered.push(inst.clone());
                        }
                        if reordered.len() == region_len {
                            // PERF: Assigned in-place recurrences do not create
                            // additional virtual live ranges. Commit only a strict
                            // producer-gap improvement; never synthesize nops.
                            block.insts[start..end].clone_from_slice(&reordered);
                            stats.dag_regions_reordered += 1;
                            stats.dag_instructions_moved += region_schedule.moved;
                            stats.latency_slots_gained += region_schedule.latency_slots_gained;
                            block_reordered = true;
                        }
                    }
                }
            }
            start = end;
        }
        stats.dag_blocks_reordered += usize::from(block_reordered);
    }

    stats
}

fn schedule_region(region: &[MachineInst]) -> Option<RegionSchedule> {
    let mut nodes = build_dependency_dag(region);
    if nodes.len() != region.len() {
        return None;
    }
    compute_dependency_heights(&mut nodes);

    let mut predecessor_counts = nodes
        .iter()
        .map(|node| node.predecessor_count)
        .collect::<Vec<_>>();
    let mut ready_at = vec![0usize; nodes.len()];
    let mut scheduled = vec![false; nodes.len()];
    let mut order = Vec::with_capacity(nodes.len());

    for slot in 0..nodes.len() {
        let mut best = None;
        for node_index in 0..nodes.len() {
            if scheduled[node_index]
                || predecessor_counts[node_index] != 0
                || ready_at[node_index] > slot
            {
                continue;
            }
            if best.is_none_or(|current| higher_priority(node_index, current, &nodes)) {
                best = Some(node_index);
            }
        }

        if best.is_none() {
            // No independent instruction can cover the remaining ordinal
            // separation. Emit the earliest structurally ready node instead
            // of manufacturing a nop; ties still use the stable DAG priority.
            for node_index in 0..nodes.len() {
                if scheduled[node_index] || predecessor_counts[node_index] != 0 {
                    continue;
                }
                if best.is_none_or(|current| {
                    ready_at[node_index] < ready_at[current]
                        || (ready_at[node_index] == ready_at[current]
                            && higher_priority(node_index, current, &nodes))
                }) {
                    best = Some(node_index);
                }
            }
        }

        let node_index = best?;
        scheduled[node_index] = true;
        order.push(node_index);
        for edge in &nodes[node_index].successors {
            let successor = edge.successor;
            if predecessor_counts.get(successor).copied()? == 0 {
                return None;
            }
            predecessor_counts[successor] -= 1;
            ready_at[successor] = ready_at[successor].max(slot + edge.separation);
        }
    }

    if order.len() != nodes.len() {
        return None;
    }
    let original_order = (0..nodes.len()).collect::<Vec<_>>();
    let original_score = latency_coverage_score(&original_order, &nodes)?;
    let candidate_score = latency_coverage_score(&order, &nodes)?;
    Some(RegionSchedule {
        moved: order
            .iter()
            .enumerate()
            .filter(|(position, original)| *position != **original)
            .count(),
        order,
        latency_slots_gained: candidate_score.saturating_sub(original_score),
    })
}

fn build_dependency_dag(region: &[MachineInst]) -> Vec<ScheduleNode> {
    let mut nodes = region
        .iter()
        .map(|inst| ScheduleNode {
            access: reg_access(inst),
            successors: Vec::new(),
            predecessor_count: 0,
            height: 1,
            priority: instruction_priority(inst),
        })
        .collect::<Vec<_>>();
    let mut register_states = Vec::<RegisterState>::new();
    let mut pending_edges = Vec::<(usize, usize, DependencyKind)>::new();

    for node_index in 0..nodes.len() {
        let uses = nodes[node_index].access.uses.clone();
        let defs = nodes[node_index].access.defs.clone();
        for reg in uses {
            let state_index = register_state_index(&mut register_states, reg);
            if let Some(definition) = register_states[state_index].last_def {
                if definition != node_index {
                    pending_edges.push((definition, node_index, DependencyKind::True));
                }
            }
            if !register_states[state_index]
                .pending_uses
                .contains(&node_index)
            {
                register_states[state_index].pending_uses.push(node_index);
            }
        }
        for reg in defs {
            let state_index = register_state_index(&mut register_states, reg);
            if let Some(definition) = register_states[state_index].last_def {
                if definition != node_index {
                    pending_edges.push((definition, node_index, DependencyKind::Output));
                }
            }
            for use_index in register_states[state_index].pending_uses.iter().copied() {
                if use_index != node_index {
                    pending_edges.push((use_index, node_index, DependencyKind::Anti));
                }
            }
            register_states[state_index].pending_uses.clear();
            register_states[state_index].last_def = Some(node_index);
        }
    }

    for (predecessor, successor, kind) in pending_edges {
        let Some(predecessor_inst) = region.get(predecessor) else {
            continue;
        };
        let Some(successor_inst) = region.get(successor) else {
            continue;
        };
        let separation = dependency_separation(predecessor_inst, successor_inst, kind);
        add_dependency_edge(&mut nodes, predecessor, successor, separation);
    }
    nodes
}

fn register_state_index(states: &mut Vec<RegisterState>, reg: MachineReg) -> usize {
    if let Some(index) = states.iter().position(|state| state.reg == reg) {
        return index;
    }
    states.push(RegisterState {
        reg,
        last_def: None,
        pending_uses: Vec::new(),
    });
    states.len() - 1
}

fn add_dependency_edge(
    nodes: &mut [ScheduleNode],
    predecessor: usize,
    successor: usize,
    separation: usize,
) {
    if predecessor >= successor || successor >= nodes.len() {
        return;
    }
    if let Some(edge) = nodes[predecessor]
        .successors
        .iter_mut()
        .find(|edge| edge.successor == successor)
    {
        edge.separation = edge.separation.max(separation);
        return;
    }
    nodes[predecessor].successors.push(ScheduleEdge {
        successor,
        separation,
    });
    nodes[successor].predecessor_count += 1;
}

fn compute_dependency_heights(nodes: &mut [ScheduleNode]) {
    let mut heights = vec![1usize; nodes.len()];
    for node_index in (0..nodes.len()).rev() {
        for edge in &nodes[node_index].successors {
            if let Some(successor_height) = heights.get(edge.successor).copied() {
                heights[node_index] = heights[node_index].max(edge.separation + successor_height);
            }
        }
    }
    for (node, height) in nodes.iter_mut().zip(heights) {
        node.height = height;
    }
}

fn higher_priority(candidate: usize, current: usize, nodes: &[ScheduleNode]) -> bool {
    let candidate_node = &nodes[candidate];
    let current_node = &nodes[current];
    candidate_node.height > current_node.height
        || (candidate_node.height == current_node.height
            && (candidate_node.priority > current_node.priority
                || (candidate_node.priority == current_node.priority && candidate < current)))
}

fn latency_coverage_score(order: &[usize], nodes: &[ScheduleNode]) -> Option<usize> {
    let mut positions = vec![0usize; nodes.len()];
    for (position, node_index) in order.iter().copied().enumerate() {
        if node_index >= positions.len() {
            return None;
        }
        positions[node_index] = position;
    }

    let mut score = 0usize;
    for (node_index, node) in nodes.iter().enumerate() {
        for edge in &node.successors {
            if edge.separation <= 1 {
                continue;
            }
            let predecessor_position = positions[node_index];
            let successor_position = *positions.get(edge.successor)?;
            if successor_position <= predecessor_position {
                return None;
            }
            let covered = (successor_position - predecessor_position - 1)
                .min(edge.separation.saturating_sub(1));
            let successor_height = nodes.get(edge.successor)?.height;
            score += covered * successor_height;
        }
    }
    Some(score)
}

fn dependency_separation(
    predecessor: &MachineInst,
    successor: &MachineInst,
    kind: DependencyKind,
) -> usize {
    // PERF: These 4/3/2/1 values are ordinal scheduling ranks, not asserted
    // BOOM-v3 cycle counts. They express which dependency gaps are most valuable
    // while the pressure gate decides whether the proposed motion is affordable.
    if kind != DependencyKind::True {
        return 1;
    }
    if is_div_or_rem(predecessor) {
        return 4;
    }
    if is_ordinary_load(predecessor) || is_ordinary_load(successor) {
        return 3;
    }
    if is_multiply(predecessor) {
        return 2;
    }
    1
}

fn instruction_priority(inst: &MachineInst) -> usize {
    if is_div_or_rem(inst) {
        4
    } else if is_ordinary_load(inst) {
        3
    } else if is_multiply(inst) {
        2
    } else {
        1
    }
}

fn is_div_or_rem(inst: &MachineInst) -> bool {
    matches!(
        inst.opcode,
        MachineOpcode::Rv(
            RvOpcode::Div
                | RvOpcode::Divu
                | RvOpcode::Divw
                | RvOpcode::Divuw
                | RvOpcode::Rem
                | RvOpcode::Remu
                | RvOpcode::Remw
                | RvOpcode::Remuw
        )
    )
}

fn is_multiply(inst: &MachineInst) -> bool {
    matches!(
        inst.opcode,
        MachineOpcode::Rv(
            RvOpcode::Mul | RvOpcode::Mulh | RvOpcode::Mulhsu | RvOpcode::Mulhu | RvOpcode::Mulw
        )
    )
}

fn is_pre_ra_dag_instruction(inst: &MachineInst) -> bool {
    if !inst.implicit_uses.is_empty()
        || !inst.implicit_defs.is_empty()
        || has_nonzero_physical_register(inst)
    {
        return false;
    }

    match inst.opcode {
        MachineOpcode::Rv(opcode) => {
            matches!(opcode.profile(), OperandProfile::Load { .. })
                || (matches!(
                    opcode.extension(),
                    super::RvExtension::I | super::RvExtension::M
                ) && matches!(
                    opcode.profile(),
                    OperandProfile::R { .. }
                        | OperandProfile::I { .. }
                        | OperandProfile::Unary { .. }
                ))
        }
        MachineOpcode::Pseudo(
            PseudoOpcode::Copy
            | PseudoOpcode::LoadImm
            | PseudoOpcode::LoadAddress
            | PseudoOpcode::FrameAddress,
        ) => true,
        MachineOpcode::Pseudo(_) => false,
    }
}

fn is_post_ra_dag_instruction(inst: &MachineInst) -> bool {
    if !inst.implicit_uses.is_empty()
        || !inst.implicit_defs.is_empty()
        || has_virtual_register(inst)
    {
        return false;
    }

    match inst.opcode {
        MachineOpcode::Rv(opcode) => {
            matches!(opcode.profile(), OperandProfile::Load { .. })
                || (matches!(
                    opcode.extension(),
                    super::RvExtension::I | super::RvExtension::M
                ) && matches!(
                    opcode.profile(),
                    OperandProfile::R { .. }
                        | OperandProfile::I { .. }
                        | OperandProfile::Unary { .. }
                ))
        }
        MachineOpcode::Pseudo(
            PseudoOpcode::Copy | PseudoOpcode::LoadImm | PseudoOpcode::LoadAddress,
        ) => true,
        MachineOpcode::Pseudo(_) => false,
    }
}

fn has_virtual_register(inst: &MachineInst) -> bool {
    inst.operands
        .iter()
        .any(|operand| matches!(operand, MachineOperand::Reg(MachineReg::Virt(_))))
}

fn has_nonzero_physical_register(inst: &MachineInst) -> bool {
    inst.operands.iter().any(|operand| {
        matches!(
            operand,
            MachineOperand::Reg(MachineReg::Phys(reg)) if *reg != super::target::ZERO
        )
    })
}

fn block_register_pressure(
    insts: &[MachineInst],
    live_out: &BTreeSet<u32>,
    vreg_classes: &BTreeMap<u32, RegClass>,
) -> (RegisterPressure, BTreeSet<u32>) {
    let mut live = live_out.clone();
    let mut peak = pressure_of(&live, vreg_classes);
    for inst in insts.iter().rev() {
        let access = reg_access(inst);
        for reg in &access.defs {
            if let MachineReg::Virt(vreg) = reg {
                live.remove(&vreg.raw());
            }
        }
        for reg in &access.uses {
            if let MachineReg::Virt(vreg) = reg {
                live.insert(vreg.raw());
            }
        }
        let current = pressure_of(&live, vreg_classes);
        peak.int = peak.int.max(current.int);
        peak.float = peak.float.max(current.float);
    }
    (peak, live)
}

fn pressure_of(live: &BTreeSet<u32>, vreg_classes: &BTreeMap<u32, RegClass>) -> RegisterPressure {
    let mut pressure = RegisterPressure::default();
    for vreg in live {
        match vreg_classes.get(vreg) {
            Some(RegClass::Int) => pressure.int += 1,
            Some(RegClass::Float) => pressure.float += 1,
            None => {}
        }
    }
    pressure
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
