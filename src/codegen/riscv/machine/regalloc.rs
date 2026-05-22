use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};
use std::time::Instant;

use super::{
    MachineAllocationInterference, MachineAllocationMatrix, MachineBlockId, MachineFunction,
    MachineLiveInterval, MachineOpcode, MachineOperand, MachineReg, MachineVRegId, PhysReg,
    PseudoOpcode, RegClass, Rv64GcTarget, SlotIndex, analyze_machine_liveness,
    coalesce_machine_copies, rewrite_machine_spills, split_machine_live_ranges_around_calls,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GreedyMachineAllocatorConfig {
    pub prefer_compressed_regs: bool,
    pub enable_eviction: bool,
    pub max_eviction_cascade: u32,
    pub max_spill_rewrite_rounds: usize,
}

impl Default for GreedyMachineAllocatorConfig {
    fn default() -> Self {
        Self {
            prefer_compressed_regs: true,
            enable_eviction: true,
            max_eviction_cascade: 8,
            max_spill_rewrite_rounds: 4,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GreedyMachineAllocation {
    pub assignments: BTreeMap<u32, PhysReg>,
    pub spilled: Vec<MachineVRegId>,
    pub split_plans: Vec<MachineSplitPlan>,
    pub stats: GreedyMachineAllocationStats,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GreedyMachineAllocationStats {
    pub allocated: usize,
    pub spilled: usize,
    pub evicted: usize,
    pub rewrite_rounds: usize,
    pub reloads_inserted: usize,
    pub spill_stores_inserted: usize,
    pub rematerialized_inserted: usize,
    pub call_split_candidates: usize,
    pub call_split_plans: usize,
    pub call_split_rollbacks: usize,
    pub call_split_rejected_not_call_crossing: usize,
    pub call_split_rejected_multi_def: usize,
    pub call_split_rejected_call_count: usize,
    pub call_split_rejected_def_not_before_call: usize,
    pub call_split_rejected_cfg_shape: usize,
    pub call_split_rejected_use_shape: usize,
    pub call_split_rejected_no_post_call_use: usize,
    pub live_range_splits: usize,
    pub compact_gpr_assignments: usize,
    pub coalesced_copies: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MachineSplitPlan {
    pub vreg: MachineVRegId,
    pub reason: MachineSplitReason,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MachineSplitReason {
    RegisterClassExhausted,
    EvictionCascadeLimit,
    FixedRegisterInterference,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct QueueItem {
    priority: MachineSpillPriority,
    vreg: MachineVRegId,
    cascade: u32,
}

impl Ord for QueueItem {
    fn cmp(&self, other: &Self) -> Ordering {
        self.priority
            .cmp(&other.priority)
            .then_with(|| other.cascade.cmp(&self.cascade))
            .then_with(|| other.vreg.raw().cmp(&self.vreg.raw()))
    }
}

impl PartialOrd for QueueItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MachineRegAllocFeatures {
    pub weighted_access_count: u32,
    pub access_count: u32,
    pub segment_count: u32,
    pub length: u32,
    pub crosses_call: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MachineSpillPriority {
    pub spill_weight: u32,
    pub weighted_access_count: u32,
    pub access_count: u32,
    pub segment_count: u32,
    pub length: u32,
    pub crosses_call: bool,
}

impl Ord for MachineSpillPriority {
    fn cmp(&self, other: &Self) -> Ordering {
        self.spill_weight
            .cmp(&other.spill_weight)
            .then_with(|| self.weighted_access_count.cmp(&other.weighted_access_count))
            .then_with(|| self.access_count.cmp(&other.access_count))
            .then_with(|| self.segment_count.cmp(&other.segment_count))
            .then_with(|| self.crosses_call.cmp(&other.crosses_call))
            .then_with(|| other.length.cmp(&self.length))
    }
}

impl PartialOrd for MachineSpillPriority {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

pub trait MachineSpillCostModel {
    fn priority(&self, features: MachineRegAllocFeatures) -> MachineSpillPriority;
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HeuristicMachineSpillCostModel;

impl MachineSpillCostModel for HeuristicMachineSpillCostModel {
    fn priority(&self, features: MachineRegAllocFeatures) -> MachineSpillPriority {
        MachineSpillPriority {
            spill_weight: features.weighted_access_count.saturating_mul(1024) / features.length,
            weighted_access_count: features.weighted_access_count,
            access_count: features.access_count,
            segment_count: features.segment_count,
            length: features.length,
            crosses_call: features.crosses_call,
        }
    }
}

pub struct GreedyMachineAllocator<M = HeuristicMachineSpillCostModel> {
    target: Rv64GcTarget,
    config: GreedyMachineAllocatorConfig,
    spill_cost_model: M,
}

impl GreedyMachineAllocator<HeuristicMachineSpillCostModel> {
    pub fn new(target: Rv64GcTarget, config: GreedyMachineAllocatorConfig) -> Self {
        Self::with_spill_cost_model(target, config, HeuristicMachineSpillCostModel)
    }
}

impl<M: MachineSpillCostModel> GreedyMachineAllocator<M> {
    pub fn with_spill_cost_model(
        target: Rv64GcTarget,
        config: GreedyMachineAllocatorConfig,
        spill_cost_model: M,
    ) -> Self {
        Self {
            target,
            config,
            spill_cost_model,
        }
    }

    pub fn allocate(&self, function: &MachineFunction) -> GreedyMachineAllocation {
        let mut rewritten = function.clone();
        self.allocate_in_place(&mut rewritten)
    }

    pub fn allocate_in_place(&self, function: &mut MachineFunction) -> GreedyMachineAllocation {
        let trace = std::env::var_os("STARLIGHT_MACHINE_GREEDY_TRACE").is_some();
        let mut stage_start = Instant::now();
        let coalesce_stats = coalesce_machine_copies(function);
        if trace {
            trace_greedy_stage(function, "coalesce", stage_start);
        }
        stage_start = Instant::now();
        let mut final_allocation = self.allocate_without_rewrite(function);
        if trace {
            trace_greedy_stage(function, "allocate-initial", stage_start);
        }
        let mut rewrite_rounds = 0usize;
        let mut reloads_inserted = 0usize;
        let mut spill_stores_inserted = 0usize;
        let mut rematerialized_inserted = 0usize;
        let mut live_range_splits = 0usize;
        let mut call_split_stats = GreedyMachineAllocationStats::default();
        while !final_allocation.spilled.is_empty()
            && rewrite_rounds < self.config.max_spill_rewrite_rounds
        {
            let before_split = function.clone();
            stage_start = Instant::now();
            let split = split_machine_live_ranges_around_calls(function, &final_allocation.spilled);
            if trace {
                trace_greedy_stage(function, "split-around-calls", stage_start);
            }
            record_call_split_stats(&mut call_split_stats, &split);
            if !split.new_vregs.is_empty() {
                stage_start = Instant::now();
                let split_allocation = self.allocate_without_rewrite(function);
                if trace {
                    trace_greedy_stage(function, "allocate-after-split", stage_start);
                }
                if split_allocation.spilled.is_empty() {
                    rewrite_rounds += 1;
                    live_range_splits += split.splits_inserted;
                    reloads_inserted += split.loads_inserted;
                    spill_stores_inserted += split.stores_inserted;
                    final_allocation = split_allocation;
                    continue;
                }
                call_split_stats.call_split_rollbacks += split.splits_inserted;
                *function = before_split;
            }

            stage_start = Instant::now();
            let rewrite = rewrite_machine_spills(function, &final_allocation.spilled);
            if trace {
                trace_greedy_stage(function, "rewrite-spills", stage_start);
            }
            if rewrite.new_vregs.is_empty() {
                break;
            }
            rewrite_rounds += 1;
            reloads_inserted += rewrite.loads_inserted;
            spill_stores_inserted += rewrite.stores_inserted;
            rematerialized_inserted += rewrite.rematerialized_inserted;
            stage_start = Instant::now();
            final_allocation = self.allocate_without_rewrite(function);
            if trace {
                trace_greedy_stage(function, "allocate-after-rewrite", stage_start);
            }
        }
        final_allocation.stats.rewrite_rounds = rewrite_rounds;
        final_allocation.stats.reloads_inserted = reloads_inserted;
        final_allocation.stats.spill_stores_inserted = spill_stores_inserted;
        final_allocation.stats.rematerialized_inserted = rematerialized_inserted;
        final_allocation.stats.live_range_splits = live_range_splits;
        final_allocation.stats.coalesced_copies = coalesce_stats.merged_pairs;
        final_allocation.stats.call_split_candidates = call_split_stats.call_split_candidates;
        final_allocation.stats.call_split_plans = call_split_stats.call_split_plans;
        final_allocation.stats.call_split_rollbacks = call_split_stats.call_split_rollbacks;
        final_allocation.stats.call_split_rejected_not_call_crossing =
            call_split_stats.call_split_rejected_not_call_crossing;
        final_allocation.stats.call_split_rejected_multi_def =
            call_split_stats.call_split_rejected_multi_def;
        final_allocation.stats.call_split_rejected_call_count =
            call_split_stats.call_split_rejected_call_count;
        final_allocation
            .stats
            .call_split_rejected_def_not_before_call =
            call_split_stats.call_split_rejected_def_not_before_call;
        final_allocation.stats.call_split_rejected_cfg_shape =
            call_split_stats.call_split_rejected_cfg_shape;
        final_allocation.stats.call_split_rejected_use_shape =
            call_split_stats.call_split_rejected_use_shape;
        final_allocation.stats.call_split_rejected_no_post_call_use =
            call_split_stats.call_split_rejected_no_post_call_use;
        final_allocation
    }

    fn allocate_without_rewrite(&self, function: &MachineFunction) -> GreedyMachineAllocation {
        let trace = std::env::var_os("STARLIGHT_MACHINE_GREEDY_TRACE").is_some();
        let mut stage_start = Instant::now();
        let liveness = analyze_machine_liveness(function);
        if trace {
            trace_greedy_stage(function, "liveness", stage_start);
        }
        stage_start = Instant::now();
        let block_frequency = estimate_machine_block_frequency(function);
        if trace {
            trace_greedy_stage(function, "block-frequency", stage_start);
        }
        stage_start = Instant::now();
        let copy_affinity = MachineCopyAffinity::new(function);
        if trace {
            trace_greedy_stage(function, "copy-affinity", stage_start);
        }
        stage_start = Instant::now();
        let mut matrix = MachineAllocationMatrix::new(self.target, &liveness);
        if trace {
            trace_greedy_stage(function, "allocation-matrix", stage_start);
        }
        stage_start = Instant::now();
        let mut queue = BinaryHeap::new();
        for interval in liveness.intervals.values() {
            if interval.segments.is_empty() {
                continue;
            }
            queue.push(QueueItem {
                priority: self.interval_priority(interval, &block_frequency),
                vreg: interval.vreg,
                cascade: 0,
            });
        }
        if trace {
            trace_greedy_stage(function, "queue", stage_start);
        }

        let mut spilled = Vec::new();
        let mut split_plans = Vec::new();
        let mut stats = GreedyMachineAllocationStats::default();
        let mut popped = 0usize;
        stage_start = Instant::now();
        while let Some(item) = queue.pop() {
            popped += 1;
            if trace && popped % 1000 == 0 {
                eprintln!(
                    "machine-greedy-trace\t{}\tallocate-loop\t{}us\tpopped={}\tremaining={}\tassigned={}\tspilled={}",
                    function.name,
                    stage_start.elapsed().as_micros(),
                    popped,
                    queue.len(),
                    matrix.assignment_count(),
                    spilled.len(),
                );
            }
            if matrix.assigned_reg(item.vreg).is_some() {
                continue;
            }
            let Some(interval) = liveness.intervals.get(&item.vreg.raw()) else {
                continue;
            };
            if let Some(reg) = self.choose_register(interval, &matrix, &copy_affinity) {
                if matrix.assign(item.vreg, reg).is_ok() {
                    continue;
                }
            }

            if self.config.enable_eviction && function.vregs.len() <= 4096 {
                match self.try_evict_and_assign(
                    interval,
                    item,
                    &mut matrix,
                    &liveness.intervals,
                    &block_frequency,
                ) {
                    EvictionOutcome::Assigned { evicted } => {
                        stats.evicted += evicted.len();
                        for vreg in evicted {
                            let Some(interval) = liveness.intervals.get(&vreg.raw()) else {
                                continue;
                            };
                            queue.push(QueueItem {
                                priority: self.interval_priority(interval, &block_frequency),
                                vreg,
                                cascade: item.cascade + 1,
                            });
                        }
                        continue;
                    }
                    EvictionOutcome::CascadeLimit => {
                        spilled.push(item.vreg);
                        split_plans.push(MachineSplitPlan {
                            vreg: item.vreg,
                            reason: MachineSplitReason::EvictionCascadeLimit,
                        });
                        continue;
                    }
                    EvictionOutcome::NoCandidate => {}
                }
            }

            spilled.push(item.vreg);
            split_plans.push(MachineSplitPlan {
                vreg: item.vreg,
                reason: self.spill_reason(interval, &matrix),
            });
        }
        if trace {
            trace_greedy_stage(function, "allocate-loop-finish", stage_start);
        }

        let assignments = liveness
            .intervals
            .keys()
            .filter_map(|raw| {
                let vreg = MachineVRegId::from_raw(*raw);
                matrix.assigned_reg(vreg).map(|reg| (*raw, reg))
            })
            .collect::<BTreeMap<_, _>>();
        spilled.sort_by_key(|vreg| vreg.raw());
        spilled.dedup_by_key(|vreg| vreg.raw());
        split_plans.sort_by_key(|plan| plan.vreg.raw());
        split_plans.dedup_by_key(|plan| plan.vreg.raw());

        stats.allocated = assignments.len();
        stats.spilled = spilled.len();
        stats.compact_gpr_assignments = assignments
            .values()
            .filter(|reg| self.target.is_compressed_allocatable_gpr(**reg))
            .count();

        GreedyMachineAllocation {
            assignments,
            spilled,
            split_plans,
            stats,
        }
    }

    fn try_evict_and_assign(
        &self,
        interval: &MachineLiveInterval,
        item: QueueItem,
        matrix: &mut MachineAllocationMatrix<'_>,
        intervals: &BTreeMap<u32, MachineLiveInterval>,
        block_frequency: &MachineBlockFrequency,
    ) -> EvictionOutcome {
        if item.cascade >= self.config.max_eviction_cascade {
            return EvictionOutcome::CascadeLimit;
        }
        let mut candidates = self
            .target
            .allocatable_regs(interval.class)
            .iter()
            .copied()
            .enumerate()
            .filter_map(|(index, reg)| {
                let interferences = matrix.interferences(interval, reg);
                if interferences.is_empty() {
                    return None;
                }
                let evicted = collect_evictable_vregs(
                    interval,
                    &interferences,
                    intervals,
                    self,
                    block_frequency,
                )?;
                if evicted.is_empty() {
                    return None;
                }
                Some((
                    evicted.len(),
                    self.register_rank(interval, reg, index),
                    reg,
                    evicted,
                ))
            })
            .collect::<Vec<_>>();
        candidates.sort_by_key(|(evicted_count, rank, _, _)| (*evicted_count, *rank));
        let Some((_, _, reg, evicted)) = candidates.into_iter().next() else {
            return EvictionOutcome::NoCandidate;
        };

        let evicted = evicted.into_iter().collect::<Vec<_>>();
        for vreg in &evicted {
            matrix.unassign(*vreg);
        }
        if matrix.assign(interval.vreg, reg).is_err() {
            return EvictionOutcome::NoCandidate;
        }
        EvictionOutcome::Assigned { evicted }
    }

    fn spill_reason(
        &self,
        interval: &MachineLiveInterval,
        matrix: &MachineAllocationMatrix<'_>,
    ) -> MachineSplitReason {
        let mut saw_fixed = false;
        for reg in self.target.allocatable_regs(interval.class) {
            let interferences = matrix.interferences(interval, *reg);
            if interferences.iter().any(|interference| {
                matches!(
                    interference,
                    MachineAllocationInterference::FixedUse { .. }
                        | MachineAllocationInterference::FixedDef { .. }
                        | MachineAllocationInterference::CallerSavedAcrossCall { .. }
                )
            }) {
                saw_fixed = true;
            }
        }
        if saw_fixed {
            MachineSplitReason::FixedRegisterInterference
        } else {
            MachineSplitReason::RegisterClassExhausted
        }
    }

    fn choose_register(
        &self,
        interval: &MachineLiveInterval,
        matrix: &MachineAllocationMatrix<'_>,
        copy_affinity: &MachineCopyAffinity,
    ) -> Option<PhysReg> {
        let mut candidates = self
            .target
            .allocatable_regs(interval.class)
            .iter()
            .copied()
            .enumerate()
            .filter(|(_, reg)| matrix.can_assign(interval, *reg))
            .collect::<Vec<_>>();
        candidates.sort_by(|(lhs_index, lhs), (rhs_index, rhs)| {
            let lhs_affinity = copy_affinity.assigned_weight(interval.vreg, *lhs, matrix);
            let rhs_affinity = copy_affinity.assigned_weight(interval.vreg, *rhs, matrix);
            rhs_affinity.cmp(&lhs_affinity).then_with(|| {
                self.register_rank(interval, *lhs, *lhs_index)
                    .cmp(&self.register_rank(interval, *rhs, *rhs_index))
            })
        });
        candidates.first().map(|(_, reg)| *reg)
    }

    fn register_rank(
        &self,
        interval: &MachineLiveInterval,
        reg: PhysReg,
        target_order: usize,
    ) -> (u8, u8, usize) {
        let prefer_compact = self.config.prefer_compressed_regs
            && interval.class == RegClass::Int
            && interval_is_small_enough_for_compact_bias(interval);
        let compact_penalty = if self.config.prefer_compressed_regs
            && prefer_compact
            && self.target.is_compressed_allocatable_gpr(reg)
        {
            0
        } else if prefer_compact {
            1
        } else {
            0
        };
        let caller_penalty = if super::is_callee_saved(reg) { 1 } else { 0 };
        (compact_penalty, caller_penalty, target_order)
    }
}

fn trace_greedy_stage(function: &MachineFunction, stage: &str, start: Instant) {
    let insts = function
        .blocks
        .iter()
        .map(|(_, block)| block.insts.len())
        .sum::<usize>();
    eprintln!(
        "machine-greedy-trace\t{}\t{}\t{}us\tblocks={}\tinsts={}\tvregs={}",
        function.name,
        stage,
        start.elapsed().as_micros(),
        function.blocks.len(),
        insts,
        function.vregs.len(),
    );
}

fn record_call_split_stats(
    stats: &mut GreedyMachineAllocationStats,
    split: &super::MachineLiveRangeSplitResult,
) {
    stats.call_split_candidates += split.candidates_seen;
    stats.call_split_plans += split.plans_built;
    stats.call_split_rejected_not_call_crossing += split.rejected_not_call_crossing;
    stats.call_split_rejected_multi_def += split.rejected_multi_def;
    stats.call_split_rejected_call_count += split.rejected_call_count;
    stats.call_split_rejected_def_not_before_call += split.rejected_def_not_before_call;
    stats.call_split_rejected_cfg_shape += split.rejected_cfg_shape;
    stats.call_split_rejected_use_shape += split.rejected_use_shape;
    stats.call_split_rejected_no_post_call_use += split.rejected_no_post_call_use;
}

enum EvictionOutcome {
    Assigned { evicted: Vec<MachineVRegId> },
    CascadeLimit,
    NoCandidate,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CopyAffinityTarget {
    VReg(MachineVRegId),
    Phys(PhysReg),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CopyAffinityEdge {
    target: CopyAffinityTarget,
    weight: u32,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct MachineCopyAffinity {
    edges: BTreeMap<u32, Vec<CopyAffinityEdge>>,
}

impl MachineCopyAffinity {
    fn new(function: &MachineFunction) -> Self {
        let mut affinity = Self::default();
        for (_, block) in function.blocks.iter() {
            for inst in &block.insts {
                match inst.opcode {
                    MachineOpcode::Pseudo(PseudoOpcode::Copy) => {
                        if let [dst, src] = inst.operands.as_slice() {
                            affinity.add_copy(function, dst, src);
                        }
                    }
                    MachineOpcode::Pseudo(PseudoOpcode::ParallelCopy) => {
                        for pair in inst.operands.chunks(2) {
                            if let [dst, src] = pair {
                                affinity.add_copy(function, dst, src);
                            }
                        }
                    }
                    MachineOpcode::Rv(_) | MachineOpcode::Pseudo(_) => {}
                }
            }
        }
        affinity
    }

    fn assigned_weight(
        &self,
        vreg: MachineVRegId,
        reg: PhysReg,
        matrix: &MachineAllocationMatrix<'_>,
    ) -> u32 {
        let Some(edges) = self.edges.get(&vreg.raw()) else {
            return 0;
        };
        edges.iter().fold(0u32, |total, edge| {
            let matched = match edge.target {
                CopyAffinityTarget::VReg(other) => matrix.assigned_reg(other) == Some(reg),
                CopyAffinityTarget::Phys(phys) => phys == reg,
            };
            if matched {
                total.saturating_add(edge.weight)
            } else {
                total
            }
        })
    }

    fn add_copy(&mut self, function: &MachineFunction, dst: &MachineOperand, src: &MachineOperand) {
        let (Some(dst), Some(src)) = (operand_reg(dst), operand_reg(src)) else {
            return;
        };
        if dst == src || reg_class(function, dst) != reg_class(function, src) {
            return;
        }
        match (dst, src) {
            (MachineReg::Virt(dst), MachineReg::Virt(src)) => {
                self.add_edge(dst, CopyAffinityTarget::VReg(src));
                self.add_edge(src, CopyAffinityTarget::VReg(dst));
            }
            (MachineReg::Virt(vreg), MachineReg::Phys(reg))
            | (MachineReg::Phys(reg), MachineReg::Virt(vreg)) => {
                self.add_edge(vreg, CopyAffinityTarget::Phys(reg));
            }
            (MachineReg::Phys(_), MachineReg::Phys(_)) => {}
        }
    }

    fn add_edge(&mut self, vreg: MachineVRegId, target: CopyAffinityTarget) {
        let edges = self.edges.entry(vreg.raw()).or_default();
        if let Some(edge) = edges.iter_mut().find(|edge| edge.target == target) {
            edge.weight = edge.weight.saturating_add(1);
        } else {
            edges.push(CopyAffinityEdge { target, weight: 1 });
        }
    }
}

fn operand_reg(operand: &MachineOperand) -> Option<MachineReg> {
    match operand {
        MachineOperand::Reg(reg) => Some(*reg),
        MachineOperand::Imm(_)
        | MachineOperand::Block(_)
        | MachineOperand::FrameIndex(_)
        | MachineOperand::Symbol(_)
        | MachineOperand::Label(_) => None,
    }
}

fn reg_class(function: &MachineFunction, reg: MachineReg) -> Option<RegClass> {
    match reg {
        MachineReg::Phys(reg) => Some(reg.class()),
        MachineReg::Virt(vreg) => function.vregs.get(vreg).map(|decl| decl.class),
    }
}

fn collect_evictable_vregs<M: MachineSpillCostModel>(
    interval: &MachineLiveInterval,
    interferences: &[MachineAllocationInterference],
    intervals: &BTreeMap<u32, MachineLiveInterval>,
    allocator: &GreedyMachineAllocator<M>,
    block_frequency: &MachineBlockFrequency,
) -> Option<Vec<MachineVRegId>> {
    let mut evicted = BTreeSet::<u32>::new();
    for interference in interferences {
        match interference {
            MachineAllocationInterference::AssignedVReg { vreg, .. } => {
                let occupant = intervals.get(&vreg.raw())?;
                if !allocator.occupant_can_be_evicted(interval, occupant, block_frequency) {
                    return None;
                }
                evicted.insert(vreg.raw());
            }
            MachineAllocationInterference::FixedUse { .. }
            | MachineAllocationInterference::FixedDef { .. }
            | MachineAllocationInterference::CallerSavedAcrossCall { .. }
            | MachineAllocationInterference::ReservedReg { .. }
            | MachineAllocationInterference::WrongClass { .. } => return None,
        }
    }
    if evicted.is_empty() {
        None
    } else {
        Some(evicted.into_iter().map(MachineVRegId::from_raw).collect())
    }
}

impl<M: MachineSpillCostModel> GreedyMachineAllocator<M> {
    fn occupant_can_be_evicted(
        &self,
        current: &MachineLiveInterval,
        occupant: &MachineLiveInterval,
        block_frequency: &MachineBlockFrequency,
    ) -> bool {
        self.interval_priority(current, block_frequency)
            > self.interval_priority(occupant, block_frequency)
    }

    fn interval_priority(
        &self,
        interval: &MachineLiveInterval,
        block_frequency: &MachineBlockFrequency,
    ) -> MachineSpillPriority {
        self.spill_cost_model
            .priority(regalloc_features(interval, block_frequency))
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct MachineBlockFrequency {
    weights: BTreeMap<u32, u32>,
}

impl MachineBlockFrequency {
    fn weight(&self, slot: SlotIndex) -> u32 {
        self.weights.get(&slot.block.raw()).copied().unwrap_or(1)
    }
}

fn estimate_machine_block_frequency(function: &MachineFunction) -> MachineBlockFrequency {
    if function.blocks.len() > 2048 {
        return uniform_machine_block_frequency(function);
    }

    let successors = machine_successors(function);
    let predecessors = machine_predecessors(function, &successors);
    let reachable = reachable_machine_blocks(function, &successors);
    let dominators = machine_dominators(function, &predecessors, &reachable);
    let mut loop_depths = BTreeMap::<u32, u32>::new();
    let mut seen_loops = BTreeSet::<Vec<u32>>::new();

    for (latch_raw, targets) in &successors {
        let latch = MachineBlockId::from_raw(*latch_raw);
        for header in targets {
            if !dominates(&dominators, *header, latch) {
                continue;
            }
            let loop_blocks = natural_machine_loop_blocks(*header, latch, &predecessors);
            let signature = loop_blocks.iter().copied().collect::<Vec<_>>();
            if !seen_loops.insert(signature) {
                continue;
            }
            for block in loop_blocks {
                *loop_depths.entry(block).or_insert(0) += 1;
            }
        }
    }

    let weights = function
        .blocks
        .iter()
        .map(|(block, _)| {
            (
                block.raw(),
                loop_depth_weight(loop_depths.get(&block.raw()).copied().unwrap_or(0)),
            )
        })
        .collect();

    MachineBlockFrequency { weights }
}

fn uniform_machine_block_frequency(function: &MachineFunction) -> MachineBlockFrequency {
    MachineBlockFrequency {
        weights: function
            .blocks
            .iter()
            .map(|(block, _)| (block.raw(), 1))
            .collect(),
    }
}

fn machine_successors(function: &MachineFunction) -> BTreeMap<u32, Vec<MachineBlockId>> {
    function
        .blocks
        .iter()
        .map(|(block_id, block)| (block_id.raw(), function.block_successors(block)))
        .collect()
}

fn machine_predecessors(
    function: &MachineFunction,
    successors: &BTreeMap<u32, Vec<MachineBlockId>>,
) -> BTreeMap<u32, Vec<MachineBlockId>> {
    let mut predecessors = function
        .blocks
        .iter()
        .map(|(block_id, _)| (block_id.raw(), Vec::new()))
        .collect::<BTreeMap<_, _>>();
    for (block_raw, targets) in successors {
        let block = MachineBlockId::from_raw(*block_raw);
        for target in targets {
            predecessors.entry(target.raw()).or_default().push(block);
        }
    }
    predecessors
}

fn reachable_machine_blocks(
    function: &MachineFunction,
    successors: &BTreeMap<u32, Vec<MachineBlockId>>,
) -> BTreeSet<u32> {
    let mut reachable = BTreeSet::new();
    let mut stack = vec![function.entry];
    while let Some(block) = stack.pop() {
        if !reachable.insert(block.raw()) {
            continue;
        }
        if let Some(targets) = successors.get(&block.raw()) {
            stack.extend(targets.iter().copied());
        }
    }
    reachable
}

fn machine_dominators(
    function: &MachineFunction,
    predecessors: &BTreeMap<u32, Vec<MachineBlockId>>,
    reachable: &BTreeSet<u32>,
) -> BTreeMap<u32, BTreeSet<u32>> {
    let mut dominators = BTreeMap::new();
    for (block_id, _) in function.blocks.iter() {
        let block_raw = block_id.raw();
        if block_id == function.entry {
            dominators.insert(block_raw, BTreeSet::from([block_raw]));
        } else if reachable.contains(&block_raw) {
            dominators.insert(block_raw, reachable.clone());
        } else {
            dominators.insert(block_raw, BTreeSet::from([block_raw]));
        }
    }

    loop {
        let mut changed = false;
        for block_raw in reachable.iter().copied() {
            if block_raw == function.entry.raw() {
                continue;
            }
            let reachable_preds = predecessors
                .get(&block_raw)
                .into_iter()
                .flatten()
                .filter(|pred| reachable.contains(&pred.raw()))
                .collect::<Vec<_>>();

            let mut next = if reachable_preds.is_empty() {
                BTreeSet::new()
            } else {
                reachable.clone()
            };
            for pred in reachable_preds {
                let Some(pred_dominators) = dominators.get(&pred.raw()) else {
                    continue;
                };
                next = next
                    .intersection(pred_dominators)
                    .copied()
                    .collect::<BTreeSet<_>>();
            }
            next.insert(block_raw);

            if dominators.get(&block_raw) != Some(&next) {
                dominators.insert(block_raw, next);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    dominators
}

fn dominates(
    dominators: &BTreeMap<u32, BTreeSet<u32>>,
    dominator: MachineBlockId,
    block: MachineBlockId,
) -> bool {
    dominators
        .get(&block.raw())
        .is_some_and(|blocks| blocks.contains(&dominator.raw()))
}

fn natural_machine_loop_blocks(
    header: MachineBlockId,
    latch: MachineBlockId,
    predecessors: &BTreeMap<u32, Vec<MachineBlockId>>,
) -> BTreeSet<u32> {
    let mut loop_blocks = BTreeSet::from([header.raw()]);
    let mut stack = vec![latch];
    while let Some(block) = stack.pop() {
        if !loop_blocks.insert(block.raw()) {
            continue;
        }
        if let Some(preds) = predecessors.get(&block.raw()) {
            stack.extend(preds.iter().copied());
        }
    }
    loop_blocks
}

fn loop_depth_weight(depth: u32) -> u32 {
    10u32.saturating_pow(depth.min(4))
}

fn regalloc_features(
    interval: &MachineLiveInterval,
    block_frequency: &MachineBlockFrequency,
) -> MachineRegAllocFeatures {
    let length = interval_length(interval).max(1);
    let access_count = interval.uses.len().saturating_add(interval.defs.len()) as u32;
    let weighted_access_count = interval
        .uses
        .iter()
        .chain(interval.defs.iter())
        .map(|slot| block_frequency.weight(*slot))
        .fold(0u32, u32::saturating_add);
    MachineRegAllocFeatures {
        weighted_access_count,
        access_count,
        segment_count: interval.segments.len() as u32,
        length,
        crosses_call: interval.crosses_call,
    }
}

fn interval_is_small_enough_for_compact_bias(interval: &MachineLiveInterval) -> bool {
    let access_count = interval.uses.len().saturating_add(interval.defs.len()) as u32;
    !interval.crosses_call && access_count <= 4 && interval_length(interval) <= 24
}

fn interval_length(interval: &MachineLiveInterval) -> u32 {
    let mut total = 0u32;
    for segment in &interval.segments {
        total += segment
            .end
            .inst
            .saturating_sub(segment.start.inst)
            .saturating_add(1);
    }
    total
}

#[cfg(test)]
mod tests {
    use crate::hir::symbol::SymbolId;

    use super::super::target::{A0, A1, A2, A3, A4, A5, A6, A7, S1, T0, T1, T2, T3, T4, T5, ZERO};
    use super::super::{
        MachineFunction, MachineInst, MachineOpcode, MachineOperand, MachineReg, PseudoOpcode,
        RegClass, Rv64GcTarget, RvOpcode,
    };
    use super::*;

    #[derive(Debug, Clone, Copy)]
    struct ColdFirstCostModel;

    impl MachineSpillCostModel for ColdFirstCostModel {
        fn priority(&self, features: MachineRegAllocFeatures) -> MachineSpillPriority {
            MachineSpillPriority {
                spill_weight: u32::MAX - features.weighted_access_count,
                weighted_access_count: u32::MAX - features.weighted_access_count,
                access_count: u32::MAX - features.access_count,
                segment_count: features.segment_count,
                length: features.length,
                crosses_call: features.crosses_call,
            }
        }
    }

    #[test]
    fn allocates_non_overlapping_values_to_same_register() {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "reuse");
        let entry = function.entry;
        let first = function.add_vreg(RegClass::Int, None, Some("first".to_string()));
        let second = function.add_vreg(RegClass::Int, None, Some("second".to_string()));
        let sink = function.add_vreg(RegClass::Int, None, Some("sink".to_string()));
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                vec![
                    MachineOperand::reg(MachineReg::virt(sink)),
                    MachineOperand::imm(0),
                ],
            ),
        );
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                vec![
                    MachineOperand::reg(MachineReg::virt(first)),
                    MachineOperand::imm(1),
                ],
            ),
        );
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Addw),
                vec![
                    MachineOperand::reg(MachineReg::virt(sink)),
                    MachineOperand::reg(MachineReg::virt(sink)),
                    MachineOperand::reg(MachineReg::virt(first)),
                ],
            ),
        );
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                vec![
                    MachineOperand::reg(MachineReg::virt(second)),
                    MachineOperand::imm(2),
                ],
            ),
        );
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Addw),
                vec![
                    MachineOperand::reg(MachineReg::virt(sink)),
                    MachineOperand::reg(MachineReg::virt(sink)),
                    MachineOperand::reg(MachineReg::virt(second)),
                ],
            ),
        );

        let allocation = GreedyMachineAllocator::new(
            Rv64GcTarget::default(),
            GreedyMachineAllocatorConfig::default(),
        )
        .allocate(&function);

        assert_eq!(allocation.spilled.len(), 0);
        assert_eq!(
            allocation.assignments.get(&first.raw()),
            allocation.assignments.get(&second.raw())
        );
    }

    #[test]
    fn avoids_fixed_registers_for_call_crossing_value() {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "call");
        let entry = function.entry;
        let value = function.add_vreg(RegClass::Int, None, Some("value".to_string()));
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                vec![
                    MachineOperand::reg(MachineReg::virt(value)),
                    MachineOperand::imm(1),
                ],
            ),
        );
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::Call),
                vec![MachineOperand::Symbol(SymbolId::from_raw(1))],
            )
            .with_implicits(vec![A0, A1, A2, T0], vec![A0, A1, A2, T0]),
        );
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::Copy),
                vec![
                    MachineOperand::reg(MachineReg::phys(A1)),
                    MachineOperand::reg(MachineReg::virt(value)),
                ],
            ),
        );

        let allocation = GreedyMachineAllocator::new(
            Rv64GcTarget::default(),
            GreedyMachineAllocatorConfig::default(),
        )
        .allocate(&function);

        assert_ne!(allocation.assignments.get(&value.raw()), Some(&A0));
        assert_ne!(allocation.assignments.get(&value.raw()), Some(&A1));
        assert_ne!(allocation.assignments.get(&value.raw()), Some(&A2));
        assert_ne!(allocation.assignments.get(&value.raw()), Some(&T0));
    }

    #[test]
    fn prefers_compressed_gpr_when_available() {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "compact");
        let entry = function.entry;
        let value = function.add_vreg(RegClass::Int, None, Some("value".to_string()));
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                vec![
                    MachineOperand::reg(MachineReg::virt(value)),
                    MachineOperand::imm(1),
                ],
            ),
        );

        let allocation = GreedyMachineAllocator::new(
            Rv64GcTarget::default(),
            GreedyMachineAllocatorConfig::default(),
        )
        .allocate(&function);

        assert_eq!(allocation.assignments.get(&value.raw()), Some(&A0));
        assert_eq!(allocation.stats.compact_gpr_assignments, 1);
    }

    #[test]
    fn reports_spills_when_register_class_is_exhausted() {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "spills");
        let entry = function.entry;
        let mut values = Vec::new();
        for index in 0..28 {
            let value = function.add_vreg(RegClass::Int, None, Some(format!("v{index}")));
            values.push(value);
            function.append_inst(
                entry,
                MachineInst::new(
                    MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                    vec![
                        MachineOperand::reg(MachineReg::virt(value)),
                        MachineOperand::imm(index),
                    ],
                ),
            );
        }
        let acc = function.add_vreg(RegClass::Int, None, Some("acc".to_string()));
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                vec![
                    MachineOperand::reg(MachineReg::virt(acc)),
                    MachineOperand::imm(0),
                ],
            ),
        );
        for value in values {
            function.append_inst(
                entry,
                MachineInst::new(
                    MachineOpcode::Rv(RvOpcode::Addw),
                    vec![
                        MachineOperand::reg(MachineReg::virt(acc)),
                        MachineOperand::reg(MachineReg::virt(acc)),
                        MachineOperand::reg(MachineReg::virt(value)),
                    ],
                ),
            );
        }

        let allocation = GreedyMachineAllocator::new(
            Rv64GcTarget::default(),
            GreedyMachineAllocatorConfig {
                max_spill_rewrite_rounds: 0,
                ..GreedyMachineAllocatorConfig::default()
            },
        )
        .allocate(&function);

        assert!(!allocation.spilled.is_empty());
        assert_eq!(allocation.stats.spilled, allocation.spilled.len());
    }

    #[test]
    fn rewrite_loop_eliminates_simple_register_pressure_spills() {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "rewrite_loop");
        let entry = function.entry;
        let mut values = Vec::new();
        for index in 0..28 {
            let value = function.add_vreg(RegClass::Int, None, Some(format!("v{index}")));
            values.push(value);
            function.append_inst(
                entry,
                MachineInst::new(
                    MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                    vec![
                        MachineOperand::reg(MachineReg::virt(value)),
                        MachineOperand::imm(index),
                    ],
                ),
            );
        }
        let acc = function.add_vreg(RegClass::Int, None, Some("acc".to_string()));
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                vec![
                    MachineOperand::reg(MachineReg::virt(acc)),
                    MachineOperand::imm(0),
                ],
            ),
        );
        for value in values {
            function.append_inst(
                entry,
                MachineInst::new(
                    MachineOpcode::Rv(RvOpcode::Addw),
                    vec![
                        MachineOperand::reg(MachineReg::virt(acc)),
                        MachineOperand::reg(MachineReg::virt(acc)),
                        MachineOperand::reg(MachineReg::virt(value)),
                    ],
                ),
            );
        }

        let allocation = GreedyMachineAllocator::new(
            Rv64GcTarget::default(),
            GreedyMachineAllocatorConfig::default(),
        )
        .allocate(&function);

        assert!(allocation.spilled.is_empty());
        assert!(allocation.stats.rewrite_rounds > 0);
        assert!(allocation.stats.rematerialized_inserted > 0);
        assert!(
            allocation.stats.reloads_inserted
                + allocation.stats.spill_stores_inserted
                + allocation.stats.rematerialized_inserted
                > 0
        );
    }

    #[test]
    fn split_around_call_eliminates_simple_call_pressure_spill() {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "call_split");
        let entry = function.entry;
        let mut values = Vec::new();
        for index in 0..12 {
            let value = function.add_vreg(RegClass::Int, None, Some(format!("arg{index}")));
            values.push(value);
            function.append_inst(
                entry,
                MachineInst::new(
                    MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                    vec![
                        MachineOperand::reg(MachineReg::virt(value)),
                        MachineOperand::imm(index),
                    ],
                ),
            );
        }
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::Call),
                vec![MachineOperand::Symbol(SymbolId::from_raw(1))],
            )
            .with_implicits(Vec::new(), caller_clobbered_gprs()),
        );
        let sink = function.add_vreg(RegClass::Int, None, Some("sink".to_string()));
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                vec![
                    MachineOperand::reg(MachineReg::virt(sink)),
                    MachineOperand::imm(0),
                ],
            ),
        );
        for value in values {
            function.append_inst(
                entry,
                MachineInst::new(
                    MachineOpcode::Rv(RvOpcode::Addw),
                    vec![
                        MachineOperand::reg(MachineReg::virt(sink)),
                        MachineOperand::reg(MachineReg::virt(sink)),
                        MachineOperand::reg(MachineReg::virt(value)),
                    ],
                ),
            );
        }

        let no_rewrite = GreedyMachineAllocator::new(
            Rv64GcTarget::default(),
            GreedyMachineAllocatorConfig {
                max_spill_rewrite_rounds: 0,
                ..GreedyMachineAllocatorConfig::default()
            },
        )
        .allocate(&function);
        assert!(!no_rewrite.spilled.is_empty());

        let allocation = GreedyMachineAllocator::new(
            Rv64GcTarget::default(),
            GreedyMachineAllocatorConfig::default(),
        )
        .allocate_in_place(&mut function);

        assert!(allocation.spilled.is_empty());
        assert_eq!(allocation.stats.live_range_splits, 1);
        assert!(allocation.stats.call_split_candidates > 0);
        assert_eq!(allocation.stats.call_split_plans, 1);
        assert_eq!(allocation.stats.call_split_rollbacks, 0);
        assert_eq!(allocation.stats.reloads_inserted, 1);
        assert_eq!(allocation.stats.spill_stores_inserted, 1);
        assert!(function.blocks.iter().any(|(_, block)| {
            block.insts.iter().any(|inst| {
                matches!(
                    inst.opcode,
                    MachineOpcode::Pseudo(PseudoOpcode::SpillLoad | PseudoOpcode::SpillStore)
                )
            })
        }));
    }

    #[test]
    fn split_around_call_rolls_back_when_pressure_remains() {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "call_split_rollback");
        let entry = function.entry;
        let mut values = Vec::new();
        for index in 0..28 {
            let lhs = function.add_vreg(RegClass::Int, None, Some(format!("lhs{index}")));
            let rhs = function.add_vreg(RegClass::Int, None, Some(format!("rhs{index}")));
            function.append_inst(
                entry,
                MachineInst::new(
                    MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                    vec![
                        MachineOperand::reg(MachineReg::virt(lhs)),
                        MachineOperand::imm(index),
                    ],
                ),
            );
            function.append_inst(
                entry,
                MachineInst::new(
                    MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                    vec![
                        MachineOperand::reg(MachineReg::virt(rhs)),
                        MachineOperand::imm(1),
                    ],
                ),
            );
            let value = function.add_vreg(RegClass::Int, None, Some(format!("arg{index}")));
            values.push(value);
            function.append_inst(
                entry,
                MachineInst::new(
                    MachineOpcode::Rv(RvOpcode::Addw),
                    vec![
                        MachineOperand::reg(MachineReg::virt(value)),
                        MachineOperand::reg(MachineReg::virt(lhs)),
                        MachineOperand::reg(MachineReg::virt(rhs)),
                    ],
                ),
            );
        }
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::Call),
                vec![MachineOperand::Symbol(SymbolId::from_raw(1))],
            )
            .with_implicits(Vec::new(), caller_clobbered_gprs()),
        );
        let sink = function.add_vreg(RegClass::Int, None, Some("sink".to_string()));
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                vec![
                    MachineOperand::reg(MachineReg::virt(sink)),
                    MachineOperand::imm(0),
                ],
            ),
        );
        for value in values {
            function.append_inst(
                entry,
                MachineInst::new(
                    MachineOpcode::Rv(RvOpcode::Addw),
                    vec![
                        MachineOperand::reg(MachineReg::virt(sink)),
                        MachineOperand::reg(MachineReg::virt(sink)),
                        MachineOperand::reg(MachineReg::virt(value)),
                    ],
                ),
            );
        }

        let allocation = GreedyMachineAllocator::new(
            Rv64GcTarget::default(),
            GreedyMachineAllocatorConfig::default(),
        )
        .allocate_in_place(&mut function);

        assert!(allocation.spilled.is_empty());
        assert_eq!(allocation.stats.live_range_splits, 0);
        assert!(allocation.stats.call_split_candidates > 0);
        assert!(allocation.stats.call_split_plans > 0);
        assert!(allocation.stats.call_split_rollbacks > 0);
        assert!(allocation.stats.rewrite_rounds > 0);
        assert!(
            allocation.stats.rematerialized_inserted > 0
                || function.frame_objects.iter().any(|(_, object)| {
                    object
                        .name
                        .as_deref()
                        .is_some_and(|name| name.starts_with("spill_v"))
                })
        );
        assert!(function.frame_objects.iter().all(|(_, object)| {
            object
                .name
                .as_deref()
                .is_none_or(|name| !name.starts_with("split_v"))
        }));
    }

    #[test]
    fn allocate_in_place_leaves_rewritten_machine_function_for_emission() {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "in_place");
        let entry = function.entry;
        let mut values = Vec::new();
        for index in 0..28 {
            let value = function.add_vreg(RegClass::Int, None, Some(format!("v{index}")));
            values.push(value);
            function.append_inst(
                entry,
                MachineInst::new(
                    MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                    vec![
                        MachineOperand::reg(MachineReg::virt(value)),
                        MachineOperand::imm(index),
                    ],
                ),
            );
        }
        let acc = function.add_vreg(RegClass::Int, None, Some("acc".to_string()));
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                vec![
                    MachineOperand::reg(MachineReg::virt(acc)),
                    MachineOperand::imm(0),
                ],
            ),
        );
        for value in values {
            function.append_inst(
                entry,
                MachineInst::new(
                    MachineOpcode::Rv(RvOpcode::Addw),
                    vec![
                        MachineOperand::reg(MachineReg::virt(acc)),
                        MachineOperand::reg(MachineReg::virt(acc)),
                        MachineOperand::reg(MachineReg::virt(value)),
                    ],
                ),
            );
        }

        let allocation = GreedyMachineAllocator::new(
            Rv64GcTarget::default(),
            GreedyMachineAllocatorConfig::default(),
        )
        .allocate_in_place(&mut function);
        super::super::apply_machine_register_assignments(&mut function, &allocation.assignments);

        assert!(allocation.spilled.is_empty());
        assert!(allocation.stats.rewrite_rounds > 0);
        assert!(allocation.stats.rematerialized_inserted > 0 || !function.frame_objects.is_empty());
        assert!(function.blocks.iter().all(|(_, block)| {
            block.insts.iter().all(|inst| {
                inst.operands.iter().all(|operand| {
                    !matches!(operand, MachineOperand::Reg(MachineReg::Virt(vreg))
                        if allocation.assignments.contains_key(&vreg.raw()))
                })
            })
        }));
    }

    #[test]
    fn can_disable_compressed_preference() {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "no_compact");
        let entry = function.entry;
        let value = function.add_vreg(RegClass::Int, None, Some("value".to_string()));
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                vec![
                    MachineOperand::reg(MachineReg::virt(value)),
                    MachineOperand::imm(1),
                ],
            ),
        );

        let allocation = GreedyMachineAllocator::new(
            Rv64GcTarget::default(),
            GreedyMachineAllocatorConfig {
                prefer_compressed_regs: false,
                ..GreedyMachineAllocatorConfig::default()
            },
        )
        .allocate(&function);

        assert_eq!(allocation.assignments.get(&value.raw()), Some(&T0));
        assert_ne!(allocation.assignments.get(&value.raw()), Some(&S1));
    }

    #[test]
    fn compact_preference_does_not_override_hot_interval_order() {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "hot");
        let entry = function.entry;
        let value = function.add_vreg(RegClass::Int, None, Some("value".to_string()));
        let acc = function.add_vreg(RegClass::Int, None, Some("acc".to_string()));
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                vec![
                    MachineOperand::reg(MachineReg::virt(value)),
                    MachineOperand::imm(1),
                ],
            ),
        );
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                vec![
                    MachineOperand::reg(MachineReg::virt(acc)),
                    MachineOperand::imm(0),
                ],
            ),
        );
        for _ in 0..8 {
            function.append_inst(
                entry,
                MachineInst::new(
                    MachineOpcode::Rv(RvOpcode::Addw),
                    vec![
                        MachineOperand::reg(MachineReg::virt(acc)),
                        MachineOperand::reg(MachineReg::virt(acc)),
                        MachineOperand::reg(MachineReg::virt(value)),
                    ],
                ),
            );
        }

        let allocation = GreedyMachineAllocator::new(
            Rv64GcTarget::default(),
            GreedyMachineAllocatorConfig::default(),
        )
        .allocate(&function);

        let assigned = allocation.assignments.get(&value.raw()).copied();
        assert!(
            matches!(assigned, Some(reg) if reg == T0 || reg == T1 || reg == T2),
            "hot interval should stay in the target-order temporary bank"
        );
        assert_ne!(assigned, Some(A0));
    }

    #[test]
    fn copy_affinity_prefers_physical_copy_destination_when_legal() {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "copy_affinity");
        let entry = function.entry;
        let value = function.add_vreg(RegClass::Int, None, Some("value".to_string()));
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                vec![
                    MachineOperand::reg(MachineReg::virt(value)),
                    MachineOperand::imm(2),
                ],
            ),
        );
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::ParallelCopy),
                vec![
                    MachineOperand::reg(MachineReg::phys(A2)),
                    MachineOperand::reg(MachineReg::virt(value)),
                ],
            ),
        );

        let allocation = GreedyMachineAllocator::new(
            Rv64GcTarget::default(),
            GreedyMachineAllocatorConfig::default(),
        )
        .allocate(&function);

        assert_eq!(allocation.assignments.get(&value.raw()), Some(&A2));
    }

    #[test]
    fn eviction_prefers_higher_priority_interval_on_occupied_matrix() {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "evict");
        let entry = function.entry;
        let cold = function.add_vreg(RegClass::Int, None, Some("cold".to_string()));
        let hot = function.add_vreg(RegClass::Int, None, Some("hot".to_string()));
        let sink = function.add_vreg(RegClass::Int, None, Some("sink".to_string()));
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                vec![
                    MachineOperand::reg(MachineReg::virt(cold)),
                    MachineOperand::imm(1),
                ],
            ),
        );
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                vec![
                    MachineOperand::reg(MachineReg::virt(hot)),
                    MachineOperand::imm(2),
                ],
            ),
        );
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Addw),
                vec![
                    MachineOperand::reg(MachineReg::virt(sink)),
                    MachineOperand::reg(MachineReg::virt(hot)),
                    MachineOperand::reg(MachineReg::virt(cold)),
                ],
            ),
        );
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Addw),
                vec![
                    MachineOperand::reg(MachineReg::virt(sink)),
                    MachineOperand::reg(MachineReg::virt(sink)),
                    MachineOperand::reg(MachineReg::virt(hot)),
                ],
            ),
        );

        let liveness = super::super::analyze_machine_liveness(&function);
        let allocator = GreedyMachineAllocator::new(
            Rv64GcTarget::default(),
            GreedyMachineAllocatorConfig::default(),
        );
        let mut matrix =
            super::super::MachineAllocationMatrix::new(Rv64GcTarget::default(), &liveness);
        let block_frequency = estimate_machine_block_frequency(&function);
        let cold_interval = liveness.intervals.get(&cold.raw()).expect("cold interval");
        let hot_interval = liveness.intervals.get(&hot.raw()).expect("hot interval");
        matrix.assign(cold, A0).expect("assign cold");

        let outcome = allocator.try_evict_and_assign(
            hot_interval,
            QueueItem {
                priority: allocator.interval_priority(hot_interval, &block_frequency),
                vreg: hot,
                cascade: 0,
            },
            &mut matrix,
            &liveness.intervals,
            &block_frequency,
        );

        assert!(allocator.occupant_can_be_evicted(hot_interval, cold_interval, &block_frequency));
        assert!(matches!(outcome, EvictionOutcome::Assigned { evicted } if evicted == vec![cold]));
        assert_eq!(matrix.assigned_reg(hot), Some(A0));
        assert_eq!(matrix.assigned_reg(cold), None);
    }

    #[test]
    fn loop_block_frequency_weights_hot_interval_priority() {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "loop_frequency");
        let entry = function.entry;
        let header = function.append_block(Some("header".to_string()));
        let latch = function.append_block(Some("latch".to_string()));
        let cold = function.add_vreg(RegClass::Int, None, Some("cold".to_string()));
        let hot = function.add_vreg(RegClass::Int, None, Some("hot".to_string()));
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                vec![
                    MachineOperand::reg(MachineReg::virt(cold)),
                    MachineOperand::imm(1),
                ],
            ),
        );
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                vec![
                    MachineOperand::reg(MachineReg::virt(hot)),
                    MachineOperand::imm(2),
                ],
            ),
        );
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Addw),
                vec![
                    MachineOperand::reg(MachineReg::virt(cold)),
                    MachineOperand::reg(MachineReg::virt(cold)),
                    MachineOperand::reg(MachineReg::virt(cold)),
                ],
            ),
        );
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Jal),
                vec![
                    MachineOperand::reg(MachineReg::phys(ZERO)),
                    MachineOperand::block(header),
                ],
            ),
        );
        function.append_inst(
            header,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Jal),
                vec![
                    MachineOperand::reg(MachineReg::phys(ZERO)),
                    MachineOperand::block(latch),
                ],
            ),
        );
        for _ in 0..4 {
            function.append_inst(
                latch,
                MachineInst::new(
                    MachineOpcode::Rv(RvOpcode::Addw),
                    vec![
                        MachineOperand::reg(MachineReg::virt(hot)),
                        MachineOperand::reg(MachineReg::virt(hot)),
                        MachineOperand::reg(MachineReg::virt(hot)),
                    ],
                ),
            );
        }
        function.append_inst(
            latch,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Jal),
                vec![
                    MachineOperand::reg(MachineReg::phys(ZERO)),
                    MachineOperand::block(header),
                ],
            ),
        );

        let block_frequency = estimate_machine_block_frequency(&function);
        assert_eq!(block_frequency.weights.get(&entry.raw()), Some(&1));
        assert_eq!(block_frequency.weights.get(&header.raw()), Some(&10));
        assert_eq!(block_frequency.weights.get(&latch.raw()), Some(&10));

        let liveness = super::super::analyze_machine_liveness(&function);
        let cold_interval = liveness.intervals.get(&cold.raw()).expect("cold interval");
        let hot_interval = liveness.intervals.get(&hot.raw()).expect("hot interval");
        let default_model = HeuristicMachineSpillCostModel;
        let cold_priority =
            default_model.priority(regalloc_features(cold_interval, &block_frequency));
        let hot_priority =
            default_model.priority(regalloc_features(hot_interval, &block_frequency));

        assert!(hot_priority.weighted_access_count > cold_priority.weighted_access_count);
        assert!(hot_priority > cold_priority);

        let cold_first_allocator = GreedyMachineAllocator::with_spill_cost_model(
            Rv64GcTarget::default(),
            GreedyMachineAllocatorConfig::default(),
            ColdFirstCostModel,
        );
        assert!(
            !cold_first_allocator.occupant_can_be_evicted(
                hot_interval,
                cold_interval,
                &block_frequency
            ),
            "custom cost model should be able to override the default hot-first heuristic"
        );
    }

    #[test]
    fn spill_plans_record_unallocated_values() {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "spill_plans");
        let entry = function.entry;
        let mut values = Vec::new();
        for index in 0..28 {
            let value = function.add_vreg(RegClass::Int, None, Some(format!("v{index}")));
            values.push(value);
            function.append_inst(
                entry,
                MachineInst::new(
                    MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                    vec![
                        MachineOperand::reg(MachineReg::virt(value)),
                        MachineOperand::imm(index),
                    ],
                ),
            );
        }
        let sink = function.add_vreg(RegClass::Int, None, Some("sink".to_string()));
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                vec![
                    MachineOperand::reg(MachineReg::virt(sink)),
                    MachineOperand::imm(0),
                ],
            ),
        );
        for value in values {
            function.append_inst(
                entry,
                MachineInst::new(
                    MachineOpcode::Rv(RvOpcode::Addw),
                    vec![
                        MachineOperand::reg(MachineReg::virt(sink)),
                        MachineOperand::reg(MachineReg::virt(sink)),
                        MachineOperand::reg(MachineReg::virt(value)),
                    ],
                ),
            );
        }

        let allocation = GreedyMachineAllocator::new(
            Rv64GcTarget::default(),
            GreedyMachineAllocatorConfig {
                enable_eviction: false,
                ..GreedyMachineAllocatorConfig::default()
            },
        )
        .allocate(&function);

        assert_eq!(allocation.spilled.len(), allocation.split_plans.len());
        assert!(
            allocation
                .split_plans
                .iter()
                .all(|plan| plan.reason == MachineSplitReason::RegisterClassExhausted)
        );
    }

    fn caller_clobbered_gprs() -> Vec<super::super::PhysReg> {
        vec![T0, T1, T2, A0, A1, A2, A3, A4, A5, A6, A7, T3, T4, T5]
    }
}
