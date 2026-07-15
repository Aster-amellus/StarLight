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
    pub enable_eviction: bool,
    pub max_eviction_cascade: u32,
    pub max_spill_rewrite_rounds: usize,
}

const MAX_CALL_SPLIT_VREGS: usize = 4096;
const MAX_DIRECT_ALLOC_SEGMENTS: usize = 512;
const MAX_CALLEE_SAVED_COMPACTION_VREGS: usize = 64;
const MAX_CALLEE_SAVED_COMPACTION_SEGMENTS: usize = 1024;
const MAX_CALLEE_SAVED_COLOR_SEARCH_NODES: usize = 8_192;

impl Default for GreedyMachineAllocatorConfig {
    fn default() -> Self {
        Self {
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
    pub coalesced_copies: usize,
    pub callee_saved_regs_removed: usize,
    pub callee_saved_vregs_recolored: usize,
    pub callee_saved_color_search_nodes: usize,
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
            if function.vregs.len() <= MAX_CALL_SPLIT_VREGS {
                let before_split = function.clone();
                stage_start = Instant::now();
                let split =
                    split_machine_live_ranges_around_calls(function, &final_allocation.spilled);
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
            if interval.segments.len() > MAX_DIRECT_ALLOC_SEGMENTS {
                spilled.push(item.vreg);
                split_plans.push(MachineSplitPlan {
                    vreg: item.vreg,
                    reason: MachineSplitReason::RegisterClassExhausted,
                });
                continue;
            }
            if let Some(reg) =
                self.choose_register(interval, &matrix, &copy_affinity, &liveness.intervals)
            {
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

        let mut assignments = liveness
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
        if spilled.is_empty() {
            let compaction = compact_callee_saved_assignments(
                self.target,
                &liveness,
                &copy_affinity,
                &mut assignments,
            );
            stats.callee_saved_regs_removed = compaction.regs_removed;
            stats.callee_saved_vregs_recolored = compaction.vregs_recolored;
            stats.callee_saved_color_search_nodes = compaction.search_nodes;
        }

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
        intervals: &BTreeMap<u32, MachineLiveInterval>,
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
            rhs_affinity
                .cmp(&lhs_affinity)
                .then_with(|| {
                    let lhs_reserved = copy_affinity
                        .reserved_for_overlapping_affinity(interval, *lhs, matrix, intervals);
                    let rhs_reserved = copy_affinity
                        .reserved_for_overlapping_affinity(interval, *rhs, matrix, intervals);
                    lhs_reserved.cmp(&rhs_reserved)
                })
                .then_with(|| {
                    self.register_rank(interval, *lhs, *lhs_index)
                        .cmp(&self.register_rank(interval, *rhs, *rhs_index))
                })
        });
        candidates.first().map(|(_, reg)| *reg)
    }

    fn register_rank(
        &self,
        _interval: &MachineLiveInterval,
        reg: PhysReg,
        target_order: usize,
    ) -> (u8, usize) {
        let caller_penalty = if super::is_callee_saved(reg) { 1 } else { 0 };
        (caller_penalty, target_order)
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
    physical_vregs: BTreeMap<&'static str, BTreeSet<u32>>,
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
        affinity.propagate_physical_affinity();
        affinity
    }

    fn propagate_physical_affinity(&mut self) {
        let physical_regs = self.physical_vregs.keys().copied().collect::<Vec<_>>();
        for reg in physical_regs {
            let mut component = self.physical_vregs.get(reg).cloned().unwrap_or_default();
            let mut worklist = component.iter().copied().collect::<Vec<_>>();
            while let Some(raw) = worklist.pop() {
                let Some(edges) = self.edges.get(&raw) else {
                    continue;
                };
                for edge in edges {
                    let CopyAffinityTarget::VReg(other) = edge.target else {
                        continue;
                    };
                    if component.insert(other.raw()) {
                        worklist.push(other.raw());
                    }
                }
            }

            // PERF: Loop-carried values often sit one or more virtual copies
            // away from their ABI live-in. Propagating the physical preference
            // through that copy component keeps short temporaries from taking
            // the ABI register first and avoids an entry move on each helper
            // invocation. This only changes allocation tie-breaking; normal
            // interference checks still decide whether sharing is legal.
            self.physical_vregs.insert(reg, component);
        }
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
        if let CopyAffinityTarget::Phys(reg) = target {
            self.physical_vregs
                .entry(reg.name())
                .or_default()
                .insert(vreg.raw());
        }
        let edges = self.edges.entry(vreg.raw()).or_default();
        if let Some(edge) = edges.iter_mut().find(|edge| edge.target == target) {
            edge.weight = edge.weight.saturating_add(1);
        } else {
            edges.push(CopyAffinityEdge { target, weight: 1 });
        }
    }

    fn reserved_for_overlapping_affinity(
        &self,
        current: &MachineLiveInterval,
        reg: PhysReg,
        matrix: &MachineAllocationMatrix<'_>,
        intervals: &BTreeMap<u32, MachineLiveInterval>,
    ) -> bool {
        let Some(affine_vregs) = self.physical_vregs.get(reg.name()) else {
            return false;
        };
        if affine_vregs.contains(&current.vreg.raw()) {
            return false;
        }

        // PERF: Do not let an unrelated interval take an ABI register just
        // because it appears early in the RVC-friendly target order when an
        // overlapping, not-yet-allocated value in the ABI-affine copy
        // component must otherwise be moved away. This is a tie-break only;
        // legality, explicit copy affinity, spill weight, and call clobbers
        // retain higher priority.
        affine_vregs.iter().any(|raw| {
            let other = MachineVRegId::from_raw(*raw);
            matrix.assigned_reg(other).is_none()
                && intervals
                    .get(raw)
                    .is_some_and(|other| machine_intervals_overlap(current, other))
        })
    }

    fn preserves_satisfied_edges(
        &self,
        original: &BTreeMap<u32, PhysReg>,
        candidate: &BTreeMap<u32, PhysReg>,
    ) -> bool {
        self.edges.iter().all(|(raw, edges)| {
            edges.iter().all(|edge| {
                !copy_edge_is_satisfied(*raw, edge, original)
                    || copy_edge_is_satisfied(*raw, edge, candidate)
            })
        })
    }
}

fn copy_edge_is_satisfied(
    raw: u32,
    edge: &CopyAffinityEdge,
    assignments: &BTreeMap<u32, PhysReg>,
) -> bool {
    let Some(reg) = assignments.get(&raw).copied() else {
        return false;
    };
    match edge.target {
        CopyAffinityTarget::VReg(other) => assignments.get(&other.raw()).copied() == Some(reg),
        CopyAffinityTarget::Phys(phys) => phys == reg,
    }
}

fn machine_intervals_overlap(lhs: &MachineLiveInterval, rhs: &MachineLiveInterval) -> bool {
    lhs.segments.iter().any(|lhs_segment| {
        rhs.segments.iter().any(|rhs_segment| {
            lhs_segment.start <= rhs_segment.end && rhs_segment.start <= lhs_segment.end
        })
    })
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct CalleeSavedCompactionStats {
    regs_removed: usize,
    vregs_recolored: usize,
    search_nodes: usize,
}

/// Recolors a successful allocation to shrink the function's callee-save set.
///
/// PERF: Greedy first-fit can open a fifth `s` register even when four colors
/// suffice (P10 fft0). A bounded DSATUR search pays compile time only for small,
/// spill-free save sets; removing one color deletes a prologue store, an
/// epilogue load, and can drop the aligned frame size by 16 bytes.
fn compact_callee_saved_assignments(
    target: Rv64GcTarget,
    liveness: &super::MachineLiveIntervals,
    copy_affinity: &MachineCopyAffinity,
    assignments: &mut BTreeMap<u32, PhysReg>,
) -> CalleeSavedCompactionStats {
    let mut stats = CalleeSavedCompactionStats::default();
    for class in [RegClass::Int, RegClass::Float] {
        if has_fixed_callee_saved_register(liveness, class) {
            continue;
        }
        let vertices = assignments
            .iter()
            .filter_map(|(raw, reg)| {
                (reg.class() == class && super::is_callee_saved(*reg))
                    .then_some(MachineVRegId::from_raw(*raw))
            })
            .collect::<Vec<_>>();
        if vertices.len() < 2 || vertices.len() > MAX_CALLEE_SAVED_COMPACTION_VREGS {
            continue;
        }
        let segment_count = vertices.iter().fold(0usize, |total, vreg| {
            total.saturating_add(
                liveness
                    .intervals
                    .get(&vreg.raw())
                    .map_or(0, |interval| interval.segments.len()),
            )
        });
        if segment_count > MAX_CALLEE_SAVED_COMPACTION_SEGMENTS {
            continue;
        }
        let original_regs = vertices
            .iter()
            .filter_map(|vreg| {
                assignments
                    .get(&vreg.raw())
                    .copied()
                    .map(|reg| (vreg.raw(), reg))
            })
            .collect::<BTreeMap<_, _>>();

        let mut search_nodes = 0usize;
        loop {
            let current_palette =
                assigned_callee_saved_palette(target, class, assignments, &vertices);
            let old_reg_count = current_palette.len();
            if old_reg_count < 2 || search_nodes >= MAX_CALLEE_SAVED_COLOR_SEARCH_NODES {
                break;
            }

            let mut accepted = None;
            // Prefer deleting the highest-numbered save register, but try
            // every member of the current save-set. No new callee-saved color
            // is introduced merely to make the recoloring easier.
            for removed in (0..current_palette.len()).rev() {
                let palette = current_palette
                    .iter()
                    .enumerate()
                    .filter_map(|(index, reg)| (index != removed).then_some(*reg))
                    .collect::<Vec<_>>();
                let Some(problem) = CalleeSavedColoringProblem::new(
                    target,
                    liveness,
                    assignments,
                    vertices.clone(),
                    palette,
                ) else {
                    continue;
                };
                let Some(colors) =
                    problem.find_coloring(&mut search_nodes, MAX_CALLEE_SAVED_COLOR_SEARCH_NODES)
                else {
                    if search_nodes >= MAX_CALLEE_SAVED_COLOR_SEARCH_NODES {
                        break;
                    }
                    continue;
                };

                let mut candidate = assignments.clone();
                for (vertex, color) in problem.vertices.iter().zip(colors) {
                    candidate.insert(vertex.raw(), problem.palette[color]);
                }
                if distinct_assigned_reg_count(&candidate, &problem.vertices) >= old_reg_count
                    || !copy_affinity.preserves_satisfied_edges(assignments, &candidate)
                    || !assignments_are_legal(target, liveness, &candidate)
                {
                    continue;
                }
                accepted = Some(candidate);
                break;
            }

            let Some(candidate) = accepted else {
                break;
            };
            let new_reg_count = distinct_assigned_reg_count(&candidate, &vertices);
            stats.regs_removed = stats
                .regs_removed
                .saturating_add(old_reg_count - new_reg_count);
            *assignments = candidate;
        }
        stats.search_nodes = stats.search_nodes.saturating_add(search_nodes);
        stats.vregs_recolored = stats.vregs_recolored.saturating_add(
            original_regs
                .iter()
                .filter(|(raw, reg)| assignments.get(raw).copied() != Some(**reg))
                .count(),
        );
    }
    stats
}

fn assigned_callee_saved_palette(
    target: Rv64GcTarget,
    class: RegClass,
    assignments: &BTreeMap<u32, PhysReg>,
    vertices: &[MachineVRegId],
) -> Vec<PhysReg> {
    target
        .allocatable_regs(class)
        .iter()
        .copied()
        .filter(|reg| {
            super::is_callee_saved(*reg)
                && vertices
                    .iter()
                    .any(|vreg| assignments.get(&vreg.raw()) == Some(reg))
        })
        .collect()
}

fn has_fixed_callee_saved_register(
    liveness: &super::MachineLiveIntervals,
    class: RegClass,
) -> bool {
    liveness
        .fixed_uses
        .values()
        .chain(liveness.fixed_defs.values())
        .flatten()
        .any(|reg| reg.class() == class && super::is_callee_saved(*reg))
}

fn distinct_assigned_reg_count(
    assignments: &BTreeMap<u32, PhysReg>,
    vertices: &[MachineVRegId],
) -> usize {
    vertices
        .iter()
        .filter_map(|vreg| assignments.get(&vreg.raw()).map(|reg| reg.name()))
        .collect::<BTreeSet<_>>()
        .len()
}

fn assignments_are_legal(
    target: Rv64GcTarget,
    liveness: &super::MachineLiveIntervals,
    assignments: &BTreeMap<u32, PhysReg>,
) -> bool {
    let mut matrix = MachineAllocationMatrix::new(target, liveness);
    assignments
        .iter()
        .all(|(raw, reg)| matrix.assign(MachineVRegId::from_raw(*raw), *reg).is_ok())
}

struct CalleeSavedColoringProblem {
    vertices: Vec<MachineVRegId>,
    palette: Vec<PhysReg>,
    adjacency: Vec<Vec<usize>>,
    allowed: Vec<Vec<bool>>,
    preferred: Vec<Option<usize>>,
}

impl CalleeSavedColoringProblem {
    fn new(
        target: Rv64GcTarget,
        liveness: &super::MachineLiveIntervals,
        assignments: &BTreeMap<u32, PhysReg>,
        vertices: Vec<MachineVRegId>,
        palette: Vec<PhysReg>,
    ) -> Option<Self> {
        let intervals = vertices
            .iter()
            .map(|vreg| liveness.intervals.get(&vreg.raw()))
            .collect::<Option<Vec<_>>>()?;
        let mut adjacency = vec![Vec::new(); vertices.len()];
        for lhs in 0..vertices.len() {
            for rhs in (lhs + 1)..vertices.len() {
                if machine_intervals_overlap(intervals[lhs], intervals[rhs]) {
                    adjacency[lhs].push(rhs);
                    adjacency[rhs].push(lhs);
                }
            }
        }

        let empty_matrix = MachineAllocationMatrix::new(target, liveness);
        let allowed = intervals
            .iter()
            .map(|interval| {
                palette
                    .iter()
                    .map(|reg| empty_matrix.can_assign(interval, *reg))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let preferred = vertices
            .iter()
            .map(|vreg| {
                assignments
                    .get(&vreg.raw())
                    .and_then(|reg| palette.iter().position(|candidate| candidate == reg))
            })
            .collect();
        Some(Self {
            vertices,
            palette,
            adjacency,
            allowed,
            preferred,
        })
    }

    fn find_coloring(&self, search_nodes: &mut usize, node_budget: usize) -> Option<Vec<usize>> {
        let color_count = self.palette.len();
        if color_count < greedy_clique_lower_bound(&self.adjacency) {
            return None;
        }
        let mut colors = vec![None; self.vertices.len()];
        match search_dsat_coloring(
            &self.adjacency,
            &self.allowed,
            &self.preferred,
            color_count,
            &mut colors,
            search_nodes,
            node_budget,
        ) {
            ColoringSearch::Found => colors.into_iter().collect::<Option<Vec<_>>>(),
            ColoringSearch::NoSolution | ColoringSearch::BudgetExceeded => None,
        }
    }
}

fn greedy_clique_lower_bound(adjacency: &[Vec<usize>]) -> usize {
    let mut order = (0..adjacency.len()).collect::<Vec<_>>();
    order.sort_by_key(|vertex| std::cmp::Reverse(adjacency[*vertex].len()));
    let mut clique = Vec::new();
    for vertex in order {
        if clique
            .iter()
            .all(|member| adjacency[vertex].contains(member))
        {
            clique.push(vertex);
        }
    }
    clique.len().max(1)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ColoringSearch {
    Found,
    NoSolution,
    BudgetExceeded,
}

fn search_dsat_coloring(
    adjacency: &[Vec<usize>],
    allowed: &[Vec<bool>],
    preferred: &[Option<usize>],
    color_count: usize,
    colors: &mut [Option<usize>],
    search_nodes: &mut usize,
    node_budget: usize,
) -> ColoringSearch {
    if colors.iter().all(Option::is_some) {
        return ColoringSearch::Found;
    }
    if *search_nodes >= node_budget {
        return ColoringSearch::BudgetExceeded;
    }
    *search_nodes += 1;

    let Some(vertex) = select_dsat_vertex(adjacency, colors, color_count) else {
        return ColoringSearch::NoSolution;
    };
    let mut candidates = Vec::with_capacity(color_count);
    if let Some(preferred) = preferred[vertex].filter(|color| *color < color_count) {
        candidates.push(preferred);
    }
    for color in 0..color_count {
        if !candidates.contains(&color) {
            candidates.push(color);
        }
    }

    for color in candidates {
        if !allowed[vertex].get(color).copied().unwrap_or(false)
            || adjacency[vertex]
                .iter()
                .any(|neighbor| colors[*neighbor] == Some(color))
        {
            continue;
        }
        colors[vertex] = Some(color);
        match search_dsat_coloring(
            adjacency,
            allowed,
            preferred,
            color_count,
            colors,
            search_nodes,
            node_budget,
        ) {
            ColoringSearch::Found => return ColoringSearch::Found,
            ColoringSearch::NoSolution => colors[vertex] = None,
            ColoringSearch::BudgetExceeded => {
                colors[vertex] = None;
                return ColoringSearch::BudgetExceeded;
            }
        }
    }
    ColoringSearch::NoSolution
}

fn select_dsat_vertex(
    adjacency: &[Vec<usize>],
    colors: &[Option<usize>],
    color_count: usize,
) -> Option<usize> {
    (0..colors.len())
        .filter(|vertex| colors[*vertex].is_none())
        .max_by_key(|vertex| {
            let mut neighbor_colors = vec![false; color_count];
            for neighbor in &adjacency[*vertex] {
                if let Some(color) = colors[*neighbor] {
                    if let Some(seen) = neighbor_colors.get_mut(color) {
                        *seen = true;
                    }
                }
            }
            (
                neighbor_colors.into_iter().filter(|seen| *seen).count(),
                adjacency[*vertex].len(),
                std::cmp::Reverse(*vertex),
            )
        })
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
pub(super) struct MachineBlockFrequency {
    weights: BTreeMap<u32, u32>,
}

impl MachineBlockFrequency {
    fn weight(&self, slot: SlotIndex) -> u32 {
        self.weights.get(&slot.block.raw()).copied().unwrap_or(1)
    }

    pub(super) fn block_weight(&self, block: MachineBlockId) -> u32 {
        self.weights.get(&block.raw()).copied().unwrap_or(1)
    }
}

pub(super) fn estimate_machine_block_frequency(
    function: &MachineFunction,
) -> MachineBlockFrequency {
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
    use super::*;
    use crate::codegen::riscv::machine::target::{S1, S2};

    #[test]
    fn callee_saved_compaction_preserves_each_satisfied_copy_edge() {
        let lhs = MachineVRegId::from_raw(0);
        let rhs = MachineVRegId::from_raw(1);
        let mut affinity = MachineCopyAffinity::default();
        affinity.add_edge(lhs, CopyAffinityTarget::VReg(rhs));
        affinity.add_edge(rhs, CopyAffinityTarget::VReg(lhs));
        affinity.add_edge(lhs, CopyAffinityTarget::Phys(S1));

        let original = BTreeMap::from([(lhs.raw(), S1), (rhs.raw(), S1)]);
        assert!(affinity.preserves_satisfied_edges(&original, &original));

        let broken_virtual_edge = BTreeMap::from([(lhs.raw(), S1), (rhs.raw(), S2)]);
        assert!(!affinity.preserves_satisfied_edges(&original, &broken_virtual_edge));

        let broken_physical_edge = BTreeMap::from([(lhs.raw(), S2), (rhs.raw(), S2)]);
        assert!(!affinity.preserves_satisfied_edges(&original, &broken_physical_edge));
    }
}
