use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};

use super::{
    MachineAllocationInterference, MachineAllocationMatrix, MachineFunction, MachineLiveInterval,
    MachineVRegId, PhysReg, RegClass, Rv64GcTarget, analyze_machine_liveness,
    rewrite_machine_spills,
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
    pub compact_gpr_assignments: usize,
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
    priority: AllocationPriority,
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
struct AllocationPriority {
    spill_weight: u32,
    access_count: u32,
    segment_count: u32,
    length: u32,
    crosses_call: bool,
}

impl Ord for AllocationPriority {
    fn cmp(&self, other: &Self) -> Ordering {
        self.spill_weight
            .cmp(&other.spill_weight)
            .then_with(|| self.access_count.cmp(&other.access_count))
            .then_with(|| self.segment_count.cmp(&other.segment_count))
            .then_with(|| self.crosses_call.cmp(&other.crosses_call))
            .then_with(|| other.length.cmp(&self.length))
    }
}

impl PartialOrd for AllocationPriority {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

pub struct GreedyMachineAllocator {
    target: Rv64GcTarget,
    config: GreedyMachineAllocatorConfig,
}

impl GreedyMachineAllocator {
    pub fn new(target: Rv64GcTarget, config: GreedyMachineAllocatorConfig) -> Self {
        Self { target, config }
    }

    pub fn allocate(&self, function: &MachineFunction) -> GreedyMachineAllocation {
        let mut rewritten = function.clone();
        self.allocate_in_place(&mut rewritten)
    }

    pub fn allocate_in_place(&self, function: &mut MachineFunction) -> GreedyMachineAllocation {
        let mut final_allocation = self.allocate_without_rewrite(function);
        let mut rewrite_rounds = 0usize;
        let mut reloads_inserted = 0usize;
        let mut spill_stores_inserted = 0usize;
        while !final_allocation.spilled.is_empty()
            && rewrite_rounds < self.config.max_spill_rewrite_rounds
        {
            let rewrite = rewrite_machine_spills(function, &final_allocation.spilled);
            if rewrite.new_vregs.is_empty() {
                break;
            }
            rewrite_rounds += 1;
            reloads_inserted += rewrite.loads_inserted;
            spill_stores_inserted += rewrite.stores_inserted;
            final_allocation = self.allocate_without_rewrite(function);
        }
        final_allocation.stats.rewrite_rounds = rewrite_rounds;
        final_allocation.stats.reloads_inserted = reloads_inserted;
        final_allocation.stats.spill_stores_inserted = spill_stores_inserted;
        final_allocation
    }

    fn allocate_without_rewrite(&self, function: &MachineFunction) -> GreedyMachineAllocation {
        let liveness = analyze_machine_liveness(function);
        let mut matrix = MachineAllocationMatrix::new(self.target, &liveness);
        let mut queue = BinaryHeap::new();
        for interval in liveness.intervals.values() {
            if interval.segments.is_empty() {
                continue;
            }
            queue.push(QueueItem {
                priority: interval_priority(interval),
                vreg: interval.vreg,
                cascade: 0,
            });
        }

        let mut spilled = Vec::new();
        let mut split_plans = Vec::new();
        let mut stats = GreedyMachineAllocationStats::default();
        while let Some(item) = queue.pop() {
            if matrix.assigned_reg(item.vreg).is_some() {
                continue;
            }
            let Some(interval) = liveness.intervals.get(&item.vreg.raw()) else {
                continue;
            };
            if let Some(reg) = self.choose_register(interval, &matrix) {
                if matrix.assign(item.vreg, reg).is_ok() {
                    continue;
                }
            }

            if self.config.enable_eviction {
                match self.try_evict_and_assign(interval, item, &mut matrix, &liveness.intervals) {
                    EvictionOutcome::Assigned { evicted } => {
                        stats.evicted += evicted.len();
                        for vreg in evicted {
                            let Some(interval) = liveness.intervals.get(&vreg.raw()) else {
                                continue;
                            };
                            queue.push(QueueItem {
                                priority: interval_priority(interval),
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
                let evicted = collect_evictable_vregs(interval, &interferences, intervals, self)?;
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
    ) -> Option<PhysReg> {
        let mut candidates = self
            .target
            .allocatable_regs(interval.class)
            .iter()
            .copied()
            .enumerate()
            .filter(|(_, reg)| matrix.can_assign(interval, *reg))
            .collect::<Vec<_>>();
        candidates.sort_by_key(|(index, reg)| self.register_rank(interval, *reg, *index));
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

enum EvictionOutcome {
    Assigned { evicted: Vec<MachineVRegId> },
    CascadeLimit,
    NoCandidate,
}

fn collect_evictable_vregs(
    interval: &MachineLiveInterval,
    interferences: &[MachineAllocationInterference],
    intervals: &BTreeMap<u32, MachineLiveInterval>,
    allocator: &GreedyMachineAllocator,
) -> Option<Vec<MachineVRegId>> {
    let mut evicted = BTreeSet::<u32>::new();
    for interference in interferences {
        match interference {
            MachineAllocationInterference::AssignedVReg { vreg, .. } => {
                let occupant = intervals.get(&vreg.raw())?;
                if !allocator.occupant_can_be_evicted(interval, occupant) {
                    return None;
                }
                evicted.insert(vreg.raw());
            }
            MachineAllocationInterference::FixedUse { .. }
            | MachineAllocationInterference::FixedDef { .. }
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

impl GreedyMachineAllocator {
    fn occupant_can_be_evicted(
        &self,
        current: &MachineLiveInterval,
        occupant: &MachineLiveInterval,
    ) -> bool {
        interval_priority(current) > interval_priority(occupant)
    }
}

fn interval_priority(interval: &MachineLiveInterval) -> AllocationPriority {
    let length = interval_length(interval).max(1);
    let access_count = interval.uses.len().saturating_add(interval.defs.len()) as u32;
    AllocationPriority {
        spill_weight: access_count.saturating_mul(1024) / length,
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

    use super::super::target::{A0, A1, A2, S1, T0, T1, T2};
    use super::super::{
        MachineFunction, MachineInst, MachineOpcode, MachineOperand, MachineReg, PseudoOpcode,
        RegClass, Rv64GcTarget, RvOpcode,
    };
    use super::*;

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
                    MachineOperand::reg(MachineReg::virt(first)),
                    MachineOperand::imm(1),
                ],
            ),
        );
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::Copy),
                vec![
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
                MachineOpcode::Pseudo(PseudoOpcode::Copy),
                vec![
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
        assert!(allocation.stats.reloads_inserted > 0);
        assert!(allocation.stats.spill_stores_inserted > 0);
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
        assert!(!function.frame_objects.is_empty());
        assert!(function.blocks.iter().any(|(_, block)| {
            block.insts.iter().any(|inst| {
                matches!(
                    inst.opcode,
                    MachineOpcode::Pseudo(PseudoOpcode::SpillLoad | PseudoOpcode::SpillStore)
                )
            })
        }));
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
        let cold_interval = liveness.intervals.get(&cold.raw()).expect("cold interval");
        let hot_interval = liveness.intervals.get(&hot.raw()).expect("hot interval");
        matrix.assign(cold, A0).expect("assign cold");

        let outcome = allocator.try_evict_and_assign(
            hot_interval,
            QueueItem {
                priority: interval_priority(hot_interval),
                vreg: hot,
                cascade: 0,
            },
            &mut matrix,
            &liveness.intervals,
        );

        assert!(allocator.occupant_can_be_evicted(hot_interval, cold_interval));
        assert!(matches!(outcome, EvictionOutcome::Assigned { evicted } if evicted == vec![cold]));
        assert_eq!(matrix.assigned_reg(hot), Some(A0));
        assert_eq!(matrix.assigned_reg(cold), None);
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
}
