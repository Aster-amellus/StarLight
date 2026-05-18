use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap};

use super::{
    MachineAllocationMatrix, MachineFunction, MachineLiveInterval, MachineVRegId, PhysReg,
    RegClass, Rv64GcTarget, analyze_machine_liveness,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GreedyMachineAllocatorConfig {
    pub prefer_compressed_regs: bool,
}

impl Default for GreedyMachineAllocatorConfig {
    fn default() -> Self {
        Self {
            prefer_compressed_regs: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GreedyMachineAllocation {
    pub assignments: BTreeMap<u32, PhysReg>,
    pub spilled: Vec<MachineVRegId>,
    pub stats: GreedyMachineAllocationStats,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GreedyMachineAllocationStats {
    pub allocated: usize,
    pub spilled: usize,
    pub compact_gpr_assignments: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct QueueItem {
    priority: AllocationPriority,
    vreg: MachineVRegId,
}

impl Ord for QueueItem {
    fn cmp(&self, other: &Self) -> Ordering {
        self.priority
            .cmp(&other.priority)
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
    use_weight: u32,
    segment_count: u32,
    length: u32,
    crosses_call: bool,
}

impl Ord for AllocationPriority {
    fn cmp(&self, other: &Self) -> Ordering {
        self.use_weight
            .cmp(&other.use_weight)
            .then_with(|| self.segment_count.cmp(&other.segment_count))
            .then_with(|| self.crosses_call.cmp(&other.crosses_call))
            .then_with(|| self.length.cmp(&other.length))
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
        let liveness = analyze_machine_liveness(function);
        let mut matrix = MachineAllocationMatrix::new(self.target, &liveness);
        let mut queue = BinaryHeap::new();
        for interval in liveness.intervals.values() {
            queue.push(QueueItem {
                priority: interval_priority(interval),
                vreg: interval.vreg,
            });
        }

        let mut spilled = Vec::new();
        let mut stats = GreedyMachineAllocationStats::default();
        while let Some(item) = queue.pop() {
            let Some(interval) = liveness.intervals.get(&item.vreg.raw()) else {
                continue;
            };
            let Some(reg) = self.choose_register(interval, &matrix) else {
                spilled.push(item.vreg);
                stats.spilled += 1;
                continue;
            };
            if matrix.assign(item.vreg, reg).is_ok() {
                stats.allocated += 1;
                if self.target.is_compressed_allocatable_gpr(reg) {
                    stats.compact_gpr_assignments += 1;
                }
            } else {
                spilled.push(item.vreg);
                stats.spilled += 1;
            }
        }

        let assignments = liveness
            .intervals
            .keys()
            .filter_map(|raw| {
                let vreg = MachineVRegId::from_raw(*raw);
                matrix.assigned_reg(vreg).map(|reg| (*raw, reg))
            })
            .collect();
        spilled.sort_by_key(|vreg| vreg.raw());
        spilled.dedup_by_key(|vreg| vreg.raw());

        GreedyMachineAllocation {
            assignments,
            spilled,
            stats,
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
        candidates.sort_by_key(|(index, reg)| self.register_rank(interval.class, *reg, *index));
        candidates.first().map(|(_, reg)| *reg)
    }

    fn register_rank(&self, class: RegClass, reg: PhysReg, target_order: usize) -> (u8, u8, usize) {
        let compact_penalty = if self.config.prefer_compressed_regs
            && class == RegClass::Int
            && self.target.is_compressed_allocatable_gpr(reg)
        {
            0
        } else {
            1
        };
        let caller_penalty = if super::is_callee_saved(reg) { 1 } else { 0 };
        (compact_penalty, caller_penalty, target_order)
    }
}

fn interval_priority(interval: &MachineLiveInterval) -> AllocationPriority {
    AllocationPriority {
        use_weight: interval.uses.len() as u32,
        segment_count: interval.segments.len() as u32,
        length: interval_length(interval),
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
    use crate::hir::symbol::SymbolId;

    use super::super::target::{A0, A1, A2, S1, T0};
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
            GreedyMachineAllocatorConfig::default(),
        )
        .allocate(&function);

        assert!(!allocation.spilled.is_empty());
        assert_eq!(allocation.stats.spilled, allocation.spilled.len());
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
            },
        )
        .allocate(&function);

        assert_eq!(allocation.assignments.get(&value.raw()), Some(&T0));
        assert_ne!(allocation.assignments.get(&value.raw()), Some(&S1));
    }
}
