use std::collections::BTreeMap;

use super::{
    MachineLiveInterval, MachineLiveIntervals, MachineLiveSegment, MachineVRegId, PhysReg,
    RegClass, Rv64GcTarget, SlotIndex, is_callee_saved,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MachineAllocationInterference {
    AssignedVReg {
        reg: PhysReg,
        vreg: MachineVRegId,
        segment: MachineLiveSegment,
    },
    FixedUse {
        reg: PhysReg,
        slot: SlotIndex,
    },
    FixedDef {
        reg: PhysReg,
        slot: SlotIndex,
    },
    ReservedReg {
        reg: PhysReg,
    },
    WrongClass {
        reg: PhysReg,
        expected: RegClass,
        actual: RegClass,
    },
    CallerSavedAcrossCall {
        reg: PhysReg,
        vreg: MachineVRegId,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MachineAllocationError {
    MissingInterval(MachineVRegId),
    Interference(MachineAllocationInterference),
}

#[derive(Debug, Clone)]
struct AssignedSegment {
    vreg: MachineVRegId,
    end: SlotIndex,
}

#[derive(Debug, Clone)]
pub struct MachineAllocationMatrix<'a> {
    target: Rv64GcTarget,
    liveness: &'a MachineLiveIntervals,
    assigned_by_vreg: BTreeMap<u32, PhysReg>,
    assigned_by_reg: BTreeMap<&'static str, BTreeMap<SlotIndex, AssignedSegment>>,
}

impl<'a> MachineAllocationMatrix<'a> {
    pub fn new(target: Rv64GcTarget, liveness: &'a MachineLiveIntervals) -> Self {
        Self {
            target,
            liveness,
            assigned_by_vreg: BTreeMap::new(),
            assigned_by_reg: BTreeMap::new(),
        }
    }

    pub fn assigned_reg(&self, vreg: MachineVRegId) -> Option<PhysReg> {
        self.assigned_by_vreg.get(&vreg.raw()).copied()
    }

    pub fn assignment_count(&self) -> usize {
        self.assigned_by_vreg.len()
    }

    pub fn assign(
        &mut self,
        vreg: MachineVRegId,
        reg: PhysReg,
    ) -> Result<(), MachineAllocationError> {
        let interval = self
            .liveness
            .intervals
            .get(&vreg.raw())
            .ok_or(MachineAllocationError::MissingInterval(vreg))?;
        if interval.segments.is_empty() {
            return Err(MachineAllocationError::MissingInterval(vreg));
        }
        if let Some(interference) = self.check_interval(interval, reg) {
            return Err(MachineAllocationError::Interference(interference));
        }
        self.unassign(vreg);
        self.assigned_by_vreg.insert(vreg.raw(), reg);
        let assigned = self.assigned_by_reg.entry(reg.name()).or_default();
        for segment in &interval.segments {
            assigned.insert(
                segment.start,
                AssignedSegment {
                    vreg,
                    end: segment.end,
                },
            );
        }
        Ok(())
    }

    pub fn unassign(&mut self, vreg: MachineVRegId) -> Option<PhysReg> {
        let reg = self.assigned_by_vreg.remove(&vreg.raw())?;
        if let Some(assigned) = self.assigned_by_reg.get_mut(reg.name()) {
            assigned.retain(|_, entry| entry.vreg != vreg);
            if assigned.is_empty() {
                self.assigned_by_reg.remove(reg.name());
            }
        }
        Some(reg)
    }

    pub fn can_assign(&self, interval: &MachineLiveInterval, reg: PhysReg) -> bool {
        !interval.segments.is_empty() && self.check_interval(interval, reg).is_none()
    }

    pub fn check_interval(
        &self,
        interval: &MachineLiveInterval,
        reg: PhysReg,
    ) -> Option<MachineAllocationInterference> {
        if self.target.is_reserved(reg) {
            return Some(MachineAllocationInterference::ReservedReg { reg });
        }
        if interval.class != reg.class() {
            return Some(MachineAllocationInterference::WrongClass {
                reg,
                expected: interval.class,
                actual: reg.class(),
            });
        }
        if interval.crosses_call && !is_callee_saved(reg) {
            return Some(MachineAllocationInterference::CallerSavedAcrossCall {
                reg,
                vreg: interval.vreg,
            });
        }
        for segment in &interval.segments {
            if let Some(interference) = self.check_fixed_interference(*segment, reg) {
                return Some(interference);
            }
            if let Some(interference) =
                self.check_assigned_interference(interval.vreg, *segment, reg)
            {
                return Some(interference);
            }
        }
        None
    }

    pub fn interferences(
        &self,
        interval: &MachineLiveInterval,
        reg: PhysReg,
    ) -> Vec<MachineAllocationInterference> {
        let mut result = Vec::new();
        if self.target.is_reserved(reg) {
            result.push(MachineAllocationInterference::ReservedReg { reg });
            return result;
        }
        if interval.class != reg.class() {
            result.push(MachineAllocationInterference::WrongClass {
                reg,
                expected: interval.class,
                actual: reg.class(),
            });
            return result;
        }
        if interval.crosses_call && !is_callee_saved(reg) {
            result.push(MachineAllocationInterference::CallerSavedAcrossCall {
                reg,
                vreg: interval.vreg,
            });
            return result;
        }
        for segment in &interval.segments {
            if let Some(interference) = self.check_fixed_interference(*segment, reg) {
                result.push(interference);
            }
            let Some(assigned) = self.assigned_by_reg.get(reg.name()) else {
                continue;
            };
            // PERF: Segments assigned to one physical register never overlap.
            // Start at the sole predecessor that can cross the query start,
            // then visit only segments beginning inside the query. This keeps
            // GreedyRA queries proportional to real interference instead of
            // rescanning every earlier interval (YARPGen seed 284: 18k vregs).
            let first = assigned
                .range(..=segment.start)
                .next_back()
                .map_or(segment.start, |(start, _)| *start);
            for (start, assigned) in assigned.range(first..=segment.end) {
                let assigned_segment = MachineLiveSegment {
                    start: *start,
                    end: assigned.end,
                };
                if assigned.vreg != interval.vreg && segments_overlap(*segment, assigned_segment) {
                    result.push(MachineAllocationInterference::AssignedVReg {
                        reg,
                        vreg: assigned.vreg,
                        segment: assigned_segment,
                    });
                }
            }
        }
        result
    }

    fn check_fixed_interference(
        &self,
        segment: MachineLiveSegment,
        reg: PhysReg,
    ) -> Option<MachineAllocationInterference> {
        for (slot, regs) in self.liveness.fixed_uses.range(segment.start..=segment.end) {
            if regs.contains(&reg) {
                return Some(MachineAllocationInterference::FixedUse { reg, slot: *slot });
            }
        }
        for (slot, regs) in self.liveness.fixed_defs.range(segment.start..=segment.end) {
            if regs.contains(&reg) {
                return Some(MachineAllocationInterference::FixedDef { reg, slot: *slot });
            }
        }
        None
    }

    fn check_assigned_interference(
        &self,
        vreg: MachineVRegId,
        segment: MachineLiveSegment,
        reg: PhysReg,
    ) -> Option<MachineAllocationInterference> {
        let assigned = self.assigned_by_reg.get(reg.name())?;
        let first = assigned
            .range(..=segment.start)
            .next_back()
            .map_or(segment.start, |(start, _)| *start);
        for (start, assigned) in assigned.range(first..=segment.end) {
            let assigned_segment = MachineLiveSegment {
                start: *start,
                end: assigned.end,
            };
            if assigned.vreg != vreg && segments_overlap(segment, assigned_segment) {
                return Some(MachineAllocationInterference::AssignedVReg {
                    reg,
                    vreg: assigned.vreg,
                    segment: assigned_segment,
                });
            }
        }
        None
    }
}

fn segments_overlap(lhs: MachineLiveSegment, rhs: MachineLiveSegment) -> bool {
    lhs.start <= rhs.end && rhs.start <= lhs.end
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codegen::riscv::machine::target::{A0, A1};
    use crate::codegen::riscv::machine::{MachineRegBank, VectorLmul};

    fn segment(start: usize, end: usize) -> MachineLiveSegment {
        let block = super::super::MachineBlockId::from_raw(0);
        MachineLiveSegment {
            start: SlotIndex::early(block, start),
            end: SlotIndex::late(block, end),
        }
    }

    fn interval(raw: u32, segments: Vec<MachineLiveSegment>) -> MachineLiveInterval {
        MachineLiveInterval {
            vreg: MachineVRegId::from_raw(raw),
            class: RegClass::Int,
            bank: MachineRegBank::Scalar,
            vector_lmul: None::<VectorLmul>,
            segments,
            uses: Vec::new(),
            defs: Vec::new(),
            crosses_call: false,
        }
    }

    fn liveness(intervals: Vec<MachineLiveInterval>) -> MachineLiveIntervals {
        MachineLiveIntervals {
            block_liveness: BTreeMap::new(),
            intervals: intervals
                .into_iter()
                .map(|interval| (interval.vreg.raw(), interval))
                .collect(),
            fixed_uses: BTreeMap::new(),
            fixed_defs: BTreeMap::new(),
        }
    }

    #[test]
    fn segment_index_finds_predecessor_and_in_range_interferences() {
        let assigned0 = interval(0, vec![segment(0, 2)]);
        let assigned1 = interval(1, vec![segment(4, 6)]);
        let assigned2 = interval(2, vec![segment(8, 10)]);
        let query = interval(3, vec![segment(1, 9)]);
        let liveness = liveness(vec![
            assigned0.clone(),
            assigned1.clone(),
            assigned2.clone(),
            query.clone(),
        ]);
        let mut matrix = MachineAllocationMatrix::new(Rv64GcTarget::default(), &liveness);

        assert!(matrix.assign(assigned0.vreg, A0).is_ok());
        assert!(matrix.assign(assigned1.vreg, A0).is_ok());
        assert!(matrix.assign(assigned2.vreg, A0).is_ok());
        let interfering = matrix
            .interferences(&query, A0)
            .into_iter()
            .filter_map(|interference| match interference {
                MachineAllocationInterference::AssignedVReg { vreg, .. } => Some(vreg.raw()),
                MachineAllocationInterference::FixedUse { .. }
                | MachineAllocationInterference::FixedDef { .. }
                | MachineAllocationInterference::ReservedReg { .. }
                | MachineAllocationInterference::WrongClass { .. }
                | MachineAllocationInterference::CallerSavedAcrossCall { .. } => None,
            })
            .collect::<Vec<_>>();

        assert_eq!(interfering, vec![0, 1, 2]);
        assert!(!matrix.can_assign(&query, A0));
    }

    #[test]
    fn segment_index_preserves_holes_and_reassignment() {
        let gapped = interval(0, vec![segment(0, 2), segment(8, 10)]);
        let in_hole = interval(1, vec![segment(3, 7)]);
        let overlaps_tail = interval(2, vec![segment(7, 8)]);
        let liveness = liveness(vec![gapped.clone(), in_hole.clone(), overlaps_tail.clone()]);
        let mut matrix = MachineAllocationMatrix::new(Rv64GcTarget::default(), &liveness);

        assert!(matrix.assign(gapped.vreg, A0).is_ok());
        assert!(matrix.can_assign(&in_hole, A0));
        assert!(!matrix.can_assign(&overlaps_tail, A0));
        assert_eq!(matrix.unassign(gapped.vreg), Some(A0));
        assert!(matrix.can_assign(&overlaps_tail, A0));

        assert!(matrix.assign(gapped.vreg, A0).is_ok());
        assert!(matrix.assign(gapped.vreg, A1).is_ok());
        assert!(matrix.can_assign(&overlaps_tail, A0));
        assert!(!matrix.can_assign(&overlaps_tail, A1));
    }

    #[test]
    fn segment_index_rejects_empty_intervals_without_mutating_assignments() {
        let empty = interval(0, Vec::new());
        let liveness = liveness(vec![empty.clone()]);
        let mut matrix = MachineAllocationMatrix::new(Rv64GcTarget::default(), &liveness);

        assert!(!matrix.can_assign(&empty, A0));
        assert_eq!(
            matrix.assign(empty.vreg, A0),
            Err(MachineAllocationError::MissingInterval(empty.vreg))
        );
        assert_eq!(matrix.assignment_count(), 0);
        assert_eq!(matrix.assigned_reg(empty.vreg), None);
    }
}
