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
struct AssignedInterval {
    vreg: MachineVRegId,
    start: SlotIndex,
    end: SlotIndex,
    segments: Vec<MachineLiveSegment>,
}

#[derive(Debug, Clone)]
pub struct MachineAllocationMatrix<'a> {
    target: Rv64GcTarget,
    liveness: &'a MachineLiveIntervals,
    assigned_by_vreg: BTreeMap<u32, PhysReg>,
    assigned_by_reg: BTreeMap<&'static str, Vec<AssignedInterval>>,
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
        if let Some(interference) = self.check_interval(interval, reg) {
            return Err(MachineAllocationError::Interference(interference));
        }
        self.unassign(vreg);
        self.assigned_by_vreg.insert(vreg.raw(), reg);
        let Some((start, end)) = interval_span(&interval.segments) else {
            return Err(MachineAllocationError::MissingInterval(vreg));
        };
        let assigned = self.assigned_by_reg.entry(reg.name()).or_default();
        let entry = AssignedInterval {
            vreg,
            start,
            end,
            segments: interval.segments.clone(),
        };
        let insert_at = assigned.partition_point(|assigned| assigned.start <= start);
        assigned.insert(insert_at, entry);
        Ok(())
    }

    pub fn unassign(&mut self, vreg: MachineVRegId) -> Option<PhysReg> {
        let reg = self.assigned_by_vreg.remove(&vreg.raw())?;
        if let Some(assigned) = self.assigned_by_reg.get_mut(reg.name()) {
            assigned.retain(|entry| entry.vreg != vreg);
            if assigned.is_empty() {
                self.assigned_by_reg.remove(reg.name());
            }
        }
        Some(reg)
    }

    pub fn can_assign(&self, interval: &MachineLiveInterval, reg: PhysReg) -> bool {
        self.check_interval(interval, reg).is_none()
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
            for assigned in self
                .assigned_by_reg
                .get(reg.name())
                .into_iter()
                .flatten()
                .filter(|assigned| assigned.vreg != interval.vreg)
            {
                if assigned.start > segment.end {
                    break;
                }
                if assigned.end < segment.start || segment.end < assigned.start {
                    continue;
                }
                for assigned_segment in &assigned.segments {
                    if segments_overlap(*segment, *assigned_segment) {
                        result.push(MachineAllocationInterference::AssignedVReg {
                            reg,
                            vreg: assigned.vreg,
                            segment: *assigned_segment,
                        });
                    }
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
        for assigned in self.assigned_by_reg.get(reg.name()).into_iter().flatten() {
            if assigned.vreg == vreg {
                continue;
            }
            if assigned.start > segment.end {
                break;
            }
            if assigned.end < segment.start || segment.end < assigned.start {
                continue;
            }
            for assigned_segment in &assigned.segments {
                if segments_overlap(segment, *assigned_segment) {
                    return Some(MachineAllocationInterference::AssignedVReg {
                        reg,
                        vreg: assigned.vreg,
                        segment: *assigned_segment,
                    });
                }
            }
        }
        None
    }
}

fn interval_span(segments: &[MachineLiveSegment]) -> Option<(SlotIndex, SlotIndex)> {
    let first = segments.first()?;
    let last = segments.last()?;
    Some((first.start, last.end))
}

fn segments_overlap(lhs: MachineLiveSegment, rhs: MachineLiveSegment) -> bool {
    lhs.start <= rhs.end && rhs.start <= lhs.end
}
