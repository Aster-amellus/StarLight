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
        self.assigned_by_reg
            .entry(reg.name())
            .or_default()
            .push(AssignedInterval {
                vreg,
                start,
                end,
                segments: interval.segments.clone(),
            });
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
        if interval.crosses_call && !is_callee_saved(reg) {
            return Some(MachineAllocationInterference::CallerSavedAcrossCall {
                reg,
                vreg: interval.vreg,
            });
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
        if interval.crosses_call && !is_callee_saved(reg) {
            result.push(MachineAllocationInterference::CallerSavedAcrossCall {
                reg,
                vreg: interval.vreg,
            });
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

#[cfg(test)]
mod tests {
    use crate::hir::symbol::SymbolId;

    use super::super::target::{A0, A1, RA, S0, S1, T0};
    use super::super::{
        MachineFunction, MachineInst, MachineOpcode, MachineOperand, MachineReg, PseudoOpcode,
        RegClass, Rv64GcTarget, RvOpcode, analyze_machine_liveness,
    };
    use super::*;

    #[test]
    fn rejects_overlapping_assigned_interval() {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "overlap");
        let entry = function.entry;
        let lhs = function.add_vreg(RegClass::Int, None, Some("lhs".to_string()));
        let rhs = function.add_vreg(RegClass::Int, None, Some("rhs".to_string()));
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                vec![
                    MachineOperand::reg(MachineReg::virt(lhs)),
                    MachineOperand::imm(1),
                ],
            ),
        );
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                vec![
                    MachineOperand::reg(MachineReg::virt(rhs)),
                    MachineOperand::imm(2),
                ],
            ),
        );
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Addw),
                vec![
                    MachineOperand::reg(MachineReg::virt(lhs)),
                    MachineOperand::reg(MachineReg::virt(lhs)),
                    MachineOperand::reg(MachineReg::virt(rhs)),
                ],
            ),
        );

        let liveness = analyze_machine_liveness(&function);
        let mut matrix = MachineAllocationMatrix::new(Rv64GcTarget::default(), &liveness);
        matrix.assign(lhs, A0).expect("assign lhs");
        let rhs_interval = liveness.intervals.get(&rhs.raw()).expect("rhs interval");

        assert!(matches!(
            matrix.check_interval(rhs_interval, A0),
            Some(MachineAllocationInterference::AssignedVReg { vreg, .. }) if vreg == lhs
        ));
        assert!(matrix.can_assign(rhs_interval, A1));
    }

    #[test]
    fn rejects_fixed_register_interference_across_call() {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "fixed");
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
            .with_implicits(vec![A0], vec![RA]),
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

        let liveness = analyze_machine_liveness(&function);
        let matrix = MachineAllocationMatrix::new(Rv64GcTarget::default(), &liveness);
        let interval = liveness
            .intervals
            .get(&value.raw())
            .expect("value interval");

        assert!(matches!(
            matrix.check_interval(interval, A0),
            Some(MachineAllocationInterference::FixedUse { reg, .. }) if reg == A0
        ));
    }

    #[test]
    fn rejects_caller_saved_register_for_call_crossing_interval_without_fixed_defs() {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "call_cross");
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
            ),
        );
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::Copy),
                vec![
                    MachineOperand::reg(MachineReg::phys(A0)),
                    MachineOperand::reg(MachineReg::virt(value)),
                ],
            ),
        );

        let liveness = analyze_machine_liveness(&function);
        let matrix = MachineAllocationMatrix::new(Rv64GcTarget::default(), &liveness);
        let interval = liveness
            .intervals
            .get(&value.raw())
            .expect("value interval");

        assert!(interval.crosses_call);
        assert!(matches!(
            matrix.check_interval(interval, A1),
            Some(MachineAllocationInterference::CallerSavedAcrossCall { reg, vreg })
                if reg == A1 && vreg == value
        ));
        assert!(matrix.can_assign(interval, S1));
    }

    #[test]
    fn keeps_live_holes_available_for_other_values() {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "holes");
        let entry = function.entry;
        let first = function.add_vreg(RegClass::Int, None, Some("first".to_string()));
        let second = function.add_vreg(RegClass::Int, None, Some("second".to_string()));
        let tmp = function.add_vreg(RegClass::Int, None, Some("tmp".to_string()));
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
                MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                vec![
                    MachineOperand::reg(MachineReg::virt(tmp)),
                    MachineOperand::imm(0),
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
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                vec![
                    MachineOperand::reg(MachineReg::virt(first)),
                    MachineOperand::imm(3),
                ],
            ),
        );
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Addw),
                vec![
                    MachineOperand::reg(MachineReg::virt(first)),
                    MachineOperand::reg(MachineReg::virt(first)),
                    MachineOperand::reg(MachineReg::virt(tmp)),
                ],
            ),
        );

        let liveness = analyze_machine_liveness(&function);
        let mut matrix = MachineAllocationMatrix::new(Rv64GcTarget::default(), &liveness);
        matrix.assign(first, T0).expect("assign first");
        let second_interval = liveness
            .intervals
            .get(&second.raw())
            .expect("second interval");

        assert!(matrix.can_assign(second_interval, T0));
    }

    #[test]
    fn rejects_reserved_and_wrong_class_regs() {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "classes");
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
        let liveness = analyze_machine_liveness(&function);
        let matrix = MachineAllocationMatrix::new(Rv64GcTarget::default(), &liveness);
        let interval = liveness
            .intervals
            .get(&value.raw())
            .expect("value interval");

        assert!(matches!(
            matrix.check_interval(interval, S0),
            Some(MachineAllocationInterference::ReservedReg { reg }) if reg == S0
        ));
        assert!(matches!(
            matrix.check_interval(interval, super::super::target::FA0),
            Some(MachineAllocationInterference::WrongClass { actual, .. })
                if actual == RegClass::Float
        ));
    }
}
