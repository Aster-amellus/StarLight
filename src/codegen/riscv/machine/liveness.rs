use std::collections::{BTreeMap, BTreeSet};

use super::{
    MachineBlockId, MachineFunction, MachineInst, MachineOperand, MachineReg, MachineVRegId,
    PhysReg, RegClass, SlotIndex,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MachineRegAccess {
    Use(MachineVRegId),
    Def(MachineVRegId),
    FixedUse(PhysReg),
    FixedDef(PhysReg),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MachineBlockLiveness {
    pub uses: BTreeSet<u32>,
    pub defs: BTreeSet<u32>,
    pub live_in: BTreeSet<u32>,
    pub live_out: BTreeSet<u32>,
    pub successors: Vec<MachineBlockId>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MachineLiveSegment {
    pub start: SlotIndex,
    pub end: SlotIndex,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MachineLiveInterval {
    pub vreg: MachineVRegId,
    pub class: RegClass,
    pub segments: Vec<MachineLiveSegment>,
    pub uses: Vec<SlotIndex>,
    pub defs: Vec<SlotIndex>,
    pub crosses_call: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MachineLiveIntervals {
    pub block_liveness: BTreeMap<u32, MachineBlockLiveness>,
    pub intervals: BTreeMap<u32, MachineLiveInterval>,
    pub fixed_uses: BTreeMap<SlotIndex, Vec<PhysReg>>,
    pub fixed_defs: BTreeMap<SlotIndex, Vec<PhysReg>>,
}

pub fn analyze_machine_liveness(function: &MachineFunction) -> MachineLiveIntervals {
    let mut block_liveness = initial_block_liveness(function);
    solve_block_liveness(&mut block_liveness);
    let builder = LiveIntervalBuilder::new(function, block_liveness);
    builder.build()
}

fn initial_block_liveness(function: &MachineFunction) -> BTreeMap<u32, MachineBlockLiveness> {
    let mut result = BTreeMap::new();
    for (block_id, block) in function.blocks.iter() {
        let mut uses = BTreeSet::new();
        let mut defs = BTreeSet::new();
        for inst in &block.insts {
            for access in collect_inst_accesses(inst) {
                match access {
                    MachineRegAccess::Use(vreg) => {
                        if !defs.contains(&vreg.raw()) {
                            uses.insert(vreg.raw());
                        }
                    }
                    MachineRegAccess::Def(vreg) => {
                        defs.insert(vreg.raw());
                    }
                    MachineRegAccess::FixedUse(_) | MachineRegAccess::FixedDef(_) => {}
                }
            }
        }
        result.insert(
            block_id.raw(),
            MachineBlockLiveness {
                uses,
                defs,
                live_in: BTreeSet::new(),
                live_out: BTreeSet::new(),
                successors: function.block_successors(block),
            },
        );
    }
    result
}

fn solve_block_liveness(block_liveness: &mut BTreeMap<u32, MachineBlockLiveness>) {
    loop {
        let mut changed = false;
        let keys = block_liveness.keys().copied().collect::<Vec<_>>();
        for block_raw in keys.into_iter().rev() {
            let Some(block) = block_liveness.get(&block_raw) else {
                continue;
            };
            let mut live_out = BTreeSet::new();
            for succ in &block.successors {
                if let Some(succ_liveness) = block_liveness.get(&succ.raw()) {
                    live_out.extend(succ_liveness.live_in.iter().copied());
                }
            }
            let mut live_in = block.uses.clone();
            for value in &live_out {
                if !block.defs.contains(value) {
                    live_in.insert(*value);
                }
            }

            let Some(block) = block_liveness.get_mut(&block_raw) else {
                continue;
            };
            if block.live_in != live_in || block.live_out != live_out {
                block.live_in = live_in;
                block.live_out = live_out;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
}

struct LiveIntervalBuilder<'a> {
    function: &'a MachineFunction,
    block_liveness: BTreeMap<u32, MachineBlockLiveness>,
    intervals: BTreeMap<u32, MachineLiveInterval>,
    fixed_uses: BTreeMap<SlotIndex, Vec<PhysReg>>,
    fixed_defs: BTreeMap<SlotIndex, Vec<PhysReg>>,
}

impl<'a> LiveIntervalBuilder<'a> {
    fn new(
        function: &'a MachineFunction,
        block_liveness: BTreeMap<u32, MachineBlockLiveness>,
    ) -> Self {
        Self {
            function,
            block_liveness,
            intervals: BTreeMap::new(),
            fixed_uses: BTreeMap::new(),
            fixed_defs: BTreeMap::new(),
        }
    }

    fn build(mut self) -> MachineLiveIntervals {
        for (vreg, decl) in self.function.vregs.iter() {
            self.intervals.insert(
                vreg.raw(),
                MachineLiveInterval {
                    vreg,
                    class: decl.class,
                    segments: Vec::new(),
                    uses: Vec::new(),
                    defs: Vec::new(),
                    crosses_call: false,
                },
            );
        }

        for (block_id, block) in self.function.blocks.iter() {
            let block_start = SlotIndex::block_start(block_id);
            let block_end = SlotIndex::block_end(block_id, block.insts.len());
            let mut active = BTreeMap::<u32, SlotIndex>::new();
            if let Some(liveness) = self.block_liveness.get(&block_id.raw()) {
                for raw in &liveness.live_out {
                    active.insert(*raw, block_end);
                }
            }

            for inst_index in (0..block.insts.len()).rev() {
                let inst = &block.insts[inst_index];
                let early = SlotIndex::early(block_id, inst_index);
                let late = SlotIndex::late(block_id, inst_index);
                let accesses = collect_inst_accesses(inst);
                for access in &accesses {
                    match access {
                        MachineRegAccess::FixedUse(reg) => {
                            self.fixed_uses.entry(early).or_default().push(*reg);
                        }
                        MachineRegAccess::FixedDef(reg) => {
                            self.fixed_defs.entry(late).or_default().push(*reg);
                        }
                        MachineRegAccess::Use(_) | MachineRegAccess::Def(_) => {}
                    }
                }
                let mut seen_defs = BTreeSet::new();
                for access in &accesses {
                    if let MachineRegAccess::Def(vreg) = access {
                        if seen_defs.insert(vreg.raw()) {
                            self.record_def(*vreg, late);
                            if let Some(end) = active.remove(&vreg.raw()) {
                                self.add_segment(vreg.raw(), late, end);
                            } else {
                                self.add_segment(vreg.raw(), late, late);
                            }
                        }
                    }
                }
                let mut seen_uses = BTreeSet::new();
                for access in &accesses {
                    if let MachineRegAccess::Use(vreg) = access {
                        if seen_uses.insert(vreg.raw()) {
                            self.record_use(*vreg, early);
                            active.entry(vreg.raw()).or_insert(early);
                        }
                    }
                }
            }
            for (raw, end) in active {
                self.add_segment(raw, block_start, end);
            }
        }

        let call_crossing_values = self.call_crossing_values();
        for interval in self.intervals.values_mut() {
            interval.segments.sort_by_key(|segment| segment.start);
            interval.segments = merge_segments(&interval.segments);
            interval.uses.sort();
            interval.uses.dedup();
            interval.defs.sort();
            interval.defs.dedup();
            interval.crosses_call = call_crossing_values.contains(&interval.vreg.raw());
        }

        MachineLiveIntervals {
            block_liveness: self.block_liveness,
            intervals: self.intervals,
            fixed_uses: self.fixed_uses,
            fixed_defs: self.fixed_defs,
        }
    }

    fn add_segment(&mut self, vreg_raw: u32, start: SlotIndex, end: SlotIndex) {
        if start > end {
            return;
        }
        if let Some(interval) = self.intervals.get_mut(&vreg_raw) {
            interval.segments.push(MachineLiveSegment { start, end });
        }
    }

    fn record_use(&mut self, vreg: MachineVRegId, slot: SlotIndex) {
        if let Some(interval) = self.intervals.get_mut(&vreg.raw()) {
            interval.uses.push(slot);
        }
    }

    fn record_def(&mut self, vreg: MachineVRegId, slot: SlotIndex) {
        if let Some(interval) = self.intervals.get_mut(&vreg.raw()) {
            interval.defs.push(slot);
        }
    }

    fn call_crossing_values(&self) -> BTreeSet<u32> {
        let mut result = BTreeSet::new();
        for (block_id, block) in self.function.blocks.iter() {
            let mut live = self
                .block_liveness
                .get(&block_id.raw())
                .map(|liveness| liveness.live_out.clone())
                .unwrap_or_default();
            for inst in block.insts.iter().rev() {
                let accesses = collect_inst_accesses(inst);
                if inst.is_call() {
                    let call_defs = accesses
                        .iter()
                        .filter_map(|access| match access {
                            MachineRegAccess::Def(vreg) => Some(vreg.raw()),
                            MachineRegAccess::Use(_)
                            | MachineRegAccess::FixedUse(_)
                            | MachineRegAccess::FixedDef(_) => None,
                        })
                        .collect::<BTreeSet<_>>();
                    result.extend(live.iter().copied().filter(|raw| !call_defs.contains(raw)));
                }
                for access in &accesses {
                    if let MachineRegAccess::Def(vreg) = access {
                        live.remove(&vreg.raw());
                    }
                }
                for access in &accesses {
                    if let MachineRegAccess::Use(vreg) = access {
                        live.insert(vreg.raw());
                    }
                }
            }
        }
        result
    }
}

fn merge_segments(segments: &[MachineLiveSegment]) -> Vec<MachineLiveSegment> {
    let mut result = Vec::<MachineLiveSegment>::new();
    for segment in segments {
        let Some(last) = result.last_mut() else {
            result.push(*segment);
            continue;
        };
        if segment.start <= last.end {
            if segment.end > last.end {
                last.end = segment.end;
            }
        } else {
            result.push(*segment);
        }
    }
    result
}

fn collect_inst_accesses(inst: &MachineInst) -> Vec<MachineRegAccess> {
    let mut accesses = Vec::new();
    match inst.opcode {
        super::MachineOpcode::Rv(opcode) => match opcode.profile() {
            super::OperandProfile::R { .. } => {
                push_def_operand(inst, 0, &mut accesses);
                push_use_operand(inst, 1, &mut accesses);
                push_use_operand(inst, 2, &mut accesses);
            }
            super::OperandProfile::R4 { .. } => {
                push_def_operand(inst, 0, &mut accesses);
                push_use_operand(inst, 1, &mut accesses);
                push_use_operand(inst, 2, &mut accesses);
                push_use_operand(inst, 3, &mut accesses);
            }
            super::OperandProfile::I { .. } | super::OperandProfile::Unary { .. } => {
                push_def_operand(inst, 0, &mut accesses);
                push_use_operand(inst, 1, &mut accesses);
            }
            super::OperandProfile::Load { .. } => {
                push_def_operand(inst, 0, &mut accesses);
                push_use_operand(inst, 1, &mut accesses);
            }
            super::OperandProfile::Store { .. } => {
                push_use_operand(inst, 0, &mut accesses);
                push_use_operand(inst, 1, &mut accesses);
            }
            super::OperandProfile::Branch { .. } => {
                push_use_operand(inst, 0, &mut accesses);
                push_use_operand(inst, 1, &mut accesses);
            }
            super::OperandProfile::U { .. } | super::OperandProfile::J { .. } => {
                push_def_operand(inst, 0, &mut accesses);
            }
            super::OperandProfile::Jalr { .. } => {
                push_def_operand(inst, 0, &mut accesses);
                push_use_operand(inst, 1, &mut accesses);
            }
            super::OperandProfile::Csr { .. } => {
                push_def_operand(inst, 0, &mut accesses);
                push_use_operand(inst, 2, &mut accesses);
            }
            super::OperandProfile::CsrImm { .. } => {
                push_def_operand(inst, 0, &mut accesses);
            }
            super::OperandProfile::AtomicLoad { .. } => {
                push_def_operand(inst, 0, &mut accesses);
                push_use_operand(inst, 1, &mut accesses);
            }
            super::OperandProfile::AtomicStore { .. } => {
                push_def_operand(inst, 0, &mut accesses);
                push_use_operand(inst, 1, &mut accesses);
                push_use_operand(inst, 2, &mut accesses);
            }
            super::OperandProfile::None
            | super::OperandProfile::Fence
            | super::OperandProfile::Compressed(_) => {
                for operand in &inst.operands {
                    if let MachineOperand::Reg(reg) = operand {
                        push_reg_use(*reg, &mut accesses);
                    }
                }
            }
        },
        super::MachineOpcode::Pseudo(opcode) => match opcode {
            super::PseudoOpcode::Copy
            | super::PseudoOpcode::LoadImm
            | super::PseudoOpcode::LoadAddress
            | super::PseudoOpcode::FrameAddress
            | super::PseudoOpcode::SpillLoad => {
                push_def_operand(inst, 0, &mut accesses);
                if matches!(opcode, super::PseudoOpcode::Copy) {
                    push_use_operand(inst, 1, &mut accesses);
                }
            }
            super::PseudoOpcode::SpillStore => {
                push_use_operand(inst, 0, &mut accesses);
            }
            super::PseudoOpcode::Call | super::PseudoOpcode::Return => {}
            super::PseudoOpcode::ParallelCopy => {
                for operands in inst.operands.chunks(2) {
                    if let Some(dst) = operands.first() {
                        push_operand_reg(dst, true, &mut accesses);
                    }
                    if let Some(src) = operands.get(1) {
                        push_operand_reg(src, false, &mut accesses);
                    }
                }
            }
        },
    }
    for reg in &inst.implicit_uses {
        accesses.push(MachineRegAccess::FixedUse(*reg));
    }
    for reg in &inst.implicit_defs {
        accesses.push(MachineRegAccess::FixedDef(*reg));
    }
    accesses
}

fn push_def_operand(inst: &MachineInst, index: usize, accesses: &mut Vec<MachineRegAccess>) {
    if let Some(operand) = inst.operands.get(index) {
        push_operand_reg(operand, true, accesses);
    }
}

fn push_use_operand(inst: &MachineInst, index: usize, accesses: &mut Vec<MachineRegAccess>) {
    if let Some(operand) = inst.operands.get(index) {
        push_operand_reg(operand, false, accesses);
    }
}

fn push_operand_reg(operand: &MachineOperand, is_def: bool, accesses: &mut Vec<MachineRegAccess>) {
    if let MachineOperand::Reg(reg) = operand {
        match (reg, is_def) {
            (MachineReg::Virt(vreg), true) => accesses.push(MachineRegAccess::Def(*vreg)),
            (MachineReg::Virt(vreg), false) => accesses.push(MachineRegAccess::Use(*vreg)),
            (MachineReg::Phys(reg), true) => accesses.push(MachineRegAccess::FixedDef(*reg)),
            (MachineReg::Phys(reg), false) => accesses.push(MachineRegAccess::FixedUse(*reg)),
        }
    }
}

fn push_reg_use(reg: MachineReg, accesses: &mut Vec<MachineRegAccess>) {
    match reg {
        MachineReg::Virt(vreg) => accesses.push(MachineRegAccess::Use(vreg)),
        MachineReg::Phys(reg) => accesses.push(MachineRegAccess::FixedUse(reg)),
    }
}

#[cfg(test)]
mod tests {
    use crate::hir::symbol::SymbolId;

    use super::super::target::{A0, RA, ZERO};
    use super::super::{
        MachineFunction, MachineInst, MachineOpcode, MachineOperand, MachineReg, PseudoOpcode,
        RegClass, RvOpcode,
    };
    use super::*;

    #[test]
    fn keeps_live_holes_for_redefined_value() {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "holes");
        let entry = function.entry;
        let value = function.add_vreg(RegClass::Int, None, Some("value".to_string()));
        let tmp = function.add_vreg(RegClass::Int, None, Some("tmp".to_string()));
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
                    MachineOperand::reg(MachineReg::virt(tmp)),
                    MachineOperand::imm(2),
                ],
            ),
        );
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Addw),
                vec![
                    MachineOperand::reg(MachineReg::virt(value)),
                    MachineOperand::reg(MachineReg::virt(value)),
                    MachineOperand::reg(MachineReg::virt(tmp)),
                ],
            ),
        );

        let liveness = analyze_machine_liveness(&function);
        let interval = liveness
            .intervals
            .get(&value.raw())
            .expect("value interval");

        assert_eq!(interval.uses.len(), 1);
        assert_eq!(interval.segments.len(), 2);
    }

    #[test]
    fn marks_intervals_crossing_calls() {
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
            )
            .with_implicits(vec![A0], vec![RA]),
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
        let interval = liveness
            .intervals
            .get(&value.raw())
            .expect("value interval");

        assert!(interval.crosses_call);
        assert!(liveness.fixed_uses.values().any(|regs| regs.contains(&A0)));
        assert!(liveness.fixed_defs.values().any(|regs| regs.contains(&RA)));
    }

    #[test]
    fn marks_cfg_live_out_values_crossing_calls() {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "cfg_call_cross");
        let entry = function.entry;
        let use_block = function.append_block(Some("use".to_string()));
        let call_block = function.append_block(Some("call".to_string()));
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
                MachineOpcode::Rv(RvOpcode::Jal),
                vec![
                    MachineOperand::reg(MachineReg::phys(ZERO)),
                    MachineOperand::block(call_block),
                ],
            ),
        );
        function.append_inst(
            call_block,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::Call),
                vec![MachineOperand::Symbol(SymbolId::from_raw(1))],
            )
            .with_implicits(vec![A0], vec![RA]),
        );
        function.append_inst(
            call_block,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Jal),
                vec![
                    MachineOperand::reg(MachineReg::phys(ZERO)),
                    MachineOperand::block(use_block),
                ],
            ),
        );
        function.append_inst(
            use_block,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::Copy),
                vec![
                    MachineOperand::reg(MachineReg::phys(A0)),
                    MachineOperand::reg(MachineReg::virt(value)),
                ],
            ),
        );

        let liveness = analyze_machine_liveness(&function);
        let interval = liveness
            .intervals
            .get(&value.raw())
            .expect("value interval");

        assert!(
            liveness
                .block_liveness
                .get(&call_block.raw())
                .expect("call block liveness")
                .live_out
                .contains(&value.raw())
        );
        assert!(interval.crosses_call);
    }
}
