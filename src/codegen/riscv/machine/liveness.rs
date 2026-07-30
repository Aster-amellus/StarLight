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

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct MachineRegisterPressure {
    pub(super) int: usize,
    pub(super) float: usize,
}

impl MachineRegisterPressure {
    pub(super) fn raise_to(&mut self, other: Self) {
        self.int = self.int.max(other.int);
        self.float = self.float.max(other.float);
    }
}

pub fn analyze_machine_liveness(function: &MachineFunction) -> MachineLiveIntervals {
    let mut block_liveness = initial_block_liveness(function);
    solve_block_liveness(&mut block_liveness);
    let builder = LiveIntervalBuilder::new(function, block_liveness);
    builder.build()
}

pub(super) fn peak_register_pressure(
    function: &MachineFunction,
    selected_blocks: &[MachineBlockId],
) -> MachineRegisterPressure {
    let liveness = analyze_machine_liveness(function);
    let classes = function
        .vregs
        .iter()
        .map(|(vreg, declaration)| (vreg.raw(), declaration.class))
        .collect::<BTreeMap<_, _>>();
    let mut peak = MachineRegisterPressure::default();
    let empty_live_out = BTreeSet::new();
    for (block, data) in function.blocks.iter() {
        if !selected_blocks.contains(&block) {
            continue;
        }
        let live_out = liveness
            .block_liveness
            .get(&block.raw())
            .map(|facts| &facts.live_out)
            .unwrap_or(&empty_live_out);
        peak.raise_to(block_register_pressure(&data.insts, live_out, &classes));
    }
    peak
}

pub(super) fn block_register_pressure(
    insts: &[MachineInst],
    live_out: &BTreeSet<u32>,
    vreg_classes: &BTreeMap<u32, RegClass>,
) -> MachineRegisterPressure {
    let mut live = live_out.clone();
    let mut peak = register_pressure_of(&live, vreg_classes);
    for inst in insts.iter().rev() {
        let accesses = collect_inst_accesses(inst);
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
        peak.raise_to(register_pressure_of(&live, vreg_classes));
    }
    peak
}

fn register_pressure_of(
    live: &BTreeSet<u32>,
    vreg_classes: &BTreeMap<u32, RegClass>,
) -> MachineRegisterPressure {
    let mut pressure = MachineRegisterPressure::default();
    for vreg in live {
        match vreg_classes.get(vreg) {
            Some(RegClass::Int) => pressure.int += 1,
            Some(RegClass::Float) => pressure.float += 1,
            None => {}
        }
    }
    pressure
}

fn initial_block_liveness(function: &MachineFunction) -> BTreeMap<u32, MachineBlockLiveness> {
    let mut result = BTreeMap::new();
    for (block_id, block) in function.blocks.iter() {
        let mut uses = BTreeSet::new();
        let mut defs = BTreeSet::new();
        for inst in &block.insts {
            let accesses = collect_inst_accesses(inst);
            // Machine uses occur at the early slot and definitions at the
            // late slot. Record every upward-exposed use before adding this
            // instruction's definitions so two-address updates such as
            // `addiw r, r, 1` keep the incoming value live across the CFG.
            for access in &accesses {
                match access {
                    MachineRegAccess::Use(vreg) => {
                        if !defs.contains(&vreg.raw()) {
                            uses.insert(vreg.raw());
                        }
                    }
                    MachineRegAccess::Def(_)
                    | MachineRegAccess::FixedUse(_)
                    | MachineRegAccess::FixedDef(_) => {}
                }
            }
            for access in accesses {
                match access {
                    MachineRegAccess::Def(vreg) => {
                        defs.insert(vreg.raw());
                    }
                    MachineRegAccess::Use(_)
                    | MachineRegAccess::FixedUse(_)
                    | MachineRegAccess::FixedDef(_) => {}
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
    let Some(max_value) = max_liveness_value(block_liveness) else {
        return;
    };
    let word_count = max_value as usize / 64 + 1;
    let keys = block_liveness.keys().copied().collect::<Vec<_>>();
    let block_indices = keys
        .iter()
        .enumerate()
        .map(|(index, block)| (*block, index))
        .collect::<BTreeMap<_, _>>();

    let uses = keys
        .iter()
        .map(|block| set_to_bits(&block_liveness[block].uses, word_count))
        .collect::<Vec<_>>();
    let defs = keys
        .iter()
        .map(|block| set_to_bits(&block_liveness[block].defs, word_count))
        .collect::<Vec<_>>();
    let successors = keys
        .iter()
        .map(|block| {
            block_liveness[block]
                .successors
                .iter()
                .filter_map(|successor| block_indices.get(&successor.raw()).copied())
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();

    let mut live_in = vec![vec![0u64; word_count]; keys.len()];
    let mut live_out = vec![vec![0u64; word_count]; keys.len()];
    loop {
        let mut changed = false;
        for index in (0..keys.len()).rev() {
            let mut next_out = vec![0u64; word_count];
            for successor in &successors[index] {
                for (dst, src) in next_out.iter_mut().zip(live_in[*successor].iter()) {
                    *dst |= *src;
                }
            }
            let mut next_in = uses[index].clone();
            for ((dst, out), defs) in next_in
                .iter_mut()
                .zip(next_out.iter())
                .zip(defs[index].iter())
            {
                *dst |= *out & !*defs;
            }

            if live_in[index] != next_in || live_out[index] != next_out {
                live_in[index] = next_in;
                live_out[index] = next_out;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    for (index, block_raw) in keys.into_iter().enumerate() {
        if let Some(block) = block_liveness.get_mut(&block_raw) {
            block.live_in = bits_to_set(&live_in[index]);
            block.live_out = bits_to_set(&live_out[index]);
        }
    }
}

fn max_liveness_value(block_liveness: &BTreeMap<u32, MachineBlockLiveness>) -> Option<u32> {
    block_liveness
        .values()
        .flat_map(|block| block.uses.iter().chain(block.defs.iter()))
        .copied()
        .max()
}

fn set_to_bits(values: &BTreeSet<u32>, word_count: usize) -> Vec<u64> {
    let mut bits = vec![0u64; word_count];
    for value in values {
        let index = *value as usize;
        if let Some(word) = bits.get_mut(index / 64) {
            *word |= 1u64 << (index % 64);
        }
    }
    bits
}

fn bits_to_set(bits: &[u64]) -> BTreeSet<u32> {
    let mut values = BTreeSet::new();
    for (word_index, mut word) in bits.iter().copied().enumerate() {
        while word != 0 {
            let bit = word.trailing_zeros();
            values.insert((word_index * 64 + bit as usize) as u32);
            word &= word - 1;
        }
    }
    values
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

pub(super) fn collect_inst_accesses(inst: &MachineInst) -> Vec<MachineRegAccess> {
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
            super::OperandProfile::None | super::OperandProfile::Fence => {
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
            super::PseudoOpcode::JumpTable => {
                push_use_operand(inst, 0, &mut accesses);
            }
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
