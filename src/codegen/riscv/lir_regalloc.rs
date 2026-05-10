use std::collections::{HashMap, HashSet};

use crate::lir::{
    LirFunction, LirOperand, LirPlace, LirRvalue, LirStatement, LirTerminator, RematKind, VRegDecl,
    VRegId,
};
use crate::mir::MirType;

use super::machine::{
    FLOAT_CALLEE_SAVED, PhysReg, RegClass, compressed_int_leaf_pool,
    compressed_int_reg_pool,
};

#[derive(Debug, Clone, Default)]
pub(crate) struct LirRegisterAssignments {
    by_vreg: HashMap<u32, PhysReg>,
    used_int: Vec<PhysReg>,
    used_float: Vec<PhysReg>,
}

impl LirRegisterAssignments {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn assign(&mut self, vreg: VRegId, reg: PhysReg) {
        self.by_vreg.insert(vreg.raw(), reg);
        match reg.class() {
            RegClass::Int => push_unique(&mut self.used_int, reg),
            RegClass::Float => push_unique(&mut self.used_float, reg),
        }
    }

    pub(crate) fn get(&self, vreg: VRegId) -> Option<PhysReg> {
        self.by_vreg.get(&vreg.raw()).copied()
    }

    pub(crate) fn used_int_regs(&self) -> &[PhysReg] {
        &self.used_int
    }

    pub(crate) fn used_float_regs(&self) -> &[PhysReg] {
        &self.used_float
    }
}

#[derive(Debug, Clone, Copy)]
struct ActiveInterval {
    interval: LirLiveInterval,
    reg: PhysReg,
}

#[derive(Debug, Clone, Copy)]
struct LirLiveInterval {
    vreg: VRegId,
    class: RegClass,
    start: usize,
    end: usize,
    has_remat: bool,
}

#[derive(Debug, Clone, Copy)]
struct IntervalBuilder {
    vreg: VRegId,
    class: RegClass,
    start: usize,
    end: usize,
    has_remat: bool,
}

#[derive(Debug, Clone)]
struct BlockLiveness {
    start: usize,
    end: usize,
    events: Vec<(usize, Vec<VRegAccess>)>,
    uses: HashSet<u32>,
    defs: HashSet<u32>,
    live_in: HashSet<u32>,
    live_out: HashSet<u32>,
    successors: Vec<usize>,
}

#[derive(Debug, Clone, Copy)]
enum VRegAccess {
    Use(VRegId),
    Def(VRegId),
}

pub(crate) fn allocate_lir_function_registers(
    function: &LirFunction,
    is_leaf: bool,
) -> LirRegisterAssignments {
    let intervals = collect_intervals(function);
    let mut assignments = LirRegisterAssignments::new();

    let int_pool: Vec<PhysReg> = if is_leaf {
        compressed_int_leaf_pool()
    } else {
        compressed_int_reg_pool()
    };

    allocate_class(
        &intervals,
        RegClass::Int,
        &int_pool,
        &mut assignments,
    );
    allocate_class(
        &intervals,
        RegClass::Float,
        &FLOAT_CALLEE_SAVED,
        &mut assignments,
    );
    assignments
}

fn allocate_class(
    intervals: &[LirLiveInterval],
    class: RegClass,
    regs: &[PhysReg],
    assignments: &mut LirRegisterAssignments,
) {
    let mut class_intervals = intervals
        .iter()
        .copied()
        .filter(|interval| interval.class == class)
        .collect::<Vec<_>>();
    class_intervals.sort_by_key(|interval| (interval.start, interval.end, interval.vreg.raw()));

    let mut free = regs.to_vec();
    free.reverse();
    let mut active = Vec::<ActiveInterval>::new();
    let mut allocated = Vec::<ActiveInterval>::new();

    for interval in class_intervals {
        expire_old_intervals(interval.start, &mut active, &mut allocated, &mut free);
        if let Some(reg) = free.pop() {
            active.push(ActiveInterval { interval, reg });
            continue;
        }

        if interval.has_remat {
            continue;
        }

        let Some(spill_index) = active
            .iter()
            .enumerate()
            .max_by_key(|(_, active)| active.interval.end)
            .map(|(index, _)| index)
        else {
            continue;
        };

        if active[spill_index].interval.end > interval.end {
            let spilled = active.swap_remove(spill_index);
            active.push(ActiveInterval {
                interval,
                reg: spilled.reg,
            });
        }
    }

    allocated.extend(active);
    allocated.sort_by_key(|active| active.interval.vreg.raw());
    for active in allocated {
        assignments.assign(active.interval.vreg, active.reg);
    }
}

fn expire_old_intervals(
    start: usize,
    active: &mut Vec<ActiveInterval>,
    allocated: &mut Vec<ActiveInterval>,
    free: &mut Vec<PhysReg>,
) {
    let mut index = 0;
    while index < active.len() {
        if active[index].interval.end < start {
            let expired = active.swap_remove(index);
            free.push(expired.reg);
            allocated.push(expired);
        } else {
            index += 1;
        }
    }
}

fn collect_intervals(function: &LirFunction) -> Vec<LirLiveInterval> {
    let eligible = eligible_vregs(function);
    let mut blocks = collect_block_liveness(function, &eligible);
    solve_liveness(&mut blocks);

    let mut builders = HashMap::<u32, IntervalBuilder>::new();
    for block in &blocks {
        for vreg in block.live_in.iter().chain(block.live_out.iter()) {
            touch_vreg_raw(*vreg, block.start, &eligible, &mut builders);
            touch_vreg_raw(*vreg, block.end, &eligible, &mut builders);
        }
        for (position, accesses) in &block.events {
            for access in accesses {
                match access {
                    VRegAccess::Use(vreg) | VRegAccess::Def(vreg) => {
                        touch_vreg(*vreg, *position, &eligible, &mut builders);
                    }
                }
            }
        }
    }

    let mut intervals = builders
        .into_values()
        .map(|builder| LirLiveInterval {
            vreg: builder.vreg,
            class: builder.class,
            start: builder.start,
            end: builder.end,
            has_remat: builder.has_remat,
        })
        .collect::<Vec<_>>();
    intervals.sort_by_key(|interval| (interval.start, interval.end, interval.vreg.raw()));
    intervals
}

fn collect_block_liveness(
    function: &LirFunction,
    eligible: &HashMap<u32, RegClass>,
) -> Vec<BlockLiveness> {
    let mut blocks = Vec::new();
    let mut position = 0usize;
    for (_, block) in function.blocks.iter() {
        let start = position;
        let mut events = Vec::new();
        let mut uses = HashSet::new();
        let mut defs = HashSet::new();
        let mut seen_defs = HashSet::new();

        for statement in &block.statements {
            let accesses = statement_accesses(statement);
            record_block_accesses(&accesses, eligible, &mut uses, &mut defs, &mut seen_defs);
            events.push((position, accesses));
            position += 1;
        }
        let accesses = terminator_accesses(&block.terminator);
        record_block_accesses(&accesses, eligible, &mut uses, &mut defs, &mut seen_defs);
        events.push((position, accesses));
        let end = position;
        position += 1;

        blocks.push(BlockLiveness {
            start,
            end,
            events,
            uses,
            defs,
            live_in: HashSet::new(),
            live_out: HashSet::new(),
            successors: terminator_successors(&block.terminator, function.blocks.len()),
        });
    }
    blocks
}

fn record_block_accesses(
    accesses: &[VRegAccess],
    eligible: &HashMap<u32, RegClass>,
    uses: &mut HashSet<u32>,
    defs: &mut HashSet<u32>,
    seen_defs: &mut HashSet<u32>,
) {
    for access in accesses {
        match access {
            VRegAccess::Use(vreg) => {
                let raw = vreg.raw();
                if eligible.contains_key(&raw) && !seen_defs.contains(&raw) {
                    uses.insert(raw);
                }
            }
            VRegAccess::Def(vreg) => {
                let raw = vreg.raw();
                if eligible.contains_key(&raw) {
                    seen_defs.insert(raw);
                    defs.insert(raw);
                }
            }
        }
    }
}

fn solve_liveness(blocks: &mut [BlockLiveness]) {
    let mut changed = true;
    while changed {
        changed = false;
        for index in (0..blocks.len()).rev() {
            let mut live_out = HashSet::new();
            for successor in blocks[index].successors.clone() {
                live_out.extend(blocks[successor].live_in.iter().copied());
            }

            let mut live_in = blocks[index].uses.clone();
            for vreg in &live_out {
                if !blocks[index].defs.contains(vreg) {
                    live_in.insert(*vreg);
                }
            }

            if live_in != blocks[index].live_in || live_out != blocks[index].live_out {
                blocks[index].live_in = live_in;
                blocks[index].live_out = live_out;
                changed = true;
            }
        }
    }
}

fn eligible_vregs(function: &LirFunction) -> HashMap<u32, RegClass> {
    let mut eligible = HashMap::new();
    for (vreg_id, vreg) in function.vregs.iter() {
        if let Some(class) = vreg_reg_class(vreg) {
            eligible.insert(vreg_id.raw(), class);
        }
    }
    eligible
}

fn vreg_reg_class(vreg: &VRegDecl) -> Option<RegClass> {
    match vreg.ty {
        MirType::I32 | MirType::Pointer { .. } => Some(RegClass::Int),
        MirType::F32 => Some(RegClass::Float),
        MirType::Void => None,
    }
}

fn statement_accesses(statement: &LirStatement) -> Vec<VRegAccess> {
    let mut accesses = Vec::new();
    match statement {
        LirStatement::Assign { place, rvalue } => {
            collect_rvalue_uses(rvalue, &mut accesses);
            collect_place_definition_or_address_uses(place, &mut accesses);
        }
        LirStatement::Store { address, value, .. } => {
            collect_operand_uses(address, &mut accesses);
            collect_operand_uses(value, &mut accesses);
        }
        LirStatement::ZeroInit { place, .. } => collect_place_address_uses(place, &mut accesses),
    }
    accesses
}

fn terminator_accesses(terminator: &LirTerminator) -> Vec<VRegAccess> {
    let mut accesses = Vec::new();
    match terminator {
        LirTerminator::SwitchBool { discr, .. } => collect_operand_uses(discr, &mut accesses),
        LirTerminator::Call {
            args, destination, ..
        } => {
            for arg in args {
                collect_operand_uses(arg, &mut accesses);
            }
            if let Some(destination) = destination {
                collect_place_definition_or_address_uses(destination, &mut accesses);
            }
        }
        LirTerminator::Return(Some(value)) => collect_operand_uses(value, &mut accesses),
        LirTerminator::Goto(_) | LirTerminator::Return(None) | LirTerminator::Unreachable => {}
    }
    accesses
}

fn collect_rvalue_uses(rvalue: &LirRvalue, out: &mut Vec<VRegAccess>) {
    match rvalue {
        LirRvalue::Use(operand) => collect_operand_uses(operand, out),
        LirRvalue::Unary { arg, .. } | LirRvalue::Cast { arg, .. } => {
            collect_operand_uses(arg, out);
        }
        LirRvalue::Binary { lhs, rhs, .. } => {
            collect_operand_uses(lhs, out);
            collect_operand_uses(rhs, out);
        }
        LirRvalue::AddressOf(place) | LirRvalue::Load(place) => {
            collect_place_address_uses(place, out);
        }
    }
}

fn collect_operand_uses(operand: &LirOperand, out: &mut Vec<VRegAccess>) {
    match operand {
        LirOperand::Copy(place) | LirOperand::Move(place) => {
            collect_place_value_uses(place, out);
        }
        LirOperand::Const(_) => {}
    }
}

fn collect_place_definition_or_address_uses(place: &LirPlace, out: &mut Vec<VRegAccess>) {
    match place {
        LirPlace::VReg(vreg) => out.push(VRegAccess::Def(*vreg)),
        LirPlace::FrameObject(_)
        | LirPlace::Global(_)
        | LirPlace::Deref(_)
        | LirPlace::Index { .. } => collect_place_address_uses(place, out),
    }
}

fn collect_place_value_uses(place: &LirPlace, out: &mut Vec<VRegAccess>) {
    match place {
        LirPlace::VReg(vreg) => out.push(VRegAccess::Use(*vreg)),
        LirPlace::Deref(address) => collect_operand_uses(address, out),
        LirPlace::Index { base, index, .. } => {
            collect_place_address_uses(base, out);
            collect_operand_uses(index, out);
        }
        LirPlace::FrameObject(_) | LirPlace::Global(_) => {}
    }
}

fn collect_place_address_uses(place: &LirPlace, out: &mut Vec<VRegAccess>) {
    match place {
        LirPlace::Deref(address) => collect_operand_uses(address, out),
        LirPlace::Index { base, index, .. } => {
            collect_place_address_uses(base, out);
            collect_operand_uses(index, out);
        }
        LirPlace::VReg(_) | LirPlace::FrameObject(_) | LirPlace::Global(_) => {}
    }
}

fn terminator_successors(terminator: &LirTerminator, block_count: usize) -> Vec<usize> {
    let mut successors = Vec::new();
    match terminator {
        LirTerminator::Goto(target) | LirTerminator::Call { target, .. } => {
            push_successor(&mut successors, target.raw(), block_count);
        }
        LirTerminator::SwitchBool {
            false_target,
            true_target,
            ..
        } => {
            push_successor(&mut successors, false_target.raw(), block_count);
            push_successor(&mut successors, true_target.raw(), block_count);
        }
        LirTerminator::Return(_) | LirTerminator::Unreachable => {}
    }
    successors
}

fn push_successor(successors: &mut Vec<usize>, raw: u32, block_count: usize) {
    let index = raw as usize;
    if index < block_count && !successors.contains(&index) {
        successors.push(index);
    }
}

fn touch_vreg(
    vreg: VRegId,
    position: usize,
    eligible: &HashMap<u32, RegClass>,
    builders: &mut HashMap<u32, IntervalBuilder>,
) {
    touch_vreg_raw(vreg.raw(), position, eligible, builders);
}

fn touch_vreg_raw(
    vreg: u32,
    position: usize,
    eligible: &HashMap<u32, RegClass>,
    builders: &mut HashMap<u32, IntervalBuilder>,
) {
    if let Some(class) = eligible.get(&vreg).copied() {
        builders
            .entry(vreg)
            .and_modify(|builder| {
                builder.start = builder.start.min(position);
                builder.end = builder.end.max(position);
            })
            .or_insert(IntervalBuilder {
                vreg: VRegId::from_raw(vreg),
                class,
                start: position,
                end: position,
                has_remat: false,
            });
    }
}

fn push_unique(regs: &mut Vec<PhysReg>, reg: PhysReg) {
    if !regs.contains(&reg) {
        regs.push(reg);
    }
}

pub(crate) fn vreg_remat_kind(function: &LirFunction, vreg: VRegId) -> Option<RematKind> {
    function.vregs.get(vreg).and_then(|decl| decl.remat)
}
