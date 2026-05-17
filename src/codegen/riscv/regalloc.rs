use std::collections::{HashMap, HashSet};

use crate::lir::{
    LirFunction, LirOperand, LirPlace, LirRvalue, LirStatement, LirTerminator, VRegDecl, VRegId,
};
use crate::mir::MirType;

use super::machine::{
    FLOAT_CALLEE_SAVED, FLOAT_CALLER_SAVED_ALLOCATABLE, INT_CALLEE_SAVED,
    INT_CALLER_SAVED_ALLOCATABLE, PhysReg, RegClass, is_callee_saved,
};

#[derive(Debug, Clone, Default)]
pub(crate) struct LirRegisterAssignments {
    by_vreg: HashMap<u32, PhysReg>,
    saved_int: Vec<PhysReg>,
    saved_float: Vec<PhysReg>,
}

impl LirRegisterAssignments {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn assign(&mut self, vreg: VRegId, reg: PhysReg) {
        self.by_vreg.insert(vreg.raw(), reg);
        self.record_saved_reg(reg);
    }

    fn rebuild_saved_regs(&mut self) {
        self.saved_int.clear();
        self.saved_float.clear();
        for reg in self.by_vreg.values().copied().collect::<Vec<_>>() {
            self.record_saved_reg(reg);
        }
    }

    fn record_saved_reg(&mut self, reg: PhysReg) {
        match reg.class() {
            RegClass::Int => {
                if is_callee_saved(reg) {
                    push_unique(&mut self.saved_int, reg);
                }
            }
            RegClass::Float => {
                if is_callee_saved(reg) {
                    push_unique(&mut self.saved_float, reg);
                }
            }
        }
    }

    pub(crate) fn get(&self, vreg: VRegId) -> Option<PhysReg> {
        self.by_vreg.get(&vreg.raw()).copied()
    }

    pub(crate) fn saved_int_regs(&self) -> &[PhysReg] {
        &self.saved_int
    }

    pub(crate) fn saved_float_regs(&self) -> &[PhysReg] {
        &self.saved_float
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
    crosses_call: bool,
    use_count: usize,
    weighted_use_count: usize,
}

#[derive(Debug, Clone, Copy)]
struct IntervalBuilder {
    vreg: VRegId,
    class: RegClass,
    start: usize,
    end: usize,
}

#[derive(Debug, Clone)]
struct BlockLiveness {
    start: usize,
    end: usize,
    loop_depth: usize,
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

pub(crate) fn allocate_lir_function_registers(function: &LirFunction) -> LirRegisterAssignments {
    let intervals = collect_intervals(function);
    let copy_hints = collect_copy_hints(function);
    let mut assignments = LirRegisterAssignments::new();
    allocate_class(
        &intervals,
        RegClass::Int,
        &INT_CALLER_SAVED_ALLOCATABLE,
        &INT_CALLEE_SAVED,
        &mut assignments,
    );
    allocate_class(
        &intervals,
        RegClass::Float,
        &FLOAT_CALLER_SAVED_ALLOCATABLE,
        &FLOAT_CALLEE_SAVED,
        &mut assignments,
    );
    coalesce_copy_hints(&intervals, &copy_hints, &mut assignments);
    assignments
}

fn allocate_class(
    intervals: &[LirLiveInterval],
    class: RegClass,
    caller_saved: &[PhysReg],
    callee_saved: &[PhysReg],
    assignments: &mut LirRegisterAssignments,
) {
    let mut class_intervals = intervals
        .iter()
        .copied()
        .filter(|interval| interval.class == class)
        .collect::<Vec<_>>();
    class_intervals.sort_by_key(|interval| (interval.start, interval.end, interval.vreg.raw()));

    let mut active = Vec::<ActiveInterval>::new();
    let mut allocated = Vec::<ActiveInterval>::new();
    let caller_then_callee = caller_saved
        .iter()
        .chain(callee_saved.iter())
        .copied()
        .collect::<Vec<_>>();

    for interval in class_intervals {
        expire_old_intervals(interval.start, &mut active, &mut allocated);
        let allowed = if interval.crosses_call {
            callee_saved
        } else {
            &caller_then_callee
        };
        if let Some(reg) = choose_free_reg(allowed, &active) {
            active.push(ActiveInterval { interval, reg });
            continue;
        }

        let Some(spill_index) = active
            .iter()
            .enumerate()
            .filter(|(_, active)| allowed.contains(&active.reg))
            .max_by_key(|(_, active)| {
                // Prefer spilling intervals with low hot-use density. A loop use is weighted
                // higher than a cold use because spill traffic competes with real memory ops.
                let span = active
                    .interval
                    .end
                    .saturating_sub(active.interval.start)
                    .max(1);
                let density = active.interval.weighted_use_count * 1000 / span;
                (
                    active.interval.end,
                    std::cmp::Reverse(density),
                    std::cmp::Reverse(active.interval.use_count),
                )
            })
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
) {
    let mut index = 0;
    while index < active.len() {
        if active[index].interval.end < start {
            let expired = active.swap_remove(index);
            allocated.push(expired);
        } else {
            index += 1;
        }
    }
}

fn choose_free_reg(allowed: &[PhysReg], active: &[ActiveInterval]) -> Option<PhysReg> {
    allowed
        .iter()
        .copied()
        .find(|reg| !active.iter().any(|active| active.reg == *reg))
}

fn coalesce_copy_hints(
    intervals: &[LirLiveInterval],
    copy_hints: &[(u32, u32)],
    assignments: &mut LirRegisterAssignments,
) {
    let by_vreg = intervals
        .iter()
        .map(|interval| (interval.vreg.raw(), *interval))
        .collect::<HashMap<_, _>>();

    for (dst, src) in copy_hints {
        let (Some(dst_interval), Some(src_interval)) = (by_vreg.get(dst), by_vreg.get(src)) else {
            continue;
        };
        if dst_interval.class != src_interval.class
            || !copy_intervals_compatible(*src_interval, *dst_interval)
        {
            continue;
        }
        let Some(reg) = assignments.get(src_interval.vreg) else {
            continue;
        };
        if dst_interval.crosses_call && !is_callee_saved(reg) {
            continue;
        }
        if intervals.iter().any(|other| {
            other.vreg != dst_interval.vreg
                && other.vreg != src_interval.vreg
                && assignments.get(other.vreg) == Some(reg)
                && intervals_overlap(*other, *dst_interval)
        }) {
            continue;
        }
        assignments.assign(dst_interval.vreg, reg);
    }
    assignments.rebuild_saved_regs();
}

fn copy_intervals_compatible(src: LirLiveInterval, dst: LirLiveInterval) -> bool {
    src.end <= dst.start || dst.end <= src.start
}

fn intervals_overlap(lhs: LirLiveInterval, rhs: LirLiveInterval) -> bool {
    lhs.start <= rhs.end && rhs.start <= lhs.end
}

fn collect_intervals(function: &LirFunction) -> Vec<LirLiveInterval> {
    let eligible = eligible_vregs(function);
    let mut blocks = collect_block_liveness(function, &eligible);
    solve_liveness(&mut blocks);
    let crosses_call = collect_call_crosses(function, &blocks, &eligible);
    let use_counts = collect_vreg_use_counts(function, &eligible);
    let weighted_use_counts = collect_weighted_vreg_use_counts(&blocks, &eligible);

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
            crosses_call: crosses_call.contains(&builder.vreg.raw()),
            use_count: use_counts.get(&builder.vreg.raw()).copied().unwrap_or(0),
            weighted_use_count: weighted_use_counts
                .get(&builder.vreg.raw())
                .copied()
                .unwrap_or(0),
        })
        .collect::<Vec<_>>();
    intervals.sort_by_key(|interval| (interval.start, interval.end, interval.vreg.raw()));
    intervals
}

fn collect_copy_hints(function: &LirFunction) -> Vec<(u32, u32)> {
    let eligible = eligible_vregs(function);
    let mut hints = Vec::new();
    for (_, block) in function.blocks.iter() {
        for statement in &block.statements {
            let LirStatement::Assign {
                place: LirPlace::VReg(dst),
                rvalue: LirRvalue::Use(LirOperand::Copy(src)),
            } = statement
            else {
                continue;
            };
            let LirPlace::VReg(src) = src.as_ref() else {
                continue;
            };
            if eligible.get(&dst.raw()) == eligible.get(&src.raw()) {
                let hint = (dst.raw(), src.raw());
                if !hints.contains(&hint) {
                    hints.push(hint);
                }
            }
        }
    }
    hints
}

fn collect_block_liveness(
    function: &LirFunction,
    eligible: &HashMap<u32, RegClass>,
) -> Vec<BlockLiveness> {
    let mut blocks = Vec::new();
    let mut position = 0usize;
    let loop_depths = collect_block_loop_depths(function);
    for (index, (_, block)) in function.blocks.iter().enumerate() {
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
            loop_depth: loop_depths.get(index).copied().unwrap_or(0),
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

fn collect_call_crosses(
    function: &LirFunction,
    blocks: &[BlockLiveness],
    eligible: &HashMap<u32, RegClass>,
) -> HashSet<u32> {
    let mut crosses = HashSet::new();
    for ((_, block), liveness) in function.blocks.iter().zip(blocks.iter()) {
        let LirTerminator::Call { destination, .. } = &block.terminator else {
            continue;
        };

        let direct_destination = destination.as_ref().and_then(|place| {
            if let LirPlace::VReg(vreg) = place {
                Some(vreg.raw())
            } else {
                None
            }
        });
        for raw in &liveness.live_out {
            if Some(*raw) != direct_destination && eligible.contains_key(raw) {
                crosses.insert(*raw);
            }
        }

        if let Some(destination) = destination {
            let mut accesses = Vec::new();
            collect_place_address_uses(destination, &mut accesses);
            for access in accesses {
                if let VRegAccess::Use(vreg) = access {
                    let raw = vreg.raw();
                    if eligible.contains_key(&raw) {
                        crosses.insert(raw);
                    }
                }
            }
        }
    }
    crosses
}

fn collect_vreg_use_counts(
    function: &LirFunction,
    eligible: &HashMap<u32, RegClass>,
) -> HashMap<u32, usize> {
    let mut counts = HashMap::new();
    for (_, block) in function.blocks.iter() {
        for statement in &block.statements {
            for access in statement_accesses(statement) {
                if let VRegAccess::Use(vreg) = access {
                    let raw = vreg.raw();
                    if eligible.contains_key(&raw) {
                        *counts.entry(raw).or_insert(0) += 1;
                    }
                }
            }
        }
        for access in terminator_accesses(&block.terminator) {
            if let VRegAccess::Use(vreg) = access {
                let raw = vreg.raw();
                if eligible.contains_key(&raw) {
                    *counts.entry(raw).or_insert(0) += 1;
                }
            }
        }
    }
    counts
}

fn collect_weighted_vreg_use_counts(
    blocks: &[BlockLiveness],
    eligible: &HashMap<u32, RegClass>,
) -> HashMap<u32, usize> {
    let mut counts = HashMap::new();
    for block in blocks {
        let weight = loop_use_weight(block.loop_depth);
        for (_, accesses) in &block.events {
            for access in accesses {
                if let VRegAccess::Use(vreg) = access {
                    let raw = vreg.raw();
                    if eligible.contains_key(&raw) {
                        *counts.entry(raw).or_insert(0) += weight;
                    }
                }
            }
        }
    }
    counts
}

fn collect_block_loop_depths(function: &LirFunction) -> Vec<usize> {
    let block_count = function.blocks.len();
    if block_count == 0 {
        return Vec::new();
    }

    let mut successors = vec![Vec::new(); block_count];
    let mut predecessors = vec![Vec::new(); block_count];
    for (index, (_, block)) in function.blocks.iter().enumerate() {
        let succs = terminator_successors(&block.terminator, block_count);
        successors[index] = succs.clone();
        for succ in succs {
            if !predecessors[succ].contains(&index) {
                predecessors[succ].push(index);
            }
        }
    }

    let entry = function.entry.raw() as usize;
    if entry >= block_count {
        return vec![0; block_count];
    }
    let dominators = compute_dominators(entry, &predecessors);
    let mut loop_blocks_by_header = HashMap::<usize, HashSet<usize>>::new();
    for latch in 0..block_count {
        for &header in &successors[latch] {
            if dominators[latch].contains(&header) {
                loop_blocks_by_header
                    .entry(header)
                    .or_default()
                    .extend(collect_natural_loop_nodes(header, latch, &predecessors));
            }
        }
    }

    let mut depths = vec![0usize; block_count];
    for loop_blocks in loop_blocks_by_header.values() {
        for block in loop_blocks {
            depths[*block] += 1;
        }
    }
    depths
}

fn compute_dominators(entry: usize, predecessors: &[Vec<usize>]) -> Vec<HashSet<usize>> {
    let block_count = predecessors.len();
    let all_blocks = (0..block_count).collect::<HashSet<_>>();
    let mut dominators = vec![all_blocks; block_count];
    dominators[entry] = [entry].into_iter().collect();

    let mut changed = true;
    while changed {
        changed = false;
        for block in 0..block_count {
            if block == entry {
                continue;
            }
            let mut new_doms = if predecessors[block].is_empty() {
                HashSet::new()
            } else {
                let mut intersection = dominators[predecessors[block][0]].clone();
                for pred in predecessors[block].iter().skip(1) {
                    intersection.retain(|candidate| dominators[*pred].contains(candidate));
                }
                intersection
            };
            new_doms.insert(block);
            if new_doms != dominators[block] {
                dominators[block] = new_doms;
                changed = true;
            }
        }
    }

    dominators
}

fn collect_natural_loop_nodes(
    header: usize,
    latch: usize,
    predecessors: &[Vec<usize>],
) -> HashSet<usize> {
    let mut loop_blocks = HashSet::new();
    let mut worklist = vec![latch];
    loop_blocks.insert(header);
    loop_blocks.insert(latch);

    while let Some(block) = worklist.pop() {
        if block == header {
            continue;
        }
        for pred in &predecessors[block] {
            if loop_blocks.insert(*pred) && *pred != header {
                worklist.push(*pred);
            }
        }
    }

    loop_blocks
}

fn loop_use_weight(loop_depth: usize) -> usize {
    match loop_depth {
        0 => 1,
        1 => 8,
        2 => 32,
        _ => 128,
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
            });
    }
}

fn push_unique(regs: &mut Vec<PhysReg>, reg: PhysReg) {
    if !regs.contains(&reg) {
        regs.push(reg);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::collection::Arena;
    use crate::hir::symbol::{FunctionSig, SymbolId};
    use crate::hir::types::{ConstValue, HirType};
    use crate::lir::{LirBlock, LirBlockId, LirFunction};
    use crate::mir::{BasicBlockId, LocalKind};

    #[test]
    fn allocates_caller_saved_for_call_dead_intervals() {
        let (function, vregs) = pressure_function(false);
        let assignments = allocate_lir_function_registers(&function);

        assert!(vregs.iter().any(|vreg| {
            assignments
                .get(*vreg)
                .is_some_and(|reg| reg.class() == RegClass::Int && reg.name().starts_with('a'))
        }));
    }

    #[test]
    fn keeps_call_live_intervals_in_callee_saved_registers() {
        let (function, vregs) = pressure_function(true);
        let assignments = allocate_lir_function_registers(&function);
        let Some(reg) = assignments.get(vregs[0]) else {
            panic!("live-across-call vreg should be allocated");
        };

        assert_eq!(reg.class(), RegClass::Int);
        assert!(reg.name().starts_with('s'));
    }

    #[test]
    fn coalesces_copy_boundary_intervals() {
        let mut vreg_arena = Arena::new();
        let src = vreg_arena.push(VRegDecl {
            name: Some("src".to_string()),
            ty: MirType::I32,
            kind: LocalKind::Temp,
            source: None,
        });
        let dst = vreg_arena.push(VRegDecl {
            name: Some("dst".to_string()),
            ty: MirType::I32,
            kind: LocalKind::Temp,
            source: None,
        });
        let mut blocks = Arena::new();
        let entry = blocks.next_id();
        blocks.push(LirBlock {
            source: BasicBlockId::from_raw(0),
            statements: vec![
                LirStatement::Assign {
                    place: LirPlace::VReg(src),
                    rvalue: LirRvalue::Use(LirOperand::Const(ConstValue::I32(1))),
                },
                LirStatement::Assign {
                    place: LirPlace::VReg(dst),
                    rvalue: LirRvalue::Use(LirOperand::Copy(Box::new(LirPlace::VReg(src)))),
                },
            ],
            terminator: LirTerminator::Return(Some(LirOperand::Copy(Box::new(LirPlace::VReg(
                dst,
            ))))),
        });
        let function = LirFunction {
            symbol: SymbolId::from_raw(0),
            sig: FunctionSig {
                ret: HirType::I32,
                params: Vec::new(),
            },
            vregs: vreg_arena,
            frame_objects: Arena::new(),
            blocks,
            entry,
        };
        let assignments = allocate_lir_function_registers(&function);

        assert_eq!(assignments.get(src), assignments.get(dst));
    }

    #[test]
    fn collects_all_copy_hints_for_redefined_destination() {
        let mut vreg_arena = Arena::new();
        let src = vreg_arena.push(VRegDecl {
            name: Some("src".to_string()),
            ty: MirType::I32,
            kind: LocalKind::Temp,
            source: None,
        });
        let dst = vreg_arena.push(VRegDecl {
            name: Some("dst".to_string()),
            ty: MirType::I32,
            kind: LocalKind::Temp,
            source: None,
        });
        let late_src = vreg_arena.push(VRegDecl {
            name: Some("late_src".to_string()),
            ty: MirType::I32,
            kind: LocalKind::Temp,
            source: None,
        });
        let mut blocks = Arena::new();
        let entry = blocks.next_id();
        blocks.push(LirBlock {
            source: BasicBlockId::from_raw(0),
            statements: vec![
                LirStatement::Assign {
                    place: LirPlace::VReg(src),
                    rvalue: LirRvalue::Use(LirOperand::Const(ConstValue::I32(1))),
                },
                LirStatement::Assign {
                    place: LirPlace::VReg(dst),
                    rvalue: LirRvalue::Use(LirOperand::Copy(Box::new(LirPlace::VReg(src)))),
                },
                LirStatement::Assign {
                    place: LirPlace::VReg(late_src),
                    rvalue: LirRvalue::Use(LirOperand::Const(ConstValue::I32(2))),
                },
                LirStatement::Assign {
                    place: LirPlace::VReg(dst),
                    rvalue: LirRvalue::Use(LirOperand::Copy(Box::new(LirPlace::VReg(late_src)))),
                },
            ],
            terminator: LirTerminator::Return(Some(LirOperand::Copy(Box::new(LirPlace::VReg(
                dst,
            ))))),
        });
        let function = LirFunction {
            symbol: SymbolId::from_raw(0),
            sig: FunctionSig {
                ret: HirType::I32,
                params: Vec::new(),
            },
            vregs: vreg_arena,
            frame_objects: Arena::new(),
            blocks,
            entry,
        };
        let hints = collect_copy_hints(&function);

        assert!(hints.contains(&(dst.raw(), src.raw())));
        assert!(hints.contains(&(dst.raw(), late_src.raw())));
    }

    #[test]
    fn weights_vreg_uses_inside_natural_loops() {
        let mut vreg_arena = Arena::new();
        let loop_value = vreg_arena.push(VRegDecl {
            name: Some("loop_value".to_string()),
            ty: MirType::I32,
            kind: LocalKind::Temp,
            source: None,
        });
        let cold_value = vreg_arena.push(VRegDecl {
            name: Some("cold_value".to_string()),
            ty: MirType::I32,
            kind: LocalKind::Temp,
            source: None,
        });

        let mut blocks = Arena::new();
        let entry = blocks.next_id();
        let header = LirBlockId::from_raw(1);
        let exit = LirBlockId::from_raw(2);
        blocks.push(LirBlock {
            source: BasicBlockId::from_raw(0),
            statements: vec![
                assign_const(loop_value, 1),
                assign_const(cold_value, 2),
                LirStatement::Assign {
                    place: LirPlace::VReg(cold_value),
                    rvalue: LirRvalue::Use(LirOperand::Copy(Box::new(LirPlace::VReg(cold_value)))),
                },
            ],
            terminator: LirTerminator::Goto(header),
        });
        blocks.push(LirBlock {
            source: BasicBlockId::from_raw(1),
            statements: vec![LirStatement::Assign {
                place: LirPlace::VReg(loop_value),
                rvalue: LirRvalue::Use(LirOperand::Copy(Box::new(LirPlace::VReg(loop_value)))),
            }],
            terminator: LirTerminator::SwitchBool {
                discr: LirOperand::Copy(Box::new(LirPlace::VReg(loop_value))),
                false_target: exit,
                true_target: header,
            },
        });
        blocks.push(LirBlock {
            source: BasicBlockId::from_raw(2),
            statements: Vec::new(),
            terminator: LirTerminator::Return(Some(LirOperand::Copy(Box::new(LirPlace::VReg(
                loop_value,
            ))))),
        });
        let function = LirFunction {
            symbol: SymbolId::from_raw(0),
            sig: FunctionSig {
                ret: HirType::I32,
                params: Vec::new(),
            },
            vregs: vreg_arena,
            frame_objects: Arena::new(),
            blocks,
            entry,
        };
        let intervals = collect_intervals(&function);
        let loop_interval = intervals
            .iter()
            .find(|interval| interval.vreg == loop_value)
            .unwrap();
        let cold_interval = intervals
            .iter()
            .find(|interval| interval.vreg == cold_value)
            .unwrap();

        assert!(loop_interval.weighted_use_count > loop_interval.use_count);
        assert_eq!(cold_interval.weighted_use_count, cold_interval.use_count);
    }

    fn pressure_function(keep_first_live_across_call: bool) -> (LirFunction, Vec<VRegId>) {
        let mut vreg_arena = Arena::new();
        let mut vregs = Vec::new();
        for index in 0..13 {
            vregs.push(vreg_arena.push(VRegDecl {
                name: Some(format!("v{index}")),
                ty: MirType::I32,
                kind: LocalKind::Temp,
                source: None,
            }));
        }

        let mut statements = Vec::new();
        for (index, vreg) in vregs.iter().copied().enumerate() {
            statements.push(LirStatement::Assign {
                place: LirPlace::VReg(vreg),
                rvalue: LirRvalue::Use(LirOperand::Const(ConstValue::I32(index as i32))),
            });
        }

        let mut blocks = Arena::new();
        let entry = blocks.next_id();
        let after_call = LirBlockId::from_raw(1);
        let args = vregs
            .iter()
            .skip(if keep_first_live_across_call { 1 } else { 0 })
            .copied()
            .map(|vreg| LirOperand::Copy(Box::new(LirPlace::VReg(vreg))))
            .collect::<Vec<_>>();
        blocks.push(LirBlock {
            source: BasicBlockId::from_raw(0),
            statements,
            terminator: LirTerminator::Call {
                callee: SymbolId::from_raw(0),
                args,
                destination: None,
                target: after_call,
            },
        });
        blocks.push(LirBlock {
            source: BasicBlockId::from_raw(1),
            statements: Vec::new(),
            terminator: if keep_first_live_across_call {
                LirTerminator::Return(Some(LirOperand::Copy(Box::new(LirPlace::VReg(vregs[0])))))
            } else {
                LirTerminator::Return(Some(LirOperand::Const(ConstValue::I32(0))))
            },
        });

        (
            LirFunction {
                symbol: SymbolId::from_raw(0),
                sig: FunctionSig {
                    ret: HirType::I32,
                    params: Vec::new(),
                },
                vregs: vreg_arena,
                frame_objects: Arena::new(),
                blocks,
                entry,
            },
            vregs,
        )
    }

    fn assign_const(vreg: VRegId, value: i32) -> LirStatement {
        LirStatement::Assign {
            place: LirPlace::VReg(vreg),
            rvalue: LirRvalue::Use(LirOperand::Const(ConstValue::I32(value))),
        }
    }
}
