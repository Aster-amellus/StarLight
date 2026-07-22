use std::collections::{BTreeMap, BTreeSet, HashSet};

use super::liveness::{analyze_machine_liveness, collect_inst_accesses};
use super::regalloc::estimate_machine_block_frequency;
use super::target::INT_ALLOCATABLE_GREEDY;

use super::{
    MachineBlockId, MachineFunction, MachineInst, MachineOpcode, MachineOperand, MachineReg,
    MachineRegAccess, MachineVRegId, PhysReg, PseudoOpcode, RegClass, RvOpcode,
    opcode::OperandProfile, target::ZERO,
};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MachineCombineStats {
    pub producer_copies_folded: usize,
    pub physical_producer_copies_folded: usize,
    pub compare_branches_fused: usize,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MachineLoopBranchStats {
    pub loops_rotated: usize,
    pub invariant_headers_rotated: usize,
    pub multi_block_loops_rotated: usize,
    pub rejected_cfg: usize,
    pub rejected_pressure: usize,
}

// PERF: Extended rotation can keep up to two header constants live through a
// loop. Leave two of GreedyRA's integer registers outside the local peak; the
// final spill/reload audit remains the benchmark acceptance gate.
const LOOP_ROTATION_INT_PRESSURE_RESERVE: usize = 2;
// PERF: Every invariant-header candidate extends a constant through its loop.
// Rank by static trip bound times loop-depth weight and admit only the hottest
// candidate per function; this bounds cumulative whole-function interference
// while still selecting nested high-trip kernels such as RNG and matrix loops.
const MAX_EXTENDED_LOOP_ROTATIONS_PER_FUNCTION: usize = 1;

/// Turns a strict top-tested loop into a guarded bottom-tested loop.
///
/// The header is deliberately retained as the zero-trip guard. Only the steady
/// state backedge moves to the body entry, so entries that execute zero
/// iterations keep their original behavior. Besides the original two-block
/// shape, the matcher accepts a single-entry natural loop with one latch and
/// pure integer constants immediately before the header branch. Reusing those
/// constants is legal only when the loop never redefines their vregs.
pub fn rotate_machine_loop_branches(function: &mut MachineFunction) -> MachineLoopBranchStats {
    let mut stats = MachineLoopBranchStats::default();
    // Sparse switch lowering can interleave an immediate materialization with
    // conditional branches. `block_successors` intentionally stops at the
    // first non-terminator while walking backward, so it may omit an earlier
    // edge. Rotation legality and liveness must agree on the complete CFG;
    // reject the whole function when they do not instead of overlooking a
    // bypass entry or a second backedge.
    if function.blocks.iter().any(|(_, block)| {
        !same_successors(
            explicit_block_successors(block),
            function.block_successors(block),
        )
    }) {
        stats.rejected_cfg = 1;
        return stats;
    }

    let headers = function
        .blocks
        .iter()
        .map(|(header, _)| header)
        .collect::<Vec<_>>();

    // Preserve all previously accepted exact two-block rotations first. They
    // add no loop-carried constants and therefore need no new profitability
    // cap or pressure transaction.
    for header in headers.iter().copied() {
        // An earlier inner-loop rewrite can change the predecessor relation of
        // an enclosing candidate. Recompute it instead of consuming a stale
        // whole-function CFG snapshot.
        let predecessors = machine_block_predecessors(function);
        let Some(candidate) = loop_rotation_candidate(function, &predecessors, header) else {
            continue;
        };
        if candidate.is_extended() {
            continue;
        }
        apply_rotation_candidate(function, candidate, &mut stats);
    }

    let frequency = estimate_machine_block_frequency(function);
    let mut extended_candidates = headers
        .into_iter()
        .filter_map(|header| {
            let predecessors = machine_block_predecessors(function);
            let candidate = loop_rotation_candidate(function, &predecessors, header)?;
            candidate.is_extended().then_some(candidate)
        })
        .collect::<Vec<_>>();
    extended_candidates.sort_by(|lhs, rhs| {
        let lhs_score = lhs.profitability_score(frequency.block_weight(lhs.header));
        let rhs_score = rhs.profitability_score(frequency.block_weight(rhs.header));
        rhs_score
            .cmp(&lhs_score)
            .then_with(|| rhs.loop_blocks.len().cmp(&lhs.loop_blocks.len()))
            .then_with(|| lhs.header.raw().cmp(&rhs.header.raw()))
    });
    for candidate in extended_candidates
        .into_iter()
        .take(MAX_EXTENDED_LOOP_ROTATIONS_PER_FUNCTION)
    {
        apply_rotation_candidate(function, candidate, &mut stats);
    }

    stats
}

fn apply_rotation_candidate(
    function: &mut MachineFunction,
    candidate: MachineLoopRotationCandidate,
    stats: &mut MachineLoopBranchStats,
) {
    let extended = candidate.is_extended();
    let baseline_pressure =
        extended.then(|| peak_rotation_pressure(function, &candidate.loop_blocks));
    let Some(latch) = function.blocks.get_mut(candidate.latch) else {
        return;
    };
    if latch.insts.last() != Some(&candidate.old_backedge) {
        return;
    }

    // PERF: The old steady state executed the header branch and a body `jal`
    // every iteration. Testing the copied induction at the unique latch leaves
    // one conditional backedge on the BOOM hot path. A pure header `li` is then
    // executed only by the zero-trip guard. The extra exit jump is cold and
    // becomes fallthrough during final block layout.
    latch.insts.pop();
    latch.insts.push(candidate.bottom_branch.clone());
    latch.insts.push(candidate.exit_jump.clone());

    if let Some(baseline_pressure) = baseline_pressure {
        let candidate_pressure = peak_rotation_pressure(function, &candidate.loop_blocks);
        let pressure_limit = INT_ALLOCATABLE_GREEDY
            .len()
            .saturating_sub(LOOP_ROTATION_INT_PRESSURE_RESERVE);
        let raises_unreserved_integer_pressure = candidate_pressure.int > baseline_pressure.int
            && candidate_pressure.int > pressure_limit;
        if raises_unreserved_integer_pressure || candidate_pressure.float > baseline_pressure.float
        {
            let Some(latch) = function.blocks.get_mut(candidate.latch) else {
                return;
            };
            latch.insts.pop();
            latch.insts.pop();
            latch.insts.push(candidate.old_backedge);
            stats.rejected_pressure += 1;
            return;
        }
    }

    stats.loops_rotated += 1;
    stats.invariant_headers_rotated += usize::from(candidate.header_constants != 0);
    stats.multi_block_loops_rotated += usize::from(candidate.loop_blocks.len() != 1);
}

#[derive(Debug)]
struct MachineLoopRotationCandidate {
    header: MachineBlockId,
    latch: MachineBlockId,
    loop_blocks: Vec<MachineBlockId>,
    header_constants: usize,
    estimated_trip_count: u64,
    old_backedge: MachineInst,
    bottom_branch: MachineInst,
    exit_jump: MachineInst,
}

impl MachineLoopRotationCandidate {
    fn is_extended(&self) -> bool {
        self.header_constants != 0 || self.loop_blocks.len() != 1
    }

    fn profitability_score(&self, block_weight: u32) -> u64 {
        self.estimated_trip_count
            .max(1)
            .saturating_mul(u64::from(block_weight))
    }
}

#[derive(Debug)]
struct ParsedLoopHeader {
    constants: Vec<(MachineVRegId, i64)>,
    condition_opcode: RvOpcode,
    lhs: MachineOperand,
    rhs: MachineOperand,
    condition_target: MachineBlockId,
    jump_target: MachineBlockId,
}

fn loop_rotation_candidate(
    function: &MachineFunction,
    predecessors: &[Vec<MachineBlockId>],
    header: MachineBlockId,
) -> Option<MachineLoopRotationCandidate> {
    let header_block = function.blocks.get(header)?;
    let parsed = parse_loop_header(header_block)?;
    if parsed.condition_target == parsed.jump_target {
        return None;
    }

    let mut body_choice = None;
    for (body, exit, condition_enters_body) in [
        (parsed.jump_target, parsed.condition_target, false),
        (parsed.condition_target, parsed.jump_target, true),
    ] {
        let Some((latch, loop_blocks)) = match_loop_region(function, predecessors, header, body)
        else {
            continue;
        };
        if loop_blocks.contains(&exit) {
            continue;
        }
        let old_backedge = function.blocks.get(latch)?.insts.last()?.clone();

        // A header constant was re-materialized on every old backedge. Skipping
        // the header is equivalent only when no loop instruction overwrites
        // that vreg. Calls are rejected for extended candidates because a
        // constant spanning a call would consume a callee-saved register or a
        // spill slot even when the loop's local pressure stays low.
        let extended = !parsed.constants.is_empty() || loop_blocks.len() != 1;
        if parsed.constants.iter().any(|(constant, _)| {
            loop_blocks.iter().any(|block| {
                function.blocks.get(*block).is_some_and(|data| {
                    data.insts.iter().any(|inst| {
                        collect_inst_accesses(inst).contains(&MachineRegAccess::Def(*constant))
                    })
                })
            })
        }) || (extended
            && loop_blocks.iter().any(|block| {
                function
                    .blocks
                    .get(*block)
                    .is_some_and(|data| data.insts.iter().any(MachineInst::is_call))
            }))
        {
            continue;
        }
        if body_choice.is_some() {
            return None;
        }
        body_choice = Some((
            body,
            exit,
            condition_enters_body,
            latch,
            loop_blocks,
            old_backedge,
        ));
    }
    let (body, exit, condition_enters_body, latch, loop_blocks, old_backedge) = body_choice?;

    let bottom_opcode = if condition_enters_body {
        parsed.condition_opcode
    } else {
        invert_integer_branch(parsed.condition_opcode)?
    };
    let estimated_trip_count = parsed
        .constants
        .iter()
        .filter_map(|(_, value)| u64::try_from(*value).ok())
        .max()
        .unwrap_or(1);
    Some(MachineLoopRotationCandidate {
        header,
        latch,
        loop_blocks,
        header_constants: parsed.constants.len(),
        estimated_trip_count,
        old_backedge,
        bottom_branch: MachineInst::new(
            MachineOpcode::Rv(bottom_opcode),
            vec![parsed.lhs, parsed.rhs, MachineOperand::block(body)],
        ),
        exit_jump: zero_jump(exit),
    })
}

fn parse_loop_header(block: &super::MachineBlock) -> Option<ParsedLoopHeader> {
    let condition_index = block.insts.len().checked_sub(2)?;
    let condition = block.insts.get(condition_index)?;
    let header_jump = block.insts.get(condition_index + 1)?;
    let (condition_opcode, lhs, rhs, condition_target) = parse_integer_branch(condition)?;
    let jump_target = parse_zero_jump(header_jump)?;

    let condition_vregs = [&lhs, &rhs]
        .into_iter()
        .filter_map(operand_vreg)
        .collect::<HashSet<_>>();
    let mut constants = Vec::new();
    for inst in &block.insts[..condition_index] {
        let (destination, value) = header_integer_constant(inst)?;
        if !condition_vregs.contains(&destination)
            || constants
                .iter()
                .any(|(existing, _)| *existing == destination)
        {
            return None;
        }
        constants.push((destination, value));
    }

    Some(ParsedLoopHeader {
        constants,
        condition_opcode,
        lhs,
        rhs,
        condition_target,
        jump_target,
    })
}

fn header_integer_constant(inst: &MachineInst) -> Option<(MachineVRegId, i64)> {
    if inst.opcode != MachineOpcode::Pseudo(PseudoOpcode::LoadImm)
        || !inst.implicit_uses.is_empty()
        || !inst.implicit_defs.is_empty()
    {
        return None;
    }
    let [
        MachineOperand::Reg(MachineReg::Virt(destination)),
        MachineOperand::Imm(value),
    ] = inst.operands.as_slice()
    else {
        return None;
    };
    Some((*destination, *value))
}

fn operand_vreg(operand: &MachineOperand) -> Option<MachineVRegId> {
    let MachineOperand::Reg(MachineReg::Virt(vreg)) = operand else {
        return None;
    };
    Some(*vreg)
}

fn match_loop_region(
    function: &MachineFunction,
    predecessors: &[Vec<MachineBlockId>],
    header: MachineBlockId,
    body: MachineBlockId,
) -> Option<(MachineBlockId, Vec<MachineBlockId>)> {
    if block_predecessors(predecessors, body) != [header] {
        return None;
    }

    let mut choice = None;
    for latch in block_predecessors(predecessors, header).iter().copied() {
        let Some(latch_block) = function.blocks.get(latch) else {
            continue;
        };
        if latch_block.insts.last().and_then(parse_zero_jump) != Some(header) {
            continue;
        }
        let Some(loop_blocks) = natural_loop_region(function, predecessors, header, body, latch)
        else {
            continue;
        };
        if choice.is_some() {
            return None;
        }
        choice = Some((latch, loop_blocks));
    }
    choice
}

fn natural_loop_region(
    function: &MachineFunction,
    predecessors: &[Vec<MachineBlockId>],
    header: MachineBlockId,
    body: MachineBlockId,
    latch: MachineBlockId,
) -> Option<Vec<MachineBlockId>> {
    let mut region = HashSet::from([latch]);
    let mut worklist = vec![latch];
    while let Some(block) = worklist.pop() {
        for predecessor in block_predecessors(predecessors, block).iter().copied() {
            if predecessor != header && region.insert(predecessor) {
                worklist.push(predecessor);
            }
        }
    }
    if !region.contains(&body) || region.contains(&header) || region.contains(&function.entry) {
        return None;
    }

    // The reverse closure above includes any bypass predecessor. Requiring all
    // accepted blocks to be reachable from the sole body entry proves that the
    // loop has no second entry hidden behind an internal diamond.
    let mut reachable = HashSet::from([body]);
    let mut worklist = vec![body];
    while let Some(block) = worklist.pop() {
        let data = function.blocks.get(block)?;
        for successor in function.block_successors(data) {
            if region.contains(&successor) && reachable.insert(successor) {
                worklist.push(successor);
            }
        }
    }
    if reachable != region {
        return None;
    }

    // PERF: Rotating an outer loop keeps its bound live across every nested
    // loop and can turn a caller-saved temporary into a callee-saved register.
    // The region with the header edge removed must therefore be acyclic. A
    // conditional diamond remains eligible, while any nested recurrence makes
    // this an outer loop and is left unchanged.
    if !loop_region_is_acyclic(function, &region) {
        return None;
    }

    for block in &region {
        let block_predecessors = block_predecessors(predecessors, *block);
        if (*block == body && block_predecessors != [header])
            || (*block != body
                && block_predecessors
                    .iter()
                    .any(|predecessor| !region.contains(predecessor)))
        {
            return None;
        }
    }

    let header_predecessors = block_predecessors(predecessors, header);
    let inside_predecessors = header_predecessors
        .iter()
        .filter(|predecessor| region.contains(predecessor))
        .copied()
        .collect::<Vec<_>>();
    let outside_predecessors = header_predecessors.len() - inside_predecessors.len();
    if inside_predecessors != [latch]
        || (header == function.entry && outside_predecessors != 0)
        || (header != function.entry && outside_predecessors != 1)
    {
        return None;
    }

    let mut blocks = region.into_iter().collect::<Vec<_>>();
    blocks.sort_by_key(|block| block.raw());
    Some(blocks)
}

fn loop_region_is_acyclic(function: &MachineFunction, region: &HashSet<MachineBlockId>) -> bool {
    let mut indegree = region
        .iter()
        .map(|block| (*block, 0usize))
        .collect::<BTreeMap<_, _>>();
    for block in region {
        let Some(data) = function.blocks.get(*block) else {
            return false;
        };
        for successor in function.block_successors(data) {
            if let Some(count) = indegree.get_mut(&successor) {
                *count += 1;
            }
        }
    }
    let mut worklist = indegree
        .iter()
        .filter_map(|(block, count)| (*count == 0).then_some(*block))
        .collect::<Vec<_>>();
    let mut visited = 0usize;
    while let Some(block) = worklist.pop() {
        visited += 1;
        let Some(data) = function.blocks.get(block) else {
            return false;
        };
        for successor in function.block_successors(data) {
            let Some(count) = indegree.get_mut(&successor) else {
                continue;
            };
            *count -= 1;
            if *count == 0 {
                worklist.push(successor);
            }
        }
    }
    visited == region.len()
}

#[derive(Debug, Clone, Copy, Default)]
struct RotationPressure {
    int: usize,
    float: usize,
}

fn peak_rotation_pressure(
    function: &MachineFunction,
    selected_blocks: &[MachineBlockId],
) -> RotationPressure {
    let liveness = analyze_machine_liveness(function);
    let classes = function
        .vregs
        .iter()
        .map(|(vreg, declaration)| (vreg.raw(), declaration.class))
        .collect::<BTreeMap<_, _>>();
    let mut peak = RotationPressure::default();
    for (block, data) in function.blocks.iter() {
        if !selected_blocks.contains(&block) {
            continue;
        }
        let mut live = liveness
            .block_liveness
            .get(&block.raw())
            .map(|facts| facts.live_out.clone())
            .unwrap_or_default();
        raise_rotation_pressure(&mut peak, &live, &classes);
        for inst in data.insts.iter().rev() {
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
            raise_rotation_pressure(&mut peak, &live, &classes);
        }
    }
    peak
}

fn raise_rotation_pressure(
    peak: &mut RotationPressure,
    live: &BTreeSet<u32>,
    classes: &BTreeMap<u32, RegClass>,
) {
    let mut current = RotationPressure::default();
    for vreg in live {
        match classes.get(vreg) {
            Some(RegClass::Int) => current.int += 1,
            Some(RegClass::Float) => current.float += 1,
            None => {}
        }
    }
    peak.int = peak.int.max(current.int);
    peak.float = peak.float.max(current.float);
}

/// Collect every explicit branch target, including sparse-switch edges that
/// are separated by non-terminator immediate materializations.
fn explicit_block_successors(block: &super::MachineBlock) -> Vec<MachineBlockId> {
    let mut successors = Vec::new();
    for inst in &block.insts {
        let has_block_targets = match inst.opcode {
            MachineOpcode::Rv(opcode) => opcode.is_branch(),
            MachineOpcode::Pseudo(PseudoOpcode::JumpTable) => true,
            MachineOpcode::Pseudo(_) => false,
        };
        if !has_block_targets {
            continue;
        }
        for operand in &inst.operands {
            let MachineOperand::Block(target) = operand else {
                continue;
            };
            if !successors.contains(target) {
                successors.push(*target);
            }
        }
    }
    successors
}

fn same_successors(mut lhs: Vec<MachineBlockId>, mut rhs: Vec<MachineBlockId>) -> bool {
    lhs.sort_unstable();
    rhs.sort_unstable();
    lhs == rhs
}

fn machine_block_predecessors(function: &MachineFunction) -> Vec<Vec<MachineBlockId>> {
    let mut predecessors = vec![Vec::new(); function.blocks.len()];
    for (block_id, block) in function.blocks.iter() {
        for successor in function.block_successors(block) {
            let Some(successor_predecessors) = predecessors.get_mut(successor.raw() as usize)
            else {
                continue;
            };
            if !successor_predecessors.contains(&block_id) {
                successor_predecessors.push(block_id);
            }
        }
    }
    predecessors
}

fn block_predecessors(
    predecessors: &[Vec<MachineBlockId>],
    block: MachineBlockId,
) -> &[MachineBlockId] {
    predecessors
        .get(block.raw() as usize)
        .map(Vec::as_slice)
        .unwrap_or(&[])
}

fn parse_integer_branch(
    inst: &MachineInst,
) -> Option<(RvOpcode, MachineOperand, MachineOperand, MachineBlockId)> {
    if !inst.implicit_uses.is_empty() || !inst.implicit_defs.is_empty() {
        return None;
    }
    let opcode = match inst.opcode {
        MachineOpcode::Rv(
            opcode @ (RvOpcode::Beq
            | RvOpcode::Bne
            | RvOpcode::Blt
            | RvOpcode::Bge
            | RvOpcode::Bltu
            | RvOpcode::Bgeu),
        ) => opcode,
        _ => return None,
    };
    let [
        lhs @ MachineOperand::Reg(_),
        rhs @ MachineOperand::Reg(_),
        MachineOperand::Block(target),
    ] = inst.operands.as_slice()
    else {
        return None;
    };
    Some((opcode, lhs.clone(), rhs.clone(), *target))
}

fn invert_integer_branch(opcode: RvOpcode) -> Option<RvOpcode> {
    Some(match opcode {
        RvOpcode::Beq => RvOpcode::Bne,
        RvOpcode::Bne => RvOpcode::Beq,
        RvOpcode::Blt => RvOpcode::Bge,
        RvOpcode::Bge => RvOpcode::Blt,
        RvOpcode::Bltu => RvOpcode::Bgeu,
        RvOpcode::Bgeu => RvOpcode::Bltu,
        _ => return None,
    })
}

fn parse_zero_jump(inst: &MachineInst) -> Option<MachineBlockId> {
    if !inst.implicit_uses.is_empty() || !inst.implicit_defs.is_empty() {
        return None;
    }
    let [
        MachineOperand::Reg(MachineReg::Phys(reg)),
        MachineOperand::Block(target),
    ] = inst.operands.as_slice()
    else {
        return None;
    };
    (inst.opcode == MachineOpcode::Rv(RvOpcode::Jal) && *reg == ZERO).then_some(*target)
}

fn zero_jump(target: MachineBlockId) -> MachineInst {
    MachineInst::new(
        MachineOpcode::Rv(RvOpcode::Jal),
        vec![
            MachineOperand::reg(MachineReg::phys(ZERO)),
            MachineOperand::block(target),
        ],
    )
}

pub fn combine_machine_producer_copies(function: &mut MachineFunction) -> MachineCombineStats {
    let uses = count_vreg_uses(function);
    let defs = count_vreg_defs(function);
    let classes = function
        .vregs
        .iter()
        .map(|(_, decl)| decl.class)
        .collect::<Vec<_>>();
    let mut stats = MachineCombineStats::default();

    for (_, block) in function.blocks.iter_mut() {
        let mut index = 0usize;
        while index + 1 < block.insts.len() {
            if let Some(dst) = foldable_producer_copy(&classes, &block.insts, index, &uses, &defs) {
                if let Some(operand) = block.insts[index].operands.first_mut() {
                    *operand = MachineOperand::reg(dst);
                }
                block.insts.remove(index + 1);
                stats.producer_copies_folded += 1;
                continue;
            }
            index += 1;
        }
    }

    stats
}

pub fn fuse_machine_compare_branches(function: &mut MachineFunction) -> MachineCombineStats {
    let uses = count_vreg_uses(function);
    let defs = count_vreg_defs(function);
    let mut stats = MachineCombineStats::default();

    for (_, block) in function.blocks.iter_mut() {
        let mut index = 0usize;
        while index + 1 < block.insts.len() {
            if let Some(branch) = fused_compare_branch(&block.insts, index, &uses, &defs) {
                block.insts[index + 1] = branch;
                block.insts.remove(index);
                stats.compare_branches_fused += 1;
                continue;
            }
            index += 1;
        }
    }

    stats
}

pub fn fold_physical_producer_copies(function: &mut MachineFunction) -> MachineCombineStats {
    let mut stats = MachineCombineStats::default();
    let liveness = analyze_physical_block_liveness(function);

    for (block_id, block) in function.blocks.iter_mut() {
        let live_out = liveness.get(&block_id.raw()).map(|block| &block.live_out);
        let mut index = 0usize;
        while index + 1 < block.insts.len() {
            if let Some(copy_index) = foldable_physical_producer_copy(&block.insts, index, live_out)
            {
                let copy_dst = physical_copy_dst(&block.insts[copy_index])
                    .expect("foldable physical producer copy has a destination");
                if let Some(operand) = block.insts[index].operands.first_mut() {
                    *operand = MachineOperand::reg(MachineReg::phys(copy_dst));
                }
                block.insts.remove(copy_index);
                stats.physical_producer_copies_folded += 1;
                continue;
            }
            index += 1;
        }
    }

    stats
}

fn fused_compare_branch(
    insts: &[MachineInst],
    index: usize,
    uses: &[usize],
    defs: &[usize],
) -> Option<MachineInst> {
    let compare = insts.get(index)?;
    let branch = insts.get(index + 1)?;
    let (unsigned, predicate, lhs, rhs) = parse_slt_compare(compare)?;
    let MachineReg::Virt(predicate_vreg) = predicate else {
        return None;
    };
    if defs
        .get(predicate_vreg.raw() as usize)
        .copied()
        .unwrap_or(0)
        != 1
        || uses
            .get(predicate_vreg.raw() as usize)
            .copied()
            .unwrap_or(0)
            != 1
    {
        return None;
    }
    let (branch_opcode, target) = parse_zero_predicate_branch(branch, predicate)?;
    let fused_opcode = match (branch_opcode, unsigned) {
        (RvOpcode::Bne, false) => RvOpcode::Blt,
        (RvOpcode::Beq, false) => RvOpcode::Bge,
        (RvOpcode::Bne, true) => RvOpcode::Bltu,
        (RvOpcode::Beq, true) => RvOpcode::Bgeu,
        _ => return None,
    };
    Some(MachineInst::new(
        MachineOpcode::Rv(fused_opcode),
        vec![MachineOperand::reg(lhs), MachineOperand::reg(rhs), target],
    ))
}

fn parse_slt_compare(inst: &MachineInst) -> Option<(bool, MachineReg, MachineReg, MachineReg)> {
    let unsigned = match inst.opcode {
        MachineOpcode::Rv(RvOpcode::Slt) => false,
        MachineOpcode::Rv(RvOpcode::Sltu) => true,
        _ => return None,
    };
    let [
        MachineOperand::Reg(dst),
        MachineOperand::Reg(lhs),
        MachineOperand::Reg(rhs),
    ] = inst.operands.as_slice()
    else {
        return None;
    };
    Some((unsigned, *dst, *lhs, *rhs))
}

fn parse_zero_predicate_branch(
    inst: &MachineInst,
    predicate: MachineReg,
) -> Option<(RvOpcode, MachineOperand)> {
    let opcode = match inst.opcode {
        MachineOpcode::Rv(RvOpcode::Beq) => RvOpcode::Beq,
        MachineOpcode::Rv(RvOpcode::Bne) => RvOpcode::Bne,
        _ => return None,
    };
    let [
        MachineOperand::Reg(lhs),
        MachineOperand::Reg(rhs),
        target @ MachineOperand::Block(_),
    ] = inst.operands.as_slice()
    else {
        return None;
    };
    if (*lhs == predicate && *rhs == MachineReg::Phys(super::target::ZERO))
        || (*rhs == predicate && *lhs == MachineReg::Phys(super::target::ZERO))
    {
        Some((opcode, target.clone()))
    } else {
        None
    }
}

fn foldable_producer_copy(
    classes: &[RegClass],
    insts: &[MachineInst],
    index: usize,
    uses: &[usize],
    defs: &[usize],
) -> Option<MachineReg> {
    let producer = insts.get(index)?;
    let copy = insts.get(index + 1)?;
    let producer_class = rewritable_producer_class(producer)?;
    let [MachineOperand::Reg(copy_dst), MachineOperand::Reg(copy_src)] = copy.operands.as_slice()
    else {
        return None;
    };
    if copy.opcode != MachineOpcode::Pseudo(PseudoOpcode::Copy)
        || copy_dst == copy_src
        || *copy_dst == MachineReg::Phys(super::target::ZERO)
    {
        return None;
    }

    let producer_dst = producer.operands.first()?;
    if producer_dst != &MachineOperand::reg(*copy_src) {
        return None;
    }
    let MachineReg::Virt(src_vreg) = copy_src else {
        return None;
    };
    if defs.get(src_vreg.raw() as usize).copied().unwrap_or(0) != 1
        || uses.get(src_vreg.raw() as usize).copied().unwrap_or(0) != 1
        || reg_class(classes, *copy_dst)? != producer_class
        || !copy_destination_is_single_def_vreg_or_phys(*copy_dst, defs)
    {
        return None;
    }

    Some(*copy_dst)
}

const MAX_PHYSICAL_COPY_FOLD_DISTANCE: usize = 6;

fn foldable_physical_producer_copy(
    insts: &[MachineInst],
    index: usize,
    live_out: Option<&HashSet<PhysReg>>,
) -> Option<usize> {
    let producer = insts.get(index)?;
    let producer_dst = physical_copy_rewritable_producer_dst(producer)?;
    if producer_dst == super::target::ZERO {
        return None;
    }
    let scan_end = insts.len().min(index + MAX_PHYSICAL_COPY_FOLD_DISTANCE + 1);

    for copy_index in index + 1..scan_end {
        let copy = insts.get(copy_index)?;
        if let Some((copy_dst, copy_src)) = physical_copy_regs(copy) {
            if copy_src == producer_dst
                && copy_dst != producer_dst
                && copy_dst.class() == producer_dst.class()
                && copy_dst != super::target::ZERO
                && !physical_copy_fold_clobbers_live_reg(
                    &insts[index + 1..copy_index],
                    producer_dst,
                    copy_dst,
                )
                && !physical_reg_live_after(insts, copy_index, live_out, producer_dst)
            {
                return Some(copy_index);
            }
        }
        if inst_mentions_phys_reg(copy, producer_dst) || copy.is_branch() || copy.is_call() {
            return None;
        }
    }
    None
}

fn physical_copy_rewritable_producer_dst(inst: &MachineInst) -> Option<PhysReg> {
    if !inst.implicit_uses.is_empty() || !inst.implicit_defs.is_empty() {
        return None;
    }

    if !physical_copy_rewritable_producer_opcode(inst.opcode) {
        return None;
    }

    let MachineOperand::Reg(MachineReg::Phys(dst)) = inst.operands.first()? else {
        return None;
    };
    Some(*dst)
}

fn physical_copy_rewritable_producer_opcode(opcode: MachineOpcode) -> bool {
    match opcode {
        MachineOpcode::Pseudo(PseudoOpcode::LoadImm) => true,
        MachineOpcode::Rv(opcode) => {
            // Post-RA retargeting is limited to single-result, side-effect-free
            // producers; memory, control-flow, and CSR ops stay out of this peephole.
            rv_def_class(opcode).is_some()
                && matches!(
                    opcode.profile(),
                    OperandProfile::R { .. }
                        | OperandProfile::I { .. }
                        | OperandProfile::Unary { .. }
                )
        }
        MachineOpcode::Pseudo(_) => false,
    }
}

fn physical_copy_dst(inst: &MachineInst) -> Option<PhysReg> {
    physical_copy_regs(inst).map(|(dst, _)| dst)
}

fn physical_copy_regs(inst: &MachineInst) -> Option<(PhysReg, PhysReg)> {
    if inst.opcode != MachineOpcode::Pseudo(PseudoOpcode::Copy)
        || !inst.implicit_uses.is_empty()
        || !inst.implicit_defs.is_empty()
    {
        return None;
    }
    let [
        MachineOperand::Reg(MachineReg::Phys(dst)),
        MachineOperand::Reg(MachineReg::Phys(src)),
    ] = inst.operands.as_slice()
    else {
        return None;
    };
    Some((*dst, *src))
}

fn physical_copy_fold_clobbers_live_reg(
    insts: &[MachineInst],
    producer_dst: PhysReg,
    copy_dst: PhysReg,
) -> bool {
    insts.iter().any(|inst| {
        inst.is_branch()
            || inst.is_call()
            || !inst.implicit_uses.is_empty()
            || !inst.implicit_defs.is_empty()
            || inst_mentions_phys_reg(inst, producer_dst)
            || inst_mentions_phys_reg(inst, copy_dst)
    })
}

fn inst_mentions_phys_reg(inst: &MachineInst, reg: PhysReg) -> bool {
    inst.implicit_uses.contains(&reg)
        || inst.implicit_defs.contains(&reg)
        || inst.operands.iter().any(|operand| {
            matches!(operand, MachineOperand::Reg(MachineReg::Phys(phys)) if *phys == reg)
    })
}

pub(super) fn physical_reg_live_after(
    insts: &[MachineInst],
    index: usize,
    live_out: Option<&HashSet<PhysReg>>,
    reg: PhysReg,
) -> bool {
    let mut live = live_out.cloned().unwrap_or_default();
    for inst in insts.iter().skip(index + 1).rev() {
        for def in physical_inst_defs(inst) {
            live.remove(&def);
        }
        for use_reg in physical_inst_uses(inst) {
            live.insert(use_reg);
        }
    }
    live.contains(&reg)
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(super) struct PhysicalBlockLiveness {
    uses: HashSet<PhysReg>,
    defs: HashSet<PhysReg>,
    live_in: HashSet<PhysReg>,
    pub(super) live_out: HashSet<PhysReg>,
    successors: Vec<super::MachineBlockId>,
}

pub(super) fn analyze_physical_block_liveness(
    function: &MachineFunction,
) -> BTreeMap<u32, PhysicalBlockLiveness> {
    let mut liveness = BTreeMap::new();
    for (block_id, block) in function.blocks.iter() {
        let mut uses = HashSet::new();
        let mut defs = HashSet::new();
        for inst in &block.insts {
            for reg in physical_inst_uses(inst) {
                if !defs.contains(&reg) {
                    uses.insert(reg);
                }
            }
            for reg in physical_inst_defs(inst) {
                defs.insert(reg);
            }
        }
        liveness.insert(
            block_id.raw(),
            PhysicalBlockLiveness {
                uses,
                defs,
                live_in: HashSet::new(),
                live_out: HashSet::new(),
                successors: function.block_successors(block),
            },
        );
    }

    let keys = liveness.keys().copied().collect::<Vec<_>>();
    loop {
        let mut changed = false;
        for block in keys.iter().rev() {
            let mut next_out = HashSet::new();
            if let Some(info) = liveness.get(block) {
                for successor in &info.successors {
                    if let Some(successor_info) = liveness.get(&successor.raw()) {
                        next_out.extend(successor_info.live_in.iter().copied());
                    }
                }
            }

            let Some(info) = liveness.get(block) else {
                continue;
            };
            let mut next_in = info.uses.clone();
            for reg in &next_out {
                if !info.defs.contains(reg) {
                    next_in.insert(*reg);
                }
            }
            if info.live_in != next_in || info.live_out != next_out {
                let info = liveness
                    .get_mut(block)
                    .expect("physical liveness block must exist");
                info.live_in = next_in;
                info.live_out = next_out;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    liveness
}

fn physical_inst_uses(inst: &MachineInst) -> Vec<PhysReg> {
    let mut uses = inst.implicit_uses.clone();
    match inst.opcode {
        MachineOpcode::Pseudo(PseudoOpcode::Copy) => {
            collect_physical_operands(inst.operands.get(1..).unwrap_or(&[]), &mut uses);
        }
        MachineOpcode::Pseudo(PseudoOpcode::ParallelCopy) => {
            for pair in inst.operands.chunks(2) {
                if let Some(src) = pair.get(1) {
                    collect_physical_operand(src, &mut uses);
                }
            }
        }
        MachineOpcode::Pseudo(PseudoOpcode::Call) | MachineOpcode::Pseudo(PseudoOpcode::Return) => {
        }
        MachineOpcode::Pseudo(PseudoOpcode::JumpTable) => {
            collect_physical_operands(inst.operands.get(0..1).unwrap_or(&[]), &mut uses);
        }
        MachineOpcode::Pseudo(
            PseudoOpcode::LoadImm | PseudoOpcode::LoadAddress | PseudoOpcode::FrameAddress,
        ) => {}
        MachineOpcode::Pseudo(PseudoOpcode::SpillLoad) => {
            collect_physical_operands(inst.operands.get(1..).unwrap_or(&[]), &mut uses);
        }
        MachineOpcode::Pseudo(PseudoOpcode::SpillStore) => {
            collect_physical_operands(&inst.operands, &mut uses);
        }
        MachineOpcode::Rv(_) if rewritable_producer_class(inst).is_some() => {
            collect_physical_operands(inst.operands.get(1..).unwrap_or(&[]), &mut uses);
        }
        MachineOpcode::Rv(_) => {
            collect_physical_operands(&inst.operands, &mut uses);
        }
    }
    uses
}

fn physical_inst_defs(inst: &MachineInst) -> Vec<PhysReg> {
    let mut defs = inst.implicit_defs.clone();
    for operand in def_operands(inst) {
        collect_physical_operand(operand, &mut defs);
    }
    defs
}

fn collect_physical_operands(operands: &[MachineOperand], regs: &mut Vec<PhysReg>) {
    for operand in operands {
        collect_physical_operand(operand, regs);
    }
}

fn collect_physical_operand(operand: &MachineOperand, regs: &mut Vec<PhysReg>) {
    if let MachineOperand::Reg(MachineReg::Phys(reg)) = operand {
        regs.push(*reg);
    }
}

fn copy_destination_is_single_def_vreg_or_phys(reg: MachineReg, defs: &[usize]) -> bool {
    match reg {
        MachineReg::Phys(_) => true,
        MachineReg::Virt(vreg) => defs.get(vreg.raw() as usize).copied().unwrap_or(0) == 1,
    }
}

fn count_vreg_uses(function: &MachineFunction) -> Vec<usize> {
    let mut uses = vec![0usize; function.vregs.len()];
    for (_, block) in function.blocks.iter() {
        for inst in &block.insts {
            for operand in use_operands(inst) {
                if let MachineOperand::Reg(MachineReg::Virt(vreg)) = operand {
                    uses[vreg.raw() as usize] += 1;
                }
            }
        }
    }
    uses
}

fn count_vreg_defs(function: &MachineFunction) -> Vec<usize> {
    let mut defs = vec![0usize; function.vregs.len()];
    for (_, block) in function.blocks.iter() {
        for inst in &block.insts {
            for operand in def_operands(inst) {
                if let MachineOperand::Reg(MachineReg::Virt(vreg)) = operand {
                    defs[vreg.raw() as usize] += 1;
                }
            }
        }
    }
    defs
}

fn rewritable_producer_class(inst: &MachineInst) -> Option<RegClass> {
    match inst.opcode {
        MachineOpcode::Pseudo(PseudoOpcode::LoadImm)
        | MachineOpcode::Pseudo(PseudoOpcode::LoadAddress)
        | MachineOpcode::Pseudo(PseudoOpcode::FrameAddress) => Some(RegClass::Int),
        MachineOpcode::Rv(opcode) => rv_def_class(opcode),
        MachineOpcode::Pseudo(_) => None,
    }
}

fn rv_def_class(opcode: RvOpcode) -> Option<RegClass> {
    match opcode {
        RvOpcode::Lw
        | RvOpcode::Ld
        | RvOpcode::Addi
        | RvOpcode::Slti
        | RvOpcode::Sltiu
        | RvOpcode::Xori
        | RvOpcode::Ori
        | RvOpcode::Andi
        | RvOpcode::Slli
        | RvOpcode::Srli
        | RvOpcode::Srai
        | RvOpcode::Addiw
        | RvOpcode::Slliw
        | RvOpcode::Srliw
        | RvOpcode::Sraiw
        | RvOpcode::Add
        | RvOpcode::Sub
        | RvOpcode::Sll
        | RvOpcode::Slt
        | RvOpcode::Sltu
        | RvOpcode::Xor
        | RvOpcode::Srl
        | RvOpcode::Sra
        | RvOpcode::Or
        | RvOpcode::And
        | RvOpcode::Addw
        | RvOpcode::Subw
        | RvOpcode::Sllw
        | RvOpcode::Srlw
        | RvOpcode::Sraw
        | RvOpcode::Mul
        | RvOpcode::Div
        | RvOpcode::Rem
        | RvOpcode::Mulw
        | RvOpcode::Divw
        | RvOpcode::Remw
        | RvOpcode::FmvXW
        | RvOpcode::FeqS
        | RvOpcode::FltS
        | RvOpcode::FleS => Some(RegClass::Int),
        RvOpcode::Flw
        | RvOpcode::Fld
        | RvOpcode::FaddS
        | RvOpcode::FsubS
        | RvOpcode::FmulS
        | RvOpcode::FdivS
        | RvOpcode::FsgnjS
        | RvOpcode::FsgnjnS
        | RvOpcode::FsgnjxS
        | RvOpcode::FcvtSW
        | RvOpcode::FmvWX => Some(RegClass::Float),
        _ => None,
    }
}

fn def_operand(inst: &MachineInst) -> Option<&MachineOperand> {
    rewritable_producer_class(inst)?;
    inst.operands.first()
}

fn def_operands(inst: &MachineInst) -> Vec<&MachineOperand> {
    match inst.opcode {
        MachineOpcode::Pseudo(PseudoOpcode::Copy)
        | MachineOpcode::Pseudo(PseudoOpcode::LoadImm)
        | MachineOpcode::Pseudo(PseudoOpcode::LoadAddress)
        | MachineOpcode::Pseudo(PseudoOpcode::FrameAddress)
        | MachineOpcode::Pseudo(PseudoOpcode::SpillLoad) => {
            inst.operands.first().into_iter().collect()
        }
        MachineOpcode::Pseudo(PseudoOpcode::ParallelCopy) => inst
            .operands
            .chunks(2)
            .filter_map(|pair| pair.first())
            .collect(),
        MachineOpcode::Rv(_) => def_operand(inst).into_iter().collect(),
        MachineOpcode::Pseudo(PseudoOpcode::SpillStore)
        | MachineOpcode::Pseudo(PseudoOpcode::Call)
        | MachineOpcode::Pseudo(PseudoOpcode::Return)
        | MachineOpcode::Pseudo(PseudoOpcode::JumpTable) => Vec::new(),
    }
}

fn use_operands(inst: &MachineInst) -> &[MachineOperand] {
    match inst.opcode {
        MachineOpcode::Pseudo(PseudoOpcode::Copy) => inst.operands.get(1..).unwrap_or(&[]),
        MachineOpcode::Pseudo(PseudoOpcode::ParallelCopy) => &inst.operands,
        MachineOpcode::Pseudo(PseudoOpcode::Call) | MachineOpcode::Pseudo(PseudoOpcode::Return) => {
            &[]
        }
        MachineOpcode::Pseudo(PseudoOpcode::JumpTable) => inst.operands.get(0..1).unwrap_or(&[]),
        MachineOpcode::Pseudo(PseudoOpcode::LoadImm)
        | MachineOpcode::Pseudo(PseudoOpcode::LoadAddress)
        | MachineOpcode::Pseudo(PseudoOpcode::FrameAddress) => &[],
        MachineOpcode::Pseudo(PseudoOpcode::SpillLoad) => inst.operands.get(1..).unwrap_or(&[]),
        MachineOpcode::Pseudo(PseudoOpcode::SpillStore) => &inst.operands,
        MachineOpcode::Rv(_) if rewritable_producer_class(inst).is_some() => {
            inst.operands.get(1..).unwrap_or(&[])
        }
        MachineOpcode::Rv(_) => &inst.operands,
    }
}

fn reg_class(classes: &[RegClass], reg: MachineReg) -> Option<RegClass> {
    match reg {
        MachineReg::Phys(reg) => Some(reg.class()),
        MachineReg::Virt(vreg) => classes.get(vreg.raw() as usize).copied(),
    }
}
