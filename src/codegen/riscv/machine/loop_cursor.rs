use std::collections::{BTreeMap, BTreeSet};

use crate::mir::MirType;

use super::frame::MachineCfgFacts;
use super::liveness::{analyze_machine_liveness, collect_inst_accesses};
use super::target::{INT_ALLOCATABLE_GREEDY, ZERO};
use super::{
    MachineBlock, MachineBlockId, MachineFunction, MachineInst, MachineOpcode, MachineOperand,
    MachineReg, MachineRegAccess, MachineVRegId, PseudoOpcode, RegClass, RvOpcode,
};

/// Keep two integer registers outside the local peak estimate. GreedyRA remains
/// the final transactional gate because interval interference is more precise
/// than this block-local liveness bound.
const INT_PRESSURE_RESERVE: usize = 2;
const ZERO_COPY_DEPTH: usize = 4;
// PERF: A split-latch loop without a zero-trip guard pays its end-pointer setup
// on every entry. Require enough proven iterations for the removed hot `addiw`
// to cover that bounded setup even before target-specific scheduling.
const MIN_CONSTANT_SPLIT_TRIP_COUNT: i64 = 3;
// PERF: Regional cursor conversion is linear in the reconstructed loop for
// every copy-only latch. Bounding the region keeps compile time predictable
// while covering the branch DAGs emitted by the unrolled matrix kernels.
const MAX_REGIONAL_CURSOR_BLOCKS: usize = 32;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MachineLoopCursorStats {
    pub loops_seen: usize,
    pub candidates_seen: usize,
    pub control_ivs_eliminated: usize,
    pub rejected_cfg: usize,
    pub rejected_call: usize,
    pub rejected_control: usize,
    pub rejected_init: usize,
    pub rejected_cursor: usize,
    pub rejected_address_safety: usize,
    pub rejected_pressure: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct InstLocation {
    block: MachineBlockId,
    index: usize,
}

#[derive(Debug, Default)]
struct VRegSummary {
    defs: Vec<InstLocation>,
    uses: Vec<InstLocation>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CursorRecurrence {
    cursor: MachineVRegId,
    step: i64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LoopCursorCandidate {
    loop_block: MachineBlockId,
    preheader: MachineBlockId,
    preheader_guard: InstLocation,
    bottom_branch: InstLocation,
    iv_init: InstLocation,
    iv_update: InstLocation,
    iv_latch: InstLocation,
    iv: MachineVRegId,
    cursor: CursorRecurrence,
    bound: MachineVRegId,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SplitCursorRecurrence {
    cursor: MachineVRegId,
    next: MachineVRegId,
    step: i64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SplitLoopCursorCandidate {
    body: MachineBlockId,
    latch: MachineBlockId,
    preheader: MachineBlockId,
    bottom_branch: InstLocation,
    iv_init: InstLocation,
    iv_update: InstLocation,
    iv_latch: InstLocation,
    bound_definition: InstLocation,
    cursor: SplitCursorRecurrence,
    exit: MachineBlockId,
    trip_count: i64,
}

#[derive(Debug, Clone)]
struct RegionalSplitLoop {
    header: MachineBlockId,
    control: MachineBlockId,
    latch: MachineBlockId,
    preheader: MachineBlockId,
    blocks: BTreeSet<MachineBlockId>,
}

/// Control locations shared by the direct split-latch and regional matchers.
/// Each matcher proves its own CFG shape before constructing these facts; the
/// common candidate builder only proves scalar-IV and cursor recurrences.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SplitControlShape {
    control: MachineBlockId,
    latch: MachineBlockId,
    preheader: MachineBlockId,
    preheader_anchor: InstLocation,
    bottom_branch: InstLocation,
    iv_next: MachineVRegId,
    bound: MachineVRegId,
    exit: MachineBlockId,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Reject {
    Cfg,
    Call,
    Control,
    Init,
    Cursor,
    AddressSafety,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct RegisterPressure {
    int: usize,
    float: usize,
}

/// Replace a dead scalar loop-control IV with an already existing pointer
/// cursor and a precomputed one-past end pointer.
///
/// The established path accepts the post-rotation shape produced by
/// `rotate_machine_loop_branches`: one guarded, single-block self-loop with a
/// unique non-self predecessor. A second, isolated path accepts the exact
/// `body -> copy-only latch -> body` shape left by SSA destruction when a
/// unique positive constant trip count proves that the unguarded body executes.
/// A third path accepts a bounded single-entry branch DAG with a distinct
/// control block and copy-only latch; removing its one latch-to-header edge
/// must make the entire natural-loop region acyclic.
/// In all forms the scalar IV starts at zero, advances by one with `addiw`, and
/// has no observable use outside loop control. Synchronized pointer cursors
/// with the same byte stride are preferred to preserve the established witness
/// choice; when no such group exists, one strictly proven pointer cursor is
/// sufficient. Every selected cursor advances by a positive power-of-two I12
/// byte stride on each iteration.
pub fn eliminate_machine_loop_control_iv(function: &mut MachineFunction) -> MachineLoopCursorStats {
    let mut stats = MachineLoopCursorStats::default();
    if function.blocks.iter().any(|(_, block)| {
        !same_successors(
            explicit_block_successors(block),
            function.block_successors(block),
        )
    }) {
        stats.rejected_cfg = 1;
        return stats;
    }

    let loop_blocks = function
        .blocks
        .iter()
        .filter_map(|(block, data)| {
            explicit_block_successors(data)
                .contains(&block)
                .then_some(block)
        })
        .collect::<Vec<_>>();

    for loop_block in loop_blocks {
        stats.loops_seen += 1;
        let predecessors = machine_block_predecessors(function);
        let summaries = summarize_vregs(function);
        let candidate = match find_candidate(function, &predecessors, &summaries, loop_block) {
            Ok(candidate) => candidate,
            Err(reject) => {
                record_reject(&mut stats, reject);
                continue;
            }
        };
        stats.candidates_seen += 1;

        let baseline = function.clone();
        if !rewrite_candidate(function, candidate) {
            *function = baseline;
            stats.rejected_cfg += 1;
            continue;
        }

        let pressure_blocks = [candidate.preheader, candidate.loop_block];
        let baseline_pressure = peak_register_pressure(&baseline, &pressure_blocks);
        let candidate_pressure = peak_register_pressure(function, &pressure_blocks);
        let pressure_limit = INT_ALLOCATABLE_GREEDY
            .len()
            .saturating_sub(INT_PRESSURE_RESERVE);
        if candidate_pressure.int > pressure_limit
            || candidate_pressure.float > baseline_pressure.float
        {
            *function = baseline;
            stats.rejected_pressure += 1;
            continue;
        }

        // PERF: The accepted steady-state loop replaces `addiw iv, iv, 1;
        // blt iv, bound` with `bne cursor, end`. For the matrix pointwise loop
        // this removes one of nine dynamically executed body instructions
        // (11.1%) while the two end-address producers execute once per entry.
        stats.control_ivs_eliminated += 1;
    }

    // Keep the original guarded self-loop path above unchanged. Split-copy
    // latches need a different exit proof and compare the next cursor before
    // the latch, so admitting them through a separate matcher avoids silently
    // weakening any established self-loop precondition.
    let predecessors = machine_block_predecessors(function);
    let split_loops = function
        .blocks
        .iter()
        .filter_map(|(body, _)| {
            unique_split_copy_latch(function, &predecessors, body).map(|latch| (body, latch))
        })
        .collect::<Vec<_>>();
    for (body, latch) in split_loops {
        stats.loops_seen += 1;
        let predecessors = machine_block_predecessors(function);
        let summaries = summarize_vregs(function);
        let candidate = match find_split_candidate(function, &predecessors, &summaries, body, latch)
        {
            Ok(candidate) => candidate,
            Err(reject) => {
                record_reject(&mut stats, reject);
                continue;
            }
        };
        stats.candidates_seen += 1;

        let baseline = function.clone();
        if !rewrite_split_candidate(function, candidate) {
            *function = baseline;
            stats.rejected_cfg += 1;
            continue;
        }

        let pressure_blocks = [candidate.preheader, candidate.body, candidate.latch];
        let baseline_pressure = peak_register_pressure(&baseline, &pressure_blocks);
        let candidate_pressure = peak_register_pressure(function, &pressure_blocks);
        let pressure_limit = INT_ALLOCATABLE_GREEDY
            .len()
            .saturating_sub(INT_PRESSURE_RESERVE);
        if candidate_pressure.int > pressure_limit
            || candidate_pressure.float > baseline_pressure.float
        {
            *function = baseline;
            stats.rejected_pressure += 1;
            continue;
        }

        // PERF: The copy latch already carries a pointer advanced once per
        // iteration. Comparing that next pointer with a precomputed end removes
        // one hot `addiw` while adding only bounded preheader setup. On
        // crypto-1 this is one instruction from each of 3.2 million RNG-loop
        // iterations; the existing post-schedule GreedyRA transaction remains
        // responsible for rejecting any spill, frame, or callee-save growth.
        stats.control_ivs_eliminated += 1;
    }

    // Branch-heavy unrolled loops place their recurrence update and exit test
    // in a common control block after an acyclic region, while the copy latch
    // jumps back to a distinct header. Keep this shape separate from the two
    // established matchers so their narrower CFG contracts remain unchanged.
    let regional_loops = collect_regional_split_loops(function);
    for loop_region in regional_loops {
        stats.loops_seen += 1;
        let predecessors = machine_block_predecessors(function);
        let summaries = summarize_vregs(function);
        let candidate = match find_regional_split_candidate(
            function,
            &predecessors,
            &summaries,
            &loop_region,
        ) {
            Ok(candidate) => candidate,
            Err(reject) => {
                record_reject(&mut stats, reject);
                continue;
            }
        };
        stats.candidates_seen += 1;

        let baseline = function.clone();
        if !rewrite_split_candidate(function, candidate) {
            *function = baseline;
            stats.rejected_cfg += 1;
            continue;
        }

        let mut pressure_blocks = Vec::with_capacity(loop_region.blocks.len() + 1);
        pressure_blocks.push(loop_region.preheader);
        pressure_blocks.extend(loop_region.blocks.iter().copied());
        let baseline_pressure = peak_register_pressure(&baseline, &pressure_blocks);
        let candidate_pressure = peak_register_pressure(function, &pressure_blocks);
        let pressure_limit = INT_ALLOCATABLE_GREEDY
            .len()
            .saturating_sub(INT_PRESSURE_RESERVE);
        if candidate_pressure.int > pressure_limit
            || candidate_pressure.float > baseline_pressure.float
        {
            *function = baseline;
            stats.rejected_pressure += 1;
            continue;
        }

        // PERF: The regional form removes one hot scalar `addiw` and the
        // per-iteration constant-bound materialization. A single preheader end
        // address replaces both; the whole-region pressure check above and the
        // post-schedule GreedyRA transaction reject any register-cost growth.
        stats.control_ivs_eliminated += 1;
    }

    stats
}

fn find_candidate(
    function: &MachineFunction,
    predecessors: &BTreeMap<MachineBlockId, Vec<MachineBlockId>>,
    summaries: &BTreeMap<u32, VRegSummary>,
    loop_block: MachineBlockId,
) -> Result<LoopCursorCandidate, Reject> {
    let loop_data = function.blocks.get(loop_block).ok_or(Reject::Cfg)?;
    if loop_data.insts.iter().any(MachineInst::is_call) {
        return Err(Reject::Call);
    }
    let [bottom_branch_index, exit_jump_index] = tail_indices(loop_data).ok_or(Reject::Cfg)?;
    let (iv, bound, branch_target) =
        parse_signed_less_branch(&loop_data.insts[bottom_branch_index]).ok_or(Reject::Control)?;
    if branch_target != loop_block {
        return Err(Reject::Control);
    }
    let exit = parse_zero_jump(&loop_data.insts[exit_jump_index]).ok_or(Reject::Cfg)?;
    if loop_data
        .insts
        .iter()
        .filter(|inst| inst.is_branch())
        .count()
        != 2
        || !same_successors(explicit_block_successors(loop_data), vec![loop_block, exit])
    {
        return Err(Reject::Cfg);
    }

    let outside_predecessors = predecessors
        .get(&loop_block)
        .into_iter()
        .flatten()
        .copied()
        .filter(|predecessor| *predecessor != loop_block)
        .collect::<Vec<_>>();
    let [preheader] = outside_predecessors.as_slice() else {
        return Err(Reject::Cfg);
    };
    let preheader_data = function.blocks.get(*preheader).ok_or(Reject::Cfg)?;
    if preheader_data.insts.iter().any(MachineInst::is_call) {
        return Err(Reject::Call);
    }
    let [guard_index, preheader_jump_index] = tail_indices(preheader_data).ok_or(Reject::Cfg)?;
    let (guard_iv, guard_bound, guard_exit) =
        parse_signed_greater_equal_branch(&preheader_data.insts[guard_index])
            .ok_or(Reject::Control)?;
    if guard_iv != iv
        || guard_bound != bound
        || guard_exit != exit
        || parse_zero_jump(&preheader_data.insts[preheader_jump_index]) != Some(loop_block)
        || preheader_data
            .insts
            .iter()
            .filter(|inst| inst.is_branch())
            .count()
            != 2
    {
        return Err(Reject::Control);
    }
    let preheader_guard = InstLocation {
        block: *preheader,
        index: guard_index,
    };
    let bottom_branch = InstLocation {
        block: loop_block,
        index: bottom_branch_index,
    };

    if vreg_type(function, iv) != Some(MirType::I32)
        || vreg_type(function, bound) != Some(MirType::I32)
        || summaries
            .get(&bound.raw())
            .is_some_and(|summary| summary.defs.iter().any(|def| def.block == loop_block))
    {
        return Err(Reject::Control);
    }

    let (iv_init, iv_update, iv_latch) = find_control_iv(
        function,
        predecessors,
        summaries,
        loop_block,
        preheader_guard,
        bottom_branch,
        iv,
    )?;

    let mut cursors_by_step = BTreeMap::<i64, Vec<CursorRecurrence>>::new();
    for (cursor, _) in function.vregs.iter() {
        if pointer_int_type(function, cursor).is_none() {
            continue;
        }
        let Some(recurrence) = find_cursor_recurrence(
            function,
            predecessors,
            summaries,
            loop_block,
            preheader_guard,
            bottom_branch_index,
            cursor,
        ) else {
            continue;
        };
        cursors_by_step
            .entry(recurrence.step)
            .or_default()
            .push(recurrence);
    }
    let cursor = select_cursor_recurrence(&cursors_by_step).ok_or(Reject::Cursor)?;

    // The machine lowering contract keeps MirType::I32 values canonically
    // sign-extended in RV64 registers. The signed zero-trip guard therefore
    // admits only bounds in 1..=i32::MAX; zero and negative bounds still leave
    // before either the old or rewritten backedge executes.
    //
    // With the largest accepted I12 power-of-two step (1024), N * step is less
    // than 2^41, hence also less than the 2^64 pointer modulus. For every
    // earlier iteration k < N, (N - k) * step is non-zero and below 2^64, so
    // modular pointer arithmetic cannot make cursor(k) equal end prematurely.
    // The equality backedge is consequently equivalent to the original signed
    // scalar-IV test for every entered iteration.
    let max_displacement = (i32::MAX as u64)
        .checked_mul(cursor.step as u64)
        .ok_or(Reject::AddressSafety)?;
    if max_displacement >= u64::MAX {
        return Err(Reject::AddressSafety);
    }

    Ok(LoopCursorCandidate {
        loop_block,
        preheader: *preheader,
        preheader_guard,
        bottom_branch,
        iv_init,
        iv_update,
        iv_latch,
        iv,
        cursor,
        bound,
    })
}

fn unique_split_copy_latch(
    function: &MachineFunction,
    predecessors: &BTreeMap<MachineBlockId, Vec<MachineBlockId>>,
    body: MachineBlockId,
) -> Option<MachineBlockId> {
    let body_data = function.blocks.get(body)?;
    let successors = explicit_block_successors(body_data);
    if successors.contains(&body) {
        return None;
    }

    let mut choice = None;
    for latch in successors {
        if !is_split_copy_latch(function, predecessors, body, latch) {
            continue;
        }
        if choice.replace(latch).is_some() {
            return None;
        }
    }
    choice
}

fn is_split_copy_latch(
    function: &MachineFunction,
    predecessors: &BTreeMap<MachineBlockId, Vec<MachineBlockId>>,
    body: MachineBlockId,
    latch: MachineBlockId,
) -> bool {
    if latch == body || predecessors.get(&latch).map(Vec::as_slice) != Some(&[body]) {
        return false;
    }
    copy_only_latch_target(function, latch) == Some(body)
}

fn copy_only_latch_target(
    function: &MachineFunction,
    latch: MachineBlockId,
) -> Option<MachineBlockId> {
    let latch_data = function.blocks.get(latch)?;
    let Some((jump, copies)) = latch_data.insts.split_last() else {
        return None;
    };
    if copies.is_empty()
        || !copies.iter().all(|inst| {
            inst.opcode == MachineOpcode::Pseudo(PseudoOpcode::Copy)
                && inst.implicit_uses.is_empty()
                && inst.implicit_defs.is_empty()
        })
        || explicit_block_successors(latch_data).len() != 1
    {
        return None;
    }
    parse_zero_jump(jump)
}

fn collect_regional_split_loops(function: &MachineFunction) -> Vec<RegionalSplitLoop> {
    let Some(cfg) = MachineCfgFacts::new(function) else {
        return Vec::new();
    };
    let predecessors = machine_block_predecessors(function);
    cfg.reachable_blocks()
        .filter_map(|latch| regional_split_loop(function, &cfg, &predecessors, latch))
        .collect()
}

fn regional_split_loop(
    function: &MachineFunction,
    cfg: &MachineCfgFacts,
    predecessors: &BTreeMap<MachineBlockId, Vec<MachineBlockId>>,
    latch: MachineBlockId,
) -> Option<RegionalSplitLoop> {
    let header = copy_only_latch_target(function, latch)?;
    let [control] = predecessors.get(&latch)?.as_slice() else {
        return None;
    };
    if header == latch
        || *control == header
        || *control == latch
        || cfg.successors(latch) != [header]
        || !cfg.dominates(header, latch)
        || !cfg.dominates(*control, latch)
    {
        return None;
    }

    // Reconstruct the single-entry natural loop by walking backwards from the
    // dedicated latch. Header dominance rejects interior side entries; the
    // complete predecessor map below also accounts for unreachable blocks.
    let mut blocks = BTreeSet::from([header, latch]);
    let mut worklist = vec![latch];
    while let Some(block) = worklist.pop() {
        for predecessor in cfg.predecessors(block) {
            if *predecessor == header || blocks.contains(predecessor) {
                continue;
            }
            if blocks.len() == MAX_REGIONAL_CURSOR_BLOCKS || !cfg.dominates(header, *predecessor) {
                return None;
            }
            blocks.insert(*predecessor);
            worklist.push(*predecessor);
        }
    }
    if !blocks.contains(control)
        || blocks.len() > MAX_REGIONAL_CURSOR_BLOCKS
        || blocks.iter().any(|block| !cfg.dominates(header, *block))
        || !regional_loop_is_acyclic_without_backedge(cfg, &blocks, latch, header)
    {
        return None;
    }

    let inside_header_predecessors = predecessors
        .get(&header)?
        .iter()
        .filter(|predecessor| blocks.contains(predecessor))
        .copied()
        .collect::<Vec<_>>();
    let outside_header_predecessors = predecessors
        .get(&header)?
        .iter()
        .filter(|predecessor| !blocks.contains(predecessor))
        .copied()
        .collect::<Vec<_>>();
    let ([inside_latch], [preheader]) = (
        inside_header_predecessors.as_slice(),
        outside_header_predecessors.as_slice(),
    ) else {
        return None;
    };
    if *inside_latch != latch
        || cfg.successors(*preheader) != [header]
        || blocks.iter().copied().any(|block| {
            block != header
                && predecessors
                    .get(&block)
                    .is_none_or(|entries| entries.iter().any(|entry| !blocks.contains(entry)))
        })
    {
        return None;
    }

    // The first regional form deliberately admits one exit edge only. Every
    // entered iteration therefore reaches the common update/control block or
    // stays within the region; path-local updates and early exits remain out
    // of scope until they have an explicit path-completeness proof.
    let exit_edges = blocks
        .iter()
        .flat_map(|block| {
            cfg.successors(*block)
                .iter()
                .filter(|successor| !blocks.contains(successor))
                .map(|successor| (*block, *successor))
        })
        .collect::<Vec<_>>();
    let [(exit_source, _)] = exit_edges.as_slice() else {
        return None;
    };
    if *exit_source != *control {
        return None;
    }

    Some(RegionalSplitLoop {
        header,
        control: *control,
        latch,
        preheader: *preheader,
        blocks,
    })
}

fn regional_loop_is_acyclic_without_backedge(
    cfg: &MachineCfgFacts,
    blocks: &BTreeSet<MachineBlockId>,
    latch: MachineBlockId,
    header: MachineBlockId,
) -> bool {
    let mut indegree = blocks
        .iter()
        .map(|block| (*block, 0usize))
        .collect::<BTreeMap<_, _>>();
    for block in blocks {
        for successor in cfg.successors(*block) {
            if *block == latch && *successor == header {
                continue;
            }
            if let Some(count) = indegree.get_mut(successor) {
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
        for successor in cfg.successors(block) {
            if block == latch && *successor == header {
                continue;
            }
            let Some(count) = indegree.get_mut(successor) else {
                continue;
            };
            *count -= 1;
            if *count == 0 {
                worklist.push(*successor);
            }
        }
    }
    visited == blocks.len()
}

fn find_regional_split_candidate(
    function: &MachineFunction,
    predecessors: &BTreeMap<MachineBlockId, Vec<MachineBlockId>>,
    summaries: &BTreeMap<u32, VRegSummary>,
    loop_region: &RegionalSplitLoop,
) -> Result<SplitLoopCursorCandidate, Reject> {
    if loop_region.blocks.iter().any(|block| {
        function
            .blocks
            .get(*block)
            .is_none_or(|data| data.insts.iter().any(MachineInst::is_call))
    }) {
        return Err(Reject::Call);
    }
    let control_data = function
        .blocks
        .get(loop_region.control)
        .ok_or(Reject::Cfg)?;
    let [bottom_branch_index, latch_jump_index] = tail_indices(control_data).ok_or(Reject::Cfg)?;
    let bottom_branch = InstLocation {
        block: loop_region.control,
        index: bottom_branch_index,
    };
    let (iv_next, bound, exit) =
        parse_signed_greater_equal_branch(&control_data.insts[bottom_branch_index])
            .ok_or(Reject::Control)?;
    if parse_zero_jump(&control_data.insts[latch_jump_index]) != Some(loop_region.latch)
        || control_data
            .insts
            .iter()
            .filter(|inst| inst.is_branch())
            .count()
            != 2
        || !same_successors(
            explicit_block_successors(control_data),
            vec![exit, loop_region.latch],
        )
        || loop_region.blocks.contains(&exit)
    {
        return Err(Reject::Cfg);
    }

    let preheader_data = function
        .blocks
        .get(loop_region.preheader)
        .ok_or(Reject::Cfg)?;
    if preheader_data.insts.iter().any(MachineInst::is_call) {
        return Err(Reject::Call);
    }
    let preheader_jump_index = preheader_data
        .insts
        .len()
        .checked_sub(1)
        .ok_or(Reject::Cfg)?;
    if parse_zero_jump(&preheader_data.insts[preheader_jump_index]) != Some(loop_region.header)
        || preheader_data
            .insts
            .iter()
            .filter(|inst| inst.is_branch())
            .count()
            != 1
        || explicit_block_successors(preheader_data) != [loop_region.header]
    {
        return Err(Reject::Cfg);
    }
    let preheader_anchor = InstLocation {
        block: loop_region.preheader,
        index: preheader_jump_index,
    };

    finish_split_candidate(
        function,
        predecessors,
        summaries,
        SplitControlShape {
            control: loop_region.control,
            latch: loop_region.latch,
            preheader: loop_region.preheader,
            preheader_anchor,
            bottom_branch,
            iv_next,
            bound,
            exit,
        },
    )
}

fn find_split_candidate(
    function: &MachineFunction,
    predecessors: &BTreeMap<MachineBlockId, Vec<MachineBlockId>>,
    summaries: &BTreeMap<u32, VRegSummary>,
    body: MachineBlockId,
    latch: MachineBlockId,
) -> Result<SplitLoopCursorCandidate, Reject> {
    if !is_split_copy_latch(function, predecessors, body, latch) {
        return Err(Reject::Cfg);
    }
    let body_data = function.blocks.get(body).ok_or(Reject::Cfg)?;
    let latch_data = function.blocks.get(latch).ok_or(Reject::Cfg)?;
    if body_data.insts.iter().any(MachineInst::is_call)
        || latch_data.insts.iter().any(MachineInst::is_call)
    {
        return Err(Reject::Call);
    }

    let [bottom_branch_index, latch_jump_index] = tail_indices(body_data).ok_or(Reject::Cfg)?;
    let bottom_branch = InstLocation {
        block: body,
        index: bottom_branch_index,
    };
    let (iv_next, bound, exit) =
        parse_signed_greater_equal_branch(&body_data.insts[bottom_branch_index])
            .ok_or(Reject::Control)?;
    if parse_zero_jump(&body_data.insts[latch_jump_index]) != Some(latch)
        || body_data
            .insts
            .iter()
            .filter(|inst| inst.is_branch())
            .count()
            != 2
        || !same_successors(explicit_block_successors(body_data), vec![exit, latch])
    {
        return Err(Reject::Cfg);
    }

    let outside_predecessors = predecessors
        .get(&body)
        .into_iter()
        .flatten()
        .copied()
        .filter(|predecessor| *predecessor != latch)
        .collect::<Vec<_>>();
    let [preheader] = outside_predecessors.as_slice() else {
        return Err(Reject::Cfg);
    };
    let preheader_data = function.blocks.get(*preheader).ok_or(Reject::Cfg)?;
    if preheader_data.insts.iter().any(MachineInst::is_call) {
        return Err(Reject::Call);
    }
    let preheader_jump_index = preheader_data
        .insts
        .len()
        .checked_sub(1)
        .ok_or(Reject::Cfg)?;
    if parse_zero_jump(&preheader_data.insts[preheader_jump_index]) != Some(body)
        || preheader_data
            .insts
            .iter()
            .filter(|inst| inst.is_branch())
            .count()
            != 1
        || explicit_block_successors(preheader_data) != [body]
    {
        return Err(Reject::Cfg);
    }
    let preheader_anchor = InstLocation {
        block: *preheader,
        index: preheader_jump_index,
    };

    finish_split_candidate(
        function,
        predecessors,
        summaries,
        SplitControlShape {
            control: body,
            latch,
            preheader: *preheader,
            preheader_anchor,
            bottom_branch,
            iv_next,
            bound,
            exit,
        },
    )
}

fn finish_split_candidate(
    function: &MachineFunction,
    predecessors: &BTreeMap<MachineBlockId, Vec<MachineBlockId>>,
    summaries: &BTreeMap<u32, VRegSummary>,
    shape: SplitControlShape,
) -> Result<SplitLoopCursorCandidate, Reject> {
    if vreg_type(function, shape.iv_next) != Some(MirType::I32)
        || vreg_type(function, shape.bound) != Some(MirType::I32)
    {
        return Err(Reject::Control);
    }
    let (bound_definition, trip_count) = find_split_constant_bound(
        function,
        predecessors,
        summaries,
        shape.bound,
        shape.bottom_branch,
    )?;
    let (iv_init, iv_update, iv_latch) = find_split_control_iv(
        function,
        predecessors,
        summaries,
        shape.control,
        shape.latch,
        shape.preheader_anchor,
        shape.bottom_branch,
        shape.iv_next,
    )?;

    let mut cursors_by_step = BTreeMap::<i64, Vec<SplitCursorRecurrence>>::new();
    for (cursor, _) in function.vregs.iter() {
        if pointer_int_type(function, cursor).is_none() {
            continue;
        }
        let Some(recurrence) = find_split_cursor_recurrence(
            function,
            predecessors,
            summaries,
            shape.control,
            shape.latch,
            shape.preheader_anchor,
            shape.bottom_branch.index,
            cursor,
        ) else {
            continue;
        };
        cursors_by_step
            .entry(recurrence.step)
            .or_default()
            .push(recurrence);
    }
    let cursor = select_split_cursor_recurrence(&cursors_by_step).ok_or(Reject::Cursor)?;

    // The zero-based i32 IV reaches a positive constant trip count before it
    // can overflow. The pointer advances by at most 1024 bytes for at most
    // i32::MAX iterations, so the one-past displacement is below 2^41. It is
    // therefore non-zero modulo 2^64 at every earlier iteration and equality
    // with the end pointer cannot terminate the loop prematurely.
    let max_displacement = (trip_count as u64)
        .checked_mul(cursor.step as u64)
        .ok_or(Reject::AddressSafety)?;
    if max_displacement >= u64::MAX {
        return Err(Reject::AddressSafety);
    }

    Ok(SplitLoopCursorCandidate {
        body: shape.control,
        latch: shape.latch,
        preheader: shape.preheader,
        bottom_branch: shape.bottom_branch,
        iv_init,
        iv_update,
        iv_latch,
        bound_definition,
        cursor,
        exit: shape.exit,
        trip_count,
    })
}

fn find_split_constant_bound(
    function: &MachineFunction,
    predecessors: &BTreeMap<MachineBlockId, Vec<MachineBlockId>>,
    summaries: &BTreeMap<u32, VRegSummary>,
    bound: MachineVRegId,
    bottom_branch: InstLocation,
) -> Result<(InstLocation, i64), Reject> {
    let summary = summaries.get(&bound.raw()).ok_or(Reject::Init)?;
    let [definition] = summary.defs.as_slice() else {
        return Err(Reject::Init);
    };
    if summary.uses.as_slice() != [bottom_branch]
        || reaching_defs_before(function, predecessors, bound, bottom_branch)
            != BTreeSet::from([*definition])
    {
        return Err(Reject::Init);
    }
    let inst = inst_at(function, *definition).ok_or(Reject::Cfg)?;
    let [
        MachineOperand::Reg(MachineReg::Virt(destination)),
        MachineOperand::Imm(value),
    ] = inst.operands.as_slice()
    else {
        return Err(Reject::Init);
    };
    if inst.opcode != MachineOpcode::Pseudo(PseudoOpcode::LoadImm)
        || !inst.implicit_uses.is_empty()
        || !inst.implicit_defs.is_empty()
        || *destination != bound
        || !(MIN_CONSTANT_SPLIT_TRIP_COUNT..=i64::from(i32::MAX)).contains(value)
    {
        return Err(Reject::Init);
    }
    Ok((*definition, *value))
}

fn find_split_control_iv(
    function: &MachineFunction,
    predecessors: &BTreeMap<MachineBlockId, Vec<MachineBlockId>>,
    summaries: &BTreeMap<u32, VRegSummary>,
    body: MachineBlockId,
    latch: MachineBlockId,
    preheader_anchor: InstLocation,
    bottom_branch: InstLocation,
    iv_next: MachineVRegId,
) -> Result<(InstLocation, InstLocation, InstLocation), Reject> {
    let next_summary = summaries.get(&iv_next.raw()).ok_or(Reject::Control)?;
    let [iv_update] = next_summary.defs.as_slice() else {
        return Err(Reject::Control);
    };
    if iv_update.block != body || iv_update.index >= bottom_branch.index {
        return Err(Reject::Control);
    }
    let iv =
        parse_unit_i32_update_source(inst_at(function, *iv_update).ok_or(Reject::Cfg)?, iv_next)
            .ok_or(Reject::Control)?;
    if vreg_type(function, iv) != Some(MirType::I32) {
        return Err(Reject::Control);
    }

    let latch_uses = next_summary
        .uses
        .iter()
        .copied()
        .filter(|location| location.block == latch)
        .collect::<Vec<_>>();
    let [iv_latch] = latch_uses.as_slice() else {
        return Err(Reject::Control);
    };
    if parse_copy_destination_source(inst_at(function, *iv_latch).ok_or(Reject::Cfg)?)
        != Some((iv, iv_next))
        || next_summary.uses.iter().copied().collect::<BTreeSet<_>>()
            != BTreeSet::from([bottom_branch, *iv_latch])
    {
        return Err(Reject::Control);
    }

    let iv_summary = summaries.get(&iv.raw()).ok_or(Reject::Init)?;
    let latch_defs = iv_summary
        .defs
        .iter()
        .copied()
        .filter(|location| location.block == latch)
        .collect::<Vec<_>>();
    if latch_defs.as_slice() != [*iv_latch]
        || iv_summary.uses.iter().copied().collect::<BTreeSet<_>>() != BTreeSet::from([*iv_update])
    {
        return Err(Reject::Control);
    }
    let init_defs = iv_summary
        .defs
        .iter()
        .copied()
        .filter(|location| *location != *iv_latch)
        .collect::<Vec<_>>();
    let [iv_init] = init_defs.as_slice() else {
        return Err(Reject::Init);
    };
    if reaching_defs_before(function, predecessors, iv, preheader_anchor)
        != BTreeSet::from([*iv_init])
        || !definition_is_zero(
            function,
            predecessors,
            *iv_init,
            iv,
            ZERO_COPY_DEPTH,
            &mut BTreeSet::new(),
        )
    {
        return Err(Reject::Init);
    }
    Ok((*iv_init, *iv_update, *iv_latch))
}

fn find_split_cursor_recurrence(
    function: &MachineFunction,
    predecessors: &BTreeMap<MachineBlockId, Vec<MachineBlockId>>,
    summaries: &BTreeMap<u32, VRegSummary>,
    body: MachineBlockId,
    latch: MachineBlockId,
    preheader_anchor: InstLocation,
    bottom_branch_index: usize,
    cursor: MachineVRegId,
) -> Option<SplitCursorRecurrence> {
    let cursor_ty = pointer_int_type(function, cursor)?;
    let summary = summaries.get(&cursor.raw())?;
    let latch_defs = summary
        .defs
        .iter()
        .copied()
        .filter(|location| location.block == latch)
        .collect::<Vec<_>>();
    let [latch_copy] = latch_defs.as_slice() else {
        return None;
    };
    let next = parse_copy_destination_source(inst_at(function, *latch_copy)?)
        .filter(|(destination, _)| *destination == cursor)
        .map(|(_, source)| source)?;
    if pointer_int_type(function, next) != Some(cursor_ty) {
        return None;
    }
    let next_summary = summaries.get(&next.raw())?;
    let [update] = next_summary.defs.as_slice() else {
        return None;
    };
    let step = parse_positive_cursor_update(inst_at(function, *update)?, next, cursor)?;
    if update.block != body
        || update.index >= bottom_branch_index
        || next_summary.uses.as_slice() != [*latch_copy]
        || summary
            .uses
            .iter()
            .any(|location| location.block == body && location.index > update.index)
    {
        return None;
    }
    let init_defs = summary
        .defs
        .iter()
        .copied()
        .filter(|location| *location != *latch_copy)
        .collect::<Vec<_>>();
    let [init] = init_defs.as_slice() else {
        return None;
    };
    if reaching_defs_before(function, predecessors, cursor, preheader_anchor)
        != BTreeSet::from([*init])
    {
        return None;
    }
    Some(SplitCursorRecurrence { cursor, next, step })
}

fn select_split_cursor_recurrence(
    cursors_by_step: &BTreeMap<i64, Vec<SplitCursorRecurrence>>,
) -> Option<SplitCursorRecurrence> {
    let grouped = cursors_by_step
        .values()
        .filter(|cursors| cursors.len() >= 2)
        .flatten()
        .min_by_key(|cursor| cursor.cursor.raw())
        .copied();
    if grouped.is_some() {
        return grouped;
    }
    cursors_by_step
        .values()
        .flatten()
        .min_by_key(|cursor| cursor.cursor.raw())
        .copied()
}

fn select_cursor_recurrence(
    cursors_by_step: &BTreeMap<i64, Vec<CursorRecurrence>>,
) -> Option<CursorRecurrence> {
    // Preserve the original pass's observable witness choice: any qualifying
    // synchronized group wins over every singleton, even when a singleton has
    // a lower vreg id. This keeps existing optimized assembly stable.
    let grouped = cursors_by_step
        .values()
        .filter(|cursors| cursors.len() >= 2)
        .flatten()
        .min_by_key(|cursor| cursor.cursor.raw())
        .copied();
    if grouped.is_some() {
        return grouped;
    }

    // PERF: Transpose-like inner loops often have one constant +4 data cursor
    // and one dynamically-strided co-walker. Accepting the independently
    // proven cursor removes one scalar `addiw` from every inner iteration;
    // setup remains at most two loop-invariant instructions per guarded entry
    // (only the final address add is needed when the byte step is one).
    cursors_by_step
        .values()
        .flatten()
        .min_by_key(|cursor| cursor.cursor.raw())
        .copied()
}

fn find_control_iv(
    function: &MachineFunction,
    predecessors: &BTreeMap<MachineBlockId, Vec<MachineBlockId>>,
    summaries: &BTreeMap<u32, VRegSummary>,
    loop_block: MachineBlockId,
    preheader_guard: InstLocation,
    bottom_branch: InstLocation,
    iv: MachineVRegId,
) -> Result<(InstLocation, InstLocation, InstLocation), Reject> {
    let iv_summary = summaries.get(&iv.raw()).ok_or(Reject::Init)?;
    let latch_defs = iv_summary
        .defs
        .iter()
        .copied()
        .filter(|location| location.block == loop_block)
        .collect::<Vec<_>>();
    let [iv_latch] = latch_defs.as_slice() else {
        return Err(Reject::Control);
    };
    let next = parse_copy_destination_source(inst_at(function, *iv_latch).ok_or(Reject::Cfg)?)
        .filter(|(destination, _)| *destination == iv)
        .map(|(_, source)| source)
        .ok_or(Reject::Control)?;

    let update_defs = summaries
        .get(&next.raw())
        .map(|summary| summary.defs.as_slice())
        .unwrap_or(&[]);
    let [iv_update] = update_defs else {
        return Err(Reject::Control);
    };
    if iv_update.block != loop_block
        || iv_update.index >= iv_latch.index
        || !is_unit_i32_update(inst_at(function, *iv_update).ok_or(Reject::Cfg)?, next, iv)
        || vreg_type(function, next) != Some(MirType::I32)
        || summaries
            .get(&next.raw())
            .map(|summary| summary.uses.as_slice())
            != Some(&[*iv_latch])
    {
        return Err(Reject::Control);
    }

    let init_defs = iv_summary
        .defs
        .iter()
        .copied()
        .filter(|location| *location != *iv_latch)
        .collect::<Vec<_>>();
    let [iv_init] = init_defs.as_slice() else {
        return Err(Reject::Init);
    };
    let required_uses = BTreeSet::from([*iv_update, preheader_guard, bottom_branch]);
    if iv_summary.uses.iter().copied().collect::<BTreeSet<_>>() != required_uses {
        return Err(Reject::Control);
    }
    if reaching_defs_before(function, predecessors, iv, preheader_guard)
        != BTreeSet::from([*iv_init])
        || !definition_is_zero(
            function,
            predecessors,
            *iv_init,
            iv,
            ZERO_COPY_DEPTH,
            &mut BTreeSet::new(),
        )
    {
        return Err(Reject::Init);
    }
    Ok((*iv_init, *iv_update, *iv_latch))
}

fn find_cursor_recurrence(
    function: &MachineFunction,
    predecessors: &BTreeMap<MachineBlockId, Vec<MachineBlockId>>,
    summaries: &BTreeMap<u32, VRegSummary>,
    loop_block: MachineBlockId,
    preheader_guard: InstLocation,
    bottom_branch_index: usize,
    cursor: MachineVRegId,
) -> Option<CursorRecurrence> {
    let cursor_ty = pointer_int_type(function, cursor)?;
    let summary = summaries.get(&cursor.raw())?;
    let loop_defs = summary
        .defs
        .iter()
        .copied()
        .filter(|location| location.block == loop_block)
        .collect::<Vec<_>>();
    let [latch] = loop_defs.as_slice() else {
        return None;
    };
    let next = parse_copy_destination_source(inst_at(function, *latch)?)
        .filter(|(destination, _)| *destination == cursor)
        .map(|(_, source)| source)?;
    // The end address and loop-carried next value may spill after this pass.
    // Requiring the same pointer type and integer register class prevents a
    // future four-byte i32 spill/reload from truncating the RV64 cursor.
    if pointer_int_type(function, next) != Some(cursor_ty) {
        return None;
    }
    let next_summary = summaries.get(&next.raw())?;
    let [update] = next_summary.defs.as_slice() else {
        return None;
    };
    let step = parse_positive_cursor_update(inst_at(function, *update)?, next, cursor)?;
    if update.block != loop_block
        || update.index >= latch.index
        || latch.index >= bottom_branch_index
        || next_summary.uses.as_slice() != [*latch]
        || summary.uses.iter().any(|use_location| {
            use_location.block == loop_block && use_location.index > update.index
        })
    {
        return None;
    }
    let init_defs = summary
        .defs
        .iter()
        .copied()
        .filter(|location| *location != *latch)
        .collect::<Vec<_>>();
    let [init] = init_defs.as_slice() else {
        return None;
    };
    if reaching_defs_before(function, predecessors, cursor, preheader_guard)
        != BTreeSet::from([*init])
    {
        return None;
    }
    Some(CursorRecurrence { cursor, step })
}

fn rewrite_candidate(function: &mut MachineFunction, candidate: LoopCursorCandidate) -> bool {
    let dead_zero_source = inst_at(function, candidate.iv_init)
        .and_then(parse_copy_destination_source)
        .filter(|(destination, _)| *destination == candidate.iv)
        .map(|(_, source)| source);
    let Some(cursor_ty) = function
        .vregs
        .get(candidate.cursor.cursor)
        .and_then(|decl| decl.ty)
    else {
        return false;
    };
    let shift = candidate.cursor.step.trailing_zeros() as i64;
    let scaled_bound = (candidate.cursor.step != 1).then(|| {
        // The scaled displacement is an RV64 pointer-arithmetic value, not an
        // i32 scalar.  Keeping the pointer width is required if GreedyRA spills
        // it: an i32 declaration would select a four-byte slot and `lw`, which
        // truncates valid byte offsets above 2^31-1.
        function.add_vreg(
            RegClass::Int,
            Some(cursor_ty),
            Some("loop.end.byte_offset".to_string()),
        )
    });
    let end = function.add_vreg(
        RegClass::Int,
        Some(cursor_ty),
        Some("loop.end.cursor".to_string()),
    );

    let Some(preheader) = function.blocks.get_mut(candidate.preheader) else {
        return false;
    };
    let Some(guard) = preheader.insts.get_mut(candidate.preheader_guard.index) else {
        return false;
    };
    let Some(lhs) = guard.operands.first_mut() else {
        return false;
    };
    *lhs = MachineOperand::reg(MachineReg::phys(ZERO));

    let Some(loop_data) = function.blocks.get_mut(candidate.loop_block) else {
        return false;
    };
    let Some(branch) = loop_data.insts.get_mut(candidate.bottom_branch.index) else {
        return false;
    };
    *branch = MachineInst::new(
        MachineOpcode::Rv(RvOpcode::Bne),
        vec![
            MachineOperand::reg(MachineReg::virt(candidate.cursor.cursor)),
            MachineOperand::reg(MachineReg::virt(end)),
            MachineOperand::block(candidate.loop_block),
        ],
    );
    let mut removed = [candidate.iv_update.index, candidate.iv_latch.index];
    removed.sort_unstable_by(|lhs, rhs| rhs.cmp(lhs));
    if removed.iter().any(|index| *index >= loop_data.insts.len()) {
        return false;
    }
    for index in removed {
        loop_data.insts.remove(index);
    }

    let Some(init_block) = function.blocks.get_mut(candidate.iv_init.block) else {
        return false;
    };
    if candidate.iv_init.index >= init_block.insts.len() {
        return false;
    }
    init_block.insts.remove(candidate.iv_init.index);
    if let Some(source) = dead_zero_source {
        remove_dead_zero_chain(function, source);
    }

    let Some(preheader) = function.blocks.get_mut(candidate.preheader) else {
        return false;
    };
    let Some(insert_index) = preheader.insts.iter().position(MachineInst::is_branch) else {
        return false;
    };
    let mut end_setup = Vec::with_capacity(2);
    let offset = if let Some(scaled_bound) = scaled_bound {
        end_setup.push(MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Slli),
            vec![
                MachineOperand::reg(MachineReg::virt(scaled_bound)),
                MachineOperand::reg(MachineReg::virt(candidate.bound)),
                MachineOperand::imm(shift),
            ],
        ));
        scaled_bound
    } else {
        candidate.bound
    };
    end_setup.push(MachineInst::new(
        MachineOpcode::Rv(RvOpcode::Add),
        vec![
            MachineOperand::reg(MachineReg::virt(end)),
            MachineOperand::reg(MachineReg::virt(candidate.cursor.cursor)),
            MachineOperand::reg(MachineReg::virt(offset)),
        ],
    ));
    // PERF: Two loop-invariant producers are paid once on the guarded entry
    // path and replace one scalar `addiw` on every steady-state iteration.
    preheader
        .insts
        .splice(insert_index..insert_index, end_setup);
    true
}

fn rewrite_split_candidate(
    function: &mut MachineFunction,
    candidate: SplitLoopCursorCandidate,
) -> bool {
    let dead_zero_source = inst_at(function, candidate.iv_init)
        .and_then(parse_copy_destination_source)
        .map(|(_, source)| source);
    let Some(cursor_ty) = function
        .vregs
        .get(candidate.cursor.cursor)
        .and_then(|decl| decl.ty)
    else {
        return false;
    };
    let Some(displacement) = candidate.trip_count.checked_mul(candidate.cursor.step) else {
        return false;
    };
    let byte_offset = (displacement > 2047).then(|| {
        // The displacement participates in RV64 pointer arithmetic. Preserve
        // an eight-byte spill width instead of declaring it as an i32 value,
        // which would truncate legal offsets above i32::MAX after a spill.
        function.add_vreg(
            RegClass::Int,
            Some(cursor_ty),
            Some("loop.split.end.byte_offset".to_string()),
        )
    });
    let end = function.add_vreg(
        RegClass::Int,
        Some(cursor_ty),
        Some("loop.split.end.cursor".to_string()),
    );

    let Some(body) = function.blocks.get_mut(candidate.body) else {
        return false;
    };
    let Some(branch) = body.insts.get_mut(candidate.bottom_branch.index) else {
        return false;
    };
    // The IV proof establishes that its first signed `>= bound` result is
    // exactly equality. The cursor proof establishes the same iteration count,
    // so comparing the already-computed next cursor preserves both exits and
    // leaves the current cursor's exit value unchanged when the latch is
    // bypassed.
    *branch = MachineInst::new(
        MachineOpcode::Rv(RvOpcode::Beq),
        vec![
            MachineOperand::reg(MachineReg::virt(candidate.cursor.next)),
            MachineOperand::reg(MachineReg::virt(end)),
            MachineOperand::block(candidate.exit),
        ],
    );

    if !remove_instruction_locations(
        function,
        &[
            candidate.iv_update,
            candidate.iv_latch,
            candidate.iv_init,
            candidate.bound_definition,
        ],
    ) {
        return false;
    }
    if let Some(source) = dead_zero_source {
        remove_dead_zero_chain(function, source);
    }

    let Some(preheader) = function.blocks.get_mut(candidate.preheader) else {
        return false;
    };
    let Some(insert_index) = preheader.insts.iter().position(MachineInst::is_branch) else {
        return false;
    };
    let mut end_setup = Vec::with_capacity(2);
    if let Some(byte_offset) = byte_offset {
        end_setup.push(MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
            vec![
                MachineOperand::reg(MachineReg::virt(byte_offset)),
                MachineOperand::imm(displacement),
            ],
        ));
        end_setup.push(MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Add),
            vec![
                MachineOperand::reg(MachineReg::virt(end)),
                MachineOperand::reg(MachineReg::virt(candidate.cursor.cursor)),
                MachineOperand::reg(MachineReg::virt(byte_offset)),
            ],
        ));
    } else {
        end_setup.push(MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Addi),
            vec![
                MachineOperand::reg(MachineReg::virt(end)),
                MachineOperand::reg(MachineReg::virt(candidate.cursor.cursor)),
                MachineOperand::imm(displacement),
            ],
        ));
    }
    // PERF: Constant end construction executes once per proven multi-trip
    // entry and replaces the scalar IV update in every body execution. Keeping
    // the pointer copy on the split latch lets the existing safe loop-phi
    // coalescer remove that copy and thread the edge before final emission.
    preheader
        .insts
        .splice(insert_index..insert_index, end_setup);
    true
}

fn remove_instruction_locations(
    function: &mut MachineFunction,
    locations: &[InstLocation],
) -> bool {
    let mut by_block = BTreeMap::<MachineBlockId, Vec<usize>>::new();
    for location in locations {
        let indices = by_block.entry(location.block).or_default();
        if indices.contains(&location.index) {
            return false;
        }
        indices.push(location.index);
    }
    if by_block.iter().any(|(block, indices)| {
        function
            .blocks
            .get(*block)
            .is_none_or(|data| indices.iter().any(|index| *index >= data.insts.len()))
    }) {
        return false;
    }
    for (block, mut indices) in by_block {
        indices.sort_unstable_by(|lhs, rhs| rhs.cmp(lhs));
        let Some(data) = function.blocks.get_mut(block) else {
            return false;
        };
        for index in indices {
            data.insts.remove(index);
        }
    }
    true
}

fn remove_dead_zero_chain(function: &mut MachineFunction, mut value: MachineVRegId) {
    for _ in 0..ZERO_COPY_DEPTH {
        let summaries = summarize_vregs(function);
        let Some(summary) = summaries.get(&value.raw()) else {
            break;
        };
        let [definition] = summary.defs.as_slice() else {
            break;
        };
        if !summary.uses.is_empty() {
            break;
        }
        let Some(inst) = inst_at(function, *definition) else {
            break;
        };
        let next = if inst.opcode == MachineOpcode::Pseudo(PseudoOpcode::LoadImm)
            && inst.implicit_uses.is_empty()
            && inst.implicit_defs.is_empty()
            && inst.operands.as_slice()
                == [
                    MachineOperand::reg(MachineReg::virt(value)),
                    MachineOperand::imm(0),
                ] {
            None
        } else {
            let Some((destination, source)) = parse_copy_destination_source(inst) else {
                break;
            };
            if destination != value {
                break;
            }
            Some(source)
        };
        let Some(block) = function.blocks.get_mut(definition.block) else {
            break;
        };
        if definition.index >= block.insts.len() {
            break;
        }
        // PERF: Removing the now-unused zero seed keeps end-pointer setup from
        // adding a dead `li 0` on every outer-loop entry.
        block.insts.remove(definition.index);
        let Some(source) = next else {
            break;
        };
        value = source;
    }
}

fn tail_indices(block: &MachineBlock) -> Option<[usize; 2]> {
    (block.insts.len() >= 2).then(|| [block.insts.len() - 2, block.insts.len() - 1])
}

fn parse_signed_less_branch(
    inst: &MachineInst,
) -> Option<(MachineVRegId, MachineVRegId, MachineBlockId)> {
    parse_two_vreg_branch(inst, RvOpcode::Blt)
}

fn parse_signed_greater_equal_branch(
    inst: &MachineInst,
) -> Option<(MachineVRegId, MachineVRegId, MachineBlockId)> {
    parse_two_vreg_branch(inst, RvOpcode::Bge)
}

fn parse_two_vreg_branch(
    inst: &MachineInst,
    opcode: RvOpcode,
) -> Option<(MachineVRegId, MachineVRegId, MachineBlockId)> {
    if inst.opcode != MachineOpcode::Rv(opcode)
        || !inst.implicit_uses.is_empty()
        || !inst.implicit_defs.is_empty()
    {
        return None;
    }
    let [
        MachineOperand::Reg(MachineReg::Virt(lhs)),
        MachineOperand::Reg(MachineReg::Virt(rhs)),
        MachineOperand::Block(target),
    ] = inst.operands.as_slice()
    else {
        return None;
    };
    Some((*lhs, *rhs, *target))
}

fn parse_zero_jump(inst: &MachineInst) -> Option<MachineBlockId> {
    if inst.opcode != MachineOpcode::Rv(RvOpcode::Jal)
        || !inst.implicit_uses.is_empty()
        || !inst.implicit_defs.is_empty()
    {
        return None;
    }
    let [
        MachineOperand::Reg(MachineReg::Phys(reg)),
        MachineOperand::Block(target),
    ] = inst.operands.as_slice()
    else {
        return None;
    };
    (*reg == ZERO).then_some(*target)
}

fn parse_copy_destination_source(inst: &MachineInst) -> Option<(MachineVRegId, MachineVRegId)> {
    if inst.opcode != MachineOpcode::Pseudo(PseudoOpcode::Copy)
        || !inst.implicit_uses.is_empty()
        || !inst.implicit_defs.is_empty()
    {
        return None;
    }
    let [
        MachineOperand::Reg(MachineReg::Virt(destination)),
        MachineOperand::Reg(MachineReg::Virt(source)),
    ] = inst.operands.as_slice()
    else {
        return None;
    };
    Some((*destination, *source))
}

fn is_unit_i32_update(inst: &MachineInst, destination: MachineVRegId, iv: MachineVRegId) -> bool {
    inst.opcode == MachineOpcode::Rv(RvOpcode::Addiw)
        && inst.implicit_uses.is_empty()
        && inst.implicit_defs.is_empty()
        && inst.operands.as_slice()
            == [
                MachineOperand::reg(MachineReg::virt(destination)),
                MachineOperand::reg(MachineReg::virt(iv)),
                MachineOperand::imm(1),
            ]
}

fn parse_unit_i32_update_source(
    inst: &MachineInst,
    destination: MachineVRegId,
) -> Option<MachineVRegId> {
    if inst.opcode != MachineOpcode::Rv(RvOpcode::Addiw)
        || !inst.implicit_uses.is_empty()
        || !inst.implicit_defs.is_empty()
    {
        return None;
    }
    let [
        MachineOperand::Reg(MachineReg::Virt(actual_destination)),
        MachineOperand::Reg(MachineReg::Virt(source)),
        MachineOperand::Imm(1),
    ] = inst.operands.as_slice()
    else {
        return None;
    };
    (*actual_destination == destination).then_some(*source)
}

fn parse_positive_cursor_update(
    inst: &MachineInst,
    destination: MachineVRegId,
    cursor: MachineVRegId,
) -> Option<i64> {
    if inst.opcode != MachineOpcode::Rv(RvOpcode::Addi)
        || !inst.implicit_uses.is_empty()
        || !inst.implicit_defs.is_empty()
    {
        return None;
    }
    let [
        MachineOperand::Reg(MachineReg::Virt(actual_destination)),
        MachineOperand::Reg(MachineReg::Virt(actual_cursor)),
        MachineOperand::Imm(step),
    ] = inst.operands.as_slice()
    else {
        return None;
    };
    (*actual_destination == destination
        && *actual_cursor == cursor
        && (1..=2047).contains(step)
        && (*step as u64).is_power_of_two())
    .then_some(*step)
}

fn definition_is_zero(
    function: &MachineFunction,
    predecessors: &BTreeMap<MachineBlockId, Vec<MachineBlockId>>,
    definition: InstLocation,
    destination: MachineVRegId,
    depth: usize,
    visiting: &mut BTreeSet<u32>,
) -> bool {
    if depth == 0 || !visiting.insert(destination.raw()) {
        return false;
    }
    let result = inst_at(function, definition).is_some_and(|inst| {
        if inst.opcode == MachineOpcode::Pseudo(PseudoOpcode::LoadImm)
            && inst.implicit_uses.is_empty()
            && inst.implicit_defs.is_empty()
            && inst.operands.as_slice()
                == [
                    MachineOperand::reg(MachineReg::virt(destination)),
                    MachineOperand::imm(0),
                ]
        {
            return true;
        }
        let Some((actual_destination, source)) = parse_copy_destination_source(inst) else {
            return false;
        };
        if actual_destination != destination {
            return false;
        }
        let definitions = reaching_defs_before(function, predecessors, source, definition);
        let source_definitions = definitions.iter().copied().collect::<Vec<_>>();
        let [source_definition] = source_definitions.as_slice() else {
            return false;
        };
        definition_is_zero(
            function,
            predecessors,
            *source_definition,
            source,
            depth - 1,
            visiting,
        )
    });
    visiting.remove(&destination.raw());
    result
}

fn reaching_defs_before(
    function: &MachineFunction,
    predecessors: &BTreeMap<MachineBlockId, Vec<MachineBlockId>>,
    vreg: MachineVRegId,
    location: InstLocation,
) -> BTreeSet<InstLocation> {
    let blocks = function.blocks.ids().collect::<Vec<_>>();
    let mut entry_defs = blocks
        .iter()
        .copied()
        .map(|block| (block, BTreeSet::new()))
        .collect::<BTreeMap<_, BTreeSet<_>>>();
    let mut exit_defs = entry_defs.clone();
    loop {
        let mut changed = false;
        for block in &blocks {
            let incoming = predecessors
                .get(block)
                .into_iter()
                .flatten()
                .filter_map(|predecessor| exit_defs.get(predecessor))
                .flat_map(|defs| defs.iter().copied())
                .collect::<BTreeSet<_>>();
            let outgoing = last_def_in_block(function, *block, vreg).map_or_else(
                || incoming.clone(),
                |definition| BTreeSet::from([definition]),
            );
            if entry_defs.get(block) != Some(&incoming) {
                entry_defs.insert(*block, incoming);
                changed = true;
            }
            if exit_defs.get(block) != Some(&outgoing) {
                exit_defs.insert(*block, outgoing);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let mut reaching = entry_defs.remove(&location.block).unwrap_or_default();
    if let Some(block) = function.blocks.get(location.block) {
        for (index, inst) in block.insts.iter().take(location.index).enumerate() {
            if inst_defines_vreg(inst, vreg) {
                reaching = BTreeSet::from([InstLocation {
                    block: location.block,
                    index,
                }]);
            }
        }
    }
    reaching
}

fn last_def_in_block(
    function: &MachineFunction,
    block: MachineBlockId,
    vreg: MachineVRegId,
) -> Option<InstLocation> {
    function.blocks.get(block).and_then(|data| {
        data.insts
            .iter()
            .enumerate()
            .rev()
            .find(|(_, inst)| inst_defines_vreg(inst, vreg))
            .map(|(index, _)| InstLocation { block, index })
    })
}

fn inst_defines_vreg(inst: &MachineInst, vreg: MachineVRegId) -> bool {
    collect_inst_accesses(inst)
        .iter()
        .any(|access| *access == MachineRegAccess::Def(vreg))
}

fn summarize_vregs(function: &MachineFunction) -> BTreeMap<u32, VRegSummary> {
    let mut summaries = BTreeMap::<u32, VRegSummary>::new();
    for (block, data) in function.blocks.iter() {
        for (index, inst) in data.insts.iter().enumerate() {
            let location = InstLocation { block, index };
            for access in collect_inst_accesses(inst) {
                match access {
                    MachineRegAccess::Use(vreg) => {
                        summaries.entry(vreg.raw()).or_default().uses.push(location);
                    }
                    MachineRegAccess::Def(vreg) => {
                        summaries.entry(vreg.raw()).or_default().defs.push(location);
                    }
                    MachineRegAccess::FixedUse(_) | MachineRegAccess::FixedDef(_) => {}
                }
            }
        }
    }
    summaries
}

fn machine_block_predecessors(
    function: &MachineFunction,
) -> BTreeMap<MachineBlockId, Vec<MachineBlockId>> {
    let mut predecessors = function
        .blocks
        .iter()
        .map(|(block, _)| (block, Vec::new()))
        .collect::<BTreeMap<_, _>>();
    for (block, data) in function.blocks.iter() {
        for successor in explicit_block_successors(data) {
            let entries = predecessors.entry(successor).or_default();
            if !entries.contains(&block) {
                entries.push(block);
            }
        }
    }
    predecessors
}

fn explicit_block_successors(block: &MachineBlock) -> Vec<MachineBlockId> {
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

fn inst_at(function: &MachineFunction, location: InstLocation) -> Option<&MachineInst> {
    function
        .blocks
        .get(location.block)
        .and_then(|block| block.insts.get(location.index))
}

fn vreg_type(function: &MachineFunction, vreg: MachineVRegId) -> Option<MirType> {
    function
        .vregs
        .get(vreg)
        .and_then(|declaration| declaration.ty)
}

fn pointer_int_type(function: &MachineFunction, vreg: MachineVRegId) -> Option<MirType> {
    let declaration = function.vregs.get(vreg)?;
    let ty = declaration.ty?;
    (declaration.class == RegClass::Int && matches!(ty, MirType::Pointer { .. })).then_some(ty)
}

fn peak_register_pressure(
    function: &MachineFunction,
    selected_blocks: &[MachineBlockId],
) -> RegisterPressure {
    let liveness = analyze_machine_liveness(function);
    let classes = function
        .vregs
        .iter()
        .map(|(vreg, declaration)| (vreg.raw(), declaration.class))
        .collect::<BTreeMap<_, _>>();
    let mut peak = RegisterPressure::default();
    for (block, data) in function.blocks.iter() {
        if !selected_blocks.contains(&block) {
            continue;
        }
        let mut live = liveness
            .block_liveness
            .get(&block.raw())
            .map(|facts| facts.live_out.clone())
            .unwrap_or_default();
        raise_pressure(&mut peak, &live, &classes);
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
            raise_pressure(&mut peak, &live, &classes);
        }
    }
    peak
}

fn raise_pressure(
    peak: &mut RegisterPressure,
    live: &BTreeSet<u32>,
    classes: &BTreeMap<u32, RegClass>,
) {
    let mut current = RegisterPressure::default();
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

fn record_reject(stats: &mut MachineLoopCursorStats, reject: Reject) {
    match reject {
        Reject::Cfg => stats.rejected_cfg += 1,
        Reject::Call => stats.rejected_call += 1,
        Reject::Control => stats.rejected_control += 1,
        Reject::Init => stats.rejected_init += 1,
        Reject::Cursor => stats.rejected_cursor += 1,
        Reject::AddressSafety => stats.rejected_address_safety += 1,
    }
}
