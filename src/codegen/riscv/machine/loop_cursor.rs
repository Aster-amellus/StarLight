use std::collections::{BTreeMap, BTreeSet};

use crate::mir::MirType;

use super::liveness::{
    MachineInstLocation as InstLocation, MachineVRegSummary as VRegSummary, collect_inst_accesses,
    machine_inst_at as inst_at, peak_register_pressure, summarize_machine_vregs as summarize_vregs,
};
use super::loop_info::{MachineLoopInfo, MachineNaturalLoop};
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

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MachineLoopCursorStats {
    pub loops_seen: usize,
    pub candidates_seen: usize,
    pub control_ivs_eliminated: usize,
    pub entry_guards_eliminated: usize,
    pub entry_guard_rollbacks: usize,
    pub rejected_cfg: usize,
    pub rejected_call: usize,
    pub rejected_control: usize,
    pub rejected_init: usize,
    pub rejected_cursor: usize,
    pub rejected_address_safety: usize,
    pub rejected_pressure: usize,
}

fn exactly_one<T>(mut values: impl Iterator<Item = T>) -> Option<T> {
    let value = values.next()?;
    values.next().is_none().then_some(value)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CursorRecurrence {
    cursor: MachineVRegId,
    next: MachineVRegId,
    step: i64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ControlRecurrence {
    current: MachineVRegId,
    init: InstLocation,
    update: InstLocation,
    latch: InstLocation,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct CountedMachineLoop {
    pub(super) header: MachineBlockId,
    pub(super) loop_block: MachineBlockId,
    pub(super) latch_block: MachineBlockId,
    pub(super) preheader: MachineBlockId,
    pub(super) exit: MachineBlockId,
    pub(super) preheader_guard: InstLocation,
    pub(super) bottom_branch: InstLocation,
    pub(super) iv_init: InstLocation,
    pub(super) iv_update: InstLocation,
    pub(super) iv_latch: InstLocation,
    pub(super) iv: MachineVRegId,
    pub(super) bound: MachineVRegId,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LoopCursorCandidate {
    counted: CountedMachineLoop,
    cursor: CursorRecurrence,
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

/// Replace a dead scalar loop-control IV with an already existing pointer
/// cursor and a precomputed one-past end pointer.
///
/// The accepted post-rotation shape is one guarded, single-block self-loop with
/// a unique non-self predecessor. The scalar IV starts at zero, advances by one
/// with `addiw`, and has no observable use outside loop control. Pointer cursors
/// with the same byte stride are preferred to preserve the established witness
/// choice; when no such group exists, one strictly proven pointer cursor is
/// sufficient. Every selected cursor advances by a positive power-of-two I12
/// byte stride on each iteration.
pub fn eliminate_machine_loop_control_iv(function: &mut MachineFunction) -> MachineLoopCursorStats {
    eliminate_machine_loop_control_iv_impl(function, true)
}

pub(crate) fn eliminate_machine_loop_control_iv_preserving_entry_guards(
    function: &mut MachineFunction,
) -> MachineLoopCursorStats {
    eliminate_machine_loop_control_iv_impl(function, false)
}

fn eliminate_machine_loop_control_iv_impl(
    function: &mut MachineFunction,
    eliminate_implied_entry_guards: bool,
) -> MachineLoopCursorStats {
    let mut stats = MachineLoopCursorStats::default();
    let Some(loop_info) = MachineLoopInfo::new(function) else {
        stats.rejected_cfg = 1;
        return stats;
    };

    let loop_blocks = loop_info
        .cfg()
        .reachable_blocks()
        .filter(|block| loop_info.cfg().successors(*block).contains(block))
        .collect::<Vec<_>>();

    for loop_block in loop_blocks {
        stats.loops_seen += 1;
        let predecessors = function.explicit_predecessors();
        let summaries = summarize_vregs(function);
        let candidate = match find_candidate(function, &predecessors, &summaries, loop_block) {
            Ok(candidate) => candidate,
            Err(reject) => {
                record_reject(&mut stats, reject);
                continue;
            }
        };
        stats.candidates_seen += 1;
        let entry_guard_redundant = eliminate_implied_entry_guards
            && same_positive_outer_domain(
                function,
                &loop_info,
                &predecessors,
                &summaries,
                candidate,
            );

        let pressure_blocks = [candidate.counted.preheader, candidate.counted.loop_block];
        if !rewrite_under_pressure_limit(
            function,
            &pressure_blocks,
            |function| rewrite_candidate(function, candidate, entry_guard_redundant),
            &mut stats,
        ) {
            continue;
        }

        // PERF: The accepted steady-state loop replaces `addiw iv, iv, 1;
        // blt iv, bound` with `bne cursor, end`. For the matrix pointwise loop
        // this removes one of nine dynamically executed body instructions
        // (11.1%) while the two end-address producers execute once per entry.
        stats.control_ivs_eliminated += 1;
        stats.entry_guards_eliminated += usize::from(entry_guard_redundant);
    }

    stats
}

fn same_positive_outer_domain(
    function: &MachineFunction,
    loop_info: &MachineLoopInfo,
    predecessors: &BTreeMap<MachineBlockId, Vec<MachineBlockId>>,
    summaries: &BTreeMap<u32, VRegSummary>,
    candidate: LoopCursorCandidate,
) -> bool {
    loop_info.loops().iter().any(|outer| {
        outer.header != candidate.counted.loop_block
            && outer.blocks.contains(&candidate.counted.preheader)
            && outer.blocks.contains(&candidate.counted.loop_block)
            && entered_zero_based_domain_proves_positive_bound(
                function,
                loop_info,
                predecessors,
                summaries,
                outer,
                candidate.counted.preheader,
                candidate.counted.bound,
            )
    })
}

fn entered_zero_based_domain_proves_positive_bound(
    function: &MachineFunction,
    loop_info: &MachineLoopInfo,
    predecessors: &BTreeMap<MachineBlockId, Vec<MachineBlockId>>,
    summaries: &BTreeMap<u32, VRegSummary>,
    outer: &MachineNaturalLoop,
    inner_preheader: MachineBlockId,
    bound: MachineVRegId,
) -> bool {
    let Some(header) = function.blocks.get(outer.header) else {
        return false;
    };
    let Some([condition_index, jump_index]) = tail_indices(header) else {
        return false;
    };
    let Some(jump_target) = parse_zero_jump(&header.insts[jump_index]) else {
        return false;
    };
    let condition = InstLocation {
        block: outer.header,
        index: condition_index,
    };
    let entered = parse_signed_greater_equal_branch(&header.insts[condition_index])
        .and_then(|(iv, actual_bound, exit)| {
            (actual_bound == bound
                && !outer.blocks.contains(&exit)
                && outer.blocks.contains(&jump_target))
            .then_some((iv, jump_target, exit))
        })
        .or_else(|| {
            parse_signed_less_branch(&header.insts[condition_index]).and_then(
                |(iv, actual_bound, body)| {
                    (actual_bound == bound
                        && outer.blocks.contains(&body)
                        && !outer.blocks.contains(&jump_target))
                    .then_some((iv, body, jump_target))
                },
            )
        });
    let Some((iv, body, exit)) = entered else {
        return false;
    };
    if header.insts.iter().filter(|inst| inst.is_branch()).count() != 2
        || !header.has_explicit_successors(&[body, exit])
        || !loop_info.cfg().dominates(body, inner_preheader)
        || summaries.get(&bound.raw()).is_some_and(|summary| {
            summary
                .defs
                .iter()
                .any(|definition| outer.blocks.contains(&definition.block))
        })
    {
        return false;
    }

    zero_based_unit_counter_is_exact(
        function,
        loop_info,
        predecessors,
        summaries,
        outer,
        condition,
        iv,
    )
}

fn zero_based_unit_counter_is_exact(
    function: &MachineFunction,
    loop_info: &MachineLoopInfo,
    predecessors: &BTreeMap<MachineBlockId, Vec<MachineBlockId>>,
    summaries: &BTreeMap<u32, VRegSummary>,
    outer: &MachineNaturalLoop,
    condition: InstLocation,
    iv: MachineVRegId,
) -> bool {
    let [latch] = outer.latches.as_slice() else {
        return false;
    };
    let Some(summary) = summaries.get(&iv.raw()) else {
        return false;
    };
    let inside = summary
        .defs
        .iter()
        .copied()
        .filter(|definition| outer.blocks.contains(&definition.block))
        .collect::<Vec<_>>();
    let outside = summary
        .defs
        .iter()
        .copied()
        .filter(|definition| !outer.blocks.contains(&definition.block))
        .collect::<Vec<_>>();
    let ([latch_definition], [initial_definition]) = (inside.as_slice(), outside.as_slice()) else {
        return false;
    };
    let Some((destination, next)) =
        inst_at(function, *latch_definition).and_then(parse_copy_destination_source)
    else {
        return false;
    };
    let Some(next_summary) = summaries.get(&next.raw()) else {
        return false;
    };
    let [update] = next_summary.defs.as_slice() else {
        return false;
    };
    let Some(update_inst) = inst_at(function, *update) else {
        return false;
    };
    let update_precedes_latch =
        update.block != latch_definition.block || update.index < latch_definition.index;
    let reaching = reaching_defs_before(function, predecessors, iv, condition);

    // The outer test admits an iteration only when iv < bound. Starting at
    // zero and advancing by one cannot wrap: for a positive i32 bound the last
    // update produces at most INT_MAX, while a non-positive bound admits no
    // first iteration. Therefore every dominated entered edge proves
    // `bound > 0`, making an inner `0 >= bound` guard redundant.
    vreg_type(function, iv) == Some(MirType::I32)
        && vreg_type(function, next) == Some(MirType::I32)
        && destination == iv
        && latch_definition.block == *latch
        && outer.preheader.is_some()
        && loop_info
            .cfg()
            .dominates(initial_definition.block, outer.header)
        && loop_info.cfg().dominates(update.block, *latch)
        && update_precedes_latch
        && parse_unit_i32_update_source(update_inst, next) == Some(iv)
        && next_summary.uses.as_slice() == [*latch_definition]
        && reaching == BTreeSet::from([*initial_definition, *latch_definition])
        && definition_is_zero(
            function,
            predecessors,
            *initial_definition,
            iv,
            ZERO_COPY_DEPTH,
            &mut BTreeSet::new(),
        )
}

fn rewrite_under_pressure_limit(
    function: &mut MachineFunction,
    pressure_blocks: &[MachineBlockId],
    rewrite: impl FnOnce(&mut MachineFunction) -> bool,
    stats: &mut MachineLoopCursorStats,
) -> bool {
    let baseline = function.clone();
    if !rewrite(function) {
        *function = baseline;
        stats.rejected_cfg += 1;
        return false;
    }

    let baseline_pressure = peak_register_pressure(&baseline, pressure_blocks);
    let candidate_pressure = peak_register_pressure(function, pressure_blocks);
    let pressure_limit = INT_ALLOCATABLE_GREEDY
        .len()
        .saturating_sub(INT_PRESSURE_RESERVE);
    if candidate_pressure.int > pressure_limit || candidate_pressure.float > baseline_pressure.float
    {
        *function = baseline;
        stats.rejected_pressure += 1;
        return false;
    }
    true
}

fn find_candidate(
    function: &MachineFunction,
    predecessors: &BTreeMap<MachineBlockId, Vec<MachineBlockId>>,
    summaries: &BTreeMap<u32, VRegSummary>,
    loop_block: MachineBlockId,
) -> Result<LoopCursorCandidate, Reject> {
    let counted = find_counted_machine_loop(function, predecessors, summaries, loop_block)?;

    let mut cursors_by_step = BTreeMap::<i64, Vec<CursorRecurrence>>::new();
    for (cursor, _) in function.vregs.iter() {
        if pointer_int_type(function, cursor).is_none() {
            continue;
        }
        let Some(recurrence) = find_cursor_recurrence(
            function,
            predecessors,
            summaries,
            counted.header,
            counted.loop_block,
            counted.preheader_guard,
            counted.bottom_branch,
            cursor,
        ) else {
            continue;
        };
        cursors_by_step
            .entry(recurrence.step)
            .or_default()
            .push(recurrence);
    }
    let cursor =
        select_cursor_recurrence(&cursors_by_step, |cursor| cursor.cursor).ok_or(Reject::Cursor)?;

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
    if max_displacement == u64::MAX {
        return Err(Reject::AddressSafety);
    }

    Ok(LoopCursorCandidate { counted, cursor })
}

pub(super) fn analyze_counted_machine_loop_region(
    function: &MachineFunction,
    natural: &MachineNaturalLoop,
    allowed_extra_iv_uses: &[InstLocation],
) -> Option<CountedMachineLoop> {
    let predecessors = function.explicit_predecessors();
    let summaries = summarize_vregs(function);
    find_counted_machine_loop_region(
        function,
        &predecessors,
        &summaries,
        natural,
        allowed_extra_iv_uses,
    )
    .ok()
}

fn find_counted_machine_loop(
    function: &MachineFunction,
    predecessors: &BTreeMap<MachineBlockId, Vec<MachineBlockId>>,
    summaries: &BTreeMap<u32, VRegSummary>,
    loop_block: MachineBlockId,
) -> Result<CountedMachineLoop, Reject> {
    let preheader = exactly_one(
        predecessors
            .get(&loop_block)
            .into_iter()
            .flatten()
            .copied()
            .filter(|predecessor| *predecessor != loop_block),
    )
    .ok_or(Reject::Cfg)?;
    let natural = MachineNaturalLoop {
        header: loop_block,
        latches: vec![loop_block],
        blocks: BTreeSet::from([loop_block]),
        preheader: Some(preheader),
        nesting_depth: 1,
    };
    find_counted_machine_loop_region(function, predecessors, summaries, &natural, &[])
}

fn find_counted_machine_loop_region(
    function: &MachineFunction,
    predecessors: &BTreeMap<MachineBlockId, Vec<MachineBlockId>>,
    summaries: &BTreeMap<u32, VRegSummary>,
    natural: &MachineNaturalLoop,
    allowed_extra_iv_uses: &[InstLocation],
) -> Result<CountedMachineLoop, Reject> {
    let [latch_block] = natural.latches.as_slice() else {
        return Err(Reject::Cfg);
    };
    let preheader = natural.preheader.ok_or(Reject::Cfg)?;
    if !natural.blocks.contains(&natural.header) || !natural.blocks.contains(latch_block) {
        return Err(Reject::Cfg);
    }
    let actual_preheader = exactly_one(
        predecessors
            .get(&natural.header)
            .into_iter()
            .flatten()
            .copied()
            .filter(|predecessor| !natural.blocks.contains(predecessor)),
    )
    .ok_or(Reject::Cfg)?;
    if actual_preheader != preheader {
        return Err(Reject::Cfg);
    }
    if natural
        .blocks
        .iter()
        .any(|block| function.blocks.get(*block).is_none())
    {
        return Err(Reject::Cfg);
    }
    function.blocks.get(natural.header).ok_or(Reject::Cfg)?;
    let latch_data = function.blocks.get(*latch_block).ok_or(Reject::Cfg)?;
    let preheader_data = function.blocks.get(preheader).ok_or(Reject::Cfg)?;
    if preheader_data.insts.iter().any(MachineInst::is_call)
        || natural.blocks.iter().any(|block| {
            function
                .blocks
                .get(*block)
                .is_none_or(|data| data.insts.iter().any(MachineInst::is_call))
        })
    {
        return Err(Reject::Call);
    }
    let [guard_index, preheader_jump_index] = tail_indices(preheader_data).ok_or(Reject::Cfg)?;
    let (guard_iv, guard_bound, guard_exit) =
        parse_signed_greater_equal_branch(&preheader_data.insts[guard_index])
            .ok_or(Reject::Control)?;
    let [bottom_branch_index, exit_jump_index] = tail_indices(latch_data).ok_or(Reject::Cfg)?;
    let (iv, bound, branch_target) =
        parse_signed_less_branch(&latch_data.insts[bottom_branch_index]).ok_or(Reject::Control)?;
    if branch_target != natural.header {
        return Err(Reject::Control);
    }
    let exit = parse_zero_jump(&latch_data.insts[exit_jump_index]).ok_or(Reject::Cfg)?;
    if natural.blocks.contains(&exit)
        || natural.blocks.iter().any(|block| {
            function.blocks.get(*block).is_some_and(|data| {
                data.explicit_successors()
                    .into_iter()
                    .any(|successor| !natural.blocks.contains(&successor) && successor != exit)
            })
        })
    {
        return Err(Reject::Cfg);
    }
    if guard_iv != iv
        || guard_bound != bound
        || guard_exit != exit
        || parse_zero_jump(&preheader_data.insts[preheader_jump_index]) != Some(natural.header)
        || preheader_data
            .insts
            .iter()
            .filter(|inst| inst.is_branch())
            .count()
            != 2
        || latch_data
            .insts
            .iter()
            .filter(|inst| inst.is_branch())
            .count()
            != 2
        || !preheader_data.has_explicit_successors(&[natural.header, exit])
        || !latch_data.has_explicit_successors(&[natural.header, exit])
    {
        return Err(Reject::Control);
    }
    let preheader_guard = InstLocation {
        block: preheader,
        index: guard_index,
    };
    let bottom_branch = InstLocation {
        block: *latch_block,
        index: bottom_branch_index,
    };

    if vreg_type(function, iv) != Some(MirType::I32)
        || vreg_type(function, bound) != Some(MirType::I32)
        || summaries.get(&bound.raw()).is_some_and(|summary| {
            summary
                .defs
                .iter()
                .any(|def| natural.blocks.contains(&def.block))
        })
        || allowed_extra_iv_uses
            .iter()
            .any(|location| inst_at(function, *location).is_none())
    {
        return Err(Reject::Control);
    }

    let update_blocks = natural.blocks.iter().copied().collect::<BTreeSet<_>>();
    let control = find_control_recurrence(
        function,
        predecessors,
        summaries,
        &update_blocks,
        *latch_block,
        preheader_guard,
        bottom_branch,
        iv,
        allowed_extra_iv_uses,
    )?;

    Ok(CountedMachineLoop {
        header: natural.header,
        loop_block: natural.header,
        latch_block: *latch_block,
        preheader,
        exit,
        preheader_guard,
        bottom_branch,
        iv_init: control.init,
        iv_update: control.update,
        iv_latch: control.latch,
        iv: control.current,
        bound,
    })
}

fn select_cursor_recurrence<T: Copy>(
    cursors_by_step: &BTreeMap<i64, Vec<T>>,
    cursor_id: impl Fn(&T) -> MachineVRegId,
) -> Option<T> {
    // Preserve the original pass's observable witness choice: any qualifying
    // synchronized group wins over every singleton, even when a singleton has
    // a lower vreg id. This keeps existing optimized assembly stable.
    let grouped = cursors_by_step
        .values()
        .filter(|cursors| cursors.len() >= 2)
        .flatten()
        .min_by_key(|cursor| cursor_id(cursor).raw())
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
        .min_by_key(|cursor| cursor_id(cursor).raw())
        .copied()
}

fn find_control_recurrence(
    function: &MachineFunction,
    predecessors: &BTreeMap<MachineBlockId, Vec<MachineBlockId>>,
    summaries: &BTreeMap<u32, VRegSummary>,
    update_blocks: &BTreeSet<MachineBlockId>,
    latch_block: MachineBlockId,
    preheader_anchor: InstLocation,
    bottom_branch: InstLocation,
    iv: MachineVRegId,
    allowed_extra_uses: &[InstLocation],
) -> Result<ControlRecurrence, Reject> {
    let iv_summary = summaries.get(&iv.raw()).ok_or(Reject::Init)?;
    let iv_latch = exactly_one(
        iv_summary
            .defs
            .iter()
            .copied()
            .filter(|location| location.block == latch_block),
    )
    .ok_or(Reject::Control)?;
    let next = parse_copy_destination_source(inst_at(function, iv_latch).ok_or(Reject::Cfg)?)
        .filter(|(destination, _)| *destination == iv)
        .map(|(_, source)| source)
        .ok_or(Reject::Control)?;
    let next_summary = summaries.get(&next.raw()).ok_or(Reject::Control)?;
    let [iv_update] = next_summary.defs.as_slice() else {
        return Err(Reject::Control);
    };
    let iv_update = *iv_update;
    if allowed_extra_uses
        .iter()
        .any(|location| inst_at(function, *location).is_none())
    {
        return Err(Reject::Control);
    }
    let mut expected_iv_uses = BTreeSet::from([iv_update, preheader_anchor, bottom_branch]);
    expected_iv_uses.extend(allowed_extra_uses.iter().copied());
    let expected_next_uses = BTreeSet::from([iv_latch]);
    let latch_defs = iv_summary
        .defs
        .iter()
        .copied()
        .filter(|location| location.block == latch_block)
        .collect::<Vec<_>>();
    if vreg_type(function, iv) != Some(MirType::I32)
        || vreg_type(function, next) != Some(MirType::I32)
        || !update_blocks.contains(&iv_update.block)
        || (iv_update.block == bottom_branch.block && iv_update.index >= bottom_branch.index)
        || (iv_update.block == iv_latch.block && iv_update.index >= iv_latch.index)
        || parse_unit_i32_update_source(inst_at(function, iv_update).ok_or(Reject::Cfg)?, next)
            != Some(iv)
        || parse_copy_destination_source(inst_at(function, iv_latch).ok_or(Reject::Cfg)?)
            != Some((iv, next))
        || latch_defs.as_slice() != [iv_latch]
        || iv_summary.uses.iter().copied().collect::<BTreeSet<_>>() != expected_iv_uses
        || next_summary.uses.iter().copied().collect::<BTreeSet<_>>() != expected_next_uses
    {
        return Err(Reject::Control);
    }
    let iv_init = exactly_one(
        iv_summary
            .defs
            .iter()
            .copied()
            .filter(|location| *location != iv_latch),
    )
    .ok_or(Reject::Init)?;
    if reaching_defs_before(function, predecessors, iv, preheader_anchor)
        != BTreeSet::from([iv_init])
        || !definition_is_zero(
            function,
            predecessors,
            iv_init,
            iv,
            ZERO_COPY_DEPTH,
            &mut BTreeSet::new(),
        )
    {
        return Err(Reject::Init);
    }
    Ok(ControlRecurrence {
        current: iv,
        init: iv_init,
        update: iv_update,
        latch: iv_latch,
    })
}

fn find_cursor_recurrence(
    function: &MachineFunction,
    predecessors: &BTreeMap<MachineBlockId, Vec<MachineBlockId>>,
    summaries: &BTreeMap<u32, VRegSummary>,
    update_block: MachineBlockId,
    latch_block: MachineBlockId,
    preheader_anchor: InstLocation,
    bottom_branch: InstLocation,
    cursor: MachineVRegId,
) -> Option<CursorRecurrence> {
    let cursor_ty = pointer_int_type(function, cursor)?;
    let summary = summaries.get(&cursor.raw())?;
    let latch_copy = exactly_one(
        summary
            .defs
            .iter()
            .copied()
            .filter(|location| location.block == latch_block),
    )?;
    let next = parse_copy_destination_source(inst_at(function, latch_copy)?)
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
    if update.block != update_block
        || (update.block == bottom_branch.block && update.index >= bottom_branch.index)
        || (latch_copy.block == bottom_branch.block && latch_copy.index >= bottom_branch.index)
        || (update.block == latch_copy.block && update.index >= latch_copy.index)
        || next_summary.uses.as_slice() != [latch_copy]
        || summary.uses.iter().any(|use_location| {
            use_location.block == update_block && use_location.index > update.index
        })
    {
        return None;
    }
    let init = exactly_one(
        summary
            .defs
            .iter()
            .copied()
            .filter(|location| *location != latch_copy),
    )?;
    if reaching_defs_before(function, predecessors, cursor, preheader_anchor)
        != BTreeSet::from([init])
    {
        return None;
    }
    Some(CursorRecurrence { cursor, next, step })
}

fn rewrite_candidate(
    function: &mut MachineFunction,
    candidate: LoopCursorCandidate,
    entry_guard_redundant: bool,
) -> bool {
    let dead_zero_source = inst_at(function, candidate.counted.iv_init)
        .and_then(parse_copy_destination_source)
        .filter(|(destination, _)| *destination == candidate.counted.iv)
        .map(|(_, source)| source);
    let Some((end, end_setup)) = build_end_pointer(
        function,
        candidate.cursor.cursor,
        candidate.counted.bound,
        candidate.cursor.step,
        "loop.end",
    ) else {
        return false;
    };

    if !entry_guard_redundant {
        let Some(preheader) = function.blocks.get_mut(candidate.counted.preheader) else {
            return false;
        };
        let Some(guard) = preheader
            .insts
            .get_mut(candidate.counted.preheader_guard.index)
        else {
            return false;
        };
        let Some(lhs) = guard.operands.first_mut() else {
            return false;
        };
        *lhs = MachineOperand::reg(MachineReg::phys(ZERO));
    }

    let Some(loop_data) = function.blocks.get_mut(candidate.counted.loop_block) else {
        return false;
    };
    let Some(branch) = loop_data
        .insts
        .get_mut(candidate.counted.bottom_branch.index)
    else {
        return false;
    };
    *branch = MachineInst::new(
        MachineOpcode::Rv(RvOpcode::Bne),
        vec![
            MachineOperand::reg(MachineReg::virt(candidate.cursor.cursor)),
            MachineOperand::reg(MachineReg::virt(end)),
            MachineOperand::block(candidate.counted.loop_block),
        ],
    );
    let mut dead_locations = vec![
        candidate.counted.iv_update,
        candidate.counted.iv_latch,
        candidate.counted.iv_init,
    ];
    if entry_guard_redundant {
        dead_locations.push(candidate.counted.preheader_guard);
    }
    if !remove_instruction_locations(function, &dead_locations) {
        return false;
    }
    if let Some(source) = dead_zero_source {
        remove_dead_zero_chain(function, source);
    }

    // PERF: Two loop-invariant producers are paid once on the entry path and
    // replace one scalar `addiw` on every steady-state iteration. When an
    // enclosing exact counted domain proves the common bound positive, the
    // now-constant zero-trip branch is removed as well.
    insert_before_first_branch(function, candidate.counted.preheader, end_setup)
}

fn build_end_pointer(
    function: &mut MachineFunction,
    cursor: MachineVRegId,
    bound: MachineVRegId,
    step: i64,
    name: &str,
) -> Option<(MachineVRegId, Vec<MachineInst>)> {
    let cursor_ty = function.vregs.get(cursor)?.ty?;
    let byte_offset = (step != 1).then(|| {
        function.add_vreg(
            RegClass::Int,
            Some(cursor_ty),
            Some(format!("{name}.byte_offset")),
        )
    });
    let end = function.add_vreg(
        RegClass::Int,
        Some(cursor_ty),
        Some(format!("{name}.cursor")),
    );
    let mut setup = Vec::with_capacity(2);
    let offset = if step == 1 {
        bound
    } else {
        // The displacement participates in RV64 pointer arithmetic. Preserve
        // pointer width so a spill cannot truncate it.
        let offset = byte_offset?;
        setup.push(MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Slli),
            vec![
                MachineOperand::reg(MachineReg::virt(offset)),
                MachineOperand::reg(MachineReg::virt(bound)),
                MachineOperand::imm(step.trailing_zeros() as i64),
            ],
        ));
        offset
    };
    setup.push(MachineInst::new(
        MachineOpcode::Rv(RvOpcode::Add),
        vec![
            MachineOperand::reg(MachineReg::virt(end)),
            MachineOperand::reg(MachineReg::virt(cursor)),
            MachineOperand::reg(MachineReg::virt(offset)),
        ],
    ));
    Some((end, setup))
}

fn insert_before_first_branch(
    function: &mut MachineFunction,
    block: MachineBlockId,
    instructions: Vec<MachineInst>,
) -> bool {
    let Some(block) = function.blocks.get_mut(block) else {
        return false;
    };
    let Some(index) = block.insts.iter().position(MachineInst::is_branch) else {
        return false;
    };
    block.insts.splice(index..index, instructions);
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
        let Some(source_definition) = exactly_one(definitions.iter().copied()) else {
            return false;
        };
        definition_is_zero(
            function,
            predecessors,
            source_definition,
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
