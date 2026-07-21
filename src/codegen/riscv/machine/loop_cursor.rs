use std::collections::{BTreeMap, BTreeSet};

use crate::mir::MirType;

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
/// This pass intentionally accepts only the post-rotation shape produced by
/// `rotate_machine_loop_branches`: one guarded, single-block self-loop with a
/// unique non-self predecessor. The scalar IV must start at zero, advance by
/// one with `addiw`, and have no uses except the guard, update, and signed
/// backedge compare. Synchronized pointer cursors with the same byte stride are
/// preferred to preserve the established witness choice; when no such group
/// exists, one strictly proven pointer cursor is sufficient. Every selected
/// cursor advances by a positive power-of-two I12 byte stride on each iteration.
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
