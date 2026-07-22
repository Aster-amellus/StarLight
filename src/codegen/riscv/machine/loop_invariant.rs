use std::collections::{BTreeMap, BTreeSet};

use super::liveness::{analyze_machine_liveness, collect_inst_accesses};
use super::target::INT_ALLOCATABLE_GREEDY;
use super::{
    MachineBlockId, MachineFunction, MachineInst, MachineOpcode, MachineOperand, MachineReg,
    MachineRegAccess, MachineVRegId, PseudoOpcode, RegClass, RvOpcode,
};

/// Keep two integer registers outside the locally estimated peak. This is a
/// profitability guard, not a legality proof: final spill/reload statistics
/// remain the integration gate because GreedyRA also sees interference and
/// copy affinities that a peak count cannot model.
const INT_PRESSURE_RESERVE: usize = 2;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MachineLoopInvariantStats {
    pub rejected_cfg: usize,
    pub loops_seen: usize,
    pub candidates_seen: usize,
    pub constants_hoisted: usize,
    pub invariant_scales_hoisted: usize,
    pub rejected_preheader: usize,
    pub rejected_call: usize,
    pub rejected_non_unique_def: usize,
    pub rejected_variant_input: usize,
    pub rejected_external_use: usize,
    pub rejected_use_order: usize,
    pub rejected_pressure: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct InstLocation {
    block: MachineBlockId,
    index: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LoopInvariantKind {
    LargeInteger,
    AddressScale { input: MachineVRegId },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LoopInvariantCandidate {
    destination: MachineVRegId,
    original_index: usize,
    kind: LoopInvariantKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MachineLoopRegion {
    body: MachineBlockId,
    split_latch: Option<MachineBlockId>,
}

impl MachineLoopRegion {
    fn blocks(self) -> Vec<MachineBlockId> {
        let mut blocks = vec![self.body];
        if let Some(latch) = self.split_latch {
            blocks.push(latch);
        }
        blocks
    }
}

#[derive(Debug, Default)]
struct VRegSummary {
    defs: Vec<InstLocation>,
    uses: Vec<InstLocation>,
}

#[derive(Debug, Clone, Copy, Default)]
struct RegisterPressure {
    int: usize,
    float: usize,
}

/// Hoist selected loop-invariant integer producers from canonical Machine loops
/// into their unique guard/preheader block.
///
/// Loop branch rotation makes important steady-state loops a single block with
/// a self edge. SSA destruction can instead leave one split-copy latch between
/// the body and its backedge; that exact two-block form is also admitted when
/// the latch has no other predecessor or successor. In either form, the only
/// predecessor outside the loop region is the preheader, and every accepted
/// use is in the body after the unique definition. Accepted producers have no
/// side effects and cannot trap, so executing one on a zero-trip path is safe.
pub fn hoist_machine_loop_constants(function: &mut MachineFunction) -> MachineLoopInvariantStats {
    let mut stats = MachineLoopInvariantStats::default();
    // Register allocation relies on `block_successors` transitively through
    // liveness. A mismatch in any block can hide a value that is live back at a
    // candidate preheader, so checking only the two blocks being rewritten is
    // not sufficient to protect the new cross-block live range.
    if function.blocks.iter().any(|(_, block)| {
        !same_successors(
            explicit_block_successors(block),
            function.block_successors(block),
        )
    }) {
        stats.rejected_cfg = 1;
        return stats;
    }

    let predecessors = machine_block_predecessors(function);
    let summaries = summarize_vregs(function);
    let vreg_classes = function
        .vregs
        .iter()
        .map(|(vreg, decl)| (vreg.raw(), decl.class))
        .collect::<BTreeMap<_, _>>();
    let candidate_loops = function
        .blocks
        .iter()
        .filter_map(|(block_id, _)| machine_loop_region(function, &predecessors, block_id))
        .collect::<Vec<_>>();
    let mut liveness = analyze_machine_liveness(function);

    'loops: for loop_region in candidate_loops {
        let loop_block = loop_region.body;
        let loop_blocks = loop_region.blocks();
        stats.loops_seen += 1;
        let candidates = function
            .blocks
            .get(loop_block)
            .map(|block| {
                block
                    .insts
                    .iter()
                    .enumerate()
                    .filter_map(|(index, inst)| loop_invariant_candidate(function, inst, index))
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        if candidates.is_empty() {
            continue;
        }
        stats.candidates_seen += candidates.len();

        let outside_predecessors = predecessors
            .get(&loop_block)
            .into_iter()
            .flatten()
            .copied()
            .filter(|predecessor| !loop_blocks.contains(predecessor))
            .collect::<Vec<_>>();
        let [preheader] = outside_predecessors.as_slice() else {
            stats.rejected_preheader += candidates.len();
            continue;
        };
        if loop_block == function.entry || *preheader == loop_block {
            stats.rejected_preheader += candidates.len();
            continue;
        }

        let Some(preheader_data) = function.blocks.get(*preheader) else {
            stats.rejected_preheader += candidates.len();
            continue;
        };
        if loop_blocks.iter().any(|block| {
            function
                .blocks
                .get(*block)
                .is_some_and(|data| data.insts.iter().any(MachineInst::is_call))
        }) || preheader_data.insts.iter().any(MachineInst::is_call)
        {
            stats.rejected_call += candidates.len();
            continue;
        }
        if preheader_data
            .insts
            .iter()
            .position(MachineInst::is_branch)
            .is_none()
        {
            stats.rejected_preheader += candidates.len();
            continue;
        }

        let Some(preheader_liveness) = liveness.block_liveness.get(&preheader.raw()) else {
            stats.rejected_pressure += candidates.len();
            continue;
        };
        let mut loop_pressure_blocks = Vec::with_capacity(loop_blocks.len());
        for block in &loop_blocks {
            let Some(block_data) = function.blocks.get(*block) else {
                stats.rejected_pressure += candidates.len();
                continue 'loops;
            };
            let Some(block_liveness) = liveness.block_liveness.get(&block.raw()) else {
                stats.rejected_pressure += candidates.len();
                continue 'loops;
            };
            loop_pressure_blocks.push((
                *block,
                block_data.insts.clone(),
                block_liveness.live_out.clone(),
            ));
        }
        let Some(loop_pressure_index) = loop_pressure_blocks
            .iter()
            .position(|(block, _, _)| *block == loop_block)
        else {
            stats.rejected_pressure += candidates.len();
            continue;
        };
        let mut preheader_insts = preheader_data.insts.clone();
        let mut preheader_live_out = preheader_liveness.live_out.clone();
        let mut original_peak = combined_pressure(
            &preheader_insts,
            &preheader_live_out,
            &loop_pressure_blocks,
            &vreg_classes,
        );
        let mut changed = false;

        let original_insert_index = preheader_data
            .insts
            .iter()
            .position(MachineInst::is_branch)
            .unwrap_or(preheader_data.insts.len());

        for candidate in candidates {
            let vreg = candidate.destination;
            let original_index = candidate.original_index;
            let Some(summary) = summaries.get(&vreg.raw()) else {
                stats.rejected_non_unique_def += 1;
                continue;
            };
            if summary.defs.as_slice()
                != [InstLocation {
                    block: loop_block,
                    index: original_index,
                }]
            {
                stats.rejected_non_unique_def += 1;
                continue;
            }
            if summary.uses.is_empty()
                || summary
                    .uses
                    .iter()
                    .any(|location| location.block != loop_block)
            {
                stats.rejected_external_use += 1;
                continue;
            }
            if summary
                .uses
                .iter()
                .any(|location| location.index <= original_index)
            {
                stats.rejected_use_order += 1;
                continue;
            }
            if let LoopInvariantKind::AddressScale { input } = candidate.kind {
                if !input_is_invariant_at_preheader(
                    &summaries,
                    input,
                    &loop_blocks,
                    *preheader,
                    original_insert_index,
                ) {
                    stats.rejected_variant_input += 1;
                    continue;
                }
            }

            let Some(loop_index) = loop_pressure_blocks[loop_pressure_index]
                .1
                .iter()
                .position(|inst| defines_candidate(inst, candidate))
            else {
                stats.rejected_non_unique_def += 1;
                continue;
            };
            let inst = loop_pressure_blocks[loop_pressure_index]
                .1
                .remove(loop_index);
            let Some(insert_index) = preheader_insts.iter().position(MachineInst::is_branch) else {
                loop_pressure_blocks[loop_pressure_index]
                    .1
                    .insert(loop_index, inst);
                stats.rejected_preheader += 1;
                continue;
            };
            preheader_insts.insert(insert_index, inst);
            preheader_live_out.insert(vreg.raw());
            for (_, _, live_out) in &mut loop_pressure_blocks {
                live_out.insert(vreg.raw());
            }

            let candidate_peak = combined_pressure(
                &preheader_insts,
                &preheader_live_out,
                &loop_pressure_blocks,
                &vreg_classes,
            );
            let pressure_limit = INT_ALLOCATABLE_GREEDY
                .len()
                .saturating_sub(INT_PRESSURE_RESERVE);
            let raises_pressure_without_reserve =
                candidate_peak.int > original_peak.int && candidate_peak.int > pressure_limit;
            if raises_pressure_without_reserve || candidate_peak.float > original_peak.float {
                let inst = preheader_insts.remove(insert_index);
                loop_pressure_blocks[loop_pressure_index]
                    .1
                    .insert(loop_index, inst);
                preheader_live_out.remove(&vreg.raw());
                for (_, _, live_out) in &mut loop_pressure_blocks {
                    live_out.remove(&vreg.raw());
                }
                stats.rejected_pressure += 1;
                continue;
            }

            // PERF: One preheader producer replaces one producer per loop
            // iteration. In dynamic-stride address recurrences this removes the
            // repeated byte-scale SLLI (transpose0: one instruction per copied
            // element). Moving, rather than cloning, keeps static code size
            // unchanged; the pressure gate above retains two integer registers
            // of local headroom whenever this extends the peak.
            original_peak = candidate_peak;
            match candidate.kind {
                LoopInvariantKind::LargeInteger => stats.constants_hoisted += 1,
                LoopInvariantKind::AddressScale { .. } => stats.invariant_scales_hoisted += 1,
            }
            changed = true;
        }

        if !changed {
            continue;
        }
        if let Some(block) = function.blocks.get_mut(*preheader) {
            block.insts = preheader_insts;
        }
        if let Some(block) = function.blocks.get_mut(loop_block) {
            block.insts = std::mem::take(&mut loop_pressure_blocks[loop_pressure_index].1);
        }
        // A preheader can itself be part of an outer loop. Recompute after a
        // successful inner-loop motion so the next pressure decision includes
        // the newly extended live range instead of relying on stale facts.
        liveness = analyze_machine_liveness(function);
    }

    stats
}

fn loop_invariant_candidate(
    function: &MachineFunction,
    inst: &MachineInst,
    original_index: usize,
) -> Option<LoopInvariantCandidate> {
    if let Some(destination) = large_integer_materialization(function, inst) {
        return Some(LoopInvariantCandidate {
            destination,
            original_index,
            kind: LoopInvariantKind::LargeInteger,
        });
    }
    invariant_address_scale(function, inst).map(|(destination, input)| LoopInvariantCandidate {
        destination,
        original_index,
        kind: LoopInvariantKind::AddressScale { input },
    })
}

fn large_integer_materialization(
    function: &MachineFunction,
    inst: &MachineInst,
) -> Option<MachineVRegId> {
    if inst.opcode != MachineOpcode::Pseudo(PseudoOpcode::LoadImm)
        || !inst.implicit_uses.is_empty()
        || !inst.implicit_defs.is_empty()
    {
        return None;
    }
    let [
        MachineOperand::Reg(MachineReg::Virt(vreg)),
        MachineOperand::Imm(immediate),
    ] = inst.operands.as_slice()
    else {
        return None;
    };
    if (-2048..=2047).contains(immediate)
        || function.vregs.get(*vreg).map(|decl| decl.class) != Some(RegClass::Int)
    {
        return None;
    }
    Some(*vreg)
}

fn invariant_address_scale(
    function: &MachineFunction,
    inst: &MachineInst,
) -> Option<(MachineVRegId, MachineVRegId)> {
    if inst.opcode != MachineOpcode::Rv(RvOpcode::Slli)
        || !inst.implicit_uses.is_empty()
        || !inst.implicit_defs.is_empty()
    {
        return None;
    }
    let [
        MachineOperand::Reg(MachineReg::Virt(destination)),
        MachineOperand::Reg(MachineReg::Virt(input)),
        MachineOperand::Imm(shift),
    ] = inst.operands.as_slice()
    else {
        return None;
    };
    if !(0..64).contains(shift)
        || function.vregs.get(*destination).map(|decl| decl.class) != Some(RegClass::Int)
        || function.vregs.get(*input).map(|decl| decl.class) != Some(RegClass::Int)
    {
        return None;
    }
    Some((*destination, *input))
}

fn input_is_invariant_at_preheader(
    summaries: &BTreeMap<u32, VRegSummary>,
    input: MachineVRegId,
    loop_blocks: &[MachineBlockId],
    preheader: MachineBlockId,
    insert_index: usize,
) -> bool {
    let Some(summary) = summaries.get(&input.raw()) else {
        return true;
    };
    summary.defs.iter().all(|location| {
        !loop_blocks.contains(&location.block)
            && (location.block != preheader || location.index < insert_index)
    })
}

fn defines_candidate(inst: &MachineInst, candidate: LoopInvariantCandidate) -> bool {
    let Some(MachineOperand::Reg(MachineReg::Virt(destination))) = inst.operands.first() else {
        return false;
    };
    if *destination != candidate.destination {
        return false;
    }
    match candidate.kind {
        LoopInvariantKind::LargeInteger => {
            inst.opcode == MachineOpcode::Pseudo(PseudoOpcode::LoadImm)
        }
        LoopInvariantKind::AddressScale { input } => {
            inst.opcode == MachineOpcode::Rv(RvOpcode::Slli)
                && matches!(
                    inst.operands.get(1),
                    Some(MachineOperand::Reg(MachineReg::Virt(actual))) if *actual == input
                )
        }
    }
}

fn summarize_vregs(function: &MachineFunction) -> BTreeMap<u32, VRegSummary> {
    let mut summaries = BTreeMap::<u32, VRegSummary>::new();
    for (block, block_data) in function.blocks.iter() {
        for (index, inst) in block_data.insts.iter().enumerate() {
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
    for (block, block_data) in function.blocks.iter() {
        for successor in explicit_block_successors(block_data) {
            let entries = predecessors.entry(successor).or_default();
            if !entries.contains(&block) {
                entries.push(block);
            }
        }
    }
    predecessors
}

fn machine_loop_region(
    function: &MachineFunction,
    predecessors: &BTreeMap<MachineBlockId, Vec<MachineBlockId>>,
    body: MachineBlockId,
) -> Option<MachineLoopRegion> {
    let body_data = function.blocks.get(body)?;
    let successors = explicit_block_successors(body_data);
    if successors.contains(&body) {
        return Some(MachineLoopRegion {
            body,
            split_latch: None,
        });
    }

    // PERF: SSA destruction places loop-carried copies on a split edge. RA
    // eventually coalesces that edge into a self-loop, but waiting until RA
    // hides invariant producers from this pass. Admit only the exact
    // body->copy-latch->body shape so the CFG and pressure proof remains as
    // bounded as the established single-block case.
    let mut split_latch = None;
    for successor in successors {
        if !is_split_copy_latch(function, predecessors, body, successor) {
            continue;
        }
        if split_latch.replace(successor).is_some() {
            return None;
        }
    }
    split_latch.map(|split_latch| MachineLoopRegion {
        body,
        split_latch: Some(split_latch),
    })
}

fn is_split_copy_latch(
    function: &MachineFunction,
    predecessors: &BTreeMap<MachineBlockId, Vec<MachineBlockId>>,
    body: MachineBlockId,
    latch: MachineBlockId,
) -> bool {
    let Some(latch_data) = function.blocks.get(latch) else {
        return false;
    };
    if latch == body
        || predecessors.get(&latch).map(Vec::as_slice) != Some(&[body])
        || explicit_block_successors(latch_data) != [body]
    {
        return false;
    }
    let Some((jump, copies)) = latch_data.insts.split_last() else {
        return false;
    };
    !copies.is_empty()
        && copies.iter().all(|inst| {
            inst.opcode == MachineOpcode::Pseudo(PseudoOpcode::Copy)
                && inst.implicit_uses.is_empty()
                && inst.implicit_defs.is_empty()
        })
        && zero_jump_target(jump) == Some(body)
}

fn zero_jump_target(inst: &MachineInst) -> Option<MachineBlockId> {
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
    (inst.opcode == MachineOpcode::Rv(RvOpcode::Jal) && *reg == super::target::ZERO)
        .then_some(*target)
}

/// Collect every explicit CFG edge, including sparse-switch branches that are
/// separated by immediate materializations. `MachineFunction::block_successors`
/// intentionally recognizes only a contiguous terminator bundle, which is not
/// strong enough for a motion legality proof because an earlier switch edge can
/// still enter the candidate loop.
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

fn combined_pressure(
    preheader_insts: &[MachineInst],
    preheader_live_out: &BTreeSet<u32>,
    loop_blocks: &[(MachineBlockId, Vec<MachineInst>, BTreeSet<u32>)],
    vreg_classes: &BTreeMap<u32, RegClass>,
) -> RegisterPressure {
    let mut peak = block_register_pressure(preheader_insts, preheader_live_out, vreg_classes);
    for (_, insts, live_out) in loop_blocks {
        let block = block_register_pressure(insts, live_out, vreg_classes);
        peak.int = peak.int.max(block.int);
        peak.float = peak.float.max(block.float);
    }
    peak
}

fn block_register_pressure(
    insts: &[MachineInst],
    live_out: &BTreeSet<u32>,
    vreg_classes: &BTreeMap<u32, RegClass>,
) -> RegisterPressure {
    let mut live = live_out.clone();
    let mut peak = pressure_of(&live, vreg_classes);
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
        let current = pressure_of(&live, vreg_classes);
        peak.int = peak.int.max(current.int);
        peak.float = peak.float.max(current.float);
    }
    peak
}

fn pressure_of(live: &BTreeSet<u32>, vreg_classes: &BTreeMap<u32, RegClass>) -> RegisterPressure {
    let mut pressure = RegisterPressure::default();
    for vreg in live {
        match vreg_classes.get(vreg) {
            Some(RegClass::Int) => pressure.int += 1,
            Some(RegClass::Float) => pressure.float += 1,
            None => {}
        }
    }
    pressure
}
