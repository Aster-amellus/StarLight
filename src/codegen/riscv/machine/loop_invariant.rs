use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::mir::MirType;

use super::cfg::MachineCfgFacts;
use super::liveness::{
    MachineInstLocation as InstLocation, MachineLiveIntervals, MachineRegisterPressure,
    MachineVRegSummary as VRegSummary, analyze_machine_liveness, block_register_pressure,
    summarize_machine_vregs as summarize_vregs,
};
use super::loop_info::{MachineLoopInfo, MachineNaturalLoop};
use super::opcode::OperandRole;
use super::target::{INT_ALLOCATABLE_GREEDY, ZERO};
use super::{
    MachineBlockId, MachineFunction, MachineInst, MachineOpcode, MachineOperand, MachineReg,
    MachineVRegId, PseudoOpcode, RegClass, RvOpcode,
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
    pub constant_materializations_eliminated: usize,
    pub invariant_scales_hoisted: usize,
    pub rejected_preheader: usize,
    pub rejected_call: usize,
    pub rejected_non_unique_def: usize,
    pub rejected_variant_input: usize,
    pub rejected_external_use: usize,
    pub rejected_use_order: usize,
    pub rejected_pressure: usize,
    pub rejected_unprofitable: usize,
}

impl MachineLoopInvariantStats {
    pub(crate) fn add(&mut self, other: Self) {
        self.rejected_cfg = self.rejected_cfg.max(other.rejected_cfg);
        self.loops_seen += other.loops_seen;
        self.candidates_seen += other.candidates_seen;
        self.constants_hoisted += other.constants_hoisted;
        self.constant_materializations_eliminated += other.constant_materializations_eliminated;
        self.invariant_scales_hoisted += other.invariant_scales_hoisted;
        self.rejected_preheader += other.rejected_preheader;
        self.rejected_call += other.rejected_call;
        self.rejected_non_unique_def += other.rejected_non_unique_def;
        self.rejected_variant_input += other.rejected_variant_input;
        self.rejected_external_use += other.rejected_external_use;
        self.rejected_use_order += other.rejected_use_order;
        self.rejected_pressure += other.rejected_pressure;
        self.rejected_unprofitable += other.rejected_unprofitable;
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MachineInvariantDivisorStats {
    pub rejected_cfg: usize,
    pub loops_seen: usize,
    pub candidates_seen: usize,
    pub divisors_reduced: usize,
    pub divrem_rewritten: usize,
    pub rejected_preheader: usize,
    pub rejected_call: usize,
    pub rejected_shape: usize,
    pub rejected_variant_divisor: usize,
    pub rejected_unprofitable: usize,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct InvariantDivRem {
    block: MachineBlockId,
    index: usize,
    opcode: RvOpcode,
    destination: MachineVRegId,
    numerator: MachineVRegId,
    divisor: MachineVRegId,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct DisjointLoopDivisorCandidate {
    operation: InvariantDivRem,
    preheader: MachineBlockId,
    loop_blocks: BTreeSet<MachineBlockId>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SharedQuotientRole {
    Producer(MachineVRegId),
    Consumer(MachineVRegId),
}

/// Replaces profitable signed i32 division/remainder operations whose divisor
/// is invariant in a natural loop with an exact reciprocal sequence.
///
/// Setup for one loop is inserted immediately before the preheader's final
/// jump, after any zero-trip guard. Multiple disjoint loops may instead share
/// one setup at a call-free common dominator when one divisor definition
/// dominates that point. The transform handles every RV64 DIVW/REMW edge case
/// explicitly and leaves register-allocation profitability to the
/// transactional GreedyRA gate in the pipeline.
pub fn strength_reduce_machine_loop_divisors(
    function: &mut MachineFunction,
) -> MachineInvariantDivisorStats {
    let mut stats = MachineInvariantDivisorStats::default();
    // PERF: Natural-loop discovery and whole-function vreg summaries are
    // unnecessary when lowering emitted no dynamic i32 division/remainder.
    // This opcode prefilter is exact and leaves every real candidate on the
    // existing legality and profitability path.
    if !has_dynamic_i32_divrem(function) {
        return stats;
    }
    let Some(loop_info) = MachineLoopInfo::new(function) else {
        stats.rejected_cfg = 1;
        return stats;
    };
    let natural_loops = loop_info.loops().to_vec();

    for natural in natural_loops {
        stats.loops_seen += 1;
        let Some(preheader) = natural.preheader else {
            stats.rejected_preheader += count_divrem(function, &natural);
            continue;
        };
        let Some(insert_index) = true_entry_insert_index(function, preheader, natural.header)
        else {
            stats.rejected_preheader += count_divrem(function, &natural);
            continue;
        };
        if natural.blocks.iter().chain([&preheader]).any(|block| {
            function
                .blocks
                .get(*block)
                .is_some_and(|data| data.insts.iter().any(MachineInst::is_call))
        }) {
            stats.rejected_call += count_divrem(function, &natural);
            continue;
        }

        let summaries = summarize_vregs(function);
        let mut by_divisor = BTreeMap::<u32, Vec<InvariantDivRem>>::new();
        for block in &natural.blocks {
            let Some(data) = function.blocks.get(*block) else {
                continue;
            };
            for (index, inst) in data.insts.iter().enumerate() {
                let Some(candidate) = parse_invariant_divrem(function, *block, index, inst) else {
                    continue;
                };
                stats.candidates_seen += 1;
                if !divisor_is_invariant_at_true_entry(
                    &summaries,
                    candidate.divisor,
                    &natural,
                    preheader,
                    insert_index,
                ) {
                    stats.rejected_variant_divisor += 1;
                    continue;
                }
                by_divisor
                    .entry(candidate.divisor.raw())
                    .or_default()
                    .push(candidate);
            }
        }

        for candidates in by_divisor.into_values() {
            if candidates.len() < 2 && natural.nesting_depth < 2 {
                continue;
            }
            let divisor = candidates[0].divisor;
            let setup = build_reciprocal_setup(function, divisor);
            let setup_values = setup.values;
            let setup_insts = setup.instructions;
            let shared_quotients =
                find_shared_quotients(function, loop_info.cfg(), &natural, &summaries, &candidates);
            rewrite_divrem_candidates(
                function,
                &candidates,
                setup_values,
                &shared_quotients,
                &mut stats,
            );
            if let Some(data) = function.blocks.get_mut(preheader) {
                data.insts.splice(insert_index..insert_index, setup_insts);
                stats.divisors_reduced += 1;
            }
        }
    }

    strength_reduce_disjoint_loop_divisors(function, &mut stats);

    stats
}

fn rewrite_divrem_candidates(
    function: &mut MachineFunction,
    candidates: &[InvariantDivRem],
    setup: ReciprocalSetupValues,
    shared_quotients: &BTreeMap<(MachineBlockId, usize), SharedQuotientRole>,
    stats: &mut MachineInvariantDivisorStats,
) {
    let mut candidates_by_block =
        BTreeMap::<MachineBlockId, BTreeMap<usize, InvariantDivRem>>::new();
    for candidate in candidates {
        candidates_by_block
            .entry(candidate.block)
            .or_default()
            .insert(candidate.index, *candidate);
    }
    for (block, replacements) in candidates_by_block {
        let Some(data) = function.blocks.get(block) else {
            continue;
        };
        let old = data.insts.clone();
        let extra = replacements.len().saturating_mul(15);
        let mut rewritten = Vec::with_capacity(old.len().saturating_add(extra));
        for (index, inst) in old.into_iter().enumerate() {
            let Some(candidate) = replacements.get(&index).copied() else {
                rewritten.push(inst);
                continue;
            };
            let role = shared_quotients.get(&(block, index)).copied();
            let Some(replacement) = build_divrem_replacement(function, candidate, setup, role)
            else {
                rewritten.push(inst);
                stats.rejected_shape += 1;
                continue;
            };
            rewritten.extend(replacement);
            stats.divrem_rewritten += 1;
        }
        if let Some(data) = function.blocks.get_mut(block) {
            data.insts = rewritten;
        }
    }
}

fn strength_reduce_disjoint_loop_divisors(
    function: &mut MachineFunction,
    stats: &mut MachineInvariantDivisorStats,
) {
    // PERF: The primary loop-local path often consumes every operation (for
    // example the nested stencil case), so avoid rebuilding CFG, dominators,
    // loops, and vreg summaries when no shallow singleton remains.
    if !has_dynamic_i32_divrem(function) {
        return;
    }
    let Some(loop_info) = MachineLoopInfo::new(function) else {
        return;
    };
    let summaries = summarize_vregs(function);
    let mut eligible = BTreeSet::<(MachineBlockId, usize)>::new();
    let mut by_divisor = BTreeMap::<u32, Vec<DisjointLoopDivisorCandidate>>::new();

    for natural in loop_info
        .loops()
        .iter()
        .filter(|natural| natural.nesting_depth == 1)
    {
        let Some(preheader) = natural.preheader else {
            continue;
        };
        let Some(insert_index) = true_entry_insert_index(function, preheader, natural.header)
        else {
            continue;
        };
        if natural.blocks.iter().chain([&preheader]).any(|block| {
            function
                .blocks
                .get(*block)
                .is_some_and(|data| data.insts.iter().any(MachineInst::is_call))
        }) {
            continue;
        }

        let mut loop_candidates = Vec::new();
        for block in &natural.blocks {
            let Some(data) = function.blocks.get(*block) else {
                continue;
            };
            for (index, inst) in data.insts.iter().enumerate() {
                let Some(candidate) = parse_invariant_divrem(function, *block, index, inst) else {
                    continue;
                };
                if divisor_is_invariant_at_true_entry(
                    &summaries,
                    candidate.divisor,
                    natural,
                    preheader,
                    insert_index,
                ) {
                    eligible.insert((candidate.block, candidate.index));
                    loop_candidates.push(candidate);
                }
            }
        }
        let [operation] = loop_candidates.as_slice() else {
            continue;
        };
        by_divisor
            .entry(operation.divisor.raw())
            .or_default()
            .push(DisjointLoopDivisorCandidate {
                operation: *operation,
                preheader,
                loop_blocks: natural.blocks.clone(),
            });
    }

    let mut rewritten = 0usize;
    for candidates in by_divisor.into_values() {
        // PERF: Two sequential, disjoint hot-loop sites amortize one exact
        // reciprocal setup. Pairwise entry dominance rejects mutually
        // exclusive sites; the transactional GreedyRA gate still rejects an
        // expensive reciprocal live range spanning the accepted loops.
        if candidates.len() < 2
            || !loops_are_pairwise_disjoint(&candidates)
            || !loop_entries_form_dominance_chain(loop_info.cfg(), &candidates)
        {
            continue;
        }
        let Some((insert_block, insert_index)) =
            shared_divisor_setup_location(function, loop_info.cfg(), &summaries, &candidates)
        else {
            continue;
        };
        let operations = candidates
            .iter()
            .map(|candidate| candidate.operation)
            .collect::<Vec<_>>();
        let setup = build_reciprocal_setup(function, operations[0].divisor);
        let before = stats.divrem_rewritten;
        rewrite_divrem_candidates(function, &operations, setup.values, &BTreeMap::new(), stats);
        let group_rewritten = stats.divrem_rewritten.saturating_sub(before);
        if group_rewritten == 0 {
            continue;
        }
        let Some(data) = function.blocks.get_mut(insert_block) else {
            continue;
        };
        data.insts
            .splice(insert_index..insert_index, setup.instructions);
        stats.divisors_reduced += 1;
        rewritten += group_rewritten;
    }
    stats.rejected_unprofitable += eligible.len().saturating_sub(rewritten);
}

fn has_dynamic_i32_divrem(function: &MachineFunction) -> bool {
    function.blocks.iter().any(|(_, block)| {
        block.insts.iter().any(|inst| {
            matches!(
                inst.opcode,
                MachineOpcode::Rv(RvOpcode::Divw | RvOpcode::Remw)
            )
        })
    })
}

fn loops_are_pairwise_disjoint(candidates: &[DisjointLoopDivisorCandidate]) -> bool {
    candidates.iter().enumerate().all(|(index, candidate)| {
        candidates[index + 1..]
            .iter()
            .all(|other| candidate.loop_blocks.is_disjoint(&other.loop_blocks))
    })
}

fn loop_entries_form_dominance_chain(
    cfg: &MachineCfgFacts,
    candidates: &[DisjointLoopDivisorCandidate],
) -> bool {
    candidates.iter().enumerate().all(|(index, candidate)| {
        candidates[index + 1..].iter().all(|other| {
            cfg.dominates(candidate.preheader, other.preheader)
                || cfg.dominates(other.preheader, candidate.preheader)
        })
    })
}

fn shared_divisor_setup_location(
    function: &MachineFunction,
    cfg: &MachineCfgFacts,
    summaries: &BTreeMap<u32, VRegSummary>,
    candidates: &[DisjointLoopDivisorCandidate],
) -> Option<(MachineBlockId, usize)> {
    let preheaders = candidates
        .iter()
        .map(|candidate| candidate.preheader)
        .collect::<Vec<_>>();
    let block = cfg.deepest_common_dominator(&preheaders)?;
    if candidates
        .iter()
        .any(|candidate| candidate.loop_blocks.contains(&block))
    {
        return None;
    }
    let data = function.blocks.get(block)?;
    let insert_index = data
        .insts
        .iter()
        .position(MachineInst::is_branch)
        .unwrap_or(data.insts.len());
    if data.insts[insert_index..].iter().any(MachineInst::is_call) {
        return None;
    }

    let divisor = candidates.first()?.operation.divisor;
    let summary = summaries.get(&divisor.raw())?;
    let [definition] = summary.defs.as_slice() else {
        return None;
    };
    if definition.block == block {
        if definition.index >= insert_index {
            return None;
        }
    } else if !cfg.dominates(definition.block, block) {
        return None;
    }

    shared_setup_paths_are_call_free(function, cfg, block, candidates)
        .then_some((block, insert_index))
}

fn shared_setup_paths_are_call_free(
    function: &MachineFunction,
    cfg: &MachineCfgFacts,
    setup_block: MachineBlockId,
    candidates: &[DisjointLoopDivisorCandidate],
) -> bool {
    let mut visited = BTreeSet::new();
    let mut worklist = candidates
        .iter()
        .map(|candidate| candidate.operation.block)
        .collect::<Vec<_>>();
    while let Some(block) = worklist.pop() {
        if block == setup_block || !visited.insert(block) {
            continue;
        }
        if !cfg.dominates(setup_block, block)
            || function
                .blocks
                .get(block)
                .is_none_or(|data| data.insts.iter().any(MachineInst::is_call))
        {
            return false;
        }
        worklist.extend(
            cfg.predecessors(block)
                .iter()
                .copied()
                .filter(|predecessor| cfg.dominates(setup_block, *predecessor)),
        );
    }
    true
}

#[derive(Debug, Clone, Copy)]
struct ReciprocalSetupValues {
    reciprocal: MachineVRegId,
}

struct ReciprocalSetup {
    values: ReciprocalSetupValues,
    instructions: Vec<MachineInst>,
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
    let mut stats = hoist_machine_simple_loop_constants(function);
    stats.add(hoist_machine_natural_loop_constants(function));
    stats
}

pub(crate) fn hoist_machine_simple_loop_constants(
    function: &mut MachineFunction,
) -> MachineLoopInvariantStats {
    let mut stats = MachineLoopInvariantStats::default();
    // Register allocation relies on `block_successors` transitively through
    // liveness. A mismatch in any block can hide a value that is live back at a
    // candidate preheader, so checking only the two blocks being rewritten is
    // not sufficient to protect the new cross-block live range.
    let Some(cfg) = MachineCfgFacts::new(function) else {
        stats.rejected_cfg = 1;
        return stats;
    };

    let summaries = summarize_vregs(function);
    let vreg_classes = function
        .vregs
        .iter()
        .map(|(vreg, decl)| (vreg.raw(), decl.class))
        .collect::<BTreeMap<_, _>>();
    let candidate_loops = function
        .blocks
        .iter()
        .filter_map(|(block_id, _)| machine_loop_region(function, &cfg, block_id))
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

        let outside_predecessors = cfg
            .predecessors(loop_block)
            .iter()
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ConstantMaterializationClass {
    immediate: i64,
    ty: Option<MirType>,
}

#[derive(Debug, Clone)]
struct NaturalLoopConstantCandidate {
    location: InstLocation,
    destination: MachineVRegId,
    instruction: MachineInst,
}

struct NaturalLoopConstantClass {
    candidates: Vec<NaturalLoopConstantCandidate>,
}

struct NaturalLoopConstantPlan {
    score: (usize, u32),
    preheader: MachineBlockId,
    natural: MachineNaturalLoop,
    candidates: Vec<NaturalLoopConstantCandidate>,
}

/// Extends constant LICM to natural loops whose CFG is not the legacy
/// single-body or split-copy-latch form.
///
/// The caller keeps the legacy result as the rollback baseline. This phase
/// changes no edges, so one complete `MachineLoopInfo` remains valid while
/// inner-to-outer motion is attempted.
pub(crate) fn hoist_machine_natural_loop_constants(
    function: &mut MachineFunction,
) -> MachineLoopInvariantStats {
    let mut stats = MachineLoopInvariantStats::default();
    // PERF: This phase requires two same-typed copies before it can rewrite.
    // Prove that lower bound function-wide before building CFG, loop, vreg,
    // and liveness facts; a class that is unique in the whole function cannot
    // become duplicated inside any one natural loop.
    if !has_repeated_large_integer_materialization(function) {
        return stats;
    }
    let Some(loop_info) = MachineLoopInfo::new(function) else {
        stats.rejected_cfg = 1;
        return stats;
    };
    let natural_loops = loop_info.loops().to_vec();
    let mut summaries = None::<BTreeMap<u32, VRegSummary>>;
    let mut plans = Vec::<NaturalLoopConstantPlan>::new();

    for natural in natural_loops {
        if natural_loop_uses_legacy_shape(function, loop_info.cfg(), &natural) {
            continue;
        }
        stats.loops_seen += 1;
        if natural.blocks.iter().any(|block| {
            !loop_info.cfg().is_reachable(*block)
                || !loop_info.cfg().dominates(natural.header, *block)
        }) {
            stats.rejected_preheader += count_natural_loop_constants(function, &natural);
            continue;
        }
        let Some(preheader) = natural.preheader else {
            stats.rejected_preheader += count_natural_loop_constants(function, &natural);
            continue;
        };
        let classes = natural_loop_constant_classes(function, &natural);
        let candidate_count = classes
            .iter()
            .map(|class| class.candidates.len())
            .sum::<usize>();
        stats.candidates_seen += candidate_count;
        if candidate_count == 0 {
            continue;
        }
        if natural.blocks.iter().chain([&preheader]).any(|block| {
            function
                .blocks
                .get(*block)
                .is_some_and(|data| data.insts.iter().any(MachineInst::is_call))
        }) {
            stats.rejected_call += candidate_count;
            continue;
        }
        if function
            .blocks
            .get(preheader)
            .and_then(|block| block.insts.iter().position(MachineInst::is_branch))
            .is_none()
        {
            stats.rejected_preheader += candidate_count;
            continue;
        }
        for class in classes {
            let class_count = class.candidates.len();
            if class_count < 2 {
                stats.rejected_unprofitable += class_count;
                continue;
            }
            let summaries = summaries.get_or_insert_with(|| summarize_vregs(function));
            let candidates = legal_natural_loop_constants(
                loop_info.cfg(),
                &natural,
                class.candidates,
                summaries,
                &mut stats,
            );
            if candidates.is_empty() {
                continue;
            }
            if candidates.len() < 2 {
                // PERF: Hoisting one multi-block materialization extends a
                // loop-live range without guaranteeing a static deletion;
                // GreedyRA can replace the old `li` with a per-iteration copy.
                // Requiring duplicate materializations makes every accepted
                // class delete at least one instruction before allocation.
                stats.rejected_unprofitable += candidates.len();
                continue;
            }
            let score = (candidates.len(), natural.nesting_depth);
            plans.push(NaturalLoopConstantPlan {
                score,
                preheader,
                natural: natural.clone(),
                candidates,
            });
        }
    }

    // PERF: At most one class can be committed, so pressure-testing every
    // legal class cloned the whole function and rebuilt global liveness for no
    // effect. YARPGen seed 284 spent 14.1 s here for 1,069 materializations.
    // Stable score order is equivalent to the previous max-selection rule:
    // test the most profitable class first and stop at the first admissible
    // plan, retaining encounter order for equal scores.
    plans.sort_by_key(|plan| std::cmp::Reverse(plan.score));
    let original_liveness = (!plans.is_empty()).then(|| analyze_machine_liveness(function));
    let vreg_classes = (!plans.is_empty()).then(|| scalar_vreg_classes(function));
    let mut original_pressures = BTreeMap::<u32, MachineRegisterPressure>::new();
    for (plan_index, plan) in plans.iter().enumerate() {
        let Some(liveness) = original_liveness.as_ref() else {
            break;
        };
        let Some(classes) = vreg_classes.as_ref() else {
            break;
        };
        let original_pressure = *original_pressures
            .entry(plan.natural.header.raw())
            .or_insert_with(|| {
                natural_loop_pressure_with_liveness(
                    function,
                    plan.preheader,
                    &plan.natural,
                    liveness,
                    classes,
                )
            });
        let mut candidate_function = function.clone();
        if !apply_natural_loop_constant_class(
            &mut candidate_function,
            plan.preheader,
            &plan.natural,
            &plan.candidates,
        ) {
            stats.rejected_preheader += plan.candidates.len();
            continue;
        }
        let candidate_liveness = analyze_machine_liveness(&candidate_function);
        let candidate_pressure = natural_loop_pressure_with_liveness(
            &candidate_function,
            plan.preheader,
            &plan.natural,
            &candidate_liveness,
            classes,
        );
        let pressure_limit = INT_ALLOCATABLE_GREEDY
            .len()
            .saturating_sub(INT_PRESSURE_RESERVE);
        let raises_unreserved_integer_pressure = candidate_pressure.int > original_pressure.int
            && candidate_pressure.int > pressure_limit;
        if raises_unreserved_integer_pressure || candidate_pressure.float > original_pressure.float
        {
            stats.rejected_pressure += plan.candidates.len();
            continue;
        }

        // One canonical preheader materialization replaces every same-typed
        // copy in the loop. Lower-ranked legal plans are intentionally left in
        // place because the one-range-per-function profitability bound has
        // already selected a strictly better or earlier-equal opportunity.
        stats.rejected_unprofitable += plans[plan_index + 1..]
            .iter()
            .map(|remaining| remaining.candidates.len())
            .sum::<usize>();
        let eliminated = plan.candidates.len().saturating_sub(1);
        *function = candidate_function;
        stats.constants_hoisted = 1;
        stats.constant_materializations_eliminated = eliminated;
        break;
    }

    stats
}

fn has_repeated_large_integer_materialization(function: &MachineFunction) -> bool {
    let mut classes = Vec::<ConstantMaterializationClass>::new();
    for (_, block) in function.blocks.iter() {
        for inst in &block.insts {
            let Some((destination, immediate)) =
                large_integer_materialization_value(function, inst)
            else {
                continue;
            };
            let Some(declaration) = function.vregs.get(destination) else {
                continue;
            };
            let class = ConstantMaterializationClass {
                immediate,
                ty: declaration.ty,
            };
            if classes.contains(&class) {
                return true;
            }
            classes.push(class);
        }
    }
    false
}

fn natural_loop_uses_legacy_shape(
    function: &MachineFunction,
    cfg: &MachineCfgFacts,
    natural: &MachineNaturalLoop,
) -> bool {
    let Some(region) = machine_loop_region(function, cfg, natural.header) else {
        return false;
    };
    region.blocks().into_iter().collect::<BTreeSet<_>>() == natural.blocks
}

fn count_natural_loop_constants(function: &MachineFunction, natural: &MachineNaturalLoop) -> usize {
    natural
        .blocks
        .iter()
        .filter_map(|block| function.blocks.get(*block))
        .flat_map(|block| &block.insts)
        .filter(|inst| large_integer_materialization(function, inst).is_some())
        .count()
}

fn natural_loop_constant_classes(
    function: &MachineFunction,
    natural: &MachineNaturalLoop,
) -> Vec<NaturalLoopConstantClass> {
    let mut class_indices = HashMap::<ConstantMaterializationClass, usize>::new();
    let mut classes = Vec::<NaturalLoopConstantClass>::new();
    for block in &natural.blocks {
        let Some(data) = function.blocks.get(*block) else {
            continue;
        };
        for (index, inst) in data.insts.iter().enumerate() {
            let Some((destination, immediate)) =
                large_integer_materialization_value(function, inst)
            else {
                continue;
            };
            let Some(declaration) = function.vregs.get(destination) else {
                continue;
            };
            let class = ConstantMaterializationClass {
                immediate,
                ty: declaration.ty,
            };
            let class_index = match class_indices.get(&class).copied() {
                Some(index) => index,
                None => {
                    let index = classes.len();
                    classes.push(NaturalLoopConstantClass {
                        candidates: Vec::new(),
                    });
                    class_indices.insert(class, index);
                    index
                }
            };
            classes[class_index]
                .candidates
                .push(NaturalLoopConstantCandidate {
                    location: InstLocation {
                        block: *block,
                        index,
                    },
                    destination,
                    instruction: inst.clone(),
                });
        }
    }
    classes
}

fn legal_natural_loop_constants(
    cfg: &MachineCfgFacts,
    natural: &MachineNaturalLoop,
    raw_candidates: Vec<NaturalLoopConstantCandidate>,
    summaries: &BTreeMap<u32, VRegSummary>,
    stats: &mut MachineLoopInvariantStats,
) -> Vec<NaturalLoopConstantCandidate> {
    let mut candidates = Vec::new();
    for candidate in raw_candidates {
        let Some(summary) = summaries.get(&candidate.destination.raw()) else {
            stats.rejected_non_unique_def += 1;
            continue;
        };
        if summary.defs.as_slice() != [candidate.location] {
            stats.rejected_non_unique_def += 1;
            continue;
        }
        if summary.uses.is_empty()
            || summary
                .uses
                .iter()
                .any(|use_location| !natural.blocks.contains(&use_location.block))
        {
            stats.rejected_external_use += 1;
            continue;
        }
        if summary.uses.iter().any(|use_location| {
            if use_location.block == candidate.location.block {
                use_location.index <= candidate.location.index
            } else {
                !cfg.dominates(candidate.location.block, use_location.block)
            }
        }) {
            stats.rejected_use_order += 1;
            continue;
        }
        candidates.push(candidate);
    }
    candidates
}

fn apply_natural_loop_constant_class(
    function: &mut MachineFunction,
    preheader: MachineBlockId,
    natural: &MachineNaturalLoop,
    candidates: &[NaturalLoopConstantCandidate],
) -> bool {
    let Some(canonical) = candidates.first() else {
        return false;
    };
    for candidate in candidates.iter().skip(1) {
        replace_vreg_uses_in_blocks(
            function,
            &natural.blocks,
            candidate.destination,
            canonical.destination,
        );
    }

    let mut removals = BTreeMap::<MachineBlockId, BTreeSet<usize>>::new();
    for candidate in candidates {
        removals
            .entry(candidate.location.block)
            .or_default()
            .insert(candidate.location.index);
    }
    for (block, indices) in removals {
        let Some(data) = function.blocks.get_mut(block) else {
            return false;
        };
        data.insts = std::mem::take(&mut data.insts)
            .into_iter()
            .enumerate()
            .filter_map(|(index, inst)| (!indices.contains(&index)).then_some(inst))
            .collect();
    }

    let Some(preheader_data) = function.blocks.get_mut(preheader) else {
        return false;
    };
    let Some(insert_index) = preheader_data.insts.iter().position(MachineInst::is_branch) else {
        return false;
    };
    preheader_data
        .insts
        .insert(insert_index, canonical.instruction.clone());
    true
}

fn replace_vreg_uses_in_blocks(
    function: &mut MachineFunction,
    blocks: &BTreeSet<MachineBlockId>,
    from: MachineVRegId,
    to: MachineVRegId,
) {
    for block in blocks {
        let Some(data) = function.blocks.get_mut(*block) else {
            continue;
        };
        for inst in &mut data.insts {
            let opcode = inst.opcode;
            for index in 0..inst.operands.len() {
                if opcode.operand_role(index) != Some(OperandRole::Use) {
                    continue;
                }
                if matches!(
                    inst.operands.get(index),
                    Some(MachineOperand::Reg(MachineReg::Virt(actual))) if *actual == from
                ) {
                    inst.operands[index] = MachineOperand::reg(MachineReg::virt(to));
                }
            }
        }
    }
}

fn scalar_vreg_classes(function: &MachineFunction) -> BTreeMap<u32, RegClass> {
    function
        .vregs
        .iter()
        .filter_map(|(vreg, declaration)| {
            (declaration.bank == super::MachineRegBank::Scalar)
                .then_some((vreg.raw(), declaration.class))
        })
        .collect()
}

fn natural_loop_pressure_with_liveness(
    function: &MachineFunction,
    preheader: MachineBlockId,
    natural: &MachineNaturalLoop,
    liveness: &MachineLiveIntervals,
    vreg_classes: &BTreeMap<u32, RegClass>,
) -> MachineRegisterPressure {
    let mut peak = MachineRegisterPressure::default();
    for block in natural
        .blocks
        .iter()
        .copied()
        .chain(std::iter::once(preheader))
    {
        let Some(data) = function.blocks.get(block) else {
            continue;
        };
        let Some(block_liveness) = liveness.block_liveness.get(&block.raw()) else {
            continue;
        };
        peak.raise_to(block_register_pressure(
            &data.insts,
            &block_liveness.live_out,
            vreg_classes,
        ));
    }
    peak
}

fn count_divrem(function: &MachineFunction, natural: &MachineNaturalLoop) -> usize {
    natural
        .blocks
        .iter()
        .filter_map(|block| function.blocks.get(*block))
        .flat_map(|block| &block.insts)
        .filter(|inst| {
            matches!(
                inst.opcode,
                MachineOpcode::Rv(RvOpcode::Divw | RvOpcode::Remw)
            )
        })
        .count()
}

fn true_entry_insert_index(
    function: &MachineFunction,
    preheader: MachineBlockId,
    header: MachineBlockId,
) -> Option<usize> {
    let data = function.blocks.get(preheader)?;
    let (index, branch) = data
        .insts
        .iter()
        .enumerate()
        .rev()
        .find(|(_, inst)| inst.is_branch())?;
    let [
        MachineOperand::Reg(MachineReg::Phys(register)),
        MachineOperand::Block(target),
    ] = branch.operands.as_slice()
    else {
        return None;
    };
    (branch.opcode == MachineOpcode::Rv(RvOpcode::Jal) && *register == ZERO && *target == header)
        .then_some(index)
}

fn parse_invariant_divrem(
    function: &MachineFunction,
    block: MachineBlockId,
    index: usize,
    inst: &MachineInst,
) -> Option<InvariantDivRem> {
    let MachineOpcode::Rv(opcode @ (RvOpcode::Divw | RvOpcode::Remw)) = inst.opcode else {
        return None;
    };
    if !inst.implicit_uses.is_empty() || !inst.implicit_defs.is_empty() {
        return None;
    }
    let [
        MachineOperand::Reg(MachineReg::Virt(destination)),
        MachineOperand::Reg(MachineReg::Virt(numerator)),
        MachineOperand::Reg(MachineReg::Virt(divisor)),
    ] = inst.operands.as_slice()
    else {
        return None;
    };
    if [*destination, *numerator, *divisor]
        .into_iter()
        .any(|vreg| function.vregs.get(vreg).map(|decl| decl.ty) != Some(Some(MirType::I32)))
    {
        return None;
    }
    Some(InvariantDivRem {
        block,
        index,
        opcode,
        destination: *destination,
        numerator: *numerator,
        divisor: *divisor,
    })
}

fn divisor_is_invariant_at_true_entry(
    summaries: &BTreeMap<u32, VRegSummary>,
    divisor: MachineVRegId,
    natural: &MachineNaturalLoop,
    preheader: MachineBlockId,
    insert_index: usize,
) -> bool {
    let Some(summary) = summaries.get(&divisor.raw()) else {
        return false;
    };
    if summary.defs.is_empty() {
        return false;
    }
    summary.defs.iter().all(|definition| {
        !natural.blocks.contains(&definition.block)
            && (definition.block != preheader || definition.index < insert_index)
    })
}

fn find_shared_quotients(
    function: &mut MachineFunction,
    cfg: &MachineCfgFacts,
    natural: &MachineNaturalLoop,
    summaries: &BTreeMap<u32, VRegSummary>,
    candidates: &[InvariantDivRem],
) -> BTreeMap<(MachineBlockId, usize), SharedQuotientRole> {
    let [latch] = natural.latches.as_slice() else {
        return BTreeMap::new();
    };
    let Some(order) =
        cfg.topological_order_ignoring_edge(&natural.blocks, Some((*latch, natural.header)))
    else {
        return BTreeMap::new();
    };
    let block_order = order
        .into_iter()
        .enumerate()
        .map(|(index, block)| (block, index))
        .collect::<BTreeMap<_, _>>();
    let rank = |block: MachineBlockId, index: usize| {
        block_order
            .get(&block)
            .copied()
            .map(|block_index| (block_index, index))
    };
    let mut roles = BTreeMap::new();
    for remainder in candidates
        .iter()
        .filter(|candidate| candidate.opcode == RvOpcode::Remw)
    {
        if roles.contains_key(&(remainder.block, remainder.index)) {
            continue;
        }
        let Some(remainder_rank) = rank(remainder.block, remainder.index) else {
            continue;
        };
        let Some(numerator_summary) = summaries.get(&remainder.numerator.raw()) else {
            continue;
        };
        let sink = candidates
            .iter()
            .filter(|candidate| {
                candidate.opcode == RvOpcode::Divw
                    && candidate.numerator == remainder.numerator
                    && candidate.divisor == remainder.divisor
                    && !roles.contains_key(&(candidate.block, candidate.index))
                    && cfg.dominates(remainder.block, candidate.block)
            })
            .filter_map(|candidate| {
                let sink_rank = rank(candidate.block, candidate.index)?;
                (remainder_rank < sink_rank
                    && numerator_summary.defs.iter().all(|definition| {
                        if !natural.blocks.contains(&definition.block) {
                            return true;
                        }
                        let Some(definition_rank) = rank(definition.block, definition.index) else {
                            return false;
                        };
                        definition_rank <= remainder_rank || definition_rank >= sink_rank
                    }))
                .then_some((sink_rank, *candidate))
            })
            .min_by_key(|(sink_rank, _)| *sink_rank)
            .map(|(_, candidate)| candidate);
        let Some(sink) = sink else {
            continue;
        };
        let shared = add_i32_vreg(function, "loop.quotient.shared");
        roles.insert(
            (remainder.block, remainder.index),
            SharedQuotientRole::Producer(shared),
        );
        roles.insert(
            (sink.block, sink.index),
            SharedQuotientRole::Consumer(shared),
        );
    }
    roles
}

fn build_reciprocal_setup(
    function: &mut MachineFunction,
    divisor: MachineVRegId,
) -> ReciprocalSetup {
    let divisor_sign = add_i64_vreg(function, "loop.divisor.sign");
    let divisor_xor = add_i64_vreg(function, "loop.divisor.xor");
    let divisor_abs = add_i64_vreg(function, "loop.divisor.abs");
    let divisor_is_zero = add_i64_vreg(function, "loop.divisor.is_zero");
    let safe_divisor = add_i64_vreg(function, "loop.divisor.safe");
    let two_to_63_minus_one = add_i64_vreg(function, "loop.divisor.two_to_63_minus_one");
    let reciprocal_floor = add_i64_vreg(function, "loop.divisor.reciprocal.floor");
    let reciprocal = add_i64_vreg(function, "loop.divisor.reciprocal");
    // PERF: For `a = abs(i32)` and `d = max(abs(i32), 1)`, using
    // `M = ceil(2^63 / d)` makes `mulhu(2*a, M)` the exact unsigned quotient.
    // The upward-rounding error is below 2^-32, while a non-integral quotient
    // is at least 1/d >= 2^-31 below the next integer. This removes the
    // multiply-back and correction chain from every hot loop iteration.
    let instructions = vec![
        rv3(
            RvOpcode::Srai,
            divisor_sign,
            MachineReg::virt(divisor),
            MachineOperand::imm(31),
        ),
        rv3(
            RvOpcode::Xor,
            divisor_xor,
            MachineReg::virt(divisor),
            MachineOperand::reg(MachineReg::virt(divisor_sign)),
        ),
        rv3(
            RvOpcode::Sub,
            divisor_abs,
            MachineReg::virt(divisor_xor),
            MachineOperand::reg(MachineReg::virt(divisor_sign)),
        ),
        rv3(
            RvOpcode::Sltiu,
            divisor_is_zero,
            MachineReg::virt(divisor_abs),
            MachineOperand::imm(1),
        ),
        rv3(
            RvOpcode::Add,
            safe_divisor,
            MachineReg::virt(divisor_abs),
            MachineOperand::reg(MachineReg::virt(divisor_is_zero)),
        ),
        MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
            vec![
                MachineOperand::reg(MachineReg::virt(two_to_63_minus_one)),
                MachineOperand::imm(i64::MAX),
            ],
        ),
        rv3(
            RvOpcode::Divu,
            reciprocal_floor,
            MachineReg::virt(two_to_63_minus_one),
            MachineOperand::reg(MachineReg::virt(safe_divisor)),
        ),
        rv3(
            RvOpcode::Addi,
            reciprocal,
            MachineReg::virt(reciprocal_floor),
            MachineOperand::imm(1),
        ),
    ];
    ReciprocalSetup {
        values: ReciprocalSetupValues { reciprocal },
        instructions,
    }
}

fn build_divrem_replacement(
    function: &mut MachineFunction,
    candidate: InvariantDivRem,
    setup: ReciprocalSetupValues,
    shared_role: Option<SharedQuotientRole>,
) -> Option<Vec<MachineInst>> {
    if let Some(SharedQuotientRole::Consumer(shared)) = shared_role {
        if candidate.opcode != RvOpcode::Divw {
            return None;
        }
        let divisor_is_zero = add_i64_vreg(function, "loop.divisor.is_zero.shared");
        let zero_mask = add_i64_vreg(function, "loop.divisor.zero_mask.shared");
        let quotient_or_zero = add_i64_vreg(function, "loop.quotient.divzero.shared");
        return Some(vec![
            rv3(
                RvOpcode::Sltiu,
                divisor_is_zero,
                MachineReg::virt(candidate.divisor),
                MachineOperand::imm(1),
            ),
            rv3(
                RvOpcode::Sub,
                zero_mask,
                MachineReg::phys(ZERO),
                MachineOperand::reg(MachineReg::virt(divisor_is_zero)),
            ),
            rv3(
                RvOpcode::Or,
                quotient_or_zero,
                MachineReg::virt(shared),
                MachineOperand::reg(MachineReg::virt(zero_mask)),
            ),
            rv3(
                RvOpcode::Addw,
                candidate.destination,
                MachineReg::virt(quotient_or_zero),
                MachineOperand::reg(MachineReg::phys(ZERO)),
            ),
        ]);
    }
    let divisor_sign = add_i64_vreg(function, "loop.divisor.sign.local");
    let numerator_sign = add_i64_vreg(function, "loop.numerator.sign");
    let numerator_xor = add_i64_vreg(function, "loop.numerator.xor");
    let numerator_abs = add_i64_vreg(function, "loop.numerator.abs");
    let doubled_numerator = add_i64_vreg(function, "loop.numerator.doubled");
    let quotient_abs = add_i64_vreg(function, "loop.quotient.abs");
    let quotient_sign = add_i64_vreg(function, "loop.quotient.sign");
    let quotient_xor = add_i64_vreg(function, "loop.quotient.xor");
    let quotient_signed = add_i64_vreg(function, "loop.quotient.signed");
    let mut instructions = vec![
        rv3(
            RvOpcode::Srai,
            divisor_sign,
            MachineReg::virt(candidate.divisor),
            MachineOperand::imm(31),
        ),
        rv3(
            RvOpcode::Srai,
            numerator_sign,
            MachineReg::virt(candidate.numerator),
            MachineOperand::imm(31),
        ),
        rv3(
            RvOpcode::Xor,
            numerator_xor,
            MachineReg::virt(candidate.numerator),
            MachineOperand::reg(MachineReg::virt(numerator_sign)),
        ),
        rv3(
            RvOpcode::Sub,
            numerator_abs,
            MachineReg::virt(numerator_xor),
            MachineOperand::reg(MachineReg::virt(numerator_sign)),
        ),
        rv3(
            RvOpcode::Slli,
            doubled_numerator,
            MachineReg::virt(numerator_abs),
            MachineOperand::imm(1),
        ),
        rv3(
            RvOpcode::Mulhu,
            quotient_abs,
            MachineReg::virt(doubled_numerator),
            MachineOperand::reg(MachineReg::virt(setup.reciprocal)),
        ),
        rv3(
            RvOpcode::Xor,
            quotient_sign,
            MachineReg::virt(numerator_sign),
            MachineOperand::reg(MachineReg::virt(divisor_sign)),
        ),
        rv3(
            RvOpcode::Xor,
            quotient_xor,
            MachineReg::virt(quotient_abs),
            MachineOperand::reg(MachineReg::virt(quotient_sign)),
        ),
        rv3(
            RvOpcode::Sub,
            quotient_signed,
            MachineReg::virt(quotient_xor),
            MachineOperand::reg(MachineReg::virt(quotient_sign)),
        ),
    ];
    match candidate.opcode {
        RvOpcode::Divw => {
            let divisor_is_zero = add_i64_vreg(function, "loop.divisor.is_zero.local");
            let zero_mask = add_i64_vreg(function, "loop.divisor.zero_mask.local");
            let quotient_or_zero = add_i64_vreg(function, "loop.quotient.divzero");
            instructions.push(rv3(
                RvOpcode::Sltiu,
                divisor_is_zero,
                MachineReg::virt(candidate.divisor),
                MachineOperand::imm(1),
            ));
            instructions.push(rv3(
                RvOpcode::Sub,
                zero_mask,
                MachineReg::phys(ZERO),
                MachineOperand::reg(MachineReg::virt(divisor_is_zero)),
            ));
            instructions.push(rv3(
                RvOpcode::Or,
                quotient_or_zero,
                MachineReg::virt(quotient_signed),
                MachineOperand::reg(MachineReg::virt(zero_mask)),
            ));
            instructions.push(rv3(
                RvOpcode::Addw,
                candidate.destination,
                MachineReg::virt(quotient_or_zero),
                MachineOperand::reg(MachineReg::phys(ZERO)),
            ));
        }
        RvOpcode::Remw => {
            let quotient_i32 = match shared_role {
                Some(SharedQuotientRole::Producer(shared)) => shared,
                Some(SharedQuotientRole::Consumer(_)) | None => {
                    add_i32_vreg(function, "loop.quotient.i32")
                }
            };
            let product_i32 = add_i32_vreg(function, "loop.remainder.product");
            instructions.push(rv3(
                RvOpcode::Addw,
                quotient_i32,
                MachineReg::virt(quotient_signed),
                MachineOperand::reg(MachineReg::phys(ZERO)),
            ));
            instructions.push(rv3(
                RvOpcode::Mulw,
                product_i32,
                MachineReg::virt(quotient_i32),
                MachineOperand::reg(MachineReg::virt(candidate.divisor)),
            ));
            instructions.push(rv3(
                RvOpcode::Subw,
                candidate.destination,
                MachineReg::virt(candidate.numerator),
                MachineOperand::reg(MachineReg::virt(product_i32)),
            ));
        }
        _ => return None,
    }
    Some(instructions)
}

fn add_i64_vreg(function: &mut MachineFunction, name: &str) -> MachineVRegId {
    function.add_vreg(RegClass::Int, None, Some(name.to_string()))
}

fn add_i32_vreg(function: &mut MachineFunction, name: &str) -> MachineVRegId {
    function.add_vreg(RegClass::Int, Some(MirType::I32), Some(name.to_string()))
}

fn rv3(
    opcode: RvOpcode,
    destination: MachineVRegId,
    lhs: MachineReg,
    rhs: MachineOperand,
) -> MachineInst {
    MachineInst::new(
        MachineOpcode::Rv(opcode),
        vec![
            MachineOperand::reg(MachineReg::virt(destination)),
            MachineOperand::reg(lhs),
            rhs,
        ],
    )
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
    large_integer_materialization_value(function, inst).map(|(destination, _)| destination)
}

fn large_integer_materialization_value(
    function: &MachineFunction,
    inst: &MachineInst,
) -> Option<(MachineVRegId, i64)> {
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
    Some((*vreg, *immediate))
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

fn machine_loop_region(
    function: &MachineFunction,
    cfg: &MachineCfgFacts,
    body: MachineBlockId,
) -> Option<MachineLoopRegion> {
    if cfg.successors(body).contains(&body) {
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
    cfg.unique_split_copy_latch(function, body)
        .map(|split_latch| MachineLoopRegion {
            body,
            split_latch: Some(split_latch),
        })
}

fn combined_pressure(
    preheader_insts: &[MachineInst],
    preheader_live_out: &BTreeSet<u32>,
    loop_blocks: &[(MachineBlockId, Vec<MachineInst>, BTreeSet<u32>)],
    vreg_classes: &BTreeMap<u32, RegClass>,
) -> MachineRegisterPressure {
    let mut peak = block_register_pressure(preheader_insts, preheader_live_out, vreg_classes);
    for (_, insts, live_out) in loop_blocks {
        let block = block_register_pressure(insts, live_out, vreg_classes);
        peak.raise_to(block);
    }
    peak
}

#[cfg(test)]
mod invariant_divisor_tests {
    fn reciprocal_divrem_model(numerator: i32, divisor: i32) -> (i32, i32) {
        let abs_i32 = |value: i32| {
            if value < 0 {
                (value as u32).wrapping_neg() as u64
            } else {
                value as u64
            }
        };
        let numerator_abs = abs_i32(numerator);
        let divisor_abs = abs_i32(divisor);
        let safe_divisor = divisor_abs.max(1);
        let reciprocal = (i64::MAX as u64) / safe_divisor + 1;
        // PERF: `numerator_abs <= 2^31` and `safe_divisor <= 2^31`.
        // Rounding `2^63 / safe_divisor` upward perturbs the exact quotient by
        // less than 2^-32, while a non-integral i32 quotient is at least
        // 2^-31 below the next integer. The high half is therefore the exact
        // floor quotient, with no per-use multiply-back correction.
        let quotient_abs = (((numerator_abs * 2) as u128 * reciprocal as u128) >> 64) as u64;
        let mut quotient_bits = quotient_abs as u32;
        if (numerator < 0) ^ (divisor < 0) {
            quotient_bits = quotient_bits.wrapping_neg();
        }
        let quotient = if divisor == 0 {
            -1
        } else {
            quotient_bits as i32
        };
        let remainder = numerator.wrapping_sub(quotient.wrapping_mul(divisor));
        (quotient, remainder)
    }

    fn rv64_divrem_expected(numerator: i32, divisor: i32) -> (i32, i32) {
        if divisor == 0 {
            return (-1, numerator);
        }
        if numerator == i32::MIN && divisor == -1 {
            return (i32::MIN, 0);
        }
        (numerator / divisor, numerator % divisor)
    }

    #[test]
    fn reciprocal_divrem_matches_rv64_edges_and_random_i32_values() {
        let edges = [i32::MIN, i32::MIN + 1, -1, 0, 1, i32::MAX - 1, i32::MAX];
        for numerator in edges {
            for divisor in edges {
                assert_eq!(
                    reciprocal_divrem_model(numerator, divisor),
                    rv64_divrem_expected(numerator, divisor),
                    "n={numerator}, d={divisor}"
                );
            }
        }

        let mut state = 0x7c4a_7f9d_1234_5678_u64;
        for _ in 0..100_000 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let numerator = state as i32;
            state = state.rotate_left(29).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            let divisor = state as i32;
            assert_eq!(
                reciprocal_divrem_model(numerator, divisor),
                rv64_divrem_expected(numerator, divisor),
                "n={numerator}, d={divisor}"
            );
        }
    }
}
