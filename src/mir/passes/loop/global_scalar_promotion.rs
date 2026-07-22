use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};

use crate::error::CompileError;
use crate::hir::symbol::SymbolId;
use crate::hir::types::ScalarType;
use crate::mir::analysis::alias::{AliasFacts, AliasResult, MemoryKey};
use crate::mir::analysis::memory_ssa::{
    MemoryAccessKind, MemoryLocation, MemoryPhiIncoming, MemorySsaLite, ReachingMemoryDef,
};
use crate::mir::analysis::{Cfg, DominatorTree, NaturalLoop};
use crate::mir::core::cfg::{EdgeRef, replace_edge_slot, rewrite_targets, terminator_edges};
use crate::mir::core::loop_shape::unique_goto_preheader;
use crate::mir::core::visit::{visit_statement_use_locals, visit_terminator_use_locals};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::counters::PassCounters;
use crate::mir::passes::framework::{
    AnalysisSnapshot, AnalysisUsage, ChangeSet, FunctionPassDriver, PassInfo,
};
use crate::mir::{
    BasicBlock, BasicBlockId, LocalDecl, LocalId, LocalKind, MirBinaryOp, MirFunction, MirGlobal,
    MirProgram, MirType, Operand, Place, Rvalue, Statement, Terminator,
};

const MAX_PEELED_GUARD_BLOCKS: usize = 6;
const MAX_PEELED_GUARD_STATEMENTS: usize = 16;
const MAX_PEELED_GUARD_EDGES: usize = 12;

/// Promotes one repeatedly accessed scalar global into a loop-carried local.
///
/// The pass runs once after the loop fixed point. Keeping the one-key pressure
/// cap outside that fixed point prevents a later round from promoting a second
/// global and silently extending another live range through the same loop.
pub struct LoopScalarGlobalPromotion;

impl MirPass for LoopScalarGlobalPromotion {
    fn info(&self) -> PassInfo {
        PassInfo::disabled_by(
            "loop-global-promotion",
            "STARLIGHT_DISABLE_LOOP_GLOBAL_PROMOTION",
        )
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        let globals = program.globals.clone();
        FunctionPassDriver::new(
            self.info(),
            AnalysisUsage {
                alias: true,
                memory: true,
                ..AnalysisUsage::loops()
            },
        )
        .run(program, ctx, |function, analyses, counters| {
            optimize_function(function, &globals, analyses, counters)
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PreheaderPlan {
    Existing(BasicBlockId),
    CreateForEntry,
}

#[derive(Debug, Clone)]
struct PromotionPlan {
    header: BasicBlockId,
    loop_blocks: Vec<BasicBlockId>,
    exits: Vec<BasicBlockId>,
    preheader: PreheaderPlan,
    candidate: Candidate,
    boundary: BoundaryPlan,
}

#[derive(Debug, Clone)]
enum BoundaryPlan {
    /// Every entry reaches both the seed read and a target write before exit.
    /// The compact preheader-load / dedicated-exit-store form is therefore
    /// profitable without cloning the loop guard.
    Guaranteed,
    /// The first-iteration guard is specialized into a clean copy. Only an
    /// edge which is proven to reach a target write may enter the active loop.
    Guarded(GuardedEntryPlan),
    /// A direct-global MemoryPhi is carried in one local from an existing
    /// preheader read through a dedicated exit's final normalization.
    MemoryPhiRegion(MemoryPhiRegionPlan),
}

#[derive(Debug, Clone)]
struct MemoryPhiRegionPlan {
    preheader: BasicBlockId,
    seed_before_statement: usize,
    exit: BasicBlockId,
    commit_statement: usize,
    guarded: GuardedEntryPlan,
}

#[derive(Debug, Clone)]
struct GuardedEntryPlan {
    activation: BasicBlockId,
    guard_blocks: Vec<BasicBlockId>,
    seed: GuardSeed,
    active_exit_edges: Vec<EdgeRef>,
}

#[derive(Debug, Clone)]
enum GuardSeed {
    /// The first dominating read is itself a cloneable guard block. Seeding
    /// its clone replaces that baseline read without charging earlier exits.
    ActivationClone,
    /// The activation is a productive body whose first target read precedes a
    /// direct write. Incoming productive guard slots share one seed block,
    /// while clean slots retain direct exits.
    ActivationEdges(Vec<EdgeRef>),
    /// The productive edge reaches a full direct target definition. Rewriting
    /// that definition initializes the promoted local without a boundary
    /// load; the cloned guard keeps the zero-trip edge completely clean.
    DefinitionEdges {
        statement: usize,
        edges: Vec<EdgeRef>,
    },
}

#[derive(Debug, Clone, Copy)]
enum GuardSeedRequest {
    ReadActivationClone,
    ReadActivationEdges,
    Definition { statement: usize },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DefinitionSeedRejection {
    ReadBeforeDefinition,
    NotDominating,
    Nonconstant,
    ReplayUnstable,
    Guard,
}

#[derive(Debug, Clone, Copy)]
struct DefinitionSeed {
    block: BasicBlockId,
    statement: usize,
}

#[derive(Debug, Clone, Copy)]
struct Candidate {
    symbol: SymbolId,
    scalar: ScalarType,
    reads: usize,
    writes: usize,
    must_reads: usize,
    must_writes: usize,
}

impl Candidate {
    fn total_accesses(self) -> usize {
        self.reads + self.writes
    }

    fn must_accesses(self) -> usize {
        self.must_reads + self.must_writes
    }

    fn is_single_recurrence(self) -> bool {
        self.reads == 1 && self.writes == 1 && self.must_reads == 1 && self.must_writes == 1
    }
}

fn optimize_function(
    function: &mut MirFunction,
    globals: &[MirGlobal],
    analyses: &AnalysisSnapshot,
    counters: &mut PassCounters,
) -> Result<ChangeSet, CompileError> {
    if !analyses.memory().is_complete() {
        counters.inc("rejected_incomplete_memory_ssa");
        return Ok(ChangeSet::none());
    }

    let mut header_counts = HashMap::<u32, usize>::new();
    for natural_loop in &analyses.loops().loops {
        *header_counts.entry(natural_loop.header.raw()).or_default() += 1;
    }

    let mut plans = Vec::new();
    for natural_loop in &analyses.loops().loops {
        counters.inc("loops_seen");
        if header_counts
            .get(&natural_loop.header.raw())
            .copied()
            .unwrap_or(0)
            != 1
        {
            counters.inc("rejected_multiple_latches");
            continue;
        }
        if let Some(plan) = plan_loop(
            function,
            globals,
            analyses.cfg(),
            analyses.dom(),
            analyses.alias(),
            analyses.memory(),
            natural_loop,
            counters,
        ) {
            plans.push(plan);
        }
    }

    // PERF: A must-execute access is paid on every productive iteration.
    // Prefer it over mutually exclusive static accesses, then use stable IR
    // identifiers only as deterministic tie-breakers; source names never
    // participate in profitability.
    plans.sort_by(compare_plans);
    let Some(plan) = plans.into_iter().next() else {
        return Ok(ChangeSet::none());
    };

    let created_preheader = matches!(plan.preheader, PreheaderPlan::CreateForEntry);
    counters.add("promoted_reads", plan.candidate.reads);
    counters.add("promoted_writes", plan.candidate.writes);
    counters.add("writeback_exits", plan.exits.len());
    if let BoundaryPlan::Guarded(guarded) = &plan.boundary {
        counters.inc("guarded_promotions");
        counters.add("peeled_guard_blocks", guarded.guard_blocks.len());
        match &guarded.seed {
            GuardSeed::ActivationEdges(edges) => {
                counters.add("activation_seed_edges", edges.len());
            }
            GuardSeed::DefinitionEdges { edges, .. } => {
                counters.inc("definition_seeded_promotions");
                counters.add("definition_seed_edges", edges.len());
            }
            GuardSeed::ActivationClone => {}
        }
    }
    if let BoundaryPlan::MemoryPhiRegion(region) = &plan.boundary {
        // PERF: Relative to the guarded 1R+1W lowering, the regional form
        // reuses one already-paid preheader read and keeps the loop value live
        // through the exit normalization. That removes two boundary loads and
        // one intermediate writeback in the generated RV64GC path.
        counters.inc("memory_phi_regions");
        counters.add("coalesced_boundary_loads", 2);
        counters.inc("coalesced_boundary_stores");
        counters.add("peeled_guard_blocks", region.guarded.guard_blocks.len());
    }
    counters.inc("promoted_globals");
    let changed_cfg = apply_plan(function, &plan)?;

    let change = ChangeSet::memory().union(ChangeSet::locals());
    Ok(if created_preheader || changed_cfg {
        change.union(ChangeSet::cfg())
    } else {
        change
    })
}

fn compare_plans(lhs: &PromotionPlan, rhs: &PromotionPlan) -> Ordering {
    rhs.candidate
        .must_accesses()
        .cmp(&lhs.candidate.must_accesses())
        .then(rhs.candidate.must_reads.cmp(&lhs.candidate.must_reads))
        .then(
            rhs.candidate
                .total_accesses()
                .cmp(&lhs.candidate.total_accesses()),
        )
        .then(lhs.loop_blocks.len().cmp(&rhs.loop_blocks.len()))
        .then(lhs.header.raw().cmp(&rhs.header.raw()))
        .then(lhs.candidate.symbol.raw().cmp(&rhs.candidate.symbol.raw()))
}

#[allow(clippy::too_many_arguments)]
fn plan_loop(
    function: &MirFunction,
    globals: &[MirGlobal],
    cfg: &Cfg,
    doms: &DominatorTree,
    alias: &AliasFacts,
    memory: &MemorySsaLite,
    natural_loop: &NaturalLoop,
    counters: &mut PassCounters,
) -> Option<PromotionPlan> {
    let loop_blocks = natural_loop.blocks.iter().copied().collect::<HashSet<_>>();
    let preheader = preheader_plan(function, cfg, natural_loop, &loop_blocks)?;

    // A return inside the loop has no CFG successor on which to place the
    // required writeback. This first slice rejects it rather than duplicating
    // stores into arbitrary terminator blocks.
    if loop_blocks.iter().any(|block| {
        function
            .blocks
            .get(*block)
            .is_none_or(|block| matches!(block.terminator, Terminator::Return(_)))
    }) {
        return None;
    }

    let exits = dedicated_exits(cfg, &loop_blocks)?;
    let existing_preheader = match preheader {
        PreheaderPlan::Existing(block) => Some(block),
        PreheaderPlan::CreateForEntry => None,
    };
    if exits.iter().any(|exit| {
        outside_reaches_loop_without_preheader(cfg, *exit, &loop_blocks, existing_preheader)
    }) {
        return None;
    }

    let mut candidates = globals
        .iter()
        .filter_map(|global| {
            let scalar = (global.object.is_none())
                .then(|| global.ty.scalar())
                .flatten()?;
            analyze_candidate(
                function,
                alias,
                memory,
                doms,
                natural_loop,
                &loop_blocks,
                global.symbol,
                scalar,
            )
        })
        .collect::<Vec<_>>();
    candidates.sort_by(compare_candidates);
    let (candidate, boundary) = candidates.into_iter().find_map(|candidate| {
        let boundary = plan_boundary(
            function,
            cfg,
            doms,
            alias,
            memory,
            natural_loop,
            &loop_blocks,
            &exits,
            preheader,
            candidate,
            counters,
        )?;
        Some((candidate, boundary))
    })?;

    Some(PromotionPlan {
        header: natural_loop.header,
        loop_blocks: natural_loop.blocks.clone(),
        exits,
        preheader,
        candidate,
        boundary,
    })
}

#[allow(clippy::too_many_arguments)]
fn plan_boundary(
    function: &MirFunction,
    cfg: &Cfg,
    doms: &DominatorTree,
    alias: &AliasFacts,
    memory: &MemorySsaLite,
    natural_loop: &NaturalLoop,
    loop_blocks: &HashSet<BasicBlockId>,
    exits: &[BasicBlockId],
    preheader: PreheaderPlan,
    candidate: Candidate,
    counters: &mut PassCounters,
) -> Option<BoundaryPlan> {
    let target = MemoryKey::Global(candidate.symbol.raw());
    let mut access_blocks = HashSet::new();
    let mut read_blocks = HashSet::new();
    for access in memory.accesses() {
        let block = memory_location_block(access.location);
        if !loop_blocks.contains(&block) {
            continue;
        }
        match &access.kind {
            MemoryAccessKind::Use { key, .. } if key.as_ref() == Some(&target) => {
                access_blocks.insert(block);
                read_blocks.insert(block);
            }
            MemoryAccessKind::Def { key, .. } if key.as_ref() == Some(&target) => {
                access_blocks.insert(block);
            }
            MemoryAccessKind::Use { .. } | MemoryAccessKind::Def { .. } => {}
        }
    }

    let Some(write_blocks) =
        direct_target_write_blocks(function, loop_blocks, candidate.symbol, candidate.writes)
    else {
        counters.inc("rejected_non_direct_target_write");
        return None;
    };

    let active_exit_edges = loop_exit_edges(function, loop_blocks)?;

    // PERF: A productive path whose first target access is a full definition
    // already has the value needed to seed the scalar recurrence. Reusing that
    // definition avoids both the boundary load and every steady-state global
    // access; the cloned header still leaves the zero-trip path untouched.
    match plan_definition_seeded_entry(
        function,
        cfg,
        doms,
        memory,
        natural_loop,
        loop_blocks,
        &access_blocks,
        &write_blocks,
        preheader,
        candidate.symbol,
        &target,
        active_exit_edges.clone(),
    ) {
        Ok(guarded) => return Some(BoundaryPlan::Guarded(guarded)),
        Err(DefinitionSeedRejection::ReadBeforeDefinition) => {
            counters.inc("rejected_definition_seed_read_before_def");
        }
        Err(DefinitionSeedRejection::NotDominating) => {
            counters.inc("rejected_definition_seed_not_dominating");
        }
        Err(DefinitionSeedRejection::Nonconstant) => {
            counters.inc("rejected_definition_seed_nonconstant");
        }
        Err(DefinitionSeedRejection::ReplayUnstable) => {
            counters.inc("rejected_definition_seed_replay_unstable");
        }
        Err(DefinitionSeedRejection::Guard) => {
            counters.inc("rejected_definition_seed_guard");
        }
    }

    // A single seed block keeps the promoted local initialized on every path
    // that can subsequently access the target. Unknown or multi-frontier
    // shapes are rejected instead of introducing a runtime initialized flag.
    let activation = read_blocks
        .into_iter()
        .filter(|block| {
            access_blocks
                .iter()
                .all(|access| doms.dominates(*block, *access))
        })
        .min_by_key(|block| block.raw());
    let Some(activation) = activation else {
        counters.inc("rejected_no_seed_dominator");
        return None;
    };

    let seed_on_every_exit = active_exit_edges
        .iter()
        .all(|edge| doms.dominates(activation, edge.from));
    let writes_before_every_exit =
        !reaches_exit_without_target_write(cfg, loop_blocks, &write_blocks, natural_loop.header);
    let single_recurrence = candidate.is_single_recurrence();
    if !single_recurrence && seed_on_every_exit && writes_before_every_exit {
        return Some(BoundaryPlan::Guaranteed);
    }

    // PERF: When the first target read and a direct write share a productive
    // activation block, seeding its incoming edge replaces the first load and
    // removes every steady-state load/store pair. This edge form is mandatory
    // for 1R+1W recurrences and also avoids cloning a higher-reuse productive
    // block such as crypto's 2R+1W state update. Zero-trip guard slots remain
    // clean because they never reach the seed.
    let seed_on_activation_edges = activation != natural_loop.header
        && write_blocks.contains(&activation)
        && activation_target_read_precedes_write(memory, &target, activation);
    if single_recurrence && !seed_on_activation_edges {
        counters.inc("rejected_single_recurrence_boundary");
        return None;
    }

    let guarded = plan_guarded_entry(
        function,
        cfg,
        doms,
        natural_loop.header,
        activation,
        loop_blocks,
        &access_blocks,
        &write_blocks,
        active_exit_edges,
        if seed_on_activation_edges {
            GuardSeedRequest::ReadActivationEdges
        } else {
            GuardSeedRequest::ReadActivationClone
        },
    );
    let Some(guarded) = guarded else {
        counters.inc("rejected_no_guarded_entry");
        return None;
    };

    // `exits` was already checked for dedicated and non-reentering shape.
    // Retaining that gate keeps every clean clone outside the active loop and
    // guarantees that a later re-entry passes through the peeled seed again.
    if exits.is_empty() {
        counters.inc("rejected_no_exit");
        return None;
    }

    // PERF: Preserve the same cloned first-iteration guard that exposes the
    // post-first modular recurrence to the late closed-form pass. The regional
    // variant changes only where the scalar value is seeded and committed; it
    // must not turn that O(1) summary back into a dynamic recurrence loop.
    if single_recurrence {
        if let Some(region) = plan_memory_phi_region(
            function,
            cfg,
            alias,
            memory,
            natural_loop,
            loop_blocks,
            exits,
            preheader,
            candidate.symbol,
            &target,
            guarded.clone(),
            counters,
        ) {
            return Some(BoundaryPlan::MemoryPhiRegion(region));
        }
        counters.inc("rejected_memory_phi_region");
    }
    Some(BoundaryPlan::Guarded(guarded))
}

#[allow(clippy::too_many_arguments)]
fn plan_memory_phi_region(
    function: &MirFunction,
    cfg: &Cfg,
    alias: &AliasFacts,
    memory: &MemorySsaLite,
    natural_loop: &NaturalLoop,
    loop_blocks: &HashSet<BasicBlockId>,
    exits: &[BasicBlockId],
    preheader: PreheaderPlan,
    symbol: SymbolId,
    target: &MemoryKey,
    guarded: GuardedEntryPlan,
    counters: &mut PassCounters,
) -> Option<MemoryPhiRegionPlan> {
    // The regional form seeds before the cloned guard and therefore consumes
    // the edge-seeded recurrence plan instead of materializing its seed block.
    // Keep this invariant explicit so a future guarded-plan extension cannot
    // accidentally route an uninitialized promoted local into the loop.
    if !matches!(&guarded.seed, GuardSeed::ActivationEdges(_)) {
        counters.inc("region_rejected_non_edge_seed");
        return None;
    }
    let PreheaderPlan::Existing(preheader) = preheader else {
        counters.inc("region_rejected_synthetic_preheader");
        return None;
    };
    let [exit] = exits else {
        counters.inc("region_rejected_exit_count");
        return None;
    };
    let exit_predecessors = cfg.predecessors(*exit);
    if exit_predecessors.len() != 1 || exit_predecessors[0] != natural_loop.header {
        counters.inc("region_rejected_exit_predecessor");
        return None;
    }

    let Some(header_state) = memory.in_state(natural_loop.header) else {
        counters.inc("region_rejected_missing_header_state");
        return None;
    };
    let ReachingMemoryDef::Phi(phi_id) = header_state.key(target) else {
        counters.inc("region_rejected_header_non_phi");
        return None;
    };
    let Some(phi) = memory.phi(phi_id) else {
        counters.inc("region_rejected_missing_phi");
        return None;
    };
    if phi.block != natural_loop.header || phi.key.as_ref() != Some(target) {
        counters.inc("region_rejected_phi_identity");
        return None;
    }

    let mut preheader_definition = None;
    let mut has_loop_incoming = false;
    for (source, definition) in &phi.incomings {
        if *definition == ReachingMemoryDef::Unknown {
            counters.inc("region_rejected_unknown_phi_incoming");
            return None;
        }
        match source {
            MemoryPhiIncoming::Block(block) if *block == preheader => {
                if preheader_definition.replace(*definition).is_some() {
                    counters.inc("region_rejected_duplicate_preheader_incoming");
                    return None;
                }
            }
            MemoryPhiIncoming::Block(block) if loop_blocks.contains(block) => {
                has_loop_incoming = true;
            }
            MemoryPhiIncoming::Entry | MemoryPhiIncoming::Block(_) => {
                counters.inc("region_rejected_foreign_phi_incoming");
                return None;
            }
        }
    }
    let Some(preheader_definition) = preheader_definition else {
        counters.inc("region_rejected_missing_preheader_incoming");
        return None;
    };
    if !has_loop_incoming || header_state.unknown() == ReachingMemoryDef::Unknown {
        counters.inc("region_rejected_incomplete_phi");
        return None;
    }

    let Some((seed_before_statement, seed_unknown)) = plan_memory_phi_preheader_seed(
        function,
        alias,
        memory,
        preheader,
        symbol,
        target,
        preheader_definition,
        counters,
    ) else {
        counters.inc("region_rejected_preheader_seed");
        return None;
    };
    if !unknown_channel_is_transparent_loop_phi(
        memory,
        header_state.unknown(),
        seed_unknown,
        natural_loop.header,
        preheader,
        loop_blocks,
    ) {
        counters.inc("region_rejected_unknown_channel");
        return None;
    }
    let Some(commit_statement) = plan_memory_phi_exit_commit(
        function,
        alias,
        memory,
        *exit,
        symbol,
        target,
        ReachingMemoryDef::Phi(phi_id),
        header_state.unknown(),
    ) else {
        counters.inc("region_rejected_exit_commit");
        return None;
    };

    Some(MemoryPhiRegionPlan {
        preheader,
        seed_before_statement,
        exit: *exit,
        commit_statement,
        guarded,
    })
}

#[allow(clippy::too_many_arguments)]
fn plan_memory_phi_preheader_seed(
    function: &MirFunction,
    alias: &AliasFacts,
    memory: &MemorySsaLite,
    preheader: BasicBlockId,
    symbol: SymbolId,
    target: &MemoryKey,
    expected_definition: ReachingMemoryDef,
    counters: &mut PassCounters,
) -> Option<(usize, ReachingMemoryDef)> {
    let Some(block) = function.blocks.get(preheader) else {
        counters.inc("region_seed_missing_block");
        return None;
    };
    let mut seed_statement = None;
    let mut seed_unknown = None;
    let mut target_uses = 0usize;

    for access in memory.accesses() {
        if memory_location_block(access.location) != preheader {
            continue;
        }
        match &access.kind {
            MemoryAccessKind::Use {
                key: Some(key),
                stamp,
            } if key == target => {
                let MemoryLocation::Statement { index, .. } = access.location else {
                    counters.inc("region_seed_non_statement_use");
                    return None;
                };
                if stamp.key != Some(expected_definition) {
                    counters.inc("region_seed_exact_stamp_mismatch");
                    return None;
                }
                target_uses += 1;
                if seed_statement.replace(index).is_some() {
                    counters.inc("region_seed_multiple_target_uses");
                    return None;
                }
                seed_unknown = Some(stamp.unknown);
            }
            MemoryAccessKind::Use { key: Some(key), .. }
            | MemoryAccessKind::Def { key: Some(key), .. }
                if alias.keys_alias(target, key) == AliasResult::NoAlias => {}
            MemoryAccessKind::Use { .. } | MemoryAccessKind::Def { .. } => {
                counters.inc("region_seed_may_alias_access");
                return None;
            }
        }
    }

    let Some(seed_statement) = seed_statement else {
        counters.inc("region_seed_missing_target_use");
        return None;
    };
    let Some(statement) = block.statements.get(seed_statement) else {
        counters.inc("region_seed_invalid_statement");
        return None;
    };
    if target_uses != 1 || direct_global_reads_in_statement(statement, symbol) != 1 {
        counters.inc("region_seed_non_direct_target_use");
        return None;
    }
    Some((seed_statement, seed_unknown?))
}

fn unknown_channel_is_transparent_loop_phi(
    memory: &MemorySsaLite,
    header_definition: ReachingMemoryDef,
    preheader_definition: ReachingMemoryDef,
    header: BasicBlockId,
    preheader: BasicBlockId,
    loop_blocks: &HashSet<BasicBlockId>,
) -> bool {
    if header_definition == preheader_definition {
        return true;
    }
    let ReachingMemoryDef::Phi(phi_id) = header_definition else {
        return false;
    };
    let Some(phi) = memory.phi(phi_id) else {
        return false;
    };
    if phi.block != header || phi.key.is_some() {
        return false;
    }

    let mut has_preheader = false;
    let mut has_backedge = false;
    for (source, definition) in &phi.incomings {
        match source {
            MemoryPhiIncoming::Block(block) if *block == preheader => {
                has_preheader = true;
                if *definition != preheader_definition {
                    return false;
                }
            }
            MemoryPhiIncoming::Block(block) if loop_blocks.contains(block) => {
                has_backedge = true;
                // No admitted loop statement clobbers the unknown channel, so
                // a transparent backedge must carry the header Phi unchanged.
                if *definition != header_definition {
                    return false;
                }
            }
            MemoryPhiIncoming::Entry | MemoryPhiIncoming::Block(_) => return false,
        }
    }
    has_preheader && has_backedge
}

#[allow(clippy::too_many_arguments)]
fn plan_memory_phi_exit_commit(
    function: &MirFunction,
    alias: &AliasFacts,
    memory: &MemorySsaLite,
    exit: BasicBlockId,
    symbol: SymbolId,
    target: &MemoryKey,
    expected_definition: ReachingMemoryDef,
    expected_unknown: ReachingMemoryDef,
) -> Option<usize> {
    let block = function.blocks.get(exit)?;
    let mut target_use_statement = None;
    let mut target_write_statement = None;

    for access in memory.accesses() {
        if memory_location_block(access.location) != exit {
            continue;
        }
        match &access.kind {
            MemoryAccessKind::Use {
                key: Some(key),
                stamp,
            } if key == target => {
                let MemoryLocation::Statement { index, .. } = access.location else {
                    return None;
                };
                if target_use_statement.replace(index).is_some()
                    || stamp.key != Some(expected_definition)
                    || stamp.unknown != expected_unknown
                {
                    return None;
                }
            }
            MemoryAccessKind::Def { key: Some(key), .. } if key == target => {
                let MemoryLocation::Statement { index, .. } = access.location else {
                    return None;
                };
                if target_write_statement.replace(index).is_some() {
                    return None;
                }
            }
            MemoryAccessKind::Use { .. } | MemoryAccessKind::Def { .. } => {}
        }
    }

    let target_use_statement = target_use_statement?;
    let target_write_statement = target_write_statement?;
    if target_use_statement > target_write_statement
        || direct_global_reads_in_statement(block.statements.get(target_use_statement)?, symbol)
            != 1
        || !matches!(
            block.statements.get(target_write_statement)?,
            Statement::Assign {
                place: Place::Global(current),
                ..
            } if *current == symbol
        )
    {
        return None;
    }

    // Only the prefix whose target write is delayed needs an alias proof.
    // The real global commit is reinserted immediately after that statement,
    // so later calls or indirect accesses observe the baseline value.
    for access in memory.accesses() {
        let MemoryLocation::Statement { block, index } = access.location else {
            continue;
        };
        if block != exit.raw() || index > target_write_statement {
            continue;
        }
        let key = match &access.kind {
            MemoryAccessKind::Use { key, .. } | MemoryAccessKind::Def { key, .. } => key,
        };
        match key {
            Some(key) if key == target => {}
            Some(key) if alias.keys_alias(target, key) == AliasResult::NoAlias => {}
            Some(_) | None => return None,
        }
    }

    Some(target_write_statement)
}

fn direct_target_write_blocks(
    function: &MirFunction,
    loop_blocks: &HashSet<BasicBlockId>,
    symbol: SymbolId,
    expected_writes: usize,
) -> Option<HashSet<BasicBlockId>> {
    let mut write_blocks = HashSet::new();
    let mut direct_writes = 0usize;
    for block_id in loop_blocks {
        let block = function.blocks.get(*block_id)?;
        for statement in &block.statements {
            if matches!(statement, Statement::Assign { place: Place::Global(current), .. } if *current == symbol)
            {
                direct_writes += 1;
                write_blocks.insert(*block_id);
            }
        }
    }

    // The rewrite only replaces direct scalar-global assignments. Requiring a
    // one-to-one match with MemorySSA prevents an exact-but-indirect store or a
    // call destination from being mistaken for an unconditional write barrier.
    (direct_writes == expected_writes && !write_blocks.is_empty()).then_some(write_blocks)
}

fn loop_exit_edges(
    function: &MirFunction,
    loop_blocks: &HashSet<BasicBlockId>,
) -> Option<Vec<EdgeRef>> {
    let mut edges = Vec::new();
    for block_id in loop_blocks {
        let block = function.blocks.get(*block_id)?;
        edges.extend(
            terminator_edges(*block_id, &block.terminator)
                .into_iter()
                .filter(|edge| !loop_blocks.contains(&edge.to)),
        );
    }
    edges.sort_by_key(|edge| (edge.from.raw(), edge.to.raw(), edge_slot_order(edge.slot)));
    (!edges.is_empty()).then_some(edges)
}

fn edge_slot_order(slot: crate::mir::core::cfg::EdgeSlot) -> usize {
    use crate::mir::core::cfg::EdgeSlot;

    match slot {
        EdgeSlot::Goto => 0,
        EdgeSlot::CallNormal => 1,
        EdgeSlot::SwitchFalse => 2,
        EdgeSlot::SwitchTrue => 3,
        EdgeSlot::SwitchIntDefault => 4,
        EdgeSlot::SwitchIntCase(index) => 5 + index,
    }
}

fn reaches_exit_without_target_write(
    cfg: &Cfg,
    loop_blocks: &HashSet<BasicBlockId>,
    write_blocks: &HashSet<BasicBlockId>,
    start: BasicBlockId,
) -> bool {
    let mut stack = vec![start];
    let mut visited = HashSet::new();
    while let Some(block) = stack.pop() {
        if !loop_blocks.contains(&block) {
            return true;
        }
        if !visited.insert(block) || write_blocks.contains(&block) {
            continue;
        }
        stack.extend(cfg.successors(block).iter().copied());
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn plan_definition_seeded_entry(
    function: &MirFunction,
    cfg: &Cfg,
    doms: &DominatorTree,
    memory: &MemorySsaLite,
    natural_loop: &NaturalLoop,
    loop_blocks: &HashSet<BasicBlockId>,
    access_blocks: &HashSet<BasicBlockId>,
    write_blocks: &HashSet<BasicBlockId>,
    preheader: PreheaderPlan,
    symbol: SymbolId,
    target: &MemoryKey,
    active_exit_edges: Vec<EdgeRef>,
) -> Result<GuardedEntryPlan, DefinitionSeedRejection> {
    if !loop_has_single_external_entry(cfg, loop_blocks, natural_loop.header, preheader) {
        return Err(DefinitionSeedRejection::Guard);
    }

    let mut seeds = Vec::new();
    for block_id in loop_blocks {
        let Some(block) = function.blocks.get(*block_id) else {
            return Err(DefinitionSeedRejection::Guard);
        };
        for (statement, value) in block.statements.iter().enumerate() {
            if matches!(value, Statement::Assign { place: Place::Global(current), .. } if *current == symbol)
            {
                seeds.push(DefinitionSeed {
                    block: *block_id,
                    statement,
                });
            }
        }
    }
    seeds.sort_by_key(|seed| (seed.block.raw(), seed.statement));

    let mut saw_read_before_definition = false;
    let mut saw_non_dominating_definition = false;
    let mut saw_nonconstant_seed = false;
    let mut saw_replay_unstable_guard = false;
    for seed in seeds {
        let Some(block) = function.blocks.get(seed.block) else {
            return Err(DefinitionSeedRejection::Guard);
        };
        let Some(statement) = block.statements.get(seed.statement) else {
            return Err(DefinitionSeedRejection::Guard);
        };
        if direct_global_reads_in_statement(statement, symbol) != 0 {
            saw_read_before_definition = true;
            continue;
        }
        let Statement::Assign { rvalue, .. } = statement else {
            return Err(DefinitionSeedRejection::Guard);
        };
        // The bridge executes before the original activation block. A local
        // computed earlier in that block is therefore not available there,
        // and cloning a load/div could also introduce observable work on a
        // path where the original definition never executed. Constants are
        // self-contained and cover the reset-style definitions admitted here.
        if !matches!(rvalue, Rvalue::Use(Operand::Const(_))) {
            saw_nonconstant_seed = true;
            continue;
        }
        match definition_seed_dominates_target_accesses(
            memory,
            doms,
            natural_loop,
            loop_blocks,
            target,
            seed,
        ) {
            Ok(()) => {}
            Err(DefinitionSeedRejection::ReadBeforeDefinition) => {
                saw_read_before_definition = true;
                continue;
            }
            Err(DefinitionSeedRejection::NotDominating) => {
                saw_non_dominating_definition = true;
                continue;
            }
            Err(DefinitionSeedRejection::Nonconstant) => {
                saw_nonconstant_seed = true;
                continue;
            }
            Err(DefinitionSeedRejection::ReplayUnstable) => {
                saw_replay_unstable_guard = true;
                continue;
            }
            Err(DefinitionSeedRejection::Guard) => {
                return Err(DefinitionSeedRejection::Guard);
            }
        }

        let Some(guarded) = plan_guarded_entry(
            function,
            cfg,
            doms,
            natural_loop.header,
            seed.block,
            loop_blocks,
            access_blocks,
            write_blocks,
            active_exit_edges.clone(),
            GuardSeedRequest::Definition {
                statement: seed.statement,
            },
        ) else {
            continue;
        };
        if !definition_guard_is_replay_stable(function, doms, &guarded.guard_blocks) {
            saw_replay_unstable_guard = true;
            continue;
        }
        return Ok(guarded);
    }

    Err(if saw_read_before_definition {
        DefinitionSeedRejection::ReadBeforeDefinition
    } else if saw_non_dominating_definition {
        DefinitionSeedRejection::NotDominating
    } else if saw_nonconstant_seed {
        DefinitionSeedRejection::Nonconstant
    } else if saw_replay_unstable_guard {
        DefinitionSeedRejection::ReplayUnstable
    } else {
        DefinitionSeedRejection::Guard
    })
}

fn definition_seed_dominates_target_accesses(
    memory: &MemorySsaLite,
    doms: &DominatorTree,
    natural_loop: &NaturalLoop,
    loop_blocks: &HashSet<BasicBlockId>,
    target: &MemoryKey,
    seed: DefinitionSeed,
) -> Result<(), DefinitionSeedRejection> {
    if seed.block == natural_loop.header || !doms.dominates(seed.block, natural_loop.latch) {
        return Err(DefinitionSeedRejection::NotDominating);
    }

    let mut seed_defs = 0usize;
    for access in memory.accesses() {
        let key = match &access.kind {
            MemoryAccessKind::Use { key, .. } | MemoryAccessKind::Def { key, .. } => key,
        };
        if key.as_ref() != Some(target) {
            continue;
        }
        let block = memory_location_block(access.location);
        if !loop_blocks.contains(&block) {
            continue;
        }
        if block != seed.block {
            if !doms.dominates(seed.block, block) {
                return Err(DefinitionSeedRejection::NotDominating);
            }
            continue;
        }

        match access.location {
            MemoryLocation::Statement { index, .. } if index < seed.statement => {
                return Err(DefinitionSeedRejection::ReadBeforeDefinition);
            }
            MemoryLocation::Statement { index, .. } if index == seed.statement => {
                match &access.kind {
                    MemoryAccessKind::Use { .. } => {
                        return Err(DefinitionSeedRejection::ReadBeforeDefinition);
                    }
                    MemoryAccessKind::Def { .. } => seed_defs += 1,
                }
            }
            MemoryLocation::Statement { .. } | MemoryLocation::Terminator { .. } => {}
        }
    }

    (seed_defs == 1)
        .then_some(())
        .ok_or(DefinitionSeedRejection::Guard)
}

fn loop_has_single_external_entry(
    cfg: &Cfg,
    loop_blocks: &HashSet<BasicBlockId>,
    header: BasicBlockId,
    preheader: PreheaderPlan,
) -> bool {
    let mut external_edges = Vec::new();
    for block in loop_blocks {
        external_edges.extend(
            cfg.predecessors(*block)
                .iter()
                .filter(|predecessor| !loop_blocks.contains(predecessor))
                .map(|predecessor| (*predecessor, *block)),
        );
    }
    match preheader {
        PreheaderPlan::Existing(expected) => external_edges.as_slice() == [(expected, header)],
        PreheaderPlan::CreateForEntry => external_edges.is_empty(),
    }
}

#[allow(clippy::too_many_arguments)]
fn plan_guarded_entry(
    function: &MirFunction,
    cfg: &Cfg,
    doms: &DominatorTree,
    header: BasicBlockId,
    activation: BasicBlockId,
    loop_blocks: &HashSet<BasicBlockId>,
    access_blocks: &HashSet<BasicBlockId>,
    write_blocks: &HashSet<BasicBlockId>,
    active_exit_edges: Vec<EdgeRef>,
    seed_request: GuardSeedRequest,
) -> Option<GuardedEntryPlan> {
    let seed_on_activation_edges = !matches!(seed_request, GuardSeedRequest::ReadActivationClone);
    let mut pending = vec![header];
    let mut guard_blocks = HashSet::new();
    let mut statement_count = 0usize;
    let mut edge_count = 0usize;
    let mut committed_edges = 0usize;
    let mut activation_edges = Vec::new();

    while let Some(block_id) = pending.pop() {
        if !guard_blocks.insert(block_id) {
            continue;
        }
        // Edge-seeded recurrences must not clone a target access: every clone
        // executes before the promoted local is initialized.
        if seed_on_activation_edges && access_blocks.contains(&block_id) {
            return None;
        }
        if write_blocks.contains(&block_id) {
            return None;
        }
        let block = function.blocks.get(block_id)?;
        if !block_is_cloneable_guard(function, block) {
            return None;
        }
        statement_count += block.statements.len();
        let edges = terminator_edges(block_id, &block.terminator);
        edge_count += edges.len();
        if guard_blocks.len() > MAX_PEELED_GUARD_BLOCKS
            || statement_count > MAX_PEELED_GUARD_STATEMENTS
            || edge_count > MAX_PEELED_GUARD_EDGES
        {
            return None;
        }

        for edge in edges {
            if !loop_blocks.contains(&edge.to) {
                continue;
            }
            if seed_on_activation_edges && edge.to == activation {
                committed_edges += 1;
                activation_edges.push(edge);
                continue;
            }
            let seed_is_available = doms.dominates(activation, block_id);
            let commits_write = seed_is_available
                && !reaches_exit_without_target_write(cfg, loop_blocks, write_blocks, edge.to);
            if commits_write {
                committed_edges += 1;
            } else {
                pending.push(edge.to);
            }
        }
    }

    if committed_edges == 0 {
        return None;
    }
    let seed = match seed_request {
        GuardSeedRequest::ReadActivationClone => {
            if !guard_blocks.contains(&activation) {
                return None;
            }
            GuardSeed::ActivationClone
        }
        GuardSeedRequest::ReadActivationEdges => {
            if activation_edges.is_empty() || guard_blocks.contains(&activation) {
                return None;
            }
            GuardSeed::ActivationEdges(activation_edges)
        }
        GuardSeedRequest::Definition { statement } => {
            if activation_edges.is_empty() || guard_blocks.contains(&activation) {
                return None;
            }
            GuardSeed::DefinitionEdges {
                statement,
                edges: activation_edges,
            }
        }
    };
    let mut guard_blocks = guard_blocks.into_iter().collect::<Vec<_>>();
    guard_blocks.sort_by_key(|block| block.raw());
    Some(GuardedEntryPlan {
        activation,
        guard_blocks,
        seed,
        active_exit_edges,
    })
}

fn activation_target_read_precedes_write(
    memory: &MemorySsaLite,
    target: &MemoryKey,
    activation: BasicBlockId,
) -> bool {
    let mut first_read = None;
    let mut first_write = None;
    for access in memory.accesses() {
        let matches_target = match &access.kind {
            MemoryAccessKind::Use { key, .. } | MemoryAccessKind::Def { key, .. } => {
                key.as_ref() == Some(target)
            }
        };
        if !matches_target || memory_location_block(access.location) != activation {
            continue;
        }
        let MemoryLocation::Statement { index, .. } = access.location else {
            return false;
        };
        match &access.kind {
            MemoryAccessKind::Use { .. } => {
                first_read = Some(first_read.map_or(index, |current: usize| current.min(index)));
            }
            MemoryAccessKind::Def { .. } => {
                first_write = Some(first_write.map_or(index, |current: usize| current.min(index)));
            }
        }
    }

    matches!((first_read, first_write), (Some(read), Some(write)) if read <= write)
}

fn block_is_cloneable_guard(function: &MirFunction, block: &BasicBlock) -> bool {
    block
        .statements
        .iter()
        .all(|statement| statement_is_cloneable_guard(function, statement))
        && matches!(
            block.terminator,
            Terminator::Goto(_) | Terminator::SwitchBool { .. } | Terminator::SwitchInt { .. }
        )
}

fn definition_guard_is_replay_stable(
    function: &MirFunction,
    doms: &DominatorTree,
    guard_blocks: &[BasicBlockId],
) -> bool {
    let mut function_definitions = HashMap::<LocalId, usize>::new();
    for (_, block) in function.blocks.iter() {
        for statement in &block.statements {
            if let Statement::Assign {
                place: Place::Local(local),
                ..
            }
            | Statement::ZeroInit {
                place: Place::Local(local),
                ..
            } = statement
            {
                *function_definitions.entry(*local).or_default() += 1;
            }
        }
        if let Terminator::Call {
            destination: Some(Place::Local(local)),
            ..
        } = &block.terminator
        {
            *function_definitions.entry(*local).or_default() += 1;
        }
    }

    let mut guard_definitions = HashMap::<LocalId, (BasicBlockId, usize)>::new();
    for block_id in guard_blocks {
        let Some(block) = function.blocks.get(*block_id) else {
            return false;
        };
        for (statement_index, statement) in block.statements.iter().enumerate() {
            let Statement::Assign {
                place: Place::Local(local),
                ..
            } = statement
            else {
                return false;
            };
            if guard_definitions
                .insert(*local, (*block_id, statement_index))
                .is_some()
                || function_definitions.get(local).copied() != Some(1)
            {
                return false;
            }
        }
    }

    // Definition seeding executes the cloned guard and then the original
    // guard without any intervening user-visible state change. Unique temp
    // definitions plus a dominating, earlier definition for every guard-local
    // use prove that the second execution recomputes the same values instead
    // of consuming state left by the first (for example `t = t + 1`).
    for block_id in guard_blocks {
        let Some(block) = function.blocks.get(*block_id) else {
            return false;
        };
        for (statement_index, statement) in block.statements.iter().enumerate() {
            let mut stable = true;
            visit_statement_use_locals(statement, &mut |local| {
                let Some((definition_block, definition_index)) =
                    guard_definitions.get(&local).copied()
                else {
                    return;
                };
                stable &= doms.dominates(definition_block, *block_id)
                    && (definition_block != *block_id || definition_index < statement_index);
            });
            if !stable {
                return false;
            }
        }
        let mut stable = true;
        visit_terminator_use_locals(&block.terminator, &mut |local| {
            let Some((definition_block, _)) = guard_definitions.get(&local).copied() else {
                return;
            };
            stable &= doms.dominates(definition_block, *block_id);
        });
        if !stable {
            return false;
        }
    }
    true
}

fn statement_is_cloneable_guard(function: &MirFunction, statement: &Statement) -> bool {
    let Statement::Assign {
        place: Place::Local(local),
        rvalue,
    } = statement
    else {
        return false;
    };
    function.locals.get(*local).is_some_and(|decl| {
        decl.kind == LocalKind::Temp && decl.object.is_none() && rvalue_is_cloneable_guard(rvalue)
    })
}

fn rvalue_is_cloneable_guard(rvalue: &Rvalue) -> bool {
    match rvalue {
        Rvalue::Use(operand) => operand_is_cloneable_guard(operand),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => operand_is_cloneable_guard(arg),
        Rvalue::Binary { op, lhs, rhs, .. } => {
            !matches!(op, MirBinaryOp::Div | MirBinaryOp::Rem)
                && operand_is_cloneable_guard(lhs)
                && operand_is_cloneable_guard(rhs)
        }
        Rvalue::AddressOf(_) | Rvalue::Load(_) => false,
    }
}

fn operand_is_cloneable_guard(operand: &Operand) -> bool {
    match operand {
        Operand::Const(_) => true,
        Operand::Copy(place) | Operand::Move(place) => {
            matches!(place.as_ref(), Place::Local(_) | Place::Global(_))
        }
    }
}

fn preheader_plan(
    function: &MirFunction,
    cfg: &Cfg,
    natural_loop: &NaturalLoop,
    loop_blocks: &HashSet<BasicBlockId>,
) -> Option<PreheaderPlan> {
    if let Some(preheader) = unique_goto_preheader(function, cfg, natural_loop) {
        return Some(PreheaderPlan::Existing(preheader));
    }

    let outside_predecessors = cfg
        .predecessors(natural_loop.header)
        .iter()
        .filter(|predecessor| !loop_blocks.contains(predecessor))
        .count();
    (natural_loop.header == function.entry && outside_predecessors == 0)
        .then_some(PreheaderPlan::CreateForEntry)
}

fn dedicated_exits(cfg: &Cfg, loop_blocks: &HashSet<BasicBlockId>) -> Option<Vec<BasicBlockId>> {
    let mut exits = HashSet::new();
    for block in loop_blocks {
        for successor in cfg.successors(*block) {
            if !loop_blocks.contains(successor) {
                exits.insert(*successor);
            }
        }
    }
    if exits.is_empty() {
        return None;
    }

    if exits.iter().any(|exit| {
        cfg.predecessors(*exit)
            .iter()
            .any(|predecessor| !loop_blocks.contains(predecessor))
    }) {
        return None;
    }

    let mut exits = exits.into_iter().collect::<Vec<_>>();
    exits.sort_by_key(|block| block.raw());
    Some(exits)
}

fn outside_reaches_loop_without_preheader(
    cfg: &Cfg,
    start: BasicBlockId,
    loop_blocks: &HashSet<BasicBlockId>,
    preheader: Option<BasicBlockId>,
) -> bool {
    let mut stack = vec![start];
    let mut visited = HashSet::new();
    while let Some(block) = stack.pop() {
        if !visited.insert(block) {
            continue;
        }
        if preheader == Some(block) {
            // Re-entry through the preheader reloads the current global value.
            continue;
        }
        if loop_blocks.contains(&block) {
            return true;
        }
        stack.extend(cfg.successors(block).iter().copied());
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn analyze_candidate(
    function: &MirFunction,
    alias: &AliasFacts,
    memory: &MemorySsaLite,
    doms: &DominatorTree,
    natural_loop: &NaturalLoop,
    loop_blocks: &HashSet<BasicBlockId>,
    symbol: SymbolId,
    scalar: ScalarType,
) -> Option<Candidate> {
    let target = MemoryKey::Global(symbol.raw());
    let mut candidate = Candidate {
        symbol,
        scalar,
        reads: 0,
        writes: 0,
        must_reads: 0,
        must_writes: 0,
    };

    for access in memory.accesses() {
        let block = memory_location_block(access.location);
        if !loop_blocks.contains(&block) {
            continue;
        }
        let must_execute = doms.dominates(block, natural_loop.latch);
        match &access.kind {
            MemoryAccessKind::Use { key, .. } => {
                let key = key.as_ref()?;
                if key == &target {
                    candidate.reads += 1;
                    candidate.must_reads += usize::from(must_execute);
                } else if alias.keys_alias(&target, key) != AliasResult::NoAlias {
                    // A may-alias read could observe a deferred write.
                    return None;
                }
            }
            MemoryAccessKind::Def { key, .. } => {
                let key = key.as_ref()?;
                if key == &target {
                    candidate.writes += 1;
                    candidate.must_writes += usize::from(must_execute);
                } else {
                    // PERF: An exact-place write advances MemorySSA's
                    // catch-all channel because its dynamic address is not one
                    // precise element. A key on a different, proven no-alias
                    // base still cannot observe or overwrite this promoted
                    // global, so target-specific legality may ignore that
                    // conservative channel update.
                    if alias.keys_alias(&target, key) != AliasResult::NoAlias {
                        return None;
                    }
                }
            }
        }
    }

    if loop_has_unsupported_target_zero_init(function, loop_blocks, symbol) {
        return None;
    }

    // PERF: Keep the original 2R+1W profitability rule for general CFGs. The
    // exact 1R+1W recurrence is only accepted later if an activation-edge seed
    // makes zero trips free and one trip memory-neutral; no other low-reuse
    // shape is admitted by this relaxed discovery gate.
    let legacy_profitable = candidate.must_reads >= 2 && candidate.must_writes >= 1;
    (legacy_profitable || candidate.is_single_recurrence()).then_some(candidate)
}

fn compare_candidates(lhs: &Candidate, rhs: &Candidate) -> Ordering {
    rhs.must_accesses()
        .cmp(&lhs.must_accesses())
        .then(rhs.must_reads.cmp(&lhs.must_reads))
        .then(rhs.total_accesses().cmp(&lhs.total_accesses()))
        .then(lhs.symbol.raw().cmp(&rhs.symbol.raw()))
}

fn memory_location_block(location: MemoryLocation) -> BasicBlockId {
    let raw = match location {
        MemoryLocation::Statement { block, .. } | MemoryLocation::Terminator { block } => block,
    };
    BasicBlockId::from_raw(raw)
}

fn loop_has_unsupported_target_zero_init(
    function: &MirFunction,
    loop_blocks: &HashSet<BasicBlockId>,
    symbol: SymbolId,
) -> bool {
    loop_blocks.iter().any(|block| {
        function.blocks.get(*block).is_none_or(|block| {
            block.statements.iter().any(
                |statement| matches!(statement, Statement::ZeroInit { place: Place::Global(current), .. } if *current == symbol),
            )
        })
    })
}

fn apply_plan(function: &mut MirFunction, plan: &PromotionPlan) -> Result<bool, CompileError> {
    let local = push_promoted_local(function, plan.candidate);
    match &plan.boundary {
        BoundaryPlan::Guaranteed => apply_guaranteed_plan(function, plan, local),
        BoundaryPlan::Guarded(guarded) => apply_guarded_plan(function, plan, guarded, local),
        BoundaryPlan::MemoryPhiRegion(region) => {
            apply_memory_phi_region(function, plan, region, local)
        }
    }
}

fn apply_memory_phi_region(
    function: &mut MirFunction,
    plan: &PromotionPlan,
    region: &MemoryPhiRegionPlan,
    local: LocalId,
) -> Result<bool, CompileError> {
    let preheader = function.blocks.get_mut(region.preheader).ok_or_else(|| {
        CompileError::new("internal error: invalid MemoryPhi promotion preheader")
    })?;
    if region.seed_before_statement >= preheader.statements.len() {
        return Err(CompileError::new(
            "internal error: MemoryPhi promotion seed moved after planning",
        ));
    }
    preheader.statements.insert(
        region.seed_before_statement,
        Statement::Assign {
            place: Place::Local(local),
            rvalue: Rvalue::Use(copy_global(plan.candidate.symbol)),
        },
    );
    for statement in preheader
        .statements
        .iter_mut()
        .skip(region.seed_before_statement + 1)
    {
        rewrite_statement(statement, plan.candidate.symbol, local);
    }

    let clones = clone_guard_blocks(function, plan, &region.guarded, local)?;
    redirect_guarded_preheader(function, plan, &clones)?;

    for block_id in &plan.loop_blocks {
        let block = function.blocks.get_mut(*block_id).ok_or_else(|| {
            CompileError::new("internal error: invalid MemoryPhi promotion loop block")
        })?;
        for statement in &mut block.statements {
            rewrite_statement(statement, plan.candidate.symbol, local);
        }
        rewrite_terminator(&mut block.terminator, plan.candidate.symbol, local);
    }

    let exit = function.blocks.get_mut(region.exit).ok_or_else(|| {
        CompileError::new("internal error: invalid MemoryPhi promotion exit block")
    })?;
    if region.commit_statement >= exit.statements.len() {
        return Err(CompileError::new(
            "internal error: MemoryPhi promotion commit moved after planning",
        ));
    }
    for statement in exit.statements.iter_mut().take(region.commit_statement + 1) {
        rewrite_statement(statement, plan.candidate.symbol, local);
    }
    // The final direct target assignment now updates the promoted local. Put
    // the observable commit at the same program point, before any unanalysed
    // continuation suffix, instead of lengthening the deferral window.
    exit.statements.insert(
        region.commit_statement + 1,
        Statement::Assign {
            place: Place::Global(plan.candidate.symbol),
            rvalue: Rvalue::Use(copy_local(local)),
        },
    );

    // Only the guard copy changes the CFG. It retains the exact first update
    // outside the steady loop so late modular-recurrence collapse can still
    // replace every remaining backedge with its bounded closed form.
    Ok(true)
}

fn clone_guard_blocks(
    function: &mut MirFunction,
    plan: &PromotionPlan,
    guarded: &GuardedEntryPlan,
    local: LocalId,
) -> Result<HashMap<BasicBlockId, BasicBlockId>, CompileError> {
    let mut clones = HashMap::new();
    for block_id in &guarded.guard_blocks {
        let mut block =
            function.blocks.get(*block_id).cloned().ok_or_else(|| {
                CompileError::new("internal error: invalid guarded promotion block")
            })?;
        for statement in &mut block.statements {
            rewrite_statement(statement, plan.candidate.symbol, local);
        }
        rewrite_terminator(&mut block.terminator, plan.candidate.symbol, local);
        let clone = function.blocks.push(block);
        clones.insert(*block_id, clone);
    }

    for block_id in &guarded.guard_blocks {
        let clone = clones
            .get(block_id)
            .copied()
            .ok_or_else(|| CompileError::new("internal error: missing guarded promotion clone"))?;
        let block = function
            .blocks
            .get_mut(clone)
            .ok_or_else(|| CompileError::new("internal error: invalid guarded promotion clone"))?;
        rewrite_targets(&mut block.terminator, |target| {
            Ok(clones.get(&target).copied().unwrap_or(target))
        })?;
    }
    Ok(clones)
}

fn redirect_guarded_preheader(
    function: &mut MirFunction,
    plan: &PromotionPlan,
    clones: &HashMap<BasicBlockId, BasicBlockId>,
) -> Result<(), CompileError> {
    let cloned_header = clones.get(&plan.header).copied().ok_or_else(|| {
        CompileError::new("internal error: missing guarded promotion header clone")
    })?;
    match plan.preheader {
        PreheaderPlan::Existing(preheader) => {
            let block = function.blocks.get_mut(preheader).ok_or_else(|| {
                CompileError::new("internal error: invalid guarded promotion preheader")
            })?;
            if !matches!(block.terminator, Terminator::Goto(target) if target == plan.header) {
                return Err(CompileError::new(
                    "internal error: guarded promotion preheader changed after planning",
                ));
            }
            block.terminator = Terminator::Goto(cloned_header);
        }
        PreheaderPlan::CreateForEntry => function.entry = cloned_header,
    }
    Ok(())
}

fn apply_guaranteed_plan(
    function: &mut MirFunction,
    plan: &PromotionPlan,
    local: LocalId,
) -> Result<bool, CompileError> {
    let preheader = match plan.preheader {
        PreheaderPlan::Existing(block) => block,
        PreheaderPlan::CreateForEntry => {
            // The complete plan was built from the old analyses before this
            // mutation. No analysis snapshot is consulted after creating the
            // block, and the pass reports full CFG invalidation on return.
            let block = function.blocks.push(BasicBlock {
                statements: Vec::new(),
                terminator: Terminator::Goto(plan.header),
            });
            function.entry = block;
            block
        }
    };

    let preheader_block = function
        .blocks
        .get_mut(preheader)
        .ok_or_else(|| CompileError::new("internal error: invalid promotion preheader"))?;
    preheader_block.statements.push(Statement::Assign {
        place: Place::Local(local),
        rvalue: Rvalue::Use(copy_global(plan.candidate.symbol)),
    });

    for block in &plan.loop_blocks {
        let block = function
            .blocks
            .get_mut(*block)
            .ok_or_else(|| CompileError::new("internal error: invalid promotion loop block"))?;
        for statement in &mut block.statements {
            rewrite_statement(statement, plan.candidate.symbol, local);
        }
        rewrite_terminator(&mut block.terminator, plan.candidate.symbol, local);
    }

    for exit in &plan.exits {
        let exit = function
            .blocks
            .get_mut(*exit)
            .ok_or_else(|| CompileError::new("internal error: invalid promotion exit block"))?;
        // Every path to a dedicated exit executes both the seed read and a
        // direct target write. Therefore no zero-trip path can pay this store.
        exit.statements.insert(
            0,
            Statement::Assign {
                place: Place::Global(plan.candidate.symbol),
                rvalue: Rvalue::Use(copy_local(local)),
            },
        );
    }
    Ok(false)
}

fn apply_guarded_plan(
    function: &mut MirFunction,
    plan: &PromotionPlan,
    guarded: &GuardedEntryPlan,
    local: LocalId,
) -> Result<bool, CompileError> {
    let definition_seed_rvalue = if let GuardSeed::DefinitionEdges { statement, .. } = &guarded.seed
    {
        let seed = function
            .blocks
            .get(guarded.activation)
            .and_then(|block| block.statements.get(*statement))
            .ok_or_else(|| {
                CompileError::new("internal error: definition seed moved after planning")
            })?;
        let Statement::Assign {
            place: Place::Global(symbol),
            rvalue,
        } = seed
        else {
            return Err(CompileError::new(
                "internal error: invalid direct-global definition seed",
            ));
        };
        if *symbol != plan.candidate.symbol
            || direct_global_reads_in_statement(seed, plan.candidate.symbol) != 0
            || !matches!(rvalue, Rvalue::Use(Operand::Const(_)))
        {
            return Err(CompileError::new(
                "internal error: invalid direct-global definition seed",
            ));
        }
        Some(rvalue.clone())
    } else {
        None
    };

    let clones = clone_guard_blocks(function, plan, guarded, local)?;

    match &guarded.seed {
        GuardSeed::ActivationClone => {
            let activation = clones.get(&guarded.activation).copied().ok_or_else(|| {
                CompileError::new("internal error: missing guarded promotion activation clone")
            })?;
            let activation_block = function.blocks.get_mut(activation).ok_or_else(|| {
                CompileError::new("internal error: invalid guarded promotion activation clone")
            })?;
            // PERF: The seed replaces the first dominating target read, while
            // earlier short-circuit exits execute no compensating store.
            activation_block.statements.insert(
                0,
                Statement::Assign {
                    place: Place::Local(local),
                    rvalue: Rvalue::Use(copy_global(plan.candidate.symbol)),
                },
            );
        }
        GuardSeed::ActivationEdges(edges) => {
            // PERF: All productive guard slots share one boundary load before
            // the target-updating body. Later iterations reuse the local;
            // clean slots do not execute this block and retain baseline
            // traffic.
            let seed = function.blocks.push(BasicBlock {
                statements: vec![Statement::Assign {
                    place: Place::Local(local),
                    rvalue: Rvalue::Use(copy_global(plan.candidate.symbol)),
                }],
                terminator: Terminator::Goto(guarded.activation),
            });
            for edge in edges {
                let source_id = clones.get(&edge.from).copied().ok_or_else(|| {
                    CompileError::new("internal error: missing activation-edge guard clone")
                })?;
                let source = function.blocks.get_mut(source_id).ok_or_else(|| {
                    CompileError::new("internal error: invalid activation-edge guard clone")
                })?;
                let edge_is_current = terminator_edges(source_id, &source.terminator)
                    .into_iter()
                    .any(|current| current.slot == edge.slot && current.to == guarded.activation);
                if !edge_is_current || !replace_edge_slot(&mut source.terminator, edge.slot, seed) {
                    return Err(CompileError::new(
                        "internal error: activation seed edge changed after planning",
                    ));
                }
            }
        }
        GuardSeed::DefinitionEdges { edges, .. } => {
            let seed_rvalue = definition_seed_rvalue.ok_or_else(|| {
                CompileError::new("internal error: missing definition seed value")
            })?;
            // PERF: Replay the pure, target-free entry guard through the
            // original header so it remains a reducible loop with one
            // preheader. Initializing the local in this shared bridge makes
            // even the correlated-but-unreachable replay exit well-defined;
            // unlike read-seeded promotion it still adds no memory load.
            let bridge = function.blocks.push(BasicBlock {
                statements: vec![Statement::Assign {
                    place: Place::Local(local),
                    rvalue: seed_rvalue,
                }],
                terminator: Terminator::Goto(plan.header),
            });
            for edge in edges {
                let source_id = clones.get(&edge.from).copied().ok_or_else(|| {
                    CompileError::new("internal error: missing definition-seed guard clone")
                })?;
                let source = function.blocks.get_mut(source_id).ok_or_else(|| {
                    CompileError::new("internal error: invalid definition-seed guard clone")
                })?;
                let edge_is_current = terminator_edges(source_id, &source.terminator)
                    .into_iter()
                    .any(|current| current.slot == edge.slot && current.to == guarded.activation);
                if !edge_is_current {
                    return Err(CompileError::new(
                        "internal error: definition seed edge changed after planning",
                    ));
                }
                if !replace_edge_slot(&mut source.terminator, edge.slot, bridge) {
                    return Err(CompileError::new(
                        "internal error: failed to route definition seed through loop header",
                    ));
                }
            }
        }
    }

    redirect_guarded_preheader(function, plan, &clones)?;

    for block_id in &plan.loop_blocks {
        let block = function.blocks.get_mut(*block_id).ok_or_else(|| {
            CompileError::new("internal error: invalid guarded promotion loop block")
        })?;
        for statement in &mut block.statements {
            rewrite_statement(statement, plan.candidate.symbol, local);
        }
        rewrite_terminator(&mut block.terminator, plan.candidate.symbol, local);
    }

    let mut writebacks = HashMap::new();
    for edge in &guarded.active_exit_edges {
        let writeback = if let Some(writeback) = writebacks.get(&edge.to).copied() {
            writeback
        } else {
            let writeback = function.blocks.push(BasicBlock {
                statements: vec![Statement::Assign {
                    place: Place::Global(plan.candidate.symbol),
                    rvalue: Rvalue::Use(copy_local(local)),
                }],
                terminator: Terminator::Goto(edge.to),
            });
            writebacks.insert(edge.to, writeback);
            writeback
        };
        let source = function.blocks.get_mut(edge.from).ok_or_else(|| {
            CompileError::new("internal error: invalid guarded promotion exit source")
        })?;
        let edge_is_current = terminator_edges(edge.from, &source.terminator)
            .into_iter()
            .any(|current| current.slot == edge.slot && current.to == edge.to);
        if !edge_is_current || !replace_edge_slot(&mut source.terminator, edge.slot, writeback) {
            return Err(CompileError::new(
                "internal error: guarded promotion exit edge changed after planning",
            ));
        }
    }

    // Guard cloning and active-edge splitting always change the CFG. All MIR
    // analyses are invalidated by the caller before another pass observes it.
    Ok(true)
}

fn push_promoted_local(function: &mut MirFunction, candidate: Candidate) -> LocalId {
    function.locals.push(LocalDecl {
        name: Some(format!(".loop.promoted.global.{}", candidate.symbol.raw())),
        ty: match candidate.scalar {
            ScalarType::I32 => MirType::I32,
            ScalarType::F32 => MirType::F32,
        },
        object: None,
        kind: LocalKind::Temp,
    })
}

fn direct_global_reads_in_statement(statement: &Statement, symbol: SymbolId) -> usize {
    match statement {
        Statement::Assign { place, rvalue } => {
            direct_global_reads_in_place_address(place, symbol)
                + direct_global_reads_in_rvalue(rvalue, symbol)
        }
        Statement::Store { address, value, .. } => {
            direct_global_reads_in_operand(address, symbol)
                + direct_global_reads_in_operand(value, symbol)
        }
        Statement::ZeroInit { place, .. } => direct_global_reads_in_place_address(place, symbol),
    }
}

fn direct_global_reads_in_rvalue(rvalue: &Rvalue, symbol: SymbolId) -> usize {
    match rvalue {
        Rvalue::Use(operand) => direct_global_reads_in_operand(operand, symbol),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => {
            direct_global_reads_in_operand(arg, symbol)
        }
        Rvalue::Binary { lhs, rhs, .. } => {
            direct_global_reads_in_operand(lhs, symbol)
                + direct_global_reads_in_operand(rhs, symbol)
        }
        Rvalue::AddressOf(place) => direct_global_reads_in_place_address(place, symbol),
        Rvalue::Load(place) => direct_global_reads_in_place_value(place, symbol),
    }
}

fn direct_global_reads_in_operand(operand: &Operand, symbol: SymbolId) -> usize {
    match operand {
        Operand::Const(_) => 0,
        Operand::Copy(place) | Operand::Move(place) => {
            direct_global_reads_in_place_value(place, symbol)
        }
    }
}

fn direct_global_reads_in_place_value(place: &Place, symbol: SymbolId) -> usize {
    match place {
        Place::Global(current) => usize::from(*current == symbol),
        Place::Index { base, index, .. } => {
            direct_global_reads_in_place_address(base, symbol)
                + direct_global_reads_in_operand(index, symbol)
        }
        Place::Local(_) | Place::Deref(_) => 0,
    }
}

fn direct_global_reads_in_place_address(place: &Place, symbol: SymbolId) -> usize {
    match place {
        Place::Index { base, index, .. } => {
            direct_global_reads_in_place_address(base, symbol)
                + direct_global_reads_in_operand(index, symbol)
        }
        Place::Local(_) | Place::Global(_) | Place::Deref(_) => 0,
    }
}

fn rewrite_statement(statement: &mut Statement, symbol: SymbolId, local: LocalId) {
    match statement {
        Statement::Assign { place, rvalue } => {
            rewrite_rvalue(rvalue, symbol, local);
            rewrite_place_indices(place, symbol, local);
            if matches!(place, Place::Global(current) if *current == symbol) {
                *place = Place::Local(local);
            }
        }
        Statement::Store { address, value, .. } => {
            rewrite_operand(address, symbol, local);
            rewrite_operand(value, symbol, local);
        }
        Statement::ZeroInit { place, .. } => rewrite_place_indices(place, symbol, local),
    }
}

fn rewrite_rvalue(rvalue: &mut Rvalue, symbol: SymbolId, local: LocalId) {
    if matches!(rvalue, Rvalue::Load(Place::Global(current)) if *current == symbol) {
        *rvalue = Rvalue::Use(copy_local(local));
        return;
    }
    match rvalue {
        Rvalue::Use(operand) => rewrite_operand(operand, symbol, local),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => rewrite_operand(arg, symbol, local),
        Rvalue::Binary { lhs, rhs, .. } => {
            rewrite_operand(lhs, symbol, local);
            rewrite_operand(rhs, symbol, local);
        }
        Rvalue::AddressOf(place) | Rvalue::Load(place) => {
            // AddressOf must keep the global's identity; only value-producing
            // index operands are rewritten.
            rewrite_place_indices(place, symbol, local);
        }
    }
}

fn rewrite_terminator(terminator: &mut Terminator, symbol: SymbolId, local: LocalId) {
    match terminator {
        Terminator::Goto(_) | Terminator::Unreachable | Terminator::Return(None) => {}
        Terminator::SwitchBool { discr, .. }
        | Terminator::SwitchInt { discr, .. }
        | Terminator::Return(Some(discr)) => rewrite_operand(discr, symbol, local),
        Terminator::Call {
            args, destination, ..
        } => {
            for arg in args {
                rewrite_operand(arg, symbol, local);
            }
            if let Some(destination) = destination {
                rewrite_place_indices(destination, symbol, local);
            }
        }
    }
}

fn rewrite_operand(operand: &mut Operand, symbol: SymbolId, local: LocalId) {
    let (Operand::Copy(place) | Operand::Move(place)) = operand else {
        return;
    };
    if matches!(place.as_ref(), Place::Global(current) if *current == symbol) {
        **place = Place::Local(local);
    } else {
        rewrite_place_indices(place, symbol, local);
    }
}

fn rewrite_place_indices(place: &mut Place, symbol: SymbolId, local: LocalId) {
    if let Place::Index { base, index, .. } = place {
        rewrite_place_indices(base, symbol, local);
        rewrite_operand(index, symbol, local);
    }
}

fn copy_global(symbol: SymbolId) -> Operand {
    Operand::Copy(Box::new(Place::Global(symbol)))
}

fn copy_local(local: LocalId) -> Operand {
    Operand::Copy(Box::new(Place::Local(local)))
}
