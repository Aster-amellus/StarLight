use std::collections::{BTreeMap, BTreeSet, HashSet};

use crate::error::CompileError;
use crate::hir::ScalarType;
use crate::mir::analysis::affine::{
    AffineAccessKind, AffineLoopBound as StableBound, AffineLoopDomain as LoopDomain,
    AffineLoopLowerBound as LowerBound, AffineMemoryAccess, AffineRegionFootprint,
    nested_affine_loop_domains,
};
use crate::mir::analysis::alias::{AliasResult, MemoryBase, StaticObjectFacts};
use crate::mir::analysis::scev::ScevValue;
use crate::mir::analysis::{LoopId, NaturalLoop};
use crate::mir::core::expr::{
    assign_copy, assign_i32_binary, assign_i32_const, const_i32, copy_local,
    local_address_is_taken, operand_const_i32,
};
use crate::mir::core::loop_facts::LoopExitFacts;
use crate::mir::core::loop_shape::{CountedLoop, LoopConditionForm, LoopSimplifyForm};
use crate::mir::core::visit::{
    LocalAccessCounts, LocalDefinitionSite, statement_def_place, statement_reads_local,
    terminator_reads_local,
};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::counters::{PassCounters, rejection_reasons};
use crate::mir::passes::framework::{
    AnalysisSnapshot, AnalysisUsage, ChangeSet, FunctionPassDriver, PassInfo,
};
use crate::mir::{
    BasicBlockId, LocalId, LocalKind, MirBinaryOp, MirFunction, MirProgram, MirType, Place, Rvalue,
    Statement, Terminator,
};

/// Collapses a repeated region whose first action completely rebuilds every
/// memory location consumed by the rest of the iteration.
///
/// The legality proof is expressed entirely in terms of canonical MIR loops,
/// exact object provenance, row-major index domains, dominance, and scalar
/// freshness.
pub struct LoopRepeatOverwriteElim;

const MAX_RUNTIME_BOUNDS: usize = 2;
const MAX_RESET_RANK: usize = 6;
const MIN_REPEAT_TRIPS: i32 = 3;

rejection_reasons! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Reject {
        Trip => Capability, "rejected_trip",
        Control => Capability, "rejected_control",
        OuterIv => Capability, "rejected_outer_iv",
        Reset => Capability, "rejected_reset",
        Scalar => Capability, "rejected_scalar",
        Effects => Capability, "rejected_effects",
        GuardBudget => Profitability, "rejected_guard_budget",
    }
}

#[derive(Debug, Clone)]
struct RepeatLoop {
    loop_id: LoopId,
    header: BasicBlockId,
    latch: BasicBlockId,
    preheader: BasicBlockId,
    exit: BasicBlockId,
    body: BasicBlockId,
    induction: LocalId,
    start: i32,
    end: i32,
    seed_statement: usize,
    comparison_statement: usize,
    update_statements: Vec<usize>,
    blocks: HashSet<BasicBlockId>,
}

#[derive(Debug, Clone)]
struct RectRegion {
    // The reset nest writes this exact object over the Cartesian product of
    // these bounds. Later target accesses must be dominated by `complete` and
    // stay inside the same domains.
    base: MemoryBase,
    element: ScalarType,
    bounds: Vec<StableBound>,
    reset_block: BasicBlockId,
    reset_statement: usize,
    complete: BasicBlockId,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct RuntimeBound {
    local: LocalId,
    extent: i32,
}

#[derive(Debug, Clone)]
struct Rewrite {
    preheader: BasicBlockId,
    seed_statement: usize,
    induction: LocalId,
    start: i32,
    end: i32,
    runtime_bounds: Vec<RuntimeBound>,
}

impl MirPass for LoopRepeatOverwriteElim {
    fn info(&self) -> PassInfo {
        PassInfo::disabled_by(
            "loop-repeat-overwrite-elimination",
            "STARLIGHT_DISABLE_LOOP_REPEAT_OVERWRITE",
        )
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        let objects = StaticObjectFacts::new(program);
        let usage = AnalysisUsage {
            cfg: true,
            dom: true,
            loops: true,
            loop_nest: true,
            alias: true,
            scev: true,
            ..AnalysisUsage::none()
        };
        FunctionPassDriver::new(self.info(), usage).run(
            program,
            ctx,
            |function, analyses, counters| {
                optimize_function(function, &objects, analyses, counters)
            },
        )
    }
}

fn optimize_function(
    function: &mut MirFunction,
    objects: &StaticObjectFacts,
    analyses: &AnalysisSnapshot,
    counters: &mut PassCounters,
) -> Result<ChangeSet, CompileError> {
    let mut exit_facts = None;
    let local_counts = LocalAccessCounts::analyze(function);
    for (loop_id, natural_loop) in analyses.loops().loops.iter().enumerate() {
        counters.inc("loops_seen");
        let rewrite = match plan_rewrite(
            function,
            objects,
            analyses,
            counters,
            loop_id,
            natural_loop,
            &local_counts,
            &mut exit_facts,
        ) {
            Ok(rewrite) => rewrite,
            Err(reason) => {
                counters.reject(reason);
                continue;
            }
        };
        apply_rewrite(function, &rewrite)?;
        counters.inc("loops_rewritten");

        // AnalysisSnapshot describes the function before mutation.  The seed
        // rewrite preserves CFG but adds locals and changes SCEV; stop after
        // one candidate rather than consulting stale scalar/alias snapshots.
        return Ok(ChangeSet::locals().union(ChangeSet::scalar_values()));
    }
    Ok(ChangeSet::none())
}

fn plan_rewrite(
    function: &MirFunction,
    objects: &StaticObjectFacts,
    analyses: &AnalysisSnapshot,
    counters: &mut PassCounters,
    loop_id: LoopId,
    natural_loop: &NaturalLoop,
    local_counts: &LocalAccessCounts,
    exit_facts: &mut Option<LoopExitFacts>,
) -> Result<Rewrite, Reject> {
    let form =
        LoopSimplifyForm::analyze(function, analyses.cfg(), natural_loop).ok_or(Reject::Control)?;
    let counted = counted_loop(function, analyses, loop_id, natural_loop, local_counts)
        .ok_or(Reject::Trip)?;
    let trips = counted.end.checked_sub(counted.start).ok_or(Reject::Trip)?;
    if trips < MIN_REPEAT_TRIPS {
        return Err(Reject::Trip);
    }
    counters.inc("exact_repeat_candidates");

    if !form
        .region()
        .has_only_header_exit(counted.header, Some(counted.exit))
    {
        return Err(Reject::Control);
    }
    if outer_induction_is_observed(function, &counted)
        || local_address_is_taken(function, counted.induction)
    {
        return Err(Reject::OuterIv);
    }

    let domains = nested_affine_loop_domains(
        function,
        analyses.cfg(),
        analyses.dom(),
        analyses.loops(),
        analyses.loop_nest(),
        analyses.scev(),
        counted.loop_id,
        &counted.blocks,
        local_counts,
    );
    let region =
        find_rect_reset(function, objects, analyses, &counted, &domains).ok_or(Reject::Reset)?;
    counters.inc("rect_resets_found");
    let footprint = AffineRegionFootprint::analyze(function, counted.blocks.iter().copied())
        .ok_or(Reject::Effects)?;
    let exit_facts = LoopExitFacts::get_or_compute(exit_facts, function, analyses.cfg());
    let values = exit_facts
        .contract(function, form.region(), form.header())
        .map_err(|_| Reject::Scalar)?;
    if values.defined().iter().any(|local| {
        *local != counted.induction
            && (exit_facts.is_live_at(counted.body, *local)
                || values.is_observable_at(*local, counted.exit))
    }) {
        return Err(Reject::Scalar);
    }

    let mut runtime_bounds = BTreeMap::<LocalId, i32>::new();
    if !iteration_effects_are_closed(
        function,
        objects,
        analyses,
        &counted,
        &domains,
        &region,
        &footprint,
        local_counts,
        &mut runtime_bounds,
    ) {
        return Err(Reject::Effects);
    }
    if runtime_bounds.len() > MAX_RUNTIME_BOUNDS {
        return Err(Reject::GuardBudget);
    }
    counters.add("runtime_bounds_guarded", runtime_bounds.len());
    let runtime_bounds = runtime_bounds
        .into_iter()
        .map(|(local, extent)| RuntimeBound { local, extent })
        .collect::<Vec<_>>();

    Ok(Rewrite {
        preheader: counted.preheader,
        seed_statement: counted.seed_statement,
        induction: counted.induction,
        start: counted.start,
        end: counted.end,
        runtime_bounds,
    })
}

fn counted_loop(
    function: &MirFunction,
    analyses: &AnalysisSnapshot,
    loop_id: LoopId,
    natural_loop: &NaturalLoop,
    local_counts: &LocalAccessCounts,
) -> Option<RepeatLoop> {
    let control = match_repeat_counted_loop(function, analyses, natural_loop)?;
    let ScevValue::ConstI32(start) = control.start else {
        return None;
    };
    let end = operand_const_i32(&control.bound)?;
    if control.step != 1 || start >= end {
        return None;
    }
    let seed_statement =
        exact_constant_seed(function, control.preheader, control.induction, start)?;
    if !induction_update_is_closed(function, &control, local_counts) {
        return None;
    }
    let update_statements = control.induction_update_statements;

    Some(RepeatLoop {
        loop_id,
        header: natural_loop.header,
        latch: control.latch,
        preheader: control.preheader,
        exit: control.exit,
        body: control.body,
        induction: control.induction,
        start,
        end,
        seed_statement,
        comparison_statement: control.comparison_statement,
        update_statements,
        blocks: natural_loop.blocks.iter().copied().collect(),
    })
}

fn match_repeat_counted_loop(
    function: &MirFunction,
    analyses: &AnalysisSnapshot,
    natural_loop: &NaturalLoop,
) -> Option<CountedLoop> {
    let counted = analyses.forward_lt_loop(function, natural_loop)?;
    (counted.condition_form == LoopConditionForm::Direct).then_some(counted)
}

fn exact_constant_seed(
    function: &MirFunction,
    preheader: BasicBlockId,
    induction: LocalId,
    start: i32,
) -> Option<usize> {
    let block = function.blocks.get(preheader)?;
    let defs = block
        .statements
        .iter()
        .enumerate()
        .filter_map(|(index, statement)| {
            matches!(statement_def_place(statement), Some(Place::Local(local)) if *local == induction)
                .then_some(index)
        })
        .collect::<Vec<_>>();
    let [seed] = defs.as_slice() else {
        return None;
    };
    if !matches!(
        block.statements.get(*seed),
        Some(Statement::Assign {
            place: Place::Local(local),
            rvalue: Rvalue::Use(value),
        }) if *local == induction && operand_const_i32(value) == Some(start)
    ) {
        return None;
    }
    if block.statements[seed + 1..]
        .iter()
        .any(|statement| statement_reads_local(statement, induction))
    {
        return None;
    }
    Some(*seed)
}

fn induction_update_is_closed(
    function: &MirFunction,
    control: &CountedLoop,
    local_counts: &LocalAccessCounts,
) -> bool {
    let Some(latch) = function.blocks.get(control.latch) else {
        return false;
    };
    matches!(latch.terminator, Terminator::Goto(_))
        && !control.induction_update_statements.is_empty()
        && control
            .induction_update_statements
            .windows(2)
            .all(|pair| pair[0] < pair[1])
        && control.induction_update_statements.iter().all(|index| {
            matches!(
                latch.statements.get(*index).and_then(statement_def_place),
                Some(Place::Local(local))
                    if *local == control.induction
                        || local_counts.is_single_def_single_use(*local)
            )
        })
}

fn outer_induction_is_observed(function: &MirFunction, counted: &RepeatLoop) -> bool {
    counted.blocks.iter().any(|block_id| {
        let Some(block) = function.blocks.get(*block_id) else {
            return true;
        };
        for (index, statement) in block.statements.iter().enumerate() {
            let allowed = (*block_id == counted.header && index == counted.comparison_statement)
                || (*block_id == counted.latch && counted.update_statements.contains(&index));
            if !allowed && statement_reads_local(statement, counted.induction) {
                return true;
            }
        }
        terminator_reads_local(&block.terminator, counted.induction)
    })
}

fn find_rect_reset(
    function: &MirFunction,
    objects: &StaticObjectFacts,
    analyses: &AnalysisSnapshot,
    counted: &RepeatLoop,
    domains: &[LoopDomain],
) -> Option<RectRegion> {
    // A perfect reset nest is a constructive coverage proof: its sole memory
    // write visits the complete row-major Cartesian product exactly once.
    for root_id in analyses.loop_nest().children(counted.loop_id) {
        let mut nest_ids = vec![*root_id];
        loop {
            match analyses.loop_nest().children(*nest_ids.last()?) {
                [] => break,
                [child] => nest_ids.push(*child),
                _ => {
                    nest_ids.clear();
                    break;
                }
            }
        }
        if nest_ids.is_empty() || nest_ids.len() > MAX_RESET_RANK {
            continue;
        }
        let Some(nest) = nest_ids
            .iter()
            .map(|loop_id| domains.iter().find(|domain| domain.loop_id == *loop_id))
            .collect::<Option<Vec<_>>>()
        else {
            continue;
        };
        let Some(root) = nest.first().copied() else {
            continue;
        };
        let Some(inner) = nest.last().copied() else {
            continue;
        };
        if root.preheader != counted.body
            || inner.body != inner.latch
            || inner.blocks != HashSet::from([inner.header, inner.latch])
            || nest.iter().any(|domain| {
                domain.lower != LowerBound::Zero
                    || !matches!(
                        function.blocks.get(domain.latch).map(|block| &block.terminator),
                        Some(Terminator::Goto(target)) if *target == domain.header
                    )
            })
            || nest.windows(2).any(|pair| {
                let [parent, child] = pair else {
                    return true;
                };
                parent.body != child.preheader
                    || child.exit != parent.latch
                    || parent.blocks
                        != child
                            .blocks
                            .iter()
                            .copied()
                            .chain([parent.header, parent.latch, child.preheader])
                            .collect()
            })
        {
            continue;
        }

        let footprint = AffineRegionFootprint::analyze(function, root.blocks.iter().copied())?;
        let memory_writes = footprint
            .accesses
            .iter()
            .filter(|site| {
                site.kind == AffineAccessKind::Write && root.blocks.contains(&site.block)
            })
            .collect::<Vec<_>>();
        let [reset] = memory_writes.as_slice() else {
            continue;
        };
        if reset.block != inner.latch {
            continue;
        }
        let access = &reset.access;
        let base = analyses.alias().place_base(access.root());
        let object = objects.object(function, base)?;
        if object.dims.len() != nest.len()
            || access.indices().len() != nest.len()
            || access.element() != object.element
            || access
                .indices()
                .iter()
                .zip(&nest)
                .any(|(index, domain)| index.expr().unit_local() != Some(domain.induction))
            || !access.has_row_major_shape(&object.dims)
        {
            continue;
        }
        return Some(RectRegion {
            base,
            element: access.element(),
            bounds: nest.iter().map(|domain| domain.upper).collect(),
            reset_block: reset.block,
            reset_statement: reset.statement,
            complete: root.exit,
        });
    }
    None
}

fn iteration_effects_are_closed(
    function: &MirFunction,
    objects: &StaticObjectFacts,
    analyses: &AnalysisSnapshot,
    counted: &RepeatLoop,
    domains: &[LoopDomain],
    region: &RectRegion,
    footprint: &AffineRegionFootprint,
    local_counts: &LocalAccessCounts,
    runtime_bounds: &mut BTreeMap<LocalId, i32>,
) -> bool {
    for site in &footprint.accesses {
        let write = site.kind == AffineAccessKind::Write;
        let is_reset =
            write && site.block == region.reset_block && site.statement == region.reset_statement;
        if !validate_memory_access(
            function,
            objects,
            analyses,
            domains,
            region,
            site.block,
            &site.access,
            write,
            is_reset,
            runtime_bounds,
        ) {
            return false;
        }
    }
    runtime_bounds.iter().all(|(local, _)| {
        bound_is_available_at_preheader(function, analyses, counted, local_counts, *local)
    })
}

#[allow(clippy::too_many_arguments)]
fn validate_memory_access(
    function: &MirFunction,
    objects: &StaticObjectFacts,
    analyses: &AnalysisSnapshot,
    domains: &[LoopDomain],
    region: &RectRegion,
    block: BasicBlockId,
    access: &AffineMemoryAccess,
    write: bool,
    reset_write: bool,
    runtime_bounds: &mut BTreeMap<LocalId, i32>,
) -> bool {
    let base = analyses.alias().place_base(access.root());
    let Some(object) = objects.object(function, base) else {
        return false;
    };
    if access.indices().len() != object.dims.len()
        || access.element() != object.element
        || !access.has_row_major_shape(&object.dims)
    {
        return false;
    }

    let target_access = base == region.base;
    if write && !target_access {
        return false;
    }
    if target_access && !reset_write && !analyses.dom().dominates(region.complete, block) {
        return false;
    }
    if !target_access && analyses.alias().bases_alias(base, region.base) != AliasResult::NoAlias {
        return false;
    }
    if target_access && access.element() != region.element {
        return false;
    }

    for (dimension, (index, extent)) in access
        .indices()
        .iter()
        .zip(object.dims.iter().copied())
        .enumerate()
    {
        let Some(induction) = index.expr().unit_local() else {
            return false;
        };
        let Some(domain) = LoopDomain::active_at(domains, analyses.dom(), block, induction) else {
            return false;
        };
        if !domain_is_nonnegative(domains, domain, extent, &mut BTreeSet::new()) {
            return false;
        }
        if target_access
            && region
                .bounds
                .get(dimension)
                .is_none_or(|bound| *bound != domain.upper)
        {
            return false;
        }
        if !record_object_bound(domain.upper, extent, runtime_bounds) {
            return false;
        }
    }
    true
}

fn domain_is_nonnegative(
    domains: &[LoopDomain],
    domain: &LoopDomain,
    guarded_extent: usize,
    visiting: &mut BTreeSet<LoopId>,
) -> bool {
    if !visiting.insert(domain.loop_id) {
        return false;
    }
    let result = match domain.lower {
        LowerBound::Zero => true,
        LowerBound::ParentPlus { parent, offset } if offset >= 0 => domains
            .iter()
            .filter(|candidate| {
                candidate.induction == parent
                    && candidate.depth < domain.depth
                    && candidate.blocks.contains(&domain.preheader)
            })
            .max_by_key(|candidate| candidate.depth)
            .is_some_and(|parent| {
                // The child and parent share an upper bound. Combined with
                // upper<=guarded_extent, this proves parent+offset cannot wrap
                // before the child loop performs a memory access.
                parent.upper == domain.upper
                    && guarded_extent_allows_offset(guarded_extent, offset)
                    && domain_is_nonnegative(domains, parent, guarded_extent, visiting)
            }),
        LowerBound::ParentPlus { .. } => false,
    };
    visiting.remove(&domain.loop_id);
    result
}

fn guarded_extent_allows_offset(extent: usize, offset: i32) -> bool {
    let Ok(extent) = i32::try_from(extent) else {
        return false;
    };
    extent == 0
        || extent
            .checked_sub(1)
            .and_then(|maximum_index| maximum_index.checked_add(offset))
            .is_some()
}

fn record_object_bound(
    bound: StableBound,
    extent: usize,
    runtime_bounds: &mut BTreeMap<LocalId, i32>,
) -> bool {
    // A constant bound is discharged statically. A symbolic upper bound is
    // guarded in the repeat preheader; merging by minimum extent gives one
    // check for a bound shared by several objects or dimensions.
    let Ok(extent) = i32::try_from(extent) else {
        return false;
    };
    match bound {
        StableBound::Const(bound) => bound <= extent,
        StableBound::Local(local) => {
            runtime_bounds
                .entry(local)
                .and_modify(|current| *current = (*current).min(extent))
                .or_insert(extent);
            true
        }
    }
}

fn bound_is_available_at_preheader(
    function: &MirFunction,
    analyses: &AnalysisSnapshot,
    counted: &RepeatLoop,
    local_counts: &LocalAccessCounts,
    local: LocalId,
) -> bool {
    if local_address_is_taken(function, local)
        || local_counts
            .definition_sites(local)
            .iter()
            .any(|site| counted.blocks.contains(&site.block()))
    {
        return false;
    }
    let Some(decl) = function.locals.get(local) else {
        return false;
    };
    if decl.kind == LocalKind::Param {
        return true;
    }
    let [definition] = local_counts.definition_sites(local) else {
        return false;
    };
    if definition.block() == counted.preheader {
        matches!(
            definition,
            LocalDefinitionSite::Statement { index, .. } if *index < counted.seed_statement
        )
    } else {
        analyses
            .dom()
            .dominates(definition.block(), counted.preheader)
    }
}

fn apply_rewrite(function: &mut MirFunction, rewrite: &Rewrite) -> Result<(), CompileError> {
    let delta = rewrite
        .end
        .checked_sub(1)
        .and_then(|last| last.checked_sub(rewrite.start))
        .ok_or_else(|| CompileError::new("invalid repeat-overwrite trip range"))?;

    let mut bound_checks = Vec::new();
    for runtime_bound in &rewrite.runtime_bounds {
        let local = function.push_named_temp(".repeat.overwrite.bound", MirType::I32);
        bound_checks.push((local, *runtime_bound));
    }
    let guard = function.push_named_temp(".repeat.overwrite.guard", MirType::I32);
    let seed = function.push_named_temp(".repeat.overwrite.seed", MirType::I32);

    let mut statements = Vec::new();
    // The conjunction is true only when every proven rectangular access fits
    // its declared object. If any upper bound exceeds an extent, guard=0
    // preserves the original seed and therefore the entire original loop.
    for (bound_local, runtime_bound) in &bound_checks {
        statements.push(assign_i32_binary(
            *bound_local,
            MirBinaryOp::Le,
            copy_local(runtime_bound.local),
            const_i32(runtime_bound.extent),
        ));
    }
    if let Some((first, rest)) = bound_checks.split_first() {
        statements.push(assign_copy(guard, first.0));
        for (bound, _) in rest {
            statements.push(assign_i32_binary(
                guard,
                MirBinaryOp::BitAnd,
                copy_local(guard),
                copy_local(*bound),
            ));
        }
    } else {
        statements.push(assign_i32_const(guard, 1));
    }
    statements.push(assign_i32_binary(
        seed,
        MirBinaryOp::Mul,
        copy_local(guard),
        const_i32(delta),
    ));
    let induction_seed = if rewrite.start == 0 {
        assign_copy(rewrite.induction, seed)
    } else {
        assign_i32_binary(
            rewrite.induction,
            MirBinaryOp::Add,
            const_i32(rewrite.start),
            copy_local(seed),
        )
    };
    statements.push(induction_seed);

    let preheader = function
        .blocks
        .get_mut(rewrite.preheader)
        .ok_or_else(|| CompileError::new("invalid repeat-overwrite preheader during rewrite"))?;
    if rewrite.seed_statement >= preheader.statements.len() {
        return Err(CompileError::new(
            "changed repeat-overwrite seed before rewrite",
        ));
    }
    // PERF: At most two preheader extent checks and one arithmetic select
    // replace at least two complete executions of a must-overwrite region.
    // The selected final seed preserves the original slow path and final IV,
    // while the RectRegion proof keeps every added temporary out of the loop.
    preheader
        .statements
        .splice(rewrite.seed_statement..=rewrite.seed_statement, statements);
    Ok(())
}
