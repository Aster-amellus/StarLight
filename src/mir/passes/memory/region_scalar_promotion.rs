use std::collections::{BTreeMap, BTreeSet, HashSet};

use crate::error::CompileError;
use crate::hir::symbol::SymbolId;
use crate::mir::analysis::alias::AliasFacts;
use crate::mir::analysis::reaching_definition::{
    DefLocation, ProgramPoint, ReachingDefinitionAnalysis, ReachingOrigin,
};
use crate::mir::analysis::scev::ScevAnalysis;
use crate::mir::analysis::{Cfg, DominatorTree, FunctionMemorySummaryAnalysis, LoopInfo};
use crate::mir::core::expr::{operand_const_i32, operand_local};
use crate::mir::core::liveness::{LoopTransformBudget, peak_register_pressure};
use crate::mir::core::loop_shape::{LoopSimplifyForm, analyze_counted_loop};
use crate::mir::core::visit::{
    PlaceContext, map_direct_global_operand_reads_in_statement,
    map_direct_global_operand_reads_in_terminator, visit_statement_place_roots_mut,
    visit_statement_places, visit_terminator_read_places,
};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::framework::{ChangeSet, PassInfo};
use crate::mir::{
    BasicBlock, BasicBlockId, LocalId, MirBinaryOp, MirFunction, MirGlobal, MirProgram, MirType,
    Operand, Place, Rvalue, Statement, Terminator,
};

pub struct RegionScalarPromotion;

const MIN_DIRECT_ACCESSES: usize = 4;
const MIN_LOOP_PROMOTION_TRIPS: i32 = 4;

#[derive(Debug, Clone, Copy, Default)]
struct GlobalAccess {
    reads: usize,
    writes: usize,
    unsupported_write: bool,
}

impl GlobalAccess {
    fn total(self) -> usize {
        self.reads.saturating_add(self.writes)
    }
}

#[derive(Debug, Clone, Copy)]
struct Promotion {
    local: LocalId,
}

#[derive(Debug, Default)]
struct LoopPromotionStats {
    loops_seen: usize,
    candidates_seen: usize,
    rejected_control: usize,
    rejected_profitability: usize,
    rejected_bound: usize,
    rejected_call: usize,
    rejected_pressure: usize,
    promoted_globals: usize,
}

#[derive(Debug, Clone)]
struct LoopPromotionCandidate {
    symbol: SymbolId,
    ty: MirType,
    preheader: BasicBlockId,
    blocks: HashSet<BasicBlockId>,
    exits: Vec<BasicBlockId>,
    static_accesses: usize,
}

impl MirPass for RegionScalarPromotion {
    fn info(&self) -> PassInfo {
        PassInfo::disabled_by(
            "region-scalar-promotion",
            "STARLIGHT_DISABLE_REGION_SCALAR_PROMOTION",
        )
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        let memory_summaries = FunctionMemorySummaryAnalysis::new(program);
        let exposed = address_exposed_scalar_globals(program);
        let scalar_globals = program
            .globals
            .iter()
            .filter_map(scalar_global)
            .collect::<BTreeMap<_, _>>();

        let mut promoted_globals = 0usize;
        let mut changed_functions = 0usize;
        let mut loop_stats = LoopPromotionStats::default();
        for function in &mut program.functions {
            let function_promoted =
                promote_function(function, &memory_summaries, &scalar_globals, &exposed)?;
            let loop_promoted = promote_loop_region(
                function,
                &memory_summaries,
                &scalar_globals,
                &exposed,
                &mut loop_stats,
            )?;
            let promoted = function_promoted.saturating_add(loop_promoted);
            promoted_globals = promoted_globals.saturating_add(promoted);
            changed_functions += usize::from(promoted != 0);
        }

        ctx.stats
            .inc(self.info().name, "promoted_globals", promoted_globals);
        ctx.stats
            .inc(self.info().name, "changed_functions", changed_functions);
        ctx.stats
            .inc(self.info().name, "loop_regions_seen", loop_stats.loops_seen);
        ctx.stats.inc(
            self.info().name,
            "loop_candidates_seen",
            loop_stats.candidates_seen,
        );
        ctx.stats.inc(
            self.info().name,
            "loop_rejected_control",
            loop_stats.rejected_control,
        );
        ctx.stats.inc(
            self.info().name,
            "loop_rejected_profitability",
            loop_stats.rejected_profitability,
        );
        ctx.stats.inc(
            self.info().name,
            "loop_rejected_bound",
            loop_stats.rejected_bound,
        );
        ctx.stats.inc(
            self.info().name,
            "loop_rejected_call",
            loop_stats.rejected_call,
        );
        ctx.stats.inc(
            self.info().name,
            "loop_rejected_pressure",
            loop_stats.rejected_pressure,
        );
        ctx.stats.inc(
            self.info().name,
            "loop_promoted_globals",
            loop_stats.promoted_globals,
        );
        Ok(ChangeSet::memory()
            .union(ChangeSet::cfg())
            .union(ChangeSet::locals())
            .union(ChangeSet::scalar_values())
            .preserved_if(changed_functions != 0))
    }
}

fn promote_loop_region(
    function: &mut MirFunction,
    memory_summaries: &FunctionMemorySummaryAnalysis,
    scalar_globals: &BTreeMap<SymbolId, MirType>,
    exposed: &BTreeSet<SymbolId>,
    stats: &mut LoopPromotionStats,
) -> Result<usize, CompileError> {
    if scalar_globals
        .iter()
        .all(|(symbol, ty)| *ty != MirType::I32 || exposed.contains(symbol))
    {
        return Ok(0);
    }

    let cfg = Cfg::new(function);
    let alias = AliasFacts::new(function);
    let reaching = ReachingDefinitionAnalysis::new(function, &cfg, &alias);
    let doms = DominatorTree::new(function, &cfg);
    let loops = LoopInfo::new(function, &cfg, &doms);
    let scev = ScevAnalysis::new_with_loop_info(function, &cfg, &loops);
    let mut best = None::<LoopPromotionCandidate>;

    for natural_loop in &loops.loops {
        stats.loops_seen = stats.loops_seen.saturating_add(1);
        let Some(form) = LoopSimplifyForm::analyze(function, &cfg, natural_loop) else {
            stats.rejected_control = stats.rejected_control.saturating_add(1);
            continue;
        };
        if form.dedicated_exits().is_empty()
            || natural_loop.blocks.iter().any(|block_id| {
                function.blocks.get(*block_id).is_none_or(|block| {
                    matches!(
                        block.terminator,
                        Terminator::Return(_) | Terminator::Unreachable
                    )
                })
            })
        {
            stats.rejected_control = stats.rejected_control.saturating_add(1);
            continue;
        }

        let blocks = natural_loop.blocks.iter().copied().collect::<HashSet<_>>();
        let accesses = direct_global_accesses_in_blocks(function, &blocks)?;
        for (symbol, access) in accesses {
            if scalar_globals.get(&symbol) != Some(&MirType::I32)
                || exposed.contains(&symbol)
                || access.unsupported_write
                || access.reads == 0
                || access.writes == 0
            {
                continue;
            }
            stats.candidates_seen = stats.candidates_seen.saturating_add(1);

            let repeated = if access.total() >= MIN_DIRECT_ACCESSES {
                true
            } else if let Some(counted) = analyze_counted_loop(function, &cfg, natural_loop, &scev)
            {
                if !counted.has_zero_start_unit_step() || counted.predicate != MirBinaryOp::Lt {
                    stats.rejected_profitability = stats.rejected_profitability.saturating_add(1);
                    false
                } else {
                    match resolve_preheader_i32_constant(
                        function,
                        &reaching,
                        counted.preheader,
                        &counted.bound,
                    ) {
                        Some(bound) if bound >= MIN_LOOP_PROMOTION_TRIPS => true,
                        Some(_) => {
                            stats.rejected_profitability =
                                stats.rejected_profitability.saturating_add(1);
                            false
                        }
                        None => {
                            stats.rejected_bound = stats.rejected_bound.saturating_add(1);
                            false
                        }
                    }
                }
            } else {
                stats.rejected_profitability = stats.rejected_profitability.saturating_add(1);
                false
            };
            if !repeated {
                continue;
            }
            // The boundary load is appended before the preheader terminator.
            // A call that writes the state there would make the cached value
            // stale before the first loop iteration.
            if function.blocks.get(form.preheader()).is_none_or(|block| {
                matches!(
                    block.terminator,
                    Terminator::Call { callee, .. }
                        if call_may_write_global(memory_summaries, callee, symbol)
                )
            }) {
                stats.rejected_call = stats.rejected_call.saturating_add(1);
                continue;
            }
            if blocks.iter().any(|block_id| {
                function.blocks.get(*block_id).is_none_or(|block| {
                    matches!(
                        block.terminator,
                        Terminator::Call { callee, .. }
                            if call_may_access_global(memory_summaries, callee, symbol)
                    )
                })
            }) {
                stats.rejected_call = stats.rejected_call.saturating_add(1);
                continue;
            }

            let pressure = peak_register_pressure(function, &cfg, &blocks);
            if !LoopTransformBudget::integer(1).admits(pressure) {
                stats.rejected_pressure = stats.rejected_pressure.saturating_add(1);
                continue;
            }

            let candidate = LoopPromotionCandidate {
                symbol,
                ty: MirType::I32,
                preheader: form.preheader(),
                blocks: blocks.clone(),
                exits: form.dedicated_exits().to_vec(),
                static_accesses: access.total(),
            };
            let replaces_best = best.as_ref().is_none_or(|current| {
                (
                    candidate.static_accesses,
                    usize::MAX - candidate.blocks.len(),
                ) > (current.static_accesses, usize::MAX - current.blocks.len())
            });
            if replaces_best {
                best = Some(candidate);
            }
        }
    }

    let Some(candidate) = best else {
        return Ok(0);
    };
    rewrite_loop_region(function, &candidate)?;
    stats.promoted_globals = stats.promoted_globals.saturating_add(1);
    Ok(1)
}

fn resolve_preheader_i32_constant(
    function: &MirFunction,
    reaching: &ReachingDefinitionAnalysis,
    preheader: BasicBlockId,
    operand: &Operand,
) -> Option<i32> {
    if let Some(value) = operand_const_i32(operand) {
        return Some(value);
    }
    let mut local = operand_local(operand)?;
    let block = function.blocks.get(preheader)?;
    let mut before = block.statements.len();
    loop {
        let point = ProgramPoint::before_statement(preheader, before);
        let ReachingOrigin::Unique(definition) = reaching.origin_at(function, local, point) else {
            return None;
        };
        let DefLocation::Statement { statement, .. } = definition.location else {
            return None;
        };
        let rvalue = reaching.definition_rvalue(function, definition)?;
        let Rvalue::Use(value) = rvalue else {
            return None;
        };
        if let Some(value) = operand_const_i32(value) {
            return Some(value);
        }
        local = operand_local(value)?;
        before = statement;
    }
}

fn rewrite_loop_region(
    function: &mut MirFunction,
    candidate: &LoopPromotionCandidate,
) -> Result<(), CompileError> {
    let local = function.push_named_temp(
        format!(".region.loop.global.{}", candidate.symbol.raw()),
        candidate.ty,
    );
    let promotions = BTreeMap::from([(candidate.symbol, Promotion { local })]);

    let preheader = function
        .blocks
        .get_mut(candidate.preheader)
        .ok_or_else(|| {
            CompileError::new("internal error: missing loop scalar-promotion preheader")
        })?;
    preheader.statements.push(Statement::Assign {
        place: Place::Local(local),
        rvalue: Rvalue::Use(Operand::Copy(Box::new(Place::Global(candidate.symbol)))),
    });

    for block_id in &candidate.blocks {
        let block = function.blocks.get_mut(*block_id).ok_or_else(|| {
            CompileError::new("internal error: missing loop scalar-promotion block")
        })?;
        for statement in &mut block.statements {
            map_direct_global_operand_reads_in_statement(statement, &mut |symbol| {
                promotions.get(&symbol).map(|promotion| promotion.local)
            });
            visit_statement_place_roots_mut(statement, &mut |place, _| {
                replace_direct_global(place, &promotions);
            });
        }
        map_direct_global_operand_reads_in_terminator(&mut block.terminator, &mut |symbol| {
            promotions.get(&symbol).map(|promotion| promotion.local)
        });
    }

    for exit in &candidate.exits {
        let block = function.blocks.get_mut(*exit).ok_or_else(|| {
            CompileError::new("internal error: missing loop scalar-promotion exit")
        })?;
        // PERF: The exact scalar state is loaded once before the closed loop
        // and written once on each dedicated exit. The profitability gate
        // requires either four static accesses or at least four proven trips,
        // replacing at least one hot load/store pair without extending the
        // local through unrelated high-pressure regions.
        block.statements.insert(
            0,
            Statement::Assign {
                place: Place::Global(candidate.symbol),
                rvalue: Rvalue::Use(Operand::Copy(Box::new(Place::Local(local)))),
            },
        );
    }
    Ok(())
}

fn scalar_global(global: &MirGlobal) -> Option<(SymbolId, MirType)> {
    (global.object.is_none() && global.ty.scalar().is_some()).then_some((global.symbol, global.ty))
}

fn address_exposed_scalar_globals(program: &MirProgram) -> BTreeSet<SymbolId> {
    let scalar_globals = program
        .globals
        .iter()
        .filter_map(scalar_global)
        .map(|(symbol, _)| symbol)
        .collect::<BTreeSet<_>>();
    let mut exposed = BTreeSet::new();
    for function in &program.functions {
        for (_, block) in function.blocks.iter() {
            for statement in &block.statements {
                let Statement::Assign {
                    rvalue: Rvalue::AddressOf(place),
                    ..
                } = statement
                else {
                    continue;
                };
                collect_global_roots(place, &scalar_globals, &mut exposed);
            }
        }
    }
    exposed
}

fn collect_global_roots(
    place: &Place,
    candidates: &BTreeSet<SymbolId>,
    exposed: &mut BTreeSet<SymbolId>,
) {
    match place {
        Place::Global(symbol) => {
            if candidates.contains(symbol) {
                exposed.insert(*symbol);
            }
        }
        Place::Index { base, .. } => collect_global_roots(base, candidates, exposed),
        Place::Local(_) | Place::Deref(_) => {}
    }
}

fn promote_function(
    function: &mut MirFunction,
    memory_summaries: &FunctionMemorySummaryAnalysis,
    scalar_globals: &BTreeMap<SymbolId, MirType>,
    exposed: &BTreeSet<SymbolId>,
) -> Result<usize, CompileError> {
    let accesses = direct_global_accesses(function);
    let candidates = accesses
        .iter()
        .filter_map(|(symbol, access)| {
            let ty = scalar_globals.get(symbol).copied()?;
            (!exposed.contains(symbol)
                && !access.unsupported_write
                // PERF: A single initialization followed by reads is handled
                // more cheaply by loop-global hoisting. Region promotion is
                // reserved for repeatedly updated state so its function-wide
                // live range replaces multiple stores as well as loads.
                && access.writes >= 2
                && access.total() >= MIN_DIRECT_ACCESSES)
                .then_some((*symbol, ty))
        })
        .collect::<Vec<_>>();
    if candidates.is_empty() {
        return Ok(0);
    }
    let cfg = crate::mir::analysis::Cfg::new(function);
    let entry_has_predecessor = !cfg.predecessors(function.entry).is_empty();
    let blocks = function
        .blocks
        .iter()
        .map(|(block, _)| block)
        .collect::<HashSet<_>>();
    let existing_pressure = peak_register_pressure(function, &cfg, &blocks);
    if !LoopTransformBudget::integer(candidates.len()).admits(existing_pressure) {
        return Ok(0);
    }

    let mut promotions = BTreeMap::new();
    for (symbol, ty) in candidates {
        let local = function.push_named_temp(format!(".region.global.{}", symbol.raw()), ty);
        promotions.insert(symbol, Promotion { local });
    }
    let mut write_blocks = direct_global_write_blocks(function, &promotions);

    let entry_loads = promotions
        .iter()
        .map(|(symbol, promotion)| Statement::Assign {
            place: Place::Local(promotion.local),
            rvalue: Rvalue::Use(Operand::Copy(Box::new(Place::Global(*symbol)))),
        })
        .collect::<Vec<_>>();

    for (_, block) in function.blocks.iter_mut() {
        for statement in &mut block.statements {
            // Indexed places keep their aggregate base, but their index operands
            // may read a promoted scalar global. Rewrite those nested value
            // inputs before handling the top-level direct read/write place.
            map_direct_global_operand_reads_in_statement(statement, &mut |symbol| {
                promotions.get(&symbol).map(|promotion| promotion.local)
            });
            visit_statement_place_roots_mut(statement, &mut |place, _| {
                replace_direct_global(place, &promotions);
            });
        }
        map_direct_global_operand_reads_in_terminator(&mut block.terminator, &mut |symbol| {
            promotions.get(&symbol).map(|promotion| promotion.local)
        });
        if let Terminator::Call {
            destination: Some(destination),
            ..
        } = &mut block.terminator
        {
            replace_direct_global(destination, &promotions);
        }
    }
    if entry_has_predecessor {
        // The promoted value must be loaded once per invocation. An entry block
        // may also be a loop header, so placing the load in that block would
        // overwrite the carried local on every backedge.
        let original_entry = function.entry;
        function.entry = function
            .blocks
            .push(BasicBlock::goto(entry_loads, original_entry));
        write_blocks.push(BTreeSet::new());
    } else {
        let entry = function
            .blocks
            .get_mut(function.entry)
            .ok_or_else(|| CompileError::new("internal error: missing scalar-promotion entry"))?;
        entry.statements.splice(0..0, entry_loads);
    }

    let dirty_at_boundary =
        dirty_promotions_at_boundaries(function, &promotions, &write_blocks, memory_summaries);
    for (block_id, dirty) in dirty_at_boundary {
        let Some(block) = function.blocks.get_mut(block_id) else {
            return Err(CompileError::new(
                "internal error: missing scalar-promotion boundary",
            ));
        };
        for symbol in dirty {
            let Some(promotion) = promotions.get(&symbol) else {
                continue;
            };
            block.statements.push(Statement::Assign {
                place: Place::Global(symbol),
                rvalue: Rvalue::Use(Operand::Copy(Box::new(Place::Local(promotion.local)))),
            });
        }
    }
    split_call_returns_with_reloads(function, &promotions, memory_summaries)?;

    Ok(promotions.len())
}

fn direct_global_accesses(function: &MirFunction) -> BTreeMap<SymbolId, GlobalAccess> {
    let mut accesses = BTreeMap::<SymbolId, GlobalAccess>::new();
    for (_, block) in function.blocks.iter() {
        record_direct_global_accesses(block, &mut accesses);
    }
    accesses
}

fn direct_global_accesses_in_blocks(
    function: &MirFunction,
    blocks: &HashSet<BasicBlockId>,
) -> Result<BTreeMap<SymbolId, GlobalAccess>, CompileError> {
    let mut accesses = BTreeMap::<SymbolId, GlobalAccess>::new();
    for block_id in blocks {
        let block = function.blocks.get(*block_id).ok_or_else(|| {
            CompileError::new("internal error: missing scalar-promotion loop block")
        })?;
        record_direct_global_accesses(block, &mut accesses);
    }
    Ok(accesses)
}

fn record_direct_global_accesses(
    block: &BasicBlock,
    accesses: &mut BTreeMap<SymbolId, GlobalAccess>,
) {
    for statement in &block.statements {
        visit_statement_places(statement, &mut |place, context| {
            let Place::Global(symbol) = place else {
                return;
            };
            let access = accesses.entry(*symbol).or_default();
            match context {
                PlaceContext::Value => access.reads = access.reads.saturating_add(1),
                PlaceContext::WriteTarget => {
                    access.writes = access.writes.saturating_add(1);
                    if matches!(statement, Statement::ZeroInit { .. }) {
                        access.unsupported_write = true;
                    }
                }
            }
        });
    }
    visit_terminator_read_places(&block.terminator, &mut |place| {
        if let Place::Global(symbol) = place {
            let access = accesses.entry(*symbol).or_default();
            access.reads = access.reads.saturating_add(1);
        }
    });
    if let Terminator::Call {
        destination: Some(Place::Global(symbol)),
        ..
    } = &block.terminator
    {
        let access = accesses.entry(*symbol).or_default();
        access.writes = access.writes.saturating_add(1);
        access.unsupported_write = true;
    }
}

fn replace_direct_global(place: &mut Place, promotions: &BTreeMap<SymbolId, Promotion>) {
    let Place::Global(symbol) = place else {
        return;
    };
    if let Some(promotion) = promotions.get(symbol) {
        *place = Place::Local(promotion.local);
    }
}

fn direct_global_write_blocks(
    function: &MirFunction,
    promotions: &BTreeMap<SymbolId, Promotion>,
) -> Vec<BTreeSet<SymbolId>> {
    let mut writes = vec![BTreeSet::new(); function.blocks.len()];
    for (block_id, block) in function.blocks.iter() {
        for statement in &block.statements {
            let Statement::Assign {
                place: Place::Global(symbol),
                ..
            } = statement
            else {
                continue;
            };
            if promotions.contains_key(symbol) {
                writes[block_id.raw() as usize].insert(*symbol);
            }
        }
    }
    writes
}

fn dirty_promotions_at_boundaries(
    function: &MirFunction,
    promotions: &BTreeMap<SymbolId, Promotion>,
    writes: &[BTreeSet<SymbolId>],
    memory_summaries: &FunctionMemorySummaryAnalysis,
) -> Vec<(crate::mir::BasicBlockId, Vec<SymbolId>)> {
    let cfg = crate::mir::analysis::Cfg::new(function);
    let block_count = function.blocks.len();
    debug_assert_eq!(writes.len(), block_count);
    debug_assert!(!promotions.is_empty());

    let mut dirty_in = vec![BTreeSet::<SymbolId>::new(); block_count];
    let mut dirty_out = vec![BTreeSet::<SymbolId>::new(); block_count];
    loop {
        let mut changed = false;
        for (block_id, block) in function.blocks.iter() {
            let index = block_id.raw() as usize;
            let mut next_in = BTreeSet::new();
            for predecessor in cfg.predecessors(block_id) {
                next_in.extend(dirty_out[predecessor.raw() as usize].iter().copied());
            }
            let mut next_out = next_in.clone();
            next_out.extend(writes[index].iter().copied());
            if let Terminator::Call { callee, .. } = block.terminator {
                next_out
                    .retain(|symbol| !call_may_access_global(memory_summaries, callee, *symbol));
            }
            if dirty_in[index] != next_in || dirty_out[index] != next_out {
                dirty_in[index] = next_in;
                dirty_out[index] = next_out;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    function
        .blocks
        .iter()
        .filter_map(|(block_id, block)| {
            let index = block_id.raw() as usize;
            let mut dirty = dirty_in[index].clone();
            dirty.extend(writes[index].iter().copied());
            match block.terminator {
                Terminator::Call { callee, .. } => {
                    dirty.retain(|symbol| call_may_access_global(memory_summaries, callee, *symbol))
                }
                Terminator::Return(_) => {}
                _ => return None,
            }
            (!dirty.is_empty()).then_some((block_id, dirty.into_iter().collect()))
        })
        .collect()
}

fn split_call_returns_with_reloads(
    function: &mut MirFunction,
    promotions: &BTreeMap<SymbolId, Promotion>,
    memory_summaries: &FunctionMemorySummaryAnalysis,
) -> Result<(), CompileError> {
    let calls = function
        .blocks
        .iter()
        .filter_map(|(block_id, block)| {
            let Terminator::Call { callee, target, .. } = block.terminator else {
                return None;
            };
            let reloads = promotions
                .iter()
                .filter(|(symbol, _)| call_may_write_global(memory_summaries, callee, **symbol))
                .map(|(symbol, promotion)| (*symbol, promotion.local))
                .collect::<Vec<_>>();
            (!reloads.is_empty()).then_some((block_id, target, reloads))
        })
        .collect::<Vec<_>>();

    for (call_block, original_target, reloads) in calls {
        let reloads = reloads
            .into_iter()
            .map(|(symbol, local)| Statement::Assign {
                place: Place::Local(local),
                rvalue: Rvalue::Use(Operand::Copy(Box::new(Place::Global(symbol)))),
            })
            .collect();
        let reload_block = function
            .blocks
            .push(BasicBlock::goto(reloads, original_target));
        let Some(block) = function.blocks.get_mut(call_block) else {
            return Err(CompileError::new(
                "internal error: missing scalar-promotion call block",
            ));
        };
        let Terminator::Call { target, .. } = &mut block.terminator else {
            return Err(CompileError::new(
                "internal error: scalar-promotion call changed before split",
            ));
        };
        if *target != original_target {
            return Err(CompileError::new(
                "internal error: scalar-promotion call target changed before split",
            ));
        }
        *target = reload_block;
    }
    Ok(())
}

fn call_may_access_global(
    summaries: &FunctionMemorySummaryAnalysis,
    callee: SymbolId,
    symbol: SymbolId,
) -> bool {
    summaries
        .get(callee)
        .is_none_or(|summary| summary.may_read_global(symbol) || summary.may_write_global(symbol))
}

fn call_may_write_global(
    summaries: &FunctionMemorySummaryAnalysis,
    callee: SymbolId,
    symbol: SymbolId,
) -> bool {
    summaries
        .get(callee)
        .is_none_or(|summary| summary.may_write_global(symbol))
}
