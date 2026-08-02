use std::collections::{BTreeMap, BTreeSet, HashSet};

use crate::error::CompileError;
use crate::hir::symbol::SymbolId;
use crate::mir::analysis::FunctionMemorySummaryAnalysis;
use crate::mir::core::liveness::{LoopTransformBudget, peak_register_pressure};
use crate::mir::core::visit::{
    PlaceContext, map_direct_global_operand_reads_in_statement,
    map_direct_global_operand_reads_in_terminator, visit_statement_place_roots_mut,
    visit_statement_places, visit_terminator_read_places,
};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::framework::{ChangeSet, PassInfo};
use crate::mir::{
    BasicBlock, LocalId, MirFunction, MirGlobal, MirProgram, MirType, Operand, Place, Rvalue,
    Statement, Terminator,
};

pub struct RegionScalarPromotion;

const MIN_DIRECT_ACCESSES: usize = 4;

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
        for function in &mut program.functions {
            let promoted =
                promote_function(function, &memory_summaries, &scalar_globals, &exposed)?;
            promoted_globals = promoted_globals.saturating_add(promoted);
            changed_functions += usize::from(promoted != 0);
        }

        ctx.stats
            .inc(self.info().name, "promoted_globals", promoted_globals);
        ctx.stats
            .inc(self.info().name, "changed_functions", changed_functions);
        Ok(ChangeSet::memory()
            .union(ChangeSet::cfg())
            .union(ChangeSet::locals())
            .union(ChangeSet::scalar_values())
            .preserved_if(changed_functions != 0))
    }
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
    accesses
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
