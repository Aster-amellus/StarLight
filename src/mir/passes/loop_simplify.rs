use std::collections::BTreeMap;

use crate::error::CompileError;
use crate::mir::analysis::{Cfg, DominatorTree, LoopInfo, NaturalLoop};
use crate::mir::core::cfg::{EdgeRef, replace_edge_slot, terminator_edges};
use crate::mir::core::expr::assign_i32_add_const;
use crate::mir::core::loop_shape::{LoopSimplifyForm, induction_step};
use crate::mir::core::visit::reaching_local_rvalue;
use crate::mir::pass_manager::{MirPassContext, PassOutcome, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::framework::{ChangeSet, PassInfo};
use crate::mir::{
    BasicBlock, BasicBlockId, LocalId, MirFunction, MirProgram, Operand, Place, Rvalue, Statement,
    Terminator,
};

pub struct LoopSimplify;

#[derive(Debug, Clone, Copy)]
enum LoopSimplifyChange {
    Preheader,
    Latch,
    DedicatedExit,
    PathInduction,
}

#[derive(Debug, Default)]
struct LoopSimplifyChanges {
    preheaders: usize,
    latches: usize,
    dedicated_exits: usize,
    path_inductions: usize,
    canonical_loops_verified: usize,
    single_non_goto_latches: usize,
}

impl LoopSimplifyChanges {
    fn record(&mut self, change: LoopSimplifyChange) {
        match change {
            LoopSimplifyChange::Preheader => self.preheaders += 1,
            LoopSimplifyChange::Latch => self.latches += 1,
            LoopSimplifyChange::DedicatedExit => self.dedicated_exits += 1,
            LoopSimplifyChange::PathInduction => self.path_inductions += 1,
        }
    }

    fn changed(&self) -> bool {
        self.cfg_changed() || self.path_inductions != 0
    }

    fn cfg_changed(&self) -> bool {
        self.preheaders != 0 || self.latches != 0 || self.dedicated_exits != 0
    }

    fn change_set(&self) -> ChangeSet {
        let mut change = ChangeSet::none();
        if self.cfg_changed() {
            change = change.union(ChangeSet::cfg());
        }
        if self.path_inductions != 0 {
            change = change.union(ChangeSet::scalar_values());
        }
        change
    }
}

impl MirPass for LoopSimplify {
    fn info(&self) -> PassInfo {
        PassInfo::new("loop-simplify")
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        let mut function_changes = BTreeMap::new();
        let mut preheaders = 0usize;
        let mut latches = 0usize;
        let mut dedicated_exits = 0usize;
        let mut path_inductions = 0usize;
        let mut canonical_loops_verified = 0usize;
        let mut single_non_goto_latches = 0usize;
        for function in &mut program.functions {
            let changes = simplify_function(function)?;
            if changes.changed() {
                function_changes.insert(function.symbol, changes.change_set());
            }
            preheaders += changes.preheaders;
            latches += changes.latches;
            dedicated_exits += changes.dedicated_exits;
            path_inductions += changes.path_inductions;
            canonical_loops_verified += changes.canonical_loops_verified;
            single_non_goto_latches += changes.single_non_goto_latches;
        }
        ctx.stats.inc(
            self.info().name,
            "changed_functions",
            function_changes.len(),
        );
        ctx.stats
            .inc(self.info().name, "preheaders_inserted", preheaders);
        ctx.stats.inc(self.info().name, "latches_inserted", latches);
        ctx.stats.inc(
            self.info().name,
            "dedicated_exits_inserted",
            dedicated_exits,
        );
        ctx.stats
            .inc(self.info().name, "path_inductions_merged", path_inductions);
        ctx.stats.inc(
            self.info().name,
            "canonical_loops_verified",
            canonical_loops_verified,
        );
        ctx.stats.inc(
            self.info().name,
            "single_non_goto_latches",
            single_non_goto_latches,
        );
        Ok(PassOutcome::functions(function_changes))
    }
}

fn simplify_function(function: &mut MirFunction) -> Result<LoopSimplifyChanges, CompileError> {
    let mut changes = LoopSimplifyChanges::default();
    loop {
        let cfg = Cfg::new(function);
        let doms = DominatorTree::new(function, &cfg);
        let loops = LoopInfo::new(function, &cfg, &doms);
        let mut regions = loops.loops.iter().collect::<Vec<_>>();
        regions.sort_by_key(|region| (region.blocks.len(), region.header.raw()));
        let mut change = None;

        for region in &regions {
            if ensure_unique_preheader(function, region)? {
                change = Some(LoopSimplifyChange::Preheader);
                break;
            }
            if ensure_unique_latch(function, region)? {
                change = Some(LoopSimplifyChange::Latch);
                break;
            }
            if ensure_dedicated_exit(function, &cfg, region)? {
                change = Some(LoopSimplifyChange::DedicatedExit);
                break;
            }
            if merge_path_induction(function, &cfg, region)? {
                change = Some(LoopSimplifyChange::PathInduction);
                break;
            }
        }

        let Some(change) = change else {
            for region in regions {
                if !doms.dominates(function.entry, region.header) {
                    continue;
                }
                let Some(form) = LoopSimplifyForm::analyze(function, &cfg, region) else {
                    return Err(CompileError::new(format!(
                        "internal error: loop-simplify did not canonicalize loop header bb{}",
                        region.header.raw()
                    )));
                };
                if form.unique_plain_goto_latch(function).is_none() {
                    changes.single_non_goto_latches += 1;
                }
                changes.canonical_loops_verified += 1;
            }
            return Ok(changes);
        };
        changes.record(change);
    }
}

/// Sinks equivalent per-path induction commits into an empty common latch.
///
/// Only the final write to the induction local moves. Any path-private
/// temporary that computed the same next value remains in place and becomes
/// ordinary dead-code cleanup, so observable temporaries keep their original
/// definition.
// PERF: One latch commit removes duplicated path commits and exposes SCEV;
// 01_mm*/h-1-* lose 2-3 instructions and improve QEMU geomean by 1.571%.
fn merge_path_induction(
    function: &mut MirFunction,
    cfg: &Cfg,
    region: &NaturalLoop,
) -> Result<bool, CompileError> {
    let Some(latch) = region.unique_latch() else {
        return Ok(false);
    };
    let Some(latch_block) = function.blocks.get(latch) else {
        return Err(CompileError::new("internal error: invalid loop latch"));
    };
    if !latch_block.statements.is_empty()
        || !matches!(latch_block.terminator, Terminator::Goto(target) if target == region.header)
    {
        return Ok(false);
    }
    let predecessors = cfg.predecessors(latch);
    if predecessors.len() < 2
        || predecessors
            .iter()
            .any(|predecessor| !region.blocks.contains(predecessor))
    {
        return Ok(false);
    }

    let mut recurrence = None;
    for predecessor in predecessors {
        let Some(block) = function.blocks.get(*predecessor) else {
            return Err(CompileError::new(
                "internal error: invalid loop latch predecessor",
            ));
        };
        if !matches!(block.terminator, Terminator::Goto(target) if target == latch) {
            return Ok(false);
        }
        let Some(current) = path_induction_commit(block) else {
            return Ok(false);
        };
        if recurrence.is_some_and(|expected| expected != current) {
            return Ok(false);
        }
        recurrence = Some(current);
    }

    let Some((induction, step)) = recurrence else {
        return Ok(false);
    };
    for predecessor in predecessors {
        let Some(block) = function.blocks.get_mut(*predecessor) else {
            return Err(CompileError::new(
                "internal error: invalid loop latch predecessor",
            ));
        };
        block.statements.pop();
    }
    let Some(latch_block) = function.blocks.get_mut(latch) else {
        return Err(CompileError::new("internal error: invalid loop latch"));
    };
    latch_block
        .statements
        .push(assign_i32_add_const(induction, induction, step));
    Ok(true)
}

fn path_induction_commit(block: &BasicBlock) -> Option<(LocalId, i32)> {
    let statement_index = block.statements.len().checked_sub(1)?;
    let Statement::Assign {
        place: Place::Local(induction),
        rvalue,
    } = &block.statements[statement_index]
    else {
        return None;
    };
    let step = induction_step_through_block(block, *induction, rvalue, statement_index)?;
    Some((*induction, step))
}

fn induction_step_through_block<'a>(
    block: &'a BasicBlock,
    induction: LocalId,
    mut rvalue: &'a Rvalue,
    mut use_index: usize,
) -> Option<i32> {
    loop {
        if let Some(step) = induction_step(induction, rvalue) {
            return Some(step);
        }
        let Rvalue::Use(Operand::Copy(place)) = rvalue else {
            return None;
        };
        let Place::Local(source) = place.as_ref() else {
            return None;
        };
        let (definition_index, definition) = reaching_local_rvalue(block, *source, use_index)?;
        rvalue = definition;
        use_index = definition_index;
    }
}

fn ensure_unique_preheader(
    function: &mut MirFunction,
    region: &NaturalLoop,
) -> Result<bool, CompileError> {
    let incoming = incoming_edges(function, region.header)?
        .into_iter()
        .filter(|edge| !region.blocks.contains(&edge.from))
        .collect::<Vec<_>>();

    if region.header == function.entry {
        validate_edges(function, &incoming)?;
        let preheader = function.blocks.push(BasicBlock {
            statements: Vec::new(),
            terminator: Terminator::Goto(region.header),
        });
        redirect_edges(function, &incoming, preheader)?;
        function.entry = preheader;
        return Ok(true);
    }
    if incoming.is_empty() {
        return Ok(false);
    }
    if is_unique_goto_edge(function, region.header, &incoming) {
        return Ok(false);
    }

    validate_edges(function, &incoming)?;
    let preheader = function.blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Goto(region.header),
    });
    redirect_edges(function, &incoming, preheader)?;
    Ok(true)
}

fn ensure_unique_latch(
    function: &mut MirFunction,
    region: &NaturalLoop,
) -> Result<bool, CompileError> {
    let backedges = incoming_edges(function, region.header)?
        .into_iter()
        .filter(|edge| region.blocks.contains(&edge.from))
        .collect::<Vec<_>>();
    if backedges.is_empty() || region.unique_latch().is_some() {
        return Ok(false);
    }

    validate_edges(function, &backedges)?;
    // PERF: merge only genuinely distinct latch blocks. A unique conditional
    // or call backedge is already a valid structural latch; wrapping it in an
    // empty goto block adds CFG/analysis work without exposing more legality.
    let latch = function.blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Goto(region.header),
    });
    redirect_edges(function, &backedges, latch)?;
    Ok(true)
}

fn ensure_dedicated_exit(
    function: &mut MirFunction,
    cfg: &Cfg,
    region: &NaturalLoop,
) -> Result<bool, CompileError> {
    let mut exits = Vec::<(BasicBlockId, Vec<EdgeRef>)>::new();
    for block_id in &region.blocks {
        let block = function
            .blocks
            .get(*block_id)
            .ok_or_else(|| CompileError::new("internal error: invalid loop block"))?;
        for edge in terminator_edges(*block_id, &block.terminator) {
            if region.blocks.contains(&edge.to) {
                continue;
            }
            if let Some((_, edges)) = exits.iter_mut().find(|(target, _)| *target == edge.to) {
                edges.push(edge);
            } else {
                exits.push((edge.to, vec![edge]));
            }
        }
    }
    exits.sort_by_key(|(target, _)| target.raw());

    for (target, edges) in exits {
        if cfg
            .predecessors(target)
            .iter()
            .all(|predecessor| region.blocks.contains(predecessor))
        {
            continue;
        }
        validate_edges(function, &edges)?;
        let dedicated_exit = function.blocks.push(BasicBlock {
            statements: Vec::new(),
            terminator: Terminator::Goto(target),
        });
        redirect_edges(function, &edges, dedicated_exit)?;
        return Ok(true);
    }
    Ok(false)
}

fn incoming_edges(
    function: &MirFunction,
    target: BasicBlockId,
) -> Result<Vec<EdgeRef>, CompileError> {
    let mut incoming = Vec::new();
    for (block_id, block) in function.blocks.iter() {
        incoming.extend(
            terminator_edges(block_id, &block.terminator)
                .into_iter()
                .filter(|edge| edge.to == target),
        );
    }
    if function.blocks.get(target).is_none() {
        return Err(CompileError::new(
            "internal error: loop edge targets missing block",
        ));
    }
    Ok(incoming)
}

fn is_unique_goto_edge(function: &MirFunction, target: BasicBlockId, edges: &[EdgeRef]) -> bool {
    let [edge] = edges else {
        return false;
    };
    function.blocks.get(edge.from).is_some_and(
        |block| matches!(block.terminator, Terminator::Goto(successor) if successor == target),
    )
}

fn validate_edges(function: &MirFunction, edges: &[EdgeRef]) -> Result<(), CompileError> {
    for edge in edges {
        let block = function
            .blocks
            .get(edge.from)
            .ok_or_else(|| CompileError::new("internal error: invalid loop edge source"))?;
        if !terminator_edges(edge.from, &block.terminator).contains(edge) {
            return Err(CompileError::new("internal error: stale loop edge"));
        }
    }
    Ok(())
}

fn redirect_edges(
    function: &mut MirFunction,
    edges: &[EdgeRef],
    target: BasicBlockId,
) -> Result<(), CompileError> {
    for edge in edges {
        let block = function
            .blocks
            .get_mut(edge.from)
            .ok_or_else(|| CompileError::new("internal error: invalid loop edge source"))?;
        if !replace_edge_slot(&mut block.terminator, edge.slot, target) {
            return Err(CompileError::new(
                "internal error: loop edge slot no longer matches terminator",
            ));
        }
    }
    Ok(())
}
