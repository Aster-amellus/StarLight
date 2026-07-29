use crate::error::CompileError;
use crate::mir::analysis::{Cfg, DominatorTree, LoopInfo, NaturalLoop};
use crate::mir::core::cfg::{EdgeRef, replace_edge_slot, terminator_edges};
use crate::mir::core::loop_shape::CanonicalLoop;
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::framework::{ChangeSet, PassInfo};
use crate::mir::{BasicBlock, BasicBlockId, MirFunction, MirProgram, Terminator};

pub struct LoopSimplify;

#[derive(Debug, Clone, Copy)]
enum LoopSimplifyChange {
    Preheader,
    Latch,
    DedicatedExit,
}

#[derive(Debug, Default)]
struct LoopSimplifyChanges {
    preheaders: usize,
    latches: usize,
    dedicated_exits: usize,
    canonical_loops_verified: usize,
}

impl LoopSimplifyChanges {
    fn record(&mut self, change: LoopSimplifyChange) {
        match change {
            LoopSimplifyChange::Preheader => self.preheaders += 1,
            LoopSimplifyChange::Latch => self.latches += 1,
            LoopSimplifyChange::DedicatedExit => self.dedicated_exits += 1,
        }
    }

    fn changed(&self) -> bool {
        self.preheaders != 0 || self.latches != 0 || self.dedicated_exits != 0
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
        let mut changed_functions = 0usize;
        let mut preheaders = 0usize;
        let mut latches = 0usize;
        let mut dedicated_exits = 0usize;
        let mut canonical_loops_verified = 0usize;
        for function in &mut program.functions {
            let changes = simplify_function(function)?;
            if changes.changed() {
                changed_functions += 1;
            }
            preheaders += changes.preheaders;
            latches += changes.latches;
            dedicated_exits += changes.dedicated_exits;
            canonical_loops_verified += changes.canonical_loops_verified;
        }
        ctx.stats
            .inc(self.info().name, "changed_functions", changed_functions);
        ctx.stats
            .inc(self.info().name, "preheaders_inserted", preheaders);
        ctx.stats.inc(self.info().name, "latches_inserted", latches);
        ctx.stats.inc(
            self.info().name,
            "dedicated_exits_inserted",
            dedicated_exits,
        );
        ctx.stats.inc(
            self.info().name,
            "canonical_loops_verified",
            canonical_loops_verified,
        );
        Ok(ChangeSet::cfg().preserved_if(changed_functions != 0))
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
        }

        let Some(change) = change else {
            for region in regions {
                if !doms.dominates(function.entry, region.header) {
                    continue;
                }
                if CanonicalLoop::analyze(function, &cfg, region).is_none() {
                    return Err(CompileError::new(format!(
                        "internal error: loop-simplify did not canonicalize loop header bb{}",
                        region.header.raw()
                    )));
                }
                changes.canonical_loops_verified += 1;
            }
            return Ok(changes);
        };
        changes.record(change);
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
    if backedges.is_empty() || is_unique_goto_edge(function, region.header, &backedges) {
        return Ok(false);
    }

    validate_edges(function, &backedges)?;
    // PERF: existing loop consumers model one explicit latch update. Merging
    // equivalent backedges exposes those general transforms; later CFG cleanup
    // can remove the bridge when no consumer leaves useful work on it.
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
