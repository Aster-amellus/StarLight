pub mod affine;
pub mod alias;
mod bounded_integer;
pub mod evaluation;
mod function_effects;
mod function_memory_summary;
pub mod loop_nest;
pub mod loop_transition;
pub mod memory_effects;
pub mod memory_ssa;
pub mod range;
pub mod reaching_definition;
mod recursive_region;
pub mod scev;
mod small_object_values;
pub mod value_stability;
pub mod vector_ir;
pub mod vector_lowering;
pub mod vector_plan;

use std::collections::HashSet;

use crate::mir::core::cfg::unique_terminator_successors;
use crate::mir::{BasicBlockId, MirFunction};

pub use function_effects::FunctionEffectAnalysis;
pub(crate) use function_memory_summary::FunctionMemorySummaryAnalysis;
pub use loop_nest::{LoopId, LoopNestAnalysis, LoopNestNode};
pub(crate) use recursive_region::{RecursiveCallSite, RecursiveRegionSummary};
pub(crate) use small_object_values::{SmallObjectValueAnalysis, SmallObjectValueQuery};
pub use vector_ir::{
    VirCost, VirExecutablePlan, VirFunctionPlan, VirNode, VirNodeKind, VirProducer,
    VirRejectReason, VirStore, VirStoreKind, VirTail, VirValueId, VirVectorLength,
    admitted_vir_cost, build_slp_vir_slices, estimate_vir_cost, legalize_vir_plan, verify_vir_plan,
};
pub use vector_lowering::{
    VectorBinaryOp, VectorLoweringNode, VectorLoweringNodeId, VectorLoweringNodeKind,
    VectorLoweringPlan, VectorLoweringRegion, VectorLoweringRejectReason, VectorLoweringStore,
    build_vector_lowering_plan,
};
pub use vector_plan::{
    ActiveLaneCount, ScalarReferenceRegion, ScalarStatementRef, VectorAccessKind, VectorAliasProof,
    VectorIterationSpace, VectorLengthContract, VectorMemoryAccess, VectorMemoryEvidence,
    VectorNoWrapObligation, VectorNoWrapProof, VectorPlan, VectorPlanAnalysis, VectorPlanDecision,
    VectorPlanRejectReason, VectorPlanRejection, VectorScalarBoundaryProof, VectorScevProof,
    VectorTailContract, VectorTripCount,
};

#[derive(Debug, Clone)]
pub struct Cfg {
    successors: Vec<Vec<BasicBlockId>>,
    predecessors: Vec<Vec<BasicBlockId>>,
}

impl Cfg {
    pub fn new(function: &MirFunction) -> Self {
        let mut successors = vec![Vec::new(); function.blocks.len()];
        let mut predecessors = vec![Vec::new(); function.blocks.len()];

        for (block_id, block) in function.blocks.iter() {
            let index = block_id.raw() as usize;
            let block_successors = unique_terminator_successors(&block.terminator);
            for target in &block_successors {
                let target_index = target.raw() as usize;
                if target_index < predecessors.len()
                    && !predecessors[target_index].contains(&block_id)
                {
                    predecessors[target_index].push(block_id);
                }
            }
            if index < successors.len() {
                successors[index] = block_successors;
            }
        }

        Self {
            successors,
            predecessors,
        }
    }

    pub fn successors(&self, block: BasicBlockId) -> &[BasicBlockId] {
        self.successors
            .get(block.raw() as usize)
            .map_or(&[], Vec::as_slice)
    }

    pub fn predecessors(&self, block: BasicBlockId) -> &[BasicBlockId] {
        self.predecessors
            .get(block.raw() as usize)
            .map_or(&[], Vec::as_slice)
    }
}

#[derive(Debug, Clone)]
pub struct DominatorTree {
    doms: Vec<Vec<bool>>,
    idoms: Vec<Option<BasicBlockId>>,
    entry: BasicBlockId,
}

impl DominatorTree {
    pub fn new(function: &MirFunction, cfg: &Cfg) -> Self {
        let len = function.blocks.len();
        let entry = function.entry;
        let reachable = reachable_blocks(function.entry, cfg, len);
        let mut doms = vec![vec![false; len]; len];

        for block in 0..len {
            if !reachable[block] {
                doms[block][block] = true;
                continue;
            }
            if block == entry.raw() as usize {
                doms[block][block] = true;
            } else {
                doms[block][..len].copy_from_slice(&reachable[..len]);
            }
        }

        let mut changed = true;
        while changed {
            changed = false;
            for block in 0..len {
                if block == entry.raw() as usize || !reachable[block] {
                    continue;
                }
                let block_id = BasicBlockId::from_raw(block as u32);
                let preds = cfg
                    .predecessors(block_id)
                    .iter()
                    .copied()
                    .filter(|pred| reachable[pred.raw() as usize])
                    .collect::<Vec<_>>();
                if preds.is_empty() {
                    continue;
                }

                let mut next = vec![true; len];
                for pred in preds {
                    let pred_index = pred.raw() as usize;
                    for (index, value) in next.iter_mut().enumerate() {
                        *value &= doms[pred_index][index];
                    }
                }
                next[block] = true;

                if next != doms[block] {
                    doms[block] = next;
                    changed = true;
                }
            }
        }

        let idoms = compute_idoms(&doms, entry);
        Self { doms, idoms, entry }
    }

    pub fn entry(&self) -> BasicBlockId {
        self.entry
    }

    pub fn dominates(&self, dominator: BasicBlockId, block: BasicBlockId) -> bool {
        self.doms
            .get(block.raw() as usize)
            .and_then(|row| row.get(dominator.raw() as usize))
            .copied()
            .unwrap_or(false)
    }

    pub fn immediate_dominator(&self, block: BasicBlockId) -> Option<BasicBlockId> {
        self.idoms.get(block.raw() as usize).copied().flatten()
    }

    pub fn dominance_frontier(&self, cfg: &Cfg) -> Vec<Vec<BasicBlockId>> {
        let mut frontier = vec![Vec::new(); self.doms.len()];
        for block_index in 0..self.doms.len() {
            let block = BasicBlockId::from_raw(block_index as u32);
            if cfg.predecessors(block).len() < 2 {
                continue;
            }
            let Some(idom) = self.immediate_dominator(block) else {
                continue;
            };
            for pred in cfg.predecessors(block) {
                let mut runner = *pred;
                while runner != idom {
                    let runner_index = runner.raw() as usize;
                    if !frontier[runner_index].contains(&block) {
                        frontier[runner_index].push(block);
                    }
                    let Some(next) = self.immediate_dominator(runner) else {
                        break;
                    };
                    runner = next;
                }
            }
        }
        frontier
    }
}

/// One reducible loop region, uniquely identified by its dominating header.
///
/// `blocks` is the union of the natural-loop closures for every backedge.
/// Consumers that require canonical steady-state control must use
/// [`NaturalLoop::unique_latch`] rather than choosing one backedge.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NaturalLoop {
    pub header: BasicBlockId,
    pub latches: Vec<BasicBlockId>,
    pub blocks: Vec<BasicBlockId>,
}

impl NaturalLoop {
    /// Returns the sole latch, conservatively rejecting multi-backedge loops.
    pub fn unique_latch(&self) -> Option<BasicBlockId> {
        let [latch] = self.latches.as_slice() else {
            return None;
        };
        Some(*latch)
    }
}

#[derive(Debug, Clone)]
pub struct LoopInfo {
    pub loops: Vec<NaturalLoop>,
}

impl LoopInfo {
    pub fn new(function: &MirFunction, cfg: &Cfg, doms: &DominatorTree) -> Self {
        let mut loops = Vec::<NaturalLoop>::new();
        for (block_id, _) in function.blocks.iter() {
            for target in cfg.successors(block_id) {
                if doms.dominates(*target, block_id) {
                    let backedge_loop = collect_natural_loop(*target, block_id, cfg);
                    if let Some(natural_loop) = loops
                        .iter_mut()
                        .find(|natural_loop| natural_loop.header == *target)
                    {
                        natural_loop.latches.push(block_id);
                        natural_loop.latches.sort_by_key(|latch| latch.raw());
                        natural_loop.blocks.extend(backedge_loop.blocks);
                        natural_loop.blocks.sort_by_key(|block| block.raw());
                        natural_loop.blocks.dedup();
                    } else {
                        loops.push(backedge_loop);
                    }
                }
            }
        }
        Self { loops }
    }
}

fn compute_idoms(doms: &[Vec<bool>], entry: BasicBlockId) -> Vec<Option<BasicBlockId>> {
    let mut idoms = vec![None; doms.len()];
    for block in 0..doms.len() {
        if block == entry.raw() as usize {
            continue;
        }
        let strict_doms = (0..doms.len())
            .filter(|dom| *dom != block && doms[block][*dom])
            .collect::<Vec<_>>();
        for candidate in &strict_doms {
            if strict_doms
                .iter()
                .all(|other| *other == *candidate || doms[*candidate][*other])
            {
                idoms[block] = Some(BasicBlockId::from_raw(*candidate as u32));
                break;
            }
        }
    }
    idoms
}

fn reachable_blocks(entry: BasicBlockId, cfg: &Cfg, len: usize) -> Vec<bool> {
    let mut reachable = vec![false; len];
    let mut worklist = vec![entry];
    let mut cursor = 0usize;
    while cursor < worklist.len() {
        let block = worklist[cursor];
        cursor += 1;
        let index = block.raw() as usize;
        if index >= len || reachable[index] {
            continue;
        }
        reachable[index] = true;
        for target in cfg.successors(block) {
            worklist.push(*target);
        }
    }
    reachable
}

fn collect_natural_loop(header: BasicBlockId, latch: BasicBlockId, cfg: &Cfg) -> NaturalLoop {
    let mut set = HashSet::from([header]);
    let mut stack = Vec::new();
    // A self-edge is already a complete natural loop. Pushing its header
    // would walk through the external preheader and incorrectly absorb every
    // predecessor into the loop body.
    if set.insert(latch) {
        stack.push(latch);
    }
    while let Some(block) = stack.pop() {
        for pred in cfg.predecessors(block) {
            if !set.insert(*pred) {
                continue;
            }
            if *pred != header {
                stack.push(*pred);
            }
        }
    }
    let mut blocks = set.into_iter().collect::<Vec<_>>();
    blocks.sort_by_key(|block| block.raw());
    NaturalLoop {
        header,
        latches: vec![latch],
        blocks,
    }
}
