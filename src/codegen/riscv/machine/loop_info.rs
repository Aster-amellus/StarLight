use std::collections::{BTreeMap, BTreeSet};

use super::cfg::MachineCfgFacts;
use super::{MachineBlockId, MachineFunction};

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct MachineNaturalLoop {
    pub(crate) header: MachineBlockId,
    pub(crate) latches: Vec<MachineBlockId>,
    pub(crate) blocks: BTreeSet<MachineBlockId>,
    pub(crate) preheader: Option<MachineBlockId>,
    pub(crate) nesting_depth: u32,
}

/// Shared natural-loop facts for Machine passes.
///
/// The analysis consumes the same bounded CFG as liveness and GreedyRA. A
/// function whose explicit successors cannot be represented by that CFG is
/// rejected instead of giving different backend stages incompatible loop
/// views.
#[derive(Debug, Clone)]
pub(crate) struct MachineLoopInfo {
    cfg: MachineCfgFacts,
    loops: Vec<MachineNaturalLoop>,
}

impl MachineLoopInfo {
    pub(crate) fn new(function: &MachineFunction) -> Option<Self> {
        let cfg = MachineCfgFacts::new(function)?;
        let mut by_header =
            BTreeMap::<MachineBlockId, (BTreeSet<MachineBlockId>, Vec<MachineBlockId>)>::new();
        for latch in cfg.reachable_blocks() {
            for header in cfg.successors(latch) {
                if !cfg.dominates(*header, latch) {
                    continue;
                }
                let natural = cfg.natural_loop_blocks(*header, latch);
                let (blocks, latches) = by_header
                    .entry(*header)
                    .or_insert_with(|| (BTreeSet::new(), Vec::new()));
                blocks.extend(natural);
                if !latches.contains(&latch) {
                    latches.push(latch);
                }
            }
        }

        let loop_blocks = by_header
            .values()
            .map(|(blocks, _)| blocks.clone())
            .collect::<Vec<_>>();
        let mut loops = by_header
            .into_iter()
            .map(|(header, (blocks, mut latches))| {
                latches.sort_by_key(|block| block.raw());
                let outside_predecessors = cfg
                    .predecessors(header)
                    .iter()
                    .copied()
                    .filter(|predecessor| !blocks.contains(predecessor))
                    .collect::<Vec<_>>();
                let preheader = match outside_predecessors.as_slice() {
                    [preheader] => Some(*preheader),
                    _ => None,
                };
                let nesting_depth = 1 + loop_blocks
                    .iter()
                    .filter(|outer| **outer != blocks && outer.is_superset(&blocks))
                    .count() as u32;
                MachineNaturalLoop {
                    header,
                    latches,
                    blocks,
                    preheader,
                    nesting_depth,
                }
            })
            .collect::<Vec<_>>();
        loops.sort_by_key(|natural| {
            (
                std::cmp::Reverse(natural.nesting_depth),
                natural.header.raw(),
            )
        });
        Some(Self { cfg, loops })
    }

    pub(crate) fn loops(&self) -> &[MachineNaturalLoop] {
        &self.loops
    }

    pub(crate) fn cfg(&self) -> &MachineCfgFacts {
        &self.cfg
    }
}
