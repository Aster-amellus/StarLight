use std::collections::{BTreeMap, BTreeSet, VecDeque};

use super::target::ZERO;
use super::{
    MachineBlockId, MachineFunction, MachineOpcode, MachineOperand, MachineReg, PseudoOpcode,
    RvOpcode,
};

#[derive(Debug, Clone)]
pub(super) struct MachineCfgFacts {
    reachable: BTreeSet<MachineBlockId>,
    successors: BTreeMap<MachineBlockId, Vec<MachineBlockId>>,
    predecessors: BTreeMap<MachineBlockId, Vec<MachineBlockId>>,
    dominators: BTreeMap<MachineBlockId, BTreeSet<MachineBlockId>>,
}

impl MachineCfgFacts {
    pub(super) fn new(function: &MachineFunction) -> Option<Self> {
        // `block_successors` intentionally models only a contiguous trailing
        // terminator bundle, while sparse SwitchInt lowering can interleave
        // earlier branches with constant materialization. Liveness and RA use
        // that same bounded CFG, so consuming the extra edges only here would
        // make their live-range proofs disagree. Conservatively reject such a
        // function until all Machine CFG consumers share the complete model.
        if !machine_cfg_matches_explicit_successors(function) {
            return None;
        }
        Self::from_bounded_cfg(function)
    }

    /// Builds the exact bounded CFG consumed by liveness and register
    /// allocation, even when earlier explicit branches are not representable.
    pub(super) fn from_bounded_cfg(function: &MachineFunction) -> Option<Self> {
        let successors = function
            .blocks
            .iter()
            .map(|(block, data)| (block, function.block_successors(data)))
            .collect::<BTreeMap<_, _>>();
        let mut predecessors = function
            .blocks
            .iter()
            .map(|(block, _)| (block, Vec::new()))
            .collect::<BTreeMap<_, _>>();
        for (block, block_successors) in &successors {
            for successor in block_successors {
                let entries = predecessors.get_mut(successor)?;
                if !entries.contains(block) {
                    entries.push(*block);
                }
            }
        }
        for entries in predecessors.values_mut() {
            entries.sort_by_key(|block| block.raw());
        }

        let mut reachable = BTreeSet::new();
        let mut worklist = VecDeque::from([function.entry]);
        while let Some(block) = worklist.pop_front() {
            if !reachable.insert(block) {
                continue;
            }
            for successor in successors.get(&block)? {
                if !reachable.contains(successor) {
                    worklist.push_back(*successor);
                }
            }
        }

        let mut dominators = function
            .blocks
            .ids()
            .map(|block| {
                let initial = if block == function.entry || !reachable.contains(&block) {
                    BTreeSet::from([block])
                } else {
                    reachable.clone()
                };
                (block, initial)
            })
            .collect::<BTreeMap<_, _>>();
        loop {
            let mut changed = false;
            for block in reachable
                .iter()
                .copied()
                .filter(|block| *block != function.entry)
            {
                let mut block_predecessors = predecessors
                    .get(&block)?
                    .iter()
                    .filter(|predecessor| reachable.contains(predecessor));
                let mut next = if let Some(first) = block_predecessors.next() {
                    dominators.get(first)?.clone()
                } else {
                    BTreeSet::new()
                };
                for predecessor in block_predecessors {
                    let predecessor_dominators = dominators.get(predecessor)?;
                    next.retain(|candidate| predecessor_dominators.contains(candidate));
                }
                next.insert(block);
                if dominators.get(&block) != Some(&next) {
                    dominators.insert(block, next);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        Some(Self {
            reachable,
            successors,
            predecessors,
            dominators,
        })
    }

    pub(super) fn successors(&self, block: MachineBlockId) -> &[MachineBlockId] {
        if !self.reachable.contains(&block) {
            return &[];
        }
        self.successors.get(&block).map_or(&[], Vec::as_slice)
    }

    pub(super) fn predecessors(&self, block: MachineBlockId) -> &[MachineBlockId] {
        if !self.reachable.contains(&block) {
            return &[];
        }
        self.predecessors.get(&block).map_or(&[], Vec::as_slice)
    }

    pub(super) fn is_reachable(&self, block: MachineBlockId) -> bool {
        self.reachable.contains(&block)
    }

    pub(super) fn dominates(&self, dominator: MachineBlockId, block: MachineBlockId) -> bool {
        self.reachable.contains(&block)
            && self.dominates_including_unreachable_self(dominator, block)
    }

    pub(super) fn loop_nesting_depths(&self) -> BTreeMap<MachineBlockId, u32> {
        let mut depths = BTreeMap::new();
        let mut seen = BTreeSet::new();
        for (latch, successors) in &self.successors {
            for header in successors {
                if !self.dominates_including_unreachable_self(*header, *latch) {
                    continue;
                }
                let blocks = self.natural_loop_blocks(*header, *latch);
                if !seen.insert(blocks.clone()) {
                    continue;
                }
                for block in blocks {
                    *depths.entry(block).or_insert(0) += 1;
                }
            }
        }
        depths
    }

    /// Reachable blocks in deterministic identifier order.
    pub(super) fn reachable_blocks(&self) -> impl Iterator<Item = MachineBlockId> + '_ {
        self.reachable.iter().copied()
    }

    pub(super) fn deepest_common_dominator(
        &self,
        blocks: &[MachineBlockId],
    ) -> Option<MachineBlockId> {
        self.common_dominators_deepest_first(blocks)
            .into_iter()
            .next()
    }

    pub(super) fn dominated_by(&self, dominator: MachineBlockId) -> BTreeSet<MachineBlockId> {
        self.reachable
            .iter()
            .copied()
            .filter(|block| self.dominates(dominator, *block))
            .collect()
    }

    /// Reconstructs the reverse-closed natural loop for a proven backedge.
    pub(super) fn natural_loop_blocks(
        &self,
        header: MachineBlockId,
        latch: MachineBlockId,
    ) -> BTreeSet<MachineBlockId> {
        self.natural_loop_blocks_bounded(header, latch, usize::MAX)
            .unwrap_or_default()
    }

    pub(super) fn natural_loop_blocks_bounded(
        &self,
        header: MachineBlockId,
        latch: MachineBlockId,
        max_blocks: usize,
    ) -> Option<BTreeSet<MachineBlockId>> {
        let mut blocks = BTreeSet::from([header]);
        let mut worklist = vec![latch];
        while let Some(block) = worklist.pop() {
            if blocks.contains(&block) {
                continue;
            }
            if blocks.len() == max_blocks {
                return None;
            }
            blocks.insert(block);
            worklist.extend(self.predecessors(block).iter().copied());
        }
        Some(blocks)
    }

    /// Returns a deterministic topological order after omitting one edge.
    ///
    /// Loop consumers use this both as an acyclicity proof and as the common
    /// traversal order for path-sensitive data-flow over a natural loop.
    pub(super) fn topological_order_ignoring_edge(
        &self,
        blocks: &BTreeSet<MachineBlockId>,
        ignored_edge: Option<(MachineBlockId, MachineBlockId)>,
    ) -> Option<Vec<MachineBlockId>> {
        let mut indegree = blocks
            .iter()
            .map(|block| (*block, 0usize))
            .collect::<BTreeMap<_, _>>();
        for block in blocks {
            for successor in self.successors(*block) {
                if ignored_edge == Some((*block, *successor)) {
                    continue;
                }
                if let Some(count) = indegree.get_mut(successor) {
                    *count += 1;
                }
            }
        }
        let mut worklist = indegree
            .iter()
            .filter_map(|(block, count)| (*count == 0).then_some(*block))
            .collect::<Vec<_>>();
        let mut order = Vec::with_capacity(blocks.len());
        while let Some(block) = worklist.pop() {
            order.push(block);
            for successor in self.successors(block) {
                if ignored_edge == Some((block, *successor)) {
                    continue;
                }
                let Some(count) = indegree.get_mut(successor) else {
                    continue;
                };
                *count -= 1;
                if *count == 0 {
                    worklist.push(*successor);
                }
            }
        }
        (order.len() == blocks.len()).then_some(order)
    }

    /// Finds the sole `body -> copy-only latch -> body` successor.
    pub(super) fn unique_split_copy_latch(
        &self,
        function: &MachineFunction,
        body: MachineBlockId,
    ) -> Option<MachineBlockId> {
        if self.successors(body).contains(&body) {
            return None;
        }
        let mut matches = self.successors(body).iter().copied().filter(|latch| {
            *latch != body
                && self.predecessors(*latch) == [body]
                && copy_only_latch_target(function, *latch) == Some(body)
        });
        let latch = matches.next()?;
        matches.next().is_none().then_some(latch)
    }

    fn common_dominators_deepest_first(&self, blocks: &[MachineBlockId]) -> Vec<MachineBlockId> {
        let Some(first) = blocks.first().copied() else {
            return Vec::new();
        };
        let Some(mut common) = self.dominators.get(&first).cloned() else {
            return Vec::new();
        };
        for block in blocks.iter().copied().skip(1) {
            let Some(dominators) = self.dominators.get(&block) else {
                return Vec::new();
            };
            common.retain(|candidate| dominators.contains(candidate));
        }
        let mut common = common.into_iter().collect::<Vec<_>>();
        common.sort_by_key(|candidate| {
            (
                std::cmp::Reverse(self.dominators.get(candidate).map_or(0, BTreeSet::len)),
                candidate.raw(),
            )
        });
        common
    }

    fn dominates_including_unreachable_self(
        &self,
        dominator: MachineBlockId,
        block: MachineBlockId,
    ) -> bool {
        self.dominators
            .get(&block)
            .is_some_and(|dominators| dominators.contains(&dominator))
    }
}

pub(super) fn copy_only_latch_target(
    function: &MachineFunction,
    latch: MachineBlockId,
) -> Option<MachineBlockId> {
    let latch_data = function.blocks.get(latch)?;
    let (jump, copies) = latch_data.insts.split_last()?;
    if copies.is_empty()
        || !copies.iter().all(|inst| {
            inst.opcode == MachineOpcode::Pseudo(PseudoOpcode::Copy)
                && inst.implicit_uses.is_empty()
                && inst.implicit_defs.is_empty()
        })
        || latch_data.explicit_successors().len() != 1
    {
        return None;
    }
    zero_jump_target(jump)
}

fn zero_jump_target(inst: &super::MachineInst) -> Option<MachineBlockId> {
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
    (inst.opcode == MachineOpcode::Rv(RvOpcode::Jal) && *reg == ZERO).then_some(*target)
}

/// Whether every explicit Machine branch edge is represented by the bounded
/// successor model used by liveness and register allocation.
fn machine_cfg_matches_explicit_successors(function: &MachineFunction) -> bool {
    function.blocks.get(function.entry).is_some()
        && function.blocks.iter().all(|(_, block)| {
            let explicit = block.explicit_successors();
            explicit
                .iter()
                .all(|target| function.blocks.get(*target).is_some())
                && block.has_explicit_successors(&function.block_successors(block))
        })
}
