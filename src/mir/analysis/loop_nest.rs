use std::collections::{BTreeMap, BTreeSet};

use crate::mir::BasicBlockId;
use crate::mir::analysis::LoopInfo;

pub type LoopId = usize;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoopNestNode {
    pub parent: Option<LoopId>,
    pub children: Vec<LoopId>,
    pub depth: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoopNestAnalysis {
    nodes: Vec<LoopNestNode>,
    header_to_loops: BTreeMap<BasicBlockId, Vec<LoopId>>,
    innermost_loop_for_block: BTreeMap<BasicBlockId, LoopId>,
}

impl LoopNestAnalysis {
    pub fn new(loops: &LoopInfo) -> Self {
        let loop_block_sets = loops
            .loops
            .iter()
            .map(|natural_loop| natural_loop.blocks.iter().copied().collect::<BTreeSet<_>>())
            .collect::<Vec<_>>();

        let parents = loop_block_sets
            .iter()
            .enumerate()
            .map(|(loop_id, blocks)| parent_loop(loop_id, blocks, &loop_block_sets))
            .collect::<Vec<_>>();
        let depths = loop_block_sets
            .iter()
            .enumerate()
            .map(|(loop_id, _)| loop_depth(loop_id, &parents, &mut Vec::new()))
            .collect::<Vec<_>>();

        let mut children = vec![Vec::new(); loop_block_sets.len()];
        for (loop_id, parent) in parents.iter().copied().enumerate() {
            if let Some(parent) = parent {
                children[parent].push(loop_id);
            }
        }

        let mut nodes = Vec::with_capacity(loop_block_sets.len());
        for loop_id in 0..loop_block_sets.len() {
            children[loop_id].sort_by_key(|child| {
                let natural_loop = &loops.loops[*child];
                (natural_loop.header.raw(), natural_loop.latch.raw())
            });
            nodes.push(LoopNestNode {
                parent: parents[loop_id],
                children: children[loop_id].clone(),
                depth: depths[loop_id],
            });
        }

        let mut header_to_loops = BTreeMap::<BasicBlockId, Vec<LoopId>>::new();
        let mut innermost_loop_for_block = BTreeMap::<BasicBlockId, LoopId>::new();
        for (loop_id, natural_loop) in loops.loops.iter().enumerate() {
            header_to_loops
                .entry(natural_loop.header)
                .or_default()
                .push(loop_id);
            for block in &natural_loop.blocks {
                let replace = innermost_loop_for_block
                    .get(block)
                    .copied()
                    .is_none_or(|current| {
                        depths[loop_id] > depths[current]
                            || (depths[loop_id] == depths[current]
                                && natural_loop.blocks.len() < loops.loops[current].blocks.len())
                    });
                if replace {
                    innermost_loop_for_block.insert(*block, loop_id);
                }
            }
        }

        Self {
            nodes,
            header_to_loops,
            innermost_loop_for_block,
        }
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    pub fn node(&self, loop_id: LoopId) -> Option<&LoopNestNode> {
        self.nodes.get(loop_id)
    }

    pub fn parent(&self, loop_id: LoopId) -> Option<LoopId> {
        self.node(loop_id).and_then(|node| node.parent)
    }

    pub fn children(&self, loop_id: LoopId) -> &[LoopId] {
        self.node(loop_id)
            .map_or(&[], |node| node.children.as_slice())
    }

    pub fn depth(&self, loop_id: LoopId) -> Option<usize> {
        self.node(loop_id).map(|node| node.depth)
    }

    pub fn is_innermost(&self, loop_id: LoopId) -> bool {
        self.children(loop_id).is_empty()
    }

    pub fn loops_for_header(&self, header: BasicBlockId) -> &[LoopId] {
        self.header_to_loops.get(&header).map_or(&[], Vec::as_slice)
    }

    pub fn innermost_loop_for_block(&self, block: BasicBlockId) -> Option<LoopId> {
        self.innermost_loop_for_block.get(&block).copied()
    }
}

fn parent_loop(
    loop_id: LoopId,
    blocks: &BTreeSet<BasicBlockId>,
    loop_block_sets: &[BTreeSet<BasicBlockId>],
) -> Option<LoopId> {
    // A loop parent must strictly contain the child loop's blocks. Choosing the
    // smallest strict superset gives the immediate parent and leaves sibling
    // loops, irreducible overlaps, and duplicate-header loops unparented rather
    // than inventing an unsafe tree edge.
    loop_block_sets
        .iter()
        .enumerate()
        .filter(|(candidate, candidate_blocks)| {
            *candidate != loop_id
                && candidate_blocks.len() > blocks.len()
                && candidate_blocks.is_superset(blocks)
        })
        .min_by_key(|(_, candidate_blocks)| candidate_blocks.len())
        .map(|(candidate, _)| candidate)
}

fn loop_depth(loop_id: LoopId, parents: &[Option<LoopId>], visiting: &mut Vec<LoopId>) -> usize {
    if visiting.contains(&loop_id) {
        return 1;
    }
    let Some(parent) = parents.get(loop_id).copied().flatten() else {
        return 1;
    };
    visiting.push(loop_id);
    let depth = 1 + loop_depth(parent, parents, visiting);
    visiting.pop();
    depth
}
