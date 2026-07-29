use std::collections::{BTreeMap, HashSet};

use crate::mir::ssa::{MirSsaBlockId, MirSsaFunction, MirSsaTerminator};

#[derive(Debug, Clone)]
pub struct SsaCfg {
    successors: Vec<Vec<MirSsaBlockId>>,
    predecessors: Vec<Vec<MirSsaBlockId>>,
    reachable: Vec<bool>,
}

impl SsaCfg {
    pub fn new(function: &MirSsaFunction) -> Self {
        let successors = successors(function);
        let predecessors = predecessors(function.blocks.len(), &successors);
        let reachable = reachable(function.entry, &successors);
        Self {
            successors,
            predecessors,
            reachable,
        }
    }

    pub fn successors(&self) -> &[Vec<MirSsaBlockId>] {
        &self.successors
    }

    pub fn predecessors(&self) -> &[Vec<MirSsaBlockId>] {
        &self.predecessors
    }

    pub fn reachable(&self) -> &[bool] {
        &self.reachable
    }
}

#[derive(Debug, Clone)]
pub struct SsaDominatorTree {
    doms: Vec<Vec<bool>>,
    entry: MirSsaBlockId,
}

pub type SsaNaturalLoop = HashSet<MirSsaBlockId>;

pub fn natural_loops(cfg: &SsaCfg, doms: &SsaDominatorTree) -> Vec<SsaNaturalLoop> {
    let mut loops = BTreeMap::<MirSsaBlockId, SsaNaturalLoop>::new();
    for (from_index, successors) in cfg.successors().iter().enumerate() {
        let from = MirSsaBlockId::from_raw(from_index as u32);
        for header in successors {
            if !doms.dominates(*header, from) {
                continue;
            }
            let mut blocks = HashSet::from([*header, from]);
            let mut pending = vec![from];
            while let Some(block) = pending.pop() {
                for predecessor in &cfg.predecessors()[block.raw() as usize] {
                    if doms.dominates(*header, *predecessor)
                        && blocks.insert(*predecessor)
                        && *predecessor != *header
                    {
                        pending.push(*predecessor);
                    }
                }
            }
            loops.entry(*header).or_default().extend(blocks);
        }
    }
    loops.into_values().collect()
}

impl SsaDominatorTree {
    pub fn new(function: &MirSsaFunction) -> Self {
        let len = function.blocks.len();
        let entry = function.entry.raw() as usize;
        let successors = successors(function);
        let predecessors = predecessors(len, &successors);
        let reachable = reachable(function.entry, &successors);
        let mut doms = vec![vec![false; len]; len];

        for block in 0..len {
            if !reachable[block] || block == entry {
                doms[block][block] = true;
            } else {
                doms[block][..len].copy_from_slice(&reachable[..len]);
            }
        }

        let mut changed = true;
        while changed {
            changed = false;
            for block in 0..len {
                if block == entry || !reachable[block] {
                    continue;
                }
                let preds = predecessors[block]
                    .iter()
                    .copied()
                    .filter(|pred| reachable[pred.raw() as usize])
                    .collect::<Vec<_>>();
                if preds.is_empty() {
                    continue;
                }

                let mut next = vec![true; len];
                for pred in preds {
                    for (index, value) in next.iter_mut().enumerate() {
                        *value &= doms[pred.raw() as usize][index];
                    }
                }
                next[block] = true;

                if next != doms[block] {
                    doms[block] = next;
                    changed = true;
                }
            }
        }

        Self {
            doms,
            entry: function.entry,
        }
    }

    pub fn children(&self) -> Vec<Vec<MirSsaBlockId>> {
        let mut children = vec![Vec::new(); self.doms.len()];
        for block in 0..self.doms.len() {
            let block_id = MirSsaBlockId::from_raw(block as u32);
            if block_id == self.entry {
                continue;
            }
            if let Some(idom) = self.immediate_dominator(block_id) {
                children[idom.raw() as usize].push(block_id);
            }
        }
        children
    }

    pub fn dominates(&self, dominator: MirSsaBlockId, block: MirSsaBlockId) -> bool {
        self.doms
            .get(block.raw() as usize)
            .and_then(|row| row.get(dominator.raw() as usize))
            .copied()
            .unwrap_or(false)
    }

    fn immediate_dominator(&self, block: MirSsaBlockId) -> Option<MirSsaBlockId> {
        let block_index = block.raw() as usize;
        let strict_doms = (0..self.doms.len())
            .filter(|dom| *dom != block_index && self.doms[block_index][*dom])
            .collect::<Vec<_>>();
        for candidate in &strict_doms {
            if strict_doms
                .iter()
                .all(|other| *other == *candidate || self.doms[*candidate][*other])
            {
                return Some(MirSsaBlockId::from_raw(*candidate as u32));
            }
        }
        None
    }
}

fn successors(function: &MirSsaFunction) -> Vec<Vec<MirSsaBlockId>> {
    let mut successors = vec![Vec::new(); function.blocks.len()];
    for (block_id, block) in function.blocks.iter() {
        push_terminator_successors(&block.terminator, &mut successors[block_id.raw() as usize]);
    }
    successors
}

fn predecessors(len: usize, successors: &[Vec<MirSsaBlockId>]) -> Vec<Vec<MirSsaBlockId>> {
    let mut predecessors = vec![Vec::new(); len];
    for (block, block_successors) in successors.iter().enumerate() {
        for successor in block_successors {
            let index = successor.raw() as usize;
            if index < len && !predecessors[index].contains(&MirSsaBlockId::from_raw(block as u32))
            {
                predecessors[index].push(MirSsaBlockId::from_raw(block as u32));
            }
        }
    }
    predecessors
}

fn reachable(entry: MirSsaBlockId, successors: &[Vec<MirSsaBlockId>]) -> Vec<bool> {
    let mut reachable = vec![false; successors.len()];
    let mut worklist = vec![entry];
    let mut cursor = 0usize;
    while cursor < worklist.len() {
        let block = worklist[cursor];
        cursor += 1;
        let index = block.raw() as usize;
        if index >= successors.len() || reachable[index] {
            continue;
        }
        reachable[index] = true;
        for successor in &successors[index] {
            worklist.push(*successor);
        }
    }
    reachable
}

fn push_terminator_successors(terminator: &MirSsaTerminator, out: &mut Vec<MirSsaBlockId>) {
    match terminator {
        MirSsaTerminator::Goto(target) | MirSsaTerminator::Call { target, .. } => {
            push_successor(out, *target);
        }
        MirSsaTerminator::SwitchBool {
            false_target,
            true_target,
            ..
        } => {
            push_successor(out, *false_target);
            push_successor(out, *true_target);
        }
        MirSsaTerminator::SwitchInt {
            cases,
            default_target,
            ..
        } => {
            push_successor(out, *default_target);
            for case in cases {
                push_successor(out, case.target);
            }
        }
        MirSsaTerminator::Return(_) | MirSsaTerminator::Unreachable => {}
    }
}

fn push_successor(out: &mut Vec<MirSsaBlockId>, block: MirSsaBlockId) {
    if !out.contains(&block) {
        out.push(block);
    }
}
