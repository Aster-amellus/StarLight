use std::collections::HashSet;

use crate::mir::analysis::{Cfg, NaturalLoop};
use crate::mir::{BasicBlockId, MirFunction, Terminator};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct LoopExitReentry {
    pub reaches_loop_without_preheader: bool,
    pub reaches_preheader: bool,
}

pub(super) fn loop_exit_reentry(
    cfg: &Cfg,
    loop_blocks: &HashSet<BasicBlockId>,
    preheader: BasicBlockId,
) -> LoopExitReentry {
    let mut reentry = LoopExitReentry::default();
    for block in loop_blocks {
        for successor in cfg.successors(*block) {
            if loop_blocks.contains(successor) {
                continue;
            }
            let reachability = outside_loop_reachability(cfg, *successor, loop_blocks, preheader);
            reentry.reaches_preheader |= reachability.reaches_preheader;
            if reachability.reaches_loop_without_preheader {
                reentry.reaches_loop_without_preheader = true;
                return reentry;
            }
        }
    }
    reentry
}

fn outside_loop_reachability(
    cfg: &Cfg,
    start: BasicBlockId,
    loop_blocks: &HashSet<BasicBlockId>,
    preheader: BasicBlockId,
) -> LoopExitReentry {
    let mut reentry = LoopExitReentry::default();
    let mut stack = vec![start];
    let mut visited = HashSet::new();
    while let Some(block) = stack.pop() {
        if !visited.insert(block) {
            continue;
        }
        if block == preheader {
            reentry.reaches_preheader = true;
            continue;
        }
        if loop_blocks.contains(&block) {
            reentry.reaches_loop_without_preheader = true;
            return reentry;
        }
        stack.extend(cfg.successors(block).iter().copied());
    }
    reentry
}

pub(super) fn is_supported_latch(function: &MirFunction, natural_loop: &NaturalLoop) -> bool {
    function
        .blocks
        .get(natural_loop.latch)
        .map(|block| match &block.terminator {
            Terminator::Goto(target) => *target == natural_loop.header,
            Terminator::SwitchBool {
                false_target,
                true_target,
                ..
            } => *false_target == natural_loop.header || *true_target == natural_loop.header,
            Terminator::SwitchInt {
                cases,
                default_target,
                ..
            } => {
                *default_target == natural_loop.header
                    || cases.iter().any(|case| case.target == natural_loop.header)
            }
            Terminator::Call { .. } | Terminator::Return(_) | Terminator::Unreachable => false,
        })
        .unwrap_or(false)
}
