use std::collections::HashSet;

use crate::error::CompileError;
use crate::mir::analysis::{Cfg, DominatorTree, LoopInfo, NaturalLoop};
use crate::mir::passes::MirPass;
use crate::mir::{BasicBlock, BasicBlockId, MirFunction, MirProgram, Terminator};

pub struct LoopSimplify;

impl MirPass for LoopSimplify {
    fn name(&self) -> &'static str {
        "loop-simplify"
    }

    fn run(&mut self, program: &mut MirProgram) -> Result<(), CompileError> {
        for function in &mut program.functions {
            simplify_function(function)?;
        }
        Ok(())
    }
}

fn simplify_function(function: &mut MirFunction) -> Result<(), CompileError> {
    loop {
        let cfg = Cfg::new(function);
        let doms = DominatorTree::new(function, &cfg);
        let loops = LoopInfo::new(function, &cfg, &doms);
        let mut changed = false;

        for natural_loop in &loops.loops {
            if ensure_unique_preheader(function, &cfg, natural_loop)? {
                changed = true;
                break;
            }
        }

        if !changed {
            return Ok(());
        }
    }
}

fn ensure_unique_preheader(
    function: &mut MirFunction,
    cfg: &Cfg,
    natural_loop: &NaturalLoop,
) -> Result<bool, CompileError> {
    let loop_blocks = natural_loop.blocks.iter().copied().collect::<HashSet<_>>();
    let outside_preds = cfg
        .predecessors(natural_loop.header)
        .iter()
        .copied()
        .filter(|pred| !loop_blocks.contains(pred))
        .collect::<Vec<_>>();

    if outside_preds.is_empty()
        || has_unique_goto_preheader(function, natural_loop.header, &outside_preds)
    {
        return Ok(false);
    }

    let preheader = function.blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Goto(natural_loop.header),
    });

    for pred in outside_preds {
        let block = function
            .blocks
            .get_mut(pred)
            .ok_or_else(|| CompileError::new("internal error: invalid loop predecessor"))?;
        redirect_target(&mut block.terminator, natural_loop.header, preheader);
    }

    Ok(true)
}

fn has_unique_goto_preheader(
    function: &MirFunction,
    header: BasicBlockId,
    outside_preds: &[BasicBlockId],
) -> bool {
    let [preheader] = outside_preds else {
        return false;
    };
    function.blocks.get(*preheader).is_some_and(
        |block| matches!(block.terminator, Terminator::Goto(target) if target == header),
    )
}

fn redirect_target(terminator: &mut Terminator, old: BasicBlockId, new: BasicBlockId) {
    match terminator {
        Terminator::Goto(target) | Terminator::Call { target, .. } => {
            if *target == old {
                *target = new;
            }
        }
        Terminator::SwitchBool {
            false_target,
            true_target,
            ..
        } => {
            if *false_target == old {
                *false_target = new;
            }
            if *true_target == old {
                *true_target = new;
            }
        }
        Terminator::Return(_) | Terminator::Unreachable => {}
    }
}
