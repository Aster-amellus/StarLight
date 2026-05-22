use std::collections::BTreeMap;

use crate::error::CompileError;
use crate::hir::ConstValue;
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::{MirFunction, MirProgram, Operand, Place, Rvalue, Statement, Terminator};

pub struct InlineConstReturn;

impl MirPass for InlineConstReturn {
    fn name(&self) -> &'static str {
        "inline-const-return"
    }

    fn run(&mut self, program: &mut MirProgram) -> Result<(), CompileError> {
        let const_returns = collect_const_returns(program);
        for function in &mut program.functions {
            inline_const_returns(function, &const_returns);
        }
        Ok(())
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        let const_returns = collect_const_returns(program);
        let mut rewritten = 0usize;
        for function in &mut program.functions {
            rewritten += inline_const_returns(function, &const_returns);
        }
        if rewritten > 0 {
            ctx.stats.inc(self.name(), "calls_rewritten", rewritten);
        }
        Ok(PreservedAnalyses::None)
    }
}

fn collect_const_returns(program: &MirProgram) -> BTreeMap<u32, ConstValue> {
    program
        .functions
        .iter()
        .filter_map(const_return_function)
        .collect()
}

fn const_return_function(function: &MirFunction) -> Option<(u32, ConstValue)> {
    if function.blocks.len() != 1 {
        return None;
    }
    let block = function.blocks.get(function.entry)?;
    if !block.statements.is_empty() {
        return None;
    }
    let Terminator::Return(Some(Operand::Const(value))) = block.terminator else {
        return None;
    };
    Some((function.symbol.raw(), value))
}

fn inline_const_returns(
    function: &mut MirFunction,
    const_returns: &BTreeMap<u32, ConstValue>,
) -> usize {
    let mut rewritten = 0usize;
    let block_ids = function.blocks.ids().collect::<Vec<_>>();
    for block_id in block_ids {
        let terminator = function
            .blocks
            .get(block_id)
            .map(|block| block.terminator.clone());
        let Some(Terminator::Call {
            callee,
            destination,
            target,
            ..
        }) = terminator
        else {
            continue;
        };
        let Some(value) = const_returns.get(&callee.raw()).copied() else {
            continue;
        };
        let Some(block) = function.blocks.get_mut(block_id) else {
            continue;
        };
        if let Some(destination) = destination {
            assign_const_return(block, destination, value);
        }
        block.terminator = Terminator::Goto(target);
        rewritten += 1;
    }
    rewritten
}

fn assign_const_return(block: &mut crate::mir::BasicBlock, destination: Place, value: ConstValue) {
    block.statements.push(Statement::Assign {
        place: destination,
        rvalue: Rvalue::Use(Operand::Const(value)),
    });
}
