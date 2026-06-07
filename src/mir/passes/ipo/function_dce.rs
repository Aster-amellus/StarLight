use std::collections::{BTreeSet, VecDeque};

use crate::error::CompileError;
use crate::hir::{SymbolId, SymbolKind};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::counters::PassCounters;
use crate::mir::passes::framework::{ChangeSet, PassInfo};
use crate::mir::{MirFunction, MirProgram, Terminator};

pub struct FunctionDce;

impl MirPass for FunctionDce {
    fn info(&self) -> PassInfo {
        PassInfo::new("function-dead-code-elimination")
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        let (change, removed) = eliminate_program(program);
        let mut counters = PassCounters::default();
        counters.add("functions_removed", removed);
        counters.record(self.info().name, ctx);
        Ok(change.preserved())
    }
}

fn eliminate_program(program: &mut MirProgram) -> (ChangeSet, usize) {
    let Some(main) = find_main(program) else {
        return (ChangeSet::none(), 0);
    };
    let reachable = reachable_functions(program, main);
    let before = program.functions.len();
    program
        .functions
        .retain(|function| reachable.contains(&function.symbol));
    let removed = before - program.functions.len();
    if removed == 0 {
        (ChangeSet::none(), 0)
    } else {
        (ChangeSet::function_list(), removed)
    }
}

fn find_main(program: &MirProgram) -> Option<SymbolId> {
    program
        .symbols
        .iter()
        .find(|(_, symbol)| symbol.kind == SymbolKind::Function && symbol.name == "main")
        .map(|(symbol, _)| symbol)
}

fn reachable_functions(program: &MirProgram, main: SymbolId) -> BTreeSet<SymbolId> {
    let mut reachable = BTreeSet::new();
    let mut queue = VecDeque::from([main]);

    while let Some(symbol) = queue.pop_front() {
        if !reachable.insert(symbol) {
            continue;
        }
        let Some(function) = function_by_symbol(program, symbol) else {
            continue;
        };
        for callee in called_functions(function) {
            if function_by_symbol(program, callee).is_some() {
                queue.push_back(callee);
            }
        }
    }

    reachable
}

fn function_by_symbol(program: &MirProgram, symbol: SymbolId) -> Option<&MirFunction> {
    program
        .functions
        .iter()
        .find(|function| function.symbol == symbol)
}

fn called_functions(function: &MirFunction) -> impl Iterator<Item = SymbolId> + '_ {
    function
        .blocks
        .iter()
        .filter_map(|(_, block)| match &block.terminator {
            Terminator::Call { callee, .. } => Some(*callee),
            Terminator::Goto(_)
            | Terminator::SwitchBool { .. }
            | Terminator::SwitchInt { .. }
            | Terminator::Return(_)
            | Terminator::Unreachable => None,
        })
}
