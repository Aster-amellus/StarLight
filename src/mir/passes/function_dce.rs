use std::collections::{BTreeSet, VecDeque};

use crate::error::CompileError;
use crate::hir::{SymbolId, SymbolKind};
use crate::mir::passes::MirPass;
use crate::mir::{MirFunction, MirProgram, Terminator};

pub struct FunctionDce;

impl MirPass for FunctionDce {
    fn name(&self) -> &'static str {
        "function-dce"
    }

    fn run(&mut self, program: &mut MirProgram) -> Result<(), CompileError> {
        let Some(main) = find_main(program) else {
            return Ok(());
        };
        let reachable = reachable_functions(program, main);
        program
            .functions
            .retain(|function| reachable.contains(&function.symbol.raw()));
        Ok(())
    }
}

fn find_main(program: &MirProgram) -> Option<SymbolId> {
    program
        .symbols
        .iter()
        .find(|(_, symbol)| symbol.kind == SymbolKind::Function && symbol.name == "main")
        .map(|(symbol, _)| symbol)
}

fn reachable_functions(program: &MirProgram, main: SymbolId) -> BTreeSet<u32> {
    let mut reachable = BTreeSet::new();
    let mut queue = VecDeque::from([main]);

    while let Some(symbol) = queue.pop_front() {
        if !reachable.insert(symbol.raw()) {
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
            | Terminator::Return(_)
            | Terminator::Unreachable => None,
        })
}
