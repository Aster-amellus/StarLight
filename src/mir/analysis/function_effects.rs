use std::collections::BTreeMap;

use crate::hir::symbol::SymbolId;
use crate::mir::{LocalId, MirFunction, MirProgram, Operand, Place, Rvalue, Statement, Terminator};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Effect {
    Pure,
    ReadOnly,
    Observable,
}

/// Interprocedural summary of source-function effects.
///
/// The fixed point distinguishes scalar referentially-transparent functions,
/// functions that may read memory but cannot modify observable state, and all
/// remaining functions. Unknown and runtime calls are observable.
pub struct FunctionEffectAnalysis {
    effects: BTreeMap<u32, Effect>,
}

impl FunctionEffectAnalysis {
    pub fn new(program: &MirProgram) -> Self {
        let functions = program
            .functions
            .iter()
            .map(|function| function.symbol.raw())
            .collect::<Vec<_>>();
        let mut effects = functions
            .iter()
            .copied()
            .map(|symbol| (symbol, Effect::Pure))
            .collect::<BTreeMap<_, _>>();

        loop {
            let before = effects.clone();
            for function in &program.functions {
                effects.insert(function.symbol.raw(), function_effect(function, &before));
            }
            if effects == before {
                return Self { effects };
            }
        }
    }

    pub fn is_pure(&self, callee: SymbolId) -> bool {
        self.effects.get(&callee.raw()) == Some(&Effect::Pure)
    }

    pub fn is_readonly(&self, callee: SymbolId) -> bool {
        self.effects
            .get(&callee.raw())
            .is_some_and(|effect| *effect <= Effect::ReadOnly)
    }
}

fn function_effect(function: &MirFunction, effects: &BTreeMap<u32, Effect>) -> Effect {
    function
        .blocks
        .iter()
        .fold(Effect::Pure, |effect, (_, block)| {
            block
                .statements
                .iter()
                .fold(effect, |effect, statement| {
                    effect.max(statement_effect(function, statement))
                })
                .max(terminator_effect(function, &block.terminator, effects))
        })
}

fn statement_effect(function: &MirFunction, statement: &Statement) -> Effect {
    match statement {
        Statement::Assign {
            place: Place::Local(local),
            rvalue,
        } if local_is_scalar(function, *local) && rvalue_is_pure(rvalue) => Effect::Pure,
        Statement::Assign {
            place: Place::Local(_),
            ..
        } => Effect::ReadOnly,
        Statement::Assign { .. } | Statement::Store { .. } | Statement::ZeroInit { .. } => {
            Effect::Observable
        }
    }
}

fn terminator_effect(
    function: &MirFunction,
    terminator: &Terminator,
    effects: &BTreeMap<u32, Effect>,
) -> Effect {
    match terminator {
        Terminator::Goto(_) | Terminator::Unreachable => Effect::Pure,
        Terminator::SwitchBool { discr, .. } | Terminator::SwitchInt { discr, .. } => {
            operand_effect(discr)
        }
        Terminator::Return(value) => value.as_ref().map_or(Effect::Pure, operand_effect),
        Terminator::Call {
            callee,
            args,
            destination,
            ..
        } => {
            let callee_effect = effects
                .get(&callee.raw())
                .copied()
                .unwrap_or(Effect::Observable);
            if callee_effect == Effect::Pure
                && args.iter().all(operand_is_pure)
                && destination.as_ref().is_none_or(|place| {
                    matches!(place, Place::Local(local) if local_is_scalar(function, *local))
                })
            {
                Effect::Pure
            } else if callee_effect <= Effect::ReadOnly
                && destination
                    .as_ref()
                    .is_none_or(|place| matches!(place, Place::Local(_)))
            {
                Effect::ReadOnly
            } else {
                Effect::Observable
            }
        }
    }
}

fn rvalue_is_pure(rvalue: &Rvalue) -> bool {
    match rvalue {
        Rvalue::Use(operand) => operand_is_pure(operand),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => operand_is_pure(arg),
        Rvalue::Binary { lhs, rhs, .. } => operand_is_pure(lhs) && operand_is_pure(rhs),
        Rvalue::AddressOf(_) | Rvalue::Load(_) => false,
    }
}

fn operand_effect(operand: &Operand) -> Effect {
    if operand_is_pure(operand) {
        Effect::Pure
    } else {
        Effect::ReadOnly
    }
}

fn operand_is_pure(operand: &Operand) -> bool {
    matches!(operand, Operand::Const(_))
        || matches!(operand, Operand::Copy(place) | Operand::Move(place) if matches!(place.as_ref(), Place::Local(_)))
}

fn local_is_scalar(function: &MirFunction, local: LocalId) -> bool {
    function
        .locals
        .get(local)
        .is_some_and(|decl| decl.object.is_none())
}
