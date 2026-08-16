use std::collections::{BTreeMap, HashSet};

use crate::hir::symbol::SymbolId;
use crate::mir::core::cfg::unique_terminator_successors;
use crate::mir::core::expr::{address_taken_locals, binary_operation_is_total};
use crate::mir::core::visit::place_address_reads_memory;
use crate::mir::{
    LocalId, LocalKind, MirFunction, MirProgram, Operand, Place, Rvalue, Statement, Terminator,
};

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
    total: BTreeMap<u32, bool>,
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

        let mut total = functions
            .iter()
            .copied()
            .map(|symbol| (symbol, false))
            .collect::<BTreeMap<_, _>>();

        loop {
            let before = effects.clone();
            let total_before = total.clone();
            for function in &program.functions {
                effects.insert(function.symbol.raw(), function_effect(function, &before));
                total.insert(
                    function.symbol.raw(),
                    function_is_total(function, &total_before),
                );
            }
            if effects == before && total == total_before {
                return Self { effects, total };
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

    pub fn is_total(&self, callee: SymbolId) -> bool {
        self.total.get(&callee.raw()).copied().unwrap_or(false)
    }
}

fn function_effect(function: &MirFunction, effects: &BTreeMap<u32, Effect>) -> Effect {
    let address_taken = address_taken_locals(function);
    let private_objects = function
        .locals
        .iter()
        .filter(|(local, decl)| {
            decl.kind == LocalKind::CompilerFrame
                && decl.object.is_some()
                && !address_taken.contains(local)
        })
        .map(|(local, _)| local)
        .collect::<HashSet<_>>();
    function
        .blocks
        .iter()
        .fold(Effect::Pure, |effect, (_, block)| {
            block
                .statements
                .iter()
                .fold(effect, |effect, statement| {
                    effect.max(statement_effect(function, statement, &private_objects))
                })
                .max(terminator_effect(
                    function,
                    &block.terminator,
                    effects,
                    &private_objects,
                ))
        })
}

fn statement_effect(
    function: &MirFunction,
    statement: &Statement,
    private_objects: &HashSet<LocalId>,
) -> Effect {
    match statement {
        Statement::Assign { place, rvalue }
            if place_is_private(function, place, private_objects)
                && rvalue_is_pure(function, rvalue, private_objects) =>
        {
            Effect::Pure
        }
        Statement::Assign {
            place: Place::Local(_),
            ..
        } => Effect::ReadOnly,
        Statement::ZeroInit { place, .. }
            if private_object_place_is_pure(function, place, private_objects) =>
        {
            Effect::Pure
        }
        Statement::Assign { .. }
        | Statement::Store { .. }
        | Statement::StorePointer { .. }
        | Statement::ZeroInit { .. } => Effect::Observable,
    }
}

fn terminator_effect(
    function: &MirFunction,
    terminator: &Terminator,
    effects: &BTreeMap<u32, Effect>,
    private_objects: &HashSet<LocalId>,
) -> Effect {
    match terminator {
        Terminator::Goto(_) | Terminator::Unreachable => Effect::Pure,
        Terminator::SwitchBool { discr, .. } | Terminator::SwitchInt { discr, .. } => {
            operand_effect(function, discr, private_objects)
        }
        Terminator::Return(value) => value.as_ref().map_or(Effect::Pure, |value| {
            operand_effect(function, value, private_objects)
        }),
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
                && args
                    .iter()
                    .all(|arg| operand_is_pure(function, arg, private_objects))
                && destination
                    .as_ref()
                    .is_none_or(|place| place_is_private(function, place, private_objects))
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

fn rvalue_is_pure(
    function: &MirFunction,
    rvalue: &Rvalue,
    private_objects: &HashSet<LocalId>,
) -> bool {
    match rvalue {
        Rvalue::Use(operand) => operand_is_pure(function, operand, private_objects),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => {
            operand_is_pure(function, arg, private_objects)
        }
        Rvalue::Binary { lhs, rhs, .. } => {
            operand_is_pure(function, lhs, private_objects)
                && operand_is_pure(function, rhs, private_objects)
        }
        Rvalue::Load(place) | Rvalue::LoadPointer { place, .. } => {
            private_object_place_is_pure(function, place, private_objects)
        }
        Rvalue::AddressOf(_) => false,
    }
}

fn operand_effect(
    function: &MirFunction,
    operand: &Operand,
    private_objects: &HashSet<LocalId>,
) -> Effect {
    if operand_is_pure(function, operand, private_objects) {
        Effect::Pure
    } else {
        Effect::ReadOnly
    }
}

fn operand_is_pure(
    function: &MirFunction,
    operand: &Operand,
    private_objects: &HashSet<LocalId>,
) -> bool {
    match operand {
        Operand::Const(_) => true,
        Operand::Copy(place) | Operand::Move(place) => {
            place_is_private(function, place, private_objects)
        }
    }
}

fn place_is_private(
    function: &MirFunction,
    place: &Place,
    private_objects: &HashSet<LocalId>,
) -> bool {
    match place {
        Place::Local(local) => local_is_scalar(function, *local),
        Place::Index { .. } | Place::PointerIndex { .. } => {
            private_object_place_is_pure(function, place, private_objects)
        }
        Place::Global(_) | Place::Deref(_) => false,
    }
}

fn private_object_place_is_pure(
    function: &MirFunction,
    place: &Place,
    private_objects: &HashSet<LocalId>,
) -> bool {
    match place {
        Place::Local(local) => private_objects.contains(local),
        Place::Index { base, index, .. } | Place::PointerIndex { base, index, .. } => {
            private_object_place_is_pure(function, base, private_objects)
                && operand_is_pure(function, index, private_objects)
        }
        Place::Global(_) | Place::Deref(_) => false,
    }
}

fn local_is_scalar(function: &MirFunction, local: LocalId) -> bool {
    function
        .locals
        .get(local)
        .is_some_and(|decl| decl.object.is_none())
}

fn function_is_total(function: &MirFunction, total: &BTreeMap<u32, bool>) -> bool {
    let Some(entry) = function.blocks.get(function.entry) else {
        return false;
    };
    let mut visiting = HashSet::new();
    let mut visited = HashSet::new();
    block_is_total_dag(
        function,
        function.entry,
        entry,
        total,
        &mut visiting,
        &mut visited,
    )
}

fn block_is_total_dag(
    function: &MirFunction,
    block_id: crate::mir::BasicBlockId,
    block: &crate::mir::BasicBlock,
    total: &BTreeMap<u32, bool>,
    visiting: &mut HashSet<crate::mir::BasicBlockId>,
    visited: &mut HashSet<crate::mir::BasicBlockId>,
) -> bool {
    if visited.contains(&block_id) {
        return true;
    }
    if !visiting.insert(block_id) {
        return false;
    }
    if !block.statements.iter().all(statement_is_total)
        || !terminator_is_total(&block.terminator, total)
    {
        return false;
    }
    for successor in unique_terminator_successors(&block.terminator) {
        let Some(successor_block) = function.blocks.get(successor) else {
            return false;
        };
        if !block_is_total_dag(
            function,
            successor,
            successor_block,
            total,
            visiting,
            visited,
        ) {
            return false;
        }
    }
    visiting.remove(&block_id);
    visited.insert(block_id);
    true
}

fn statement_is_total(statement: &Statement) -> bool {
    match statement {
        Statement::Assign { place, rvalue } => {
            place_address_is_total(place) && rvalue_is_total(rvalue)
        }
        Statement::Store { address, value, .. } => {
            operand_is_total(address) && operand_is_total(value)
        }
        Statement::StorePointer { place, value, .. } => {
            place_address_is_total(place) && operand_is_total(value)
        }
        Statement::ZeroInit { place, .. } => place_address_is_total(place),
    }
}

fn terminator_is_total(terminator: &Terminator, total: &BTreeMap<u32, bool>) -> bool {
    match terminator {
        Terminator::Goto(_) => true,
        Terminator::Unreachable => false,
        Terminator::SwitchBool { discr, .. } | Terminator::SwitchInt { discr, .. } => {
            operand_is_total(discr)
        }
        Terminator::Return(value) => value.as_ref().is_none_or(operand_is_total),
        Terminator::Call {
            callee,
            args,
            destination,
            ..
        } => {
            total.get(&callee.raw()).copied().unwrap_or(false)
                && args.iter().all(operand_is_total)
                && destination.as_ref().is_none_or(place_address_is_total)
        }
    }
}

fn rvalue_is_total(rvalue: &Rvalue) -> bool {
    match rvalue {
        Rvalue::Use(operand) => operand_is_total(operand),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => operand_is_total(arg),
        Rvalue::Binary {
            op, lhs, rhs, ty, ..
        } => {
            operand_is_total(lhs)
                && operand_is_total(rhs)
                && binary_operation_is_total(*op, *ty, rhs)
        }
        Rvalue::AddressOf(place) => place_address_is_total(place),
        Rvalue::Load(_) | Rvalue::LoadPointer { .. } => false,
    }
}

fn operand_is_total(operand: &Operand) -> bool {
    match operand {
        Operand::Const(_) => true,
        Operand::Copy(place) | Operand::Move(place) => place_value_is_total(place),
    }
}

fn place_value_is_total(place: &Place) -> bool {
    matches!(place, Place::Local(_) | Place::Global(_))
}

fn place_address_is_total(place: &Place) -> bool {
    !place_address_reads_memory(place)
}
