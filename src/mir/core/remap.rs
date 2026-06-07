use std::collections::{BTreeMap, HashSet};

use crate::mir::{BasicBlockId, LocalId, Operand, Place, Rvalue, Statement, Terminator};

#[derive(Debug, Clone, Default)]
pub struct LocalMap {
    map: BTreeMap<LocalId, LocalId>,
}

#[derive(Debug, Clone, Default)]
pub struct BlockMap {
    map: BTreeMap<BasicBlockId, BasicBlockId>,
}

impl LocalMap {
    pub fn insert(&mut self, old: LocalId, new: LocalId) {
        self.map.insert(old, new);
    }

    pub fn get(&self, old: LocalId) -> LocalId {
        self.get_optional(old).unwrap_or(old)
    }

    pub fn get_optional(&self, old: LocalId) -> Option<LocalId> {
        self.map.get(&old).copied()
    }
}

impl BlockMap {
    pub fn insert(&mut self, old: BasicBlockId, new: BasicBlockId) {
        self.map.insert(old, new);
    }

    pub fn get(&self, old: BasicBlockId) -> BasicBlockId {
        self.get_optional(old).unwrap_or(old)
    }

    pub fn get_optional(&self, old: BasicBlockId) -> Option<BasicBlockId> {
        self.map.get(&old).copied()
    }
}

pub fn remap_place(place: &Place, locals: &LocalMap) -> Place {
    remap_place_except(place, locals, &HashSet::new())
}

pub fn remap_place_except(place: &Place, locals: &LocalMap, keep: &HashSet<LocalId>) -> Place {
    match place {
        Place::Local(local) if keep.contains(local) => Place::Local(*local),
        Place::Local(local) => Place::Local(locals.get(*local)),
        Place::Global(symbol) => Place::Global(*symbol),
        Place::Deref(local) if keep.contains(local) => Place::Deref(*local),
        Place::Deref(local) => Place::Deref(locals.get(*local)),
        Place::Index {
            base,
            index,
            stride,
            element,
        } => Place::Index {
            base: Box::new(remap_place_except(base, locals, keep)),
            index: remap_operand_except(index, locals, keep),
            stride: *stride,
            element: *element,
        },
    }
}

pub fn remap_operand(operand: &Operand, locals: &LocalMap) -> Operand {
    remap_operand_except(operand, locals, &HashSet::new())
}

pub fn remap_operand_except(
    operand: &Operand,
    locals: &LocalMap,
    keep: &HashSet<LocalId>,
) -> Operand {
    match operand {
        Operand::Const(value) => Operand::Const(*value),
        Operand::Copy(place) => Operand::Copy(Box::new(remap_place_except(place, locals, keep))),
        Operand::Move(place) => Operand::Move(Box::new(remap_place_except(place, locals, keep))),
    }
}

pub fn remap_rvalue(rvalue: &Rvalue, locals: &LocalMap) -> Rvalue {
    remap_rvalue_except(rvalue, locals, &HashSet::new())
}

pub fn remap_rvalue_except(rvalue: &Rvalue, locals: &LocalMap, keep: &HashSet<LocalId>) -> Rvalue {
    match rvalue {
        Rvalue::Use(operand) => Rvalue::Use(remap_operand_except(operand, locals, keep)),
        Rvalue::Unary { op, arg, ty } => Rvalue::Unary {
            op: *op,
            arg: remap_operand_except(arg, locals, keep),
            ty: *ty,
        },
        Rvalue::Binary { op, lhs, rhs, ty } => Rvalue::Binary {
            op: *op,
            lhs: remap_operand_except(lhs, locals, keep),
            rhs: remap_operand_except(rhs, locals, keep),
            ty: *ty,
        },
        Rvalue::Cast { arg, from, to } => Rvalue::Cast {
            arg: remap_operand_except(arg, locals, keep),
            from: *from,
            to: *to,
        },
        Rvalue::AddressOf(place) => Rvalue::AddressOf(remap_place_except(place, locals, keep)),
        Rvalue::Load(place) => Rvalue::Load(remap_place_except(place, locals, keep)),
    }
}

pub fn remap_statement(statement: &Statement, locals: &LocalMap) -> Statement {
    remap_statement_except(statement, locals, &HashSet::new())
}

pub fn remap_statement_except(
    statement: &Statement,
    locals: &LocalMap,
    keep: &HashSet<LocalId>,
) -> Statement {
    match statement {
        Statement::Assign { place, rvalue } => Statement::Assign {
            place: remap_place_except(place, locals, keep),
            rvalue: remap_rvalue_except(rvalue, locals, keep),
        },
        Statement::Store { address, value, ty } => Statement::Store {
            address: remap_operand_except(address, locals, keep),
            value: remap_operand_except(value, locals, keep),
            ty: *ty,
        },
        Statement::ZeroInit {
            place,
            elements,
            element,
        } => Statement::ZeroInit {
            place: remap_place_except(place, locals, keep),
            elements: *elements,
            element: *element,
        },
    }
}

pub fn remap_terminator(
    terminator: &Terminator,
    blocks: &BlockMap,
    locals: &LocalMap,
) -> Terminator {
    remap_terminator_except(terminator, blocks, locals, &HashSet::new())
}

pub fn remap_terminator_except(
    terminator: &Terminator,
    blocks: &BlockMap,
    locals: &LocalMap,
    keep: &HashSet<LocalId>,
) -> Terminator {
    match terminator {
        Terminator::Goto(target) => Terminator::Goto(blocks.get(*target)),
        Terminator::SwitchBool {
            discr,
            false_target,
            true_target,
        } => Terminator::SwitchBool {
            discr: remap_operand_except(discr, locals, keep),
            false_target: blocks.get(*false_target),
            true_target: blocks.get(*true_target),
        },
        Terminator::SwitchInt {
            discr,
            cases,
            default_target,
        } => Terminator::SwitchInt {
            discr: remap_operand_except(discr, locals, keep),
            cases: cases
                .iter()
                .map(|case| crate::mir::SwitchIntCase {
                    value: case.value,
                    target: blocks.get(case.target),
                })
                .collect(),
            default_target: blocks.get(*default_target),
        },
        Terminator::Call {
            callee,
            args,
            destination,
            target,
        } => Terminator::Call {
            callee: *callee,
            args: args
                .iter()
                .map(|arg| remap_operand_except(arg, locals, keep))
                .collect(),
            destination: destination
                .as_ref()
                .map(|place| remap_place_except(place, locals, keep)),
            target: blocks.get(*target),
        },
        Terminator::Return(value) => Terminator::Return(
            value
                .as_ref()
                .map(|operand| remap_operand_except(operand, locals, keep)),
        ),
        Terminator::Unreachable => Terminator::Unreachable,
    }
}

pub fn remap_terminator_with_backedge(
    terminator: &Terminator,
    blocks: &BlockMap,
    locals: &LocalMap,
    old_header: BasicBlockId,
    new_backedge_target: BasicBlockId,
) -> Terminator {
    let remap_target = |target: BasicBlockId| {
        if target == old_header {
            new_backedge_target
        } else {
            blocks.get(target)
        }
    };

    match terminator {
        Terminator::Goto(target) => Terminator::Goto(remap_target(*target)),
        Terminator::SwitchBool {
            discr,
            false_target,
            true_target,
        } => Terminator::SwitchBool {
            discr: remap_operand(discr, locals),
            false_target: remap_target(*false_target),
            true_target: remap_target(*true_target),
        },
        Terminator::SwitchInt {
            discr,
            cases,
            default_target,
        } => Terminator::SwitchInt {
            discr: remap_operand(discr, locals),
            cases: cases
                .iter()
                .map(|case| crate::mir::SwitchIntCase {
                    value: case.value,
                    target: remap_target(case.target),
                })
                .collect(),
            default_target: remap_target(*default_target),
        },
        Terminator::Call { .. } => remap_terminator(terminator, blocks, locals),
        Terminator::Return(_) | Terminator::Unreachable => {
            remap_terminator(terminator, blocks, locals)
        }
    }
}

pub fn remap_terminator_except_with_backedge(
    terminator: &Terminator,
    blocks: &BlockMap,
    locals: &LocalMap,
    keep: &HashSet<LocalId>,
    old_header: BasicBlockId,
    new_backedge_target: BasicBlockId,
) -> Terminator {
    let remap_target = |target: BasicBlockId| {
        if target == old_header {
            new_backedge_target
        } else {
            blocks.get(target)
        }
    };

    match terminator {
        Terminator::Goto(target) => Terminator::Goto(remap_target(*target)),
        Terminator::SwitchBool {
            discr,
            false_target,
            true_target,
        } => Terminator::SwitchBool {
            discr: remap_operand_except(discr, locals, keep),
            false_target: remap_target(*false_target),
            true_target: remap_target(*true_target),
        },
        Terminator::SwitchInt {
            discr,
            cases,
            default_target,
        } => Terminator::SwitchInt {
            discr: remap_operand_except(discr, locals, keep),
            cases: cases
                .iter()
                .map(|case| crate::mir::SwitchIntCase {
                    value: case.value,
                    target: remap_target(case.target),
                })
                .collect(),
            default_target: remap_target(*default_target),
        },
        Terminator::Call {
            callee,
            args,
            destination,
            target,
        } => Terminator::Call {
            callee: *callee,
            args: args
                .iter()
                .map(|arg| remap_operand_except(arg, locals, keep))
                .collect(),
            destination: destination
                .as_ref()
                .map(|place| remap_place_except(place, locals, keep)),
            target: remap_target(*target),
        },
        Terminator::Return(value) => Terminator::Return(
            value
                .as_ref()
                .map(|operand| remap_operand_except(operand, locals, keep)),
        ),
        Terminator::Unreachable => Terminator::Unreachable,
    }
}
