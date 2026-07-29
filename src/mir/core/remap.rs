use std::collections::BTreeMap;

use crate::mir::{LocalId, Operand, Place, Rvalue, Statement};

#[derive(Debug, Clone, Default)]
pub struct LocalMap {
    map: BTreeMap<LocalId, LocalId>,
}

impl LocalMap {
    pub fn insert(&mut self, old: LocalId, new: LocalId) {
        self.map.insert(old, new);
    }

    fn get(&self, old: LocalId) -> LocalId {
        self.map.get(&old).copied().unwrap_or(old)
    }
}

fn remap_place(place: &Place, locals: &LocalMap) -> Place {
    match place {
        Place::Local(local) => Place::Local(locals.get(*local)),
        Place::Global(symbol) => Place::Global(*symbol),
        Place::Deref(local) => Place::Deref(locals.get(*local)),
        Place::Index {
            base,
            index,
            stride,
            element,
        } => Place::Index {
            base: Box::new(remap_place(base, locals)),
            index: remap_operand(index, locals),
            stride: *stride,
            element: *element,
        },
    }
}

pub fn remap_operand(operand: &Operand, locals: &LocalMap) -> Operand {
    match operand {
        Operand::Const(value) => Operand::Const(*value),
        Operand::Copy(place) => Operand::Copy(Box::new(remap_place(place, locals))),
        Operand::Move(place) => Operand::Move(Box::new(remap_place(place, locals))),
    }
}

fn remap_rvalue(rvalue: &Rvalue, locals: &LocalMap) -> Rvalue {
    match rvalue {
        Rvalue::Use(operand) => Rvalue::Use(remap_operand(operand, locals)),
        Rvalue::Unary { op, arg, ty } => Rvalue::Unary {
            op: *op,
            arg: remap_operand(arg, locals),
            ty: *ty,
        },
        Rvalue::Binary { op, lhs, rhs, ty } => Rvalue::Binary {
            op: *op,
            lhs: remap_operand(lhs, locals),
            rhs: remap_operand(rhs, locals),
            ty: *ty,
        },
        Rvalue::Cast { arg, from, to } => Rvalue::Cast {
            arg: remap_operand(arg, locals),
            from: *from,
            to: *to,
        },
        Rvalue::AddressOf(place) => Rvalue::AddressOf(remap_place(place, locals)),
        Rvalue::Load(place) => Rvalue::Load(remap_place(place, locals)),
    }
}

pub fn remap_statement(statement: &Statement, locals: &LocalMap) -> Statement {
    match statement {
        Statement::Assign { place, rvalue } => Statement::Assign {
            place: remap_place(place, locals),
            rvalue: remap_rvalue(rvalue, locals),
        },
        Statement::Store { address, value, ty } => Statement::Store {
            address: remap_operand(address, locals),
            value: remap_operand(value, locals),
            ty: *ty,
        },
        Statement::ZeroInit {
            place,
            elements,
            element,
        } => Statement::ZeroInit {
            place: remap_place(place, locals),
            elements: *elements,
            element: *element,
        },
    }
}
