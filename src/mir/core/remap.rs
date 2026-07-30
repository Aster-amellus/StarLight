use std::collections::BTreeMap;
use std::convert::Infallible;

use crate::mir::{LocalId, Operand, Place, Rvalue, Statement};

#[derive(Debug, Clone, Default)]
pub struct LocalMap {
    map: BTreeMap<LocalId, LocalId>,
}

impl LocalMap {
    pub fn insert(&mut self, old: LocalId, new: LocalId) {
        self.map.insert(old, new);
    }

    fn get_or_identity(&self, old: LocalId) -> LocalId {
        self.map.get(&old).copied().unwrap_or(old)
    }
}

fn infallible<T>(result: Result<T, Infallible>) -> T {
    match result {
        Ok(value) => value,
        Err(error) => match error {},
    }
}

pub fn remap_place(place: &Place, locals: &LocalMap) -> Place {
    infallible(try_remap_place(place, &|local| {
        Ok(locals.get_or_identity(local))
    }))
}

/// Clones a place while requiring the caller to map every referenced local.
pub fn try_remap_place<E>(
    place: &Place,
    map_local: &impl Fn(LocalId) -> Result<LocalId, E>,
) -> Result<Place, E> {
    match place {
        Place::Local(local) => Ok(Place::Local(map_local(*local)?)),
        Place::Global(symbol) => Ok(Place::Global(*symbol)),
        Place::Deref(local) => Ok(Place::Deref(map_local(*local)?)),
        Place::Index {
            base,
            index,
            stride,
            element,
        } => Ok(Place::Index {
            base: Box::new(try_remap_place(base, map_local)?),
            index: try_remap_operand(index, map_local)?,
            stride: *stride,
            element: *element,
        }),
    }
}

pub fn remap_operand(operand: &Operand, locals: &LocalMap) -> Operand {
    infallible(try_remap_operand(operand, &|local| {
        Ok(locals.get_or_identity(local))
    }))
}

/// Clones an operand while requiring the caller to map every referenced local.
pub fn try_remap_operand<E>(
    operand: &Operand,
    map_local: &impl Fn(LocalId) -> Result<LocalId, E>,
) -> Result<Operand, E> {
    match operand {
        Operand::Const(value) => Ok(Operand::Const(*value)),
        Operand::Copy(place) => Ok(Operand::Copy(Box::new(try_remap_place(place, map_local)?))),
        Operand::Move(place) => Ok(Operand::Move(Box::new(try_remap_place(place, map_local)?))),
    }
}

/// Clones an rvalue while requiring the caller to map every referenced local.
pub fn try_remap_rvalue<E>(
    rvalue: &Rvalue,
    map_local: &impl Fn(LocalId) -> Result<LocalId, E>,
) -> Result<Rvalue, E> {
    match rvalue {
        Rvalue::Use(operand) => Ok(Rvalue::Use(try_remap_operand(operand, map_local)?)),
        Rvalue::Unary { op, arg, ty } => Ok(Rvalue::Unary {
            op: *op,
            arg: try_remap_operand(arg, map_local)?,
            ty: *ty,
        }),
        Rvalue::Binary { op, lhs, rhs, ty } => Ok(Rvalue::Binary {
            op: *op,
            lhs: try_remap_operand(lhs, map_local)?,
            rhs: try_remap_operand(rhs, map_local)?,
            ty: *ty,
        }),
        Rvalue::Cast { arg, from, to } => Ok(Rvalue::Cast {
            arg: try_remap_operand(arg, map_local)?,
            from: *from,
            to: *to,
        }),
        Rvalue::AddressOf(place) => Ok(Rvalue::AddressOf(try_remap_place(place, map_local)?)),
        Rvalue::Load(place) => Ok(Rvalue::Load(try_remap_place(place, map_local)?)),
    }
}

pub fn remap_statement(statement: &Statement, locals: &LocalMap) -> Statement {
    infallible(try_remap_statement(statement, &|local| {
        Ok(locals.get_or_identity(local))
    }))
}

/// Clones a statement while requiring the caller to map every referenced local.
pub fn try_remap_statement<E>(
    statement: &Statement,
    map_local: &impl Fn(LocalId) -> Result<LocalId, E>,
) -> Result<Statement, E> {
    match statement {
        Statement::Assign { place, rvalue } => Ok(Statement::Assign {
            place: try_remap_place(place, map_local)?,
            rvalue: try_remap_rvalue(rvalue, map_local)?,
        }),
        Statement::Store { address, value, ty } => Ok(Statement::Store {
            address: try_remap_operand(address, map_local)?,
            value: try_remap_operand(value, map_local)?,
            ty: *ty,
        }),
        Statement::ZeroInit {
            place,
            elements,
            element,
        } => Ok(Statement::ZeroInit {
            place: try_remap_place(place, map_local)?,
            elements: *elements,
            element: *element,
        }),
    }
}
