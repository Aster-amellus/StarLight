use std::convert::Infallible;

use crate::mir::{
    BasicBlockId, LocalId, Operand, Place, Rvalue, Statement, SwitchIntCase, Terminator,
};

fn infallible<T>(result: Result<T, Infallible>) -> T {
    match result {
        Ok(value) => value,
        Err(error) => match error {},
    }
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
        Place::PointerIndex {
            base,
            index,
            stride,
            pointee,
        } => Ok(Place::PointerIndex {
            base: Box::new(try_remap_place(base, map_local)?),
            index: try_remap_operand(index, map_local)?,
            stride: *stride,
            pointee: *pointee,
        }),
    }
}

pub fn remap_operand(operand: &Operand, locals: &[(LocalId, LocalId)]) -> Operand {
    infallible(try_remap_operand(operand, &|local| {
        Ok(remapped_local(locals, local))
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
        Rvalue::LoadPointer { place, pointee } => Ok(Rvalue::LoadPointer {
            place: try_remap_place(place, map_local)?,
            pointee: *pointee,
        }),
    }
}

pub fn remap_statement(statement: &Statement, locals: &[(LocalId, LocalId)]) -> Statement {
    infallible(try_remap_statement(statement, &|local| {
        Ok(remapped_local(locals, local))
    }))
}

fn remapped_local(locals: &[(LocalId, LocalId)], local: LocalId) -> LocalId {
    locals
        .iter()
        .find_map(|(old, new)| (*old == local).then_some(*new))
        .unwrap_or(local)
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
        Statement::StorePointer {
            place,
            value,
            pointee,
        } => Ok(Statement::StorePointer {
            place: try_remap_place(place, map_local)?,
            value: try_remap_operand(value, map_local)?,
            pointee: *pointee,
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

pub fn remap_terminator(terminator: &Terminator, locals: &[(LocalId, LocalId)]) -> Terminator {
    infallible(try_remap_terminator(
        terminator,
        &|local| Ok(remapped_local(locals, local)),
        &|block| Ok(block),
    ))
}

/// Clones a terminator while requiring the caller to map every referenced
/// local and CFG target.
pub fn try_remap_terminator<E>(
    terminator: &Terminator,
    map_local: &impl Fn(LocalId) -> Result<LocalId, E>,
    map_block: &impl Fn(BasicBlockId) -> Result<BasicBlockId, E>,
) -> Result<Terminator, E> {
    match terminator {
        Terminator::Goto(target) => Ok(Terminator::Goto(map_block(*target)?)),
        Terminator::SwitchBool {
            discr,
            false_target,
            true_target,
        } => Ok(Terminator::SwitchBool {
            discr: try_remap_operand(discr, map_local)?,
            false_target: map_block(*false_target)?,
            true_target: map_block(*true_target)?,
        }),
        Terminator::SwitchInt {
            discr,
            cases,
            default_target,
        } => Ok(Terminator::SwitchInt {
            discr: try_remap_operand(discr, map_local)?,
            cases: cases
                .iter()
                .map(|case| {
                    Ok(SwitchIntCase {
                        value: case.value,
                        target: map_block(case.target)?,
                    })
                })
                .collect::<Result<Vec<_>, E>>()?,
            default_target: map_block(*default_target)?,
        }),
        Terminator::Call {
            callee,
            args,
            destination,
            target,
        } => Ok(Terminator::Call {
            callee: *callee,
            args: args
                .iter()
                .map(|arg| try_remap_operand(arg, map_local))
                .collect::<Result<Vec<_>, E>>()?,
            destination: destination
                .as_ref()
                .map(|place| try_remap_place(place, map_local))
                .transpose()?,
            target: map_block(*target)?,
        }),
        Terminator::Return(value) => Ok(Terminator::Return(
            value
                .as_ref()
                .map(|operand| try_remap_operand(operand, map_local))
                .transpose()?,
        )),
        Terminator::Unreachable => Ok(Terminator::Unreachable),
    }
}
