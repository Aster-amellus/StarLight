use crate::error::CompileError;
use crate::mir::{
    BasicBlock, LocalId, MirFunction, Operand, Place, Rvalue, Statement, Terminator,
};

use super::MirPass;

pub struct LoopUnroll {
    pub max_unroll: usize,
}

impl Default for LoopUnroll {
    fn default() -> Self {
        Self { max_unroll: 8 }
    }
}

impl MirPass for LoopUnroll {
    fn name(&self) -> &'static str {
        "LoopUnroll"
    }

    fn run(&mut self, program: &mut crate::mir::MirProgram) -> Result<(), CompileError> {
        let _ = self.max_unroll;
        for _function in &mut program.functions {}
        Ok(())
    }
}

pub struct InductionVar {
    pub local: LocalId,
    pub step: i32,
}

pub fn clone_block_for_unroll(
    source: &BasicBlock,
    local_map: &std::collections::HashMap<u32, LocalId>,
) -> Result<BasicBlock, CompileError> {
    let mut new_block = BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Unreachable,
    };

    for stmt in &source.statements {
        new_block.statements.push(remap_statement(stmt, local_map)?);
    }

    new_block.terminator = remap_terminator(&source.terminator, local_map)?;
    Ok(new_block)
}

fn remap_statement(
    stmt: &Statement,
    local_map: &std::collections::HashMap<u32, LocalId>,
) -> Result<Statement, CompileError> {
    match stmt {
        Statement::Assign { place, rvalue } => Ok(Statement::Assign {
            place: remap_place(place, local_map)?,
            rvalue: remap_rvalue(rvalue, local_map)?,
        }),
        Statement::Store { address, value, ty } => Ok(Statement::Store {
            address: remap_operand(address, local_map)?,
            value: remap_operand(value, local_map)?,
            ty: *ty,
        }),
        Statement::ZeroInit {
            place,
            elements,
            element,
        } => Ok(Statement::ZeroInit {
            place: remap_place(place, local_map)?,
            elements: *elements,
            element: *element,
        }),
    }
}

fn remap_rvalue(
    rvalue: &Rvalue,
    local_map: &std::collections::HashMap<u32, LocalId>,
) -> Result<Rvalue, CompileError> {
    match rvalue {
        Rvalue::Use(op) => Ok(Rvalue::Use(remap_operand(op, local_map)?)),
        Rvalue::Unary { op, arg, ty } => Ok(Rvalue::Unary {
            op: *op,
            arg: remap_operand(arg, local_map)?,
            ty: *ty,
        }),
        Rvalue::Binary { op, lhs, rhs, ty } => Ok(Rvalue::Binary {
            op: *op,
            lhs: remap_operand(lhs, local_map)?,
            rhs: remap_operand(rhs, local_map)?,
            ty: *ty,
        }),
        Rvalue::Cast { arg, from, to } => Ok(Rvalue::Cast {
            arg: remap_operand(arg, local_map)?,
            from: *from,
            to: *to,
        }),
        Rvalue::AddressOf(place) => Ok(Rvalue::AddressOf(remap_place(place, local_map)?)),
        Rvalue::Load(place) => Ok(Rvalue::Load(remap_place(place, local_map)?)),
    }
}

fn remap_terminator(
    term: &Terminator,
    local_map: &std::collections::HashMap<u32, LocalId>,
) -> Result<Terminator, CompileError> {
    match term {
        Terminator::Goto(target) => Ok(Terminator::Goto(*target)),
        Terminator::Return(val) => Ok(Terminator::Return(val.clone())),
        Terminator::Unreachable => Ok(Terminator::Unreachable),
        Terminator::SwitchBool {
            discr,
            false_target,
            true_target,
        } => Ok(Terminator::SwitchBool {
            discr: remap_operand(discr, local_map)?,
            false_target: *false_target,
            true_target: *true_target,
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
                .map(|a| remap_operand(a, local_map))
                .collect::<Result<Vec<_>, _>>()?,
            destination: destination
                .as_ref()
                .map(|p| remap_place(p, local_map))
                .transpose()?,
            target: *target,
        }),
    }
}

fn remap_operand(
    op: &Operand,
    local_map: &std::collections::HashMap<u32, LocalId>,
) -> Result<Operand, CompileError> {
    match op {
        Operand::Const(c) => Ok(Operand::Const(*c)),
        Operand::Copy(place) => Ok(Operand::Copy(Box::new(remap_place(place, local_map)?))),
        Operand::Move(place) => Ok(Operand::Move(Box::new(remap_place(place, local_map)?))),
    }
}

fn remap_place(
    place: &Place,
    local_map: &std::collections::HashMap<u32, LocalId>,
) -> Result<Place, CompileError> {
    match place {
        Place::Local(local) => Ok(Place::Local(
            local_map.get(&local.raw()).copied().unwrap_or(*local),
        )),
        Place::Global(sym) => Ok(Place::Global(*sym)),
        Place::Deref(local) => Ok(Place::Deref(
            local_map.get(&local.raw()).copied().unwrap_or(*local),
        )),
        Place::Index {
            base,
            index,
            stride,
            element,
        } => Ok(Place::Index {
            base: Box::new(remap_place(base, local_map)?),
            index: remap_operand(index, local_map)?,
            stride: *stride,
            element: *element,
        }),
    }
}
