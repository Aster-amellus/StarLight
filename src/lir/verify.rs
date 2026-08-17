use crate::error::CompileError;
use crate::hir::ConstValue;
use crate::lir::{
    LirBlockId, LirFunction, LirOperand, LirPlace, LirProgram, LirRvalue, LirStatement,
    LirTerminator,
};
use crate::mir::MirType;

pub fn verify_lir_program(program: &LirProgram) -> Result<(), CompileError> {
    for function in &program.functions {
        verify_function(program, function)?;
    }
    Ok(())
}

fn verify_function(program: &LirProgram, function: &LirFunction) -> Result<(), CompileError> {
    if function.blocks.get(function.entry).is_none() {
        return Err(function_error(function, "entry block id is invalid"));
    }
    for (block, body) in function.blocks.iter() {
        for statement in &body.statements {
            verify_statement(program, function, block, statement)?;
        }
        verify_terminator(program, function, block, &body.terminator)?;
    }
    Ok(())
}

fn verify_statement(
    program: &LirProgram,
    function: &LirFunction,
    block: LirBlockId,
    statement: &LirStatement,
) -> Result<(), CompileError> {
    match statement {
        LirStatement::Assign { place, rvalue } => {
            verify_place(program, function, block, place)?;
            verify_rvalue(program, function, block, rvalue)
        }
        LirStatement::Store { address, value, .. } => {
            verify_operand(program, function, block, address)?;
            verify_operand(program, function, block, value)
        }
        LirStatement::StorePointer {
            place,
            value,
            pointee,
        } => {
            verify_place(program, function, block, place)?;
            verify_operand(program, function, block, value)?;
            let pointer_ty = MirType::Pointer { pointee: *pointee };
            let place_ty = place_type(program, function, block, place)?;
            if place_ty != pointer_ty {
                return Err(block_error(
                    function,
                    block,
                    format!(
                        "pointer store destination type mismatch: place is {}, expected {}",
                        place_ty.name(),
                        pointer_ty.name()
                    ),
                ));
            }
            let value_ty = operand_type(program, function, block, value)?;
            if value_ty != pointer_ty {
                return Err(block_error(
                    function,
                    block,
                    format!(
                        "pointer store value type mismatch: value is {}, expected {}",
                        value_ty.name(),
                        pointer_ty.name()
                    ),
                ));
            }
            Ok(())
        }
        LirStatement::ZeroInit { place, .. } => verify_place(program, function, block, place),
    }
}

fn verify_terminator(
    program: &LirProgram,
    function: &LirFunction,
    block: LirBlockId,
    terminator: &LirTerminator,
) -> Result<(), CompileError> {
    match terminator {
        LirTerminator::Goto(target) => verify_target(function, block, *target),
        LirTerminator::SwitchBool {
            discr,
            false_target,
            true_target,
        } => {
            verify_operand(program, function, block, discr)?;
            verify_target(function, block, *false_target)?;
            verify_target(function, block, *true_target)
        }
        LirTerminator::SwitchInt {
            discr,
            cases,
            default_target,
        } => {
            verify_operand(program, function, block, discr)?;
            verify_target(function, block, *default_target)?;
            for case in cases {
                verify_target(function, block, case.target)?;
            }
            Ok(())
        }
        LirTerminator::Call {
            callee,
            args,
            destination,
            target,
        } => {
            if program.symbols.get(*callee).is_none() {
                return Err(block_error(
                    function,
                    block,
                    "call callee symbol id is invalid",
                ));
            }
            for arg in args {
                verify_operand(program, function, block, arg)?;
            }
            if let Some(destination) = destination {
                verify_place(program, function, block, destination)?;
            }
            verify_target(function, block, *target)
        }
        LirTerminator::Return(Some(value)) => verify_operand(program, function, block, value),
        LirTerminator::Return(None) | LirTerminator::Unreachable => Ok(()),
    }
}

fn verify_rvalue(
    program: &LirProgram,
    function: &LirFunction,
    block: LirBlockId,
    rvalue: &LirRvalue,
) -> Result<(), CompileError> {
    match rvalue {
        LirRvalue::Use(operand)
        | LirRvalue::Unary { arg: operand, .. }
        | LirRvalue::Cast { arg: operand, .. } => verify_operand(program, function, block, operand),
        LirRvalue::Binary { lhs, rhs, .. } => {
            verify_operand(program, function, block, lhs)?;
            verify_operand(program, function, block, rhs)
        }
        LirRvalue::AddressOf(place) | LirRvalue::Load(place) => {
            verify_place(program, function, block, place)
        }
        LirRvalue::LoadPointer { place, pointee } => {
            verify_place(program, function, block, place)?;
            let pointer_ty = MirType::Pointer { pointee: *pointee };
            let place_ty = place_type(program, function, block, place)?;
            if place_ty != pointer_ty {
                return Err(block_error(
                    function,
                    block,
                    format!(
                        "pointer load source type mismatch: place is {}, expected {}",
                        place_ty.name(),
                        pointer_ty.name()
                    ),
                ));
            }
            Ok(())
        }
    }
}

fn operand_type(
    program: &LirProgram,
    function: &LirFunction,
    block: LirBlockId,
    operand: &LirOperand,
) -> Result<MirType, CompileError> {
    match operand {
        LirOperand::Const(ConstValue::I32(_)) => Ok(MirType::I32),
        LirOperand::Const(ConstValue::Integer { ty, .. }) => Ok(MirType::from_scalar(*ty)),
        LirOperand::Const(ConstValue::F32(_)) => Ok(MirType::F32),
        LirOperand::Const(ConstValue::F64(_)) => Ok(MirType::F64),
        LirOperand::Copy(place) | LirOperand::Move(place) => {
            place_type(program, function, block, place)
        }
    }
}

fn place_type(
    program: &LirProgram,
    function: &LirFunction,
    block: LirBlockId,
    place: &LirPlace,
) -> Result<MirType, CompileError> {
    match place {
        LirPlace::VReg(vreg) => function
            .vregs
            .get(*vreg)
            .map(|decl| decl.ty)
            .ok_or_else(|| {
                block_error(function, block, format!("vreg %{} is invalid", vreg.raw()))
            }),
        LirPlace::FrameObject(object) => function
            .frame_objects
            .get(*object)
            .map(|decl| decl.ty)
            .ok_or_else(|| {
                block_error(
                    function,
                    block,
                    format!("frame object %{} is invalid", object.raw()),
                )
            }),
        LirPlace::Global(symbol) => program
            .globals
            .iter()
            .find(|global| global.symbol == *symbol)
            .map(|global| global.ty)
            .ok_or_else(|| {
                block_error(
                    function,
                    block,
                    format!("global symbol #{} is invalid", symbol.raw()),
                )
            }),
        LirPlace::Deref(address) => match operand_type(program, function, block, address)? {
            MirType::Pointer { pointee } => Ok(MirType::from_scalar(pointee)),
            ty => Err(block_error(
                function,
                block,
                format!("deref address is {}, expected pointer", ty.name()),
            )),
        },
        LirPlace::Index { element, .. } => Ok(MirType::from_scalar(*element)),
        LirPlace::PointerIndex { pointee, .. } => Ok(MirType::Pointer { pointee: *pointee }),
    }
}

fn verify_operand(
    program: &LirProgram,
    function: &LirFunction,
    block: LirBlockId,
    operand: &LirOperand,
) -> Result<(), CompileError> {
    match operand {
        LirOperand::Copy(place) | LirOperand::Move(place) => {
            verify_place(program, function, block, place)
        }
        LirOperand::Const(_) => Ok(()),
    }
}

fn verify_place(
    program: &LirProgram,
    function: &LirFunction,
    block: LirBlockId,
    place: &LirPlace,
) -> Result<(), CompileError> {
    match place {
        LirPlace::VReg(vreg) => function.vregs.get(*vreg).map(|_| ()).ok_or_else(|| {
            block_error(function, block, format!("vreg %{} is invalid", vreg.raw()))
        }),
        LirPlace::FrameObject(object) => function
            .frame_objects
            .get(*object)
            .map(|_| ())
            .ok_or_else(|| {
                block_error(
                    function,
                    block,
                    format!("frame object %{} is invalid", object.raw()),
                )
            }),
        LirPlace::Global(symbol) => program
            .globals
            .iter()
            .find(|global| global.symbol == *symbol)
            .map(|_| ())
            .ok_or_else(|| {
                block_error(
                    function,
                    block,
                    format!("global symbol #{} is invalid", symbol.raw()),
                )
            }),
        LirPlace::Deref(address) => verify_operand(program, function, block, address),
        LirPlace::Index { base, index, .. } | LirPlace::PointerIndex { base, index, .. } => {
            verify_place(program, function, block, base)?;
            verify_operand(program, function, block, index)
        }
    }
}

fn verify_target(
    function: &LirFunction,
    block: LirBlockId,
    target: LirBlockId,
) -> Result<(), CompileError> {
    if function.blocks.get(target).is_none() {
        return Err(block_error(
            function,
            block,
            format!("terminator target bb{} is invalid", target.raw()),
        ));
    }
    Ok(())
}

fn function_error(function: &LirFunction, message: impl Into<String>) -> CompileError {
    CompileError::new(format!(
        "LIR verifier failed in #{}: {}",
        function.symbol.raw(),
        message.into()
    ))
}

fn block_error(
    function: &LirFunction,
    block: LirBlockId,
    message: impl Into<String>,
) -> CompileError {
    CompileError::new(format!(
        "LIR verifier failed in #{} bb{}: {}",
        function.symbol.raw(),
        block.raw(),
        message.into()
    ))
}
