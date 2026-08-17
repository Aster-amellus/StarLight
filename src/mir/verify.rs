use crate::error::CompileError;
use crate::hir::{ConstValue, HirType, ScalarType};
use crate::mir::core::cfg::terminator_successors;
use crate::mir::{
    BasicBlock, BasicBlockId, MirFunction, MirProgram, MirType, Operand, Place, Rvalue, Statement,
    Terminator,
};

pub fn verify_mir_program(program: &MirProgram) -> Result<(), CompileError> {
    for function in &program.functions {
        verify_function(program, function)?;
    }
    Ok(())
}

fn verify_function(program: &MirProgram, function: &MirFunction) -> Result<(), CompileError> {
    if function.blocks.get(function.entry).is_none() {
        return Err(verify_error(function, "entry block id is invalid"));
    }

    let reachable = reachable_blocks(function);
    for (block_id, block) in function.blocks.iter() {
        if !reachable
            .get(block_id.raw() as usize)
            .copied()
            .unwrap_or(false)
        {
            continue;
        }
        verify_block(program, function, block_id, block)?;
    }
    Ok(())
}

fn verify_block(
    program: &MirProgram,
    function: &MirFunction,
    block_id: BasicBlockId,
    block: &BasicBlock,
) -> Result<(), CompileError> {
    for statement in &block.statements {
        verify_statement(program, function, block_id, statement)?;
    }
    verify_terminator(program, function, block_id, &block.terminator)
}

fn verify_statement(
    program: &MirProgram,
    function: &MirFunction,
    block_id: BasicBlockId,
    statement: &Statement,
) -> Result<(), CompileError> {
    match statement {
        Statement::Assign { place, rvalue } => {
            let place_ty = place_type(program, function, place)?;
            let rvalue_ty = rvalue_type(program, function, rvalue)?;
            if place_ty != rvalue_ty {
                return Err(block_error(
                    function,
                    block_id,
                    format!(
                        "assign type mismatch: place is {}, rvalue is {}",
                        place_ty.name(),
                        rvalue_ty.name()
                    ),
                ));
            }
        }
        Statement::Store { address, value, ty } => {
            let address_ty = operand_type(program, function, address)?;
            if !matches!(address_ty, MirType::Pointer { .. }) {
                return Err(block_error(
                    function,
                    block_id,
                    format!("store address is {}, expected pointer", address_ty.name()),
                ));
            }
            let value_ty = operand_type(program, function, value)?;
            if value_ty != scalar_mir_type(*ty) {
                return Err(block_error(
                    function,
                    block_id,
                    format!(
                        "store value type mismatch: value is {}, store is {}",
                        value_ty.name(),
                        ty.name()
                    ),
                ));
            }
        }
        Statement::StorePointer {
            place,
            value,
            pointee,
        } => {
            let place_ty = place_type(program, function, place)?;
            let value_ty = operand_type(program, function, value)?;
            let store_ty = MirType::Pointer { pointee: *pointee };
            if place_ty != store_ty {
                return Err(block_error(
                    function,
                    block_id,
                    format!(
                        "pointer store destination type mismatch: place is {}, store is {}",
                        place_ty.name(),
                        store_ty.name()
                    ),
                ));
            }
            if value_ty != store_ty {
                return Err(block_error(
                    function,
                    block_id,
                    format!(
                        "pointer store value type mismatch: value is {}, store is {}",
                        value_ty.name(),
                        store_ty.name()
                    ),
                ));
            }
        }
        Statement::ZeroInit { place, element, .. } => {
            let place_element = place_element_type(program, function, place)?;
            if place_element != *element {
                return Err(block_error(
                    function,
                    block_id,
                    format!(
                        "zero_init element mismatch: place is {}, zero_init is {}",
                        place_element.name(),
                        element.name()
                    ),
                ));
            }
        }
    }
    Ok(())
}

fn verify_terminator(
    program: &MirProgram,
    function: &MirFunction,
    block_id: BasicBlockId,
    terminator: &Terminator,
) -> Result<(), CompileError> {
    match terminator {
        Terminator::Goto(target) => verify_target(function, block_id, *target),
        Terminator::SwitchBool {
            discr,
            false_target,
            true_target,
        } => {
            let discr_ty = operand_type(program, function, discr)?;
            if discr_ty != MirType::I32 {
                return Err(block_error(
                    function,
                    block_id,
                    format!("switch discr is {}, expected i32", discr_ty.name()),
                ));
            }
            verify_target(function, block_id, *false_target)?;
            verify_target(function, block_id, *true_target)
        }
        Terminator::SwitchInt {
            discr,
            cases,
            default_target,
        } => {
            let discr_ty = operand_type(program, function, discr)?;
            if discr_ty != MirType::I32 {
                return Err(block_error(
                    function,
                    block_id,
                    format!("switch_int discr is {}, expected i32", discr_ty.name()),
                ));
            }
            verify_target(function, block_id, *default_target)?;
            for case in cases {
                verify_target(function, block_id, case.target)?;
            }
            Ok(())
        }
        Terminator::Call {
            callee,
            args,
            destination,
            target,
        } => {
            let symbol = program.symbols.get(*callee).ok_or_else(|| {
                block_error(function, block_id, "call callee symbol id is invalid")
            })?;
            let sig = symbol.signature.as_ref().ok_or_else(|| {
                block_error(function, block_id, "call callee has no function signature")
            })?;
            if args.len() != sig.params.len() {
                return Err(block_error(
                    function,
                    block_id,
                    format!(
                        "call argument count mismatch: got {}, expected {}",
                        args.len(),
                        sig.params.len()
                    ),
                ));
            }
            for (index, (arg, param)) in args.iter().zip(&sig.params).enumerate() {
                let arg_ty = operand_type(program, function, arg)?;
                let param_ty = MirType::from_hir(param.ty);
                if arg_ty != param_ty {
                    return Err(block_error(
                        function,
                        block_id,
                        format!(
                            "call argument {index} type mismatch: got {}, expected {}",
                            arg_ty.name(),
                            param_ty.name()
                        ),
                    ));
                }
            }
            verify_call_destination(program, function, block_id, destination.as_ref(), sig.ret)?;
            verify_target(function, block_id, *target)
        }
        Terminator::Return(value) => verify_return(program, function, block_id, value.as_ref()),
        Terminator::Unreachable => Ok(()),
    }
}

fn verify_call_destination(
    program: &MirProgram,
    function: &MirFunction,
    block_id: BasicBlockId,
    destination: Option<&Place>,
    ret: HirType,
) -> Result<(), CompileError> {
    let ret_ty = MirType::from_hir(ret);
    match (ret_ty, destination) {
        (MirType::Void, None) => Ok(()),
        (MirType::Void, Some(_)) => Err(block_error(
            function,
            block_id,
            "void call cannot have a destination",
        )),
        (expected, Some(place)) => {
            let dst_ty = place_type(program, function, place)?;
            if dst_ty == expected {
                Ok(())
            } else {
                Err(block_error(
                    function,
                    block_id,
                    format!(
                        "call destination type mismatch: got {}, expected {}",
                        dst_ty.name(),
                        expected.name()
                    ),
                ))
            }
        }
        (_, None) => Err(block_error(
            function,
            block_id,
            "non-void call is missing a destination",
        )),
    }
}

fn verify_return(
    program: &MirProgram,
    function: &MirFunction,
    block_id: BasicBlockId,
    value: Option<&Operand>,
) -> Result<(), CompileError> {
    let ret_ty = MirType::from_hir(function.sig.ret);
    match (ret_ty, value) {
        (MirType::Void, None) => Ok(()),
        (MirType::Void, Some(_)) => Err(block_error(
            function,
            block_id,
            "void function returns a value",
        )),
        (expected, Some(value)) => {
            let value_ty = operand_type(program, function, value)?;
            if value_ty == expected {
                Ok(())
            } else {
                Err(block_error(
                    function,
                    block_id,
                    format!(
                        "return type mismatch: got {}, expected {}",
                        value_ty.name(),
                        expected.name()
                    ),
                ))
            }
        }
        (_, None) => Err(block_error(
            function,
            block_id,
            "non-void function returns without a value",
        )),
    }
}

fn verify_target(
    function: &MirFunction,
    source: BasicBlockId,
    target: BasicBlockId,
) -> Result<(), CompileError> {
    if function.blocks.get(target).is_none() {
        return Err(block_error(
            function,
            source,
            format!("terminator target bb{} is invalid", target.raw()),
        ));
    }
    Ok(())
}

fn reachable_blocks(function: &MirFunction) -> Vec<bool> {
    let mut reachable = vec![false; function.blocks.len()];
    let mut stack = vec![function.entry];
    while let Some(block_id) = stack.pop() {
        let index = block_id.raw() as usize;
        if index >= reachable.len() || reachable[index] {
            continue;
        }
        reachable[index] = true;
        let Some(block) = function.blocks.get(block_id) else {
            continue;
        };
        stack.extend(terminator_successors(&block.terminator));
    }
    reachable
}

fn rvalue_type(
    program: &MirProgram,
    function: &MirFunction,
    rvalue: &Rvalue,
) -> Result<MirType, CompileError> {
    match rvalue {
        Rvalue::Use(operand) => operand_type(program, function, operand),
        Rvalue::Unary { op, arg, ty } => {
            verify_operand_type(
                program,
                function,
                arg,
                scalar_mir_type(*ty),
                "unary operand",
            )?;
            if matches!(op, crate::mir::MirUnaryOp::Not) {
                Ok(MirType::I32)
            } else {
                Ok(scalar_mir_type(*ty))
            }
        }
        Rvalue::Cast { arg, from, to } => {
            verify_operand_type(
                program,
                function,
                arg,
                scalar_mir_type(*from),
                "cast operand",
            )?;
            Ok(scalar_mir_type(*to))
        }
        Rvalue::Binary { op, lhs, rhs, ty } => {
            let expected = scalar_mir_type(*ty);
            verify_operand_type(program, function, lhs, expected, "binary lhs")?;
            verify_operand_type(program, function, rhs, expected, "binary rhs")?;
            if op.is_comparison() {
                Ok(MirType::I32)
            } else {
                Ok(scalar_mir_type(*ty))
            }
        }
        Rvalue::AddressOf(place) => Ok(MirType::Pointer {
            pointee: place_element_type(program, function, place)?,
        }),
        Rvalue::Load(place) => Ok(scalar_mir_type(place_element_type(
            program, function, place,
        )?)),
        Rvalue::LoadPointer { place, pointee } => {
            let place_ty = place_type(program, function, place)?;
            let load_ty = MirType::Pointer { pointee: *pointee };
            if place_ty != load_ty {
                return Err(verify_error(
                    function,
                    format!(
                        "pointer load source type mismatch: place is {}, load is {}",
                        place_ty.name(),
                        load_ty.name()
                    ),
                ));
            }
            Ok(load_ty)
        }
    }
}

fn operand_type(
    program: &MirProgram,
    function: &MirFunction,
    operand: &Operand,
) -> Result<MirType, CompileError> {
    match operand {
        Operand::Const(ConstValue::I32(_)) => Ok(MirType::I32),
        Operand::Const(ConstValue::Integer { ty, .. }) => Ok(MirType::from_scalar(*ty)),
        Operand::Const(ConstValue::F32(_)) => Ok(MirType::F32),
        Operand::Const(ConstValue::F64(_)) => Ok(MirType::F64),
        Operand::Copy(place) | Operand::Move(place) => place_type(program, function, place),
    }
}

fn verify_operand_type(
    program: &MirProgram,
    function: &MirFunction,
    operand: &Operand,
    expected: MirType,
    context: &str,
) -> Result<(), CompileError> {
    let actual = operand_type(program, function, operand)?;
    if actual != expected {
        return Err(verify_error(
            function,
            format!(
                "{context} type mismatch: got {}, expected {}",
                actual.name(),
                expected.name()
            ),
        ));
    }
    Ok(())
}

fn place_type(
    program: &MirProgram,
    function: &MirFunction,
    place: &Place,
) -> Result<MirType, CompileError> {
    match place {
        Place::Local(local) => function
            .locals
            .get(*local)
            .map(|local| local.ty)
            .ok_or_else(|| verify_error(function, format!("local %{} is invalid", local.raw()))),
        Place::Global(symbol) => global_type(program, function, *symbol),
        Place::Deref(local) => match place_type(program, function, &Place::Local(*local))? {
            MirType::Pointer { pointee } => Ok(scalar_mir_type(pointee)),
            other => Err(verify_error(
                function,
                format!(
                    "deref local %{} has non-pointer type {}",
                    local.raw(),
                    other.name()
                ),
            )),
        },
        Place::Index {
            base,
            index,
            element,
            ..
        } => {
            let _ = place_type(program, function, base)?;
            let index_ty = operand_type(program, function, index)?;
            if index_ty != MirType::I32 {
                return Err(verify_error(
                    function,
                    format!("index operand is {}, expected i32", index_ty.name()),
                ));
            }
            Ok(scalar_mir_type(*element))
        }
        Place::PointerIndex {
            base,
            index,
            pointee,
            ..
        } => {
            let _ = place_type(program, function, base)?;
            let index_ty = operand_type(program, function, index)?;
            if index_ty != MirType::I32 {
                return Err(verify_error(
                    function,
                    format!("index operand is {}, expected i32", index_ty.name()),
                ));
            }
            Ok(MirType::Pointer { pointee: *pointee })
        }
    }
}

fn place_element_type(
    program: &MirProgram,
    function: &MirFunction,
    place: &Place,
) -> Result<ScalarType, CompileError> {
    match place {
        Place::Local(local) => {
            let local = function.locals.get(*local).ok_or_else(|| {
                verify_error(function, format!("local %{} is invalid", local.raw()))
            })?;
            local
                .object
                .as_ref()
                .map(|object| object.element)
                .or_else(|| local.ty.scalar())
                .ok_or_else(|| verify_error(function, "local place has no scalar element type"))
        }
        Place::Global(symbol) => program
            .globals
            .iter()
            .find(|global| global.symbol == *symbol)
            .and_then(|global| {
                global
                    .object
                    .as_ref()
                    .map(|object| object.element)
                    .or_else(|| global.ty.scalar())
            })
            .ok_or_else(|| verify_error(function, "global place has no scalar element type")),
        Place::Deref(local) => match place_type(program, function, &Place::Local(*local))? {
            MirType::Pointer { pointee } => Ok(pointee),
            other => Err(verify_error(
                function,
                format!(
                    "deref local %{} has non-pointer type {}",
                    local.raw(),
                    other.name()
                ),
            )),
        },
        Place::Index {
            base,
            index,
            element,
            ..
        } => {
            let _ = place_type(program, function, base)?;
            let index_ty = operand_type(program, function, index)?;
            if index_ty != MirType::I32 {
                return Err(verify_error(
                    function,
                    format!("index operand is {}, expected i32", index_ty.name()),
                ));
            }
            Ok(*element)
        }
        Place::PointerIndex { base, index, .. } => {
            let _ = place_type(program, function, base)?;
            let index_ty = operand_type(program, function, index)?;
            if index_ty != MirType::I32 {
                return Err(verify_error(
                    function,
                    format!("index operand is {}, expected i32", index_ty.name()),
                ));
            }
            Err(verify_error(
                function,
                "pointer slot place has no scalar element type",
            ))
        }
    }
}

fn global_type(
    program: &MirProgram,
    function: &MirFunction,
    symbol: crate::hir::symbol::SymbolId,
) -> Result<MirType, CompileError> {
    program
        .globals
        .iter()
        .find(|global| global.symbol == symbol)
        .map(|global| global.ty)
        .ok_or_else(|| {
            verify_error(
                function,
                format!("global symbol #{} is invalid", symbol.raw()),
            )
        })
}

fn verify_error(function: &MirFunction, message: impl Into<String>) -> CompileError {
    let name = function_name(function);
    CompileError::new(format!("MIR verifier failed in {name}: {}", message.into()))
}

fn block_error(
    function: &MirFunction,
    block: BasicBlockId,
    message: impl Into<String>,
) -> CompileError {
    let name = function_name(function);
    CompileError::new(format!(
        "MIR verifier failed in {name} bb{}: {}",
        block.raw(),
        message.into()
    ))
}

fn function_name(function: &MirFunction) -> String {
    format!("#{}", function.symbol.raw())
}

fn scalar_mir_type(value: ScalarType) -> MirType {
    match value {
        ScalarType::I32 => MirType::I32,
        ScalarType::F32 => MirType::F32,
        ScalarType::F64 => MirType::F64,
        ScalarType::CInteger(kind) => MirType::CInteger(kind),
    }
}

trait MirBinaryOpExt {
    fn is_comparison(&self) -> bool;
}

impl MirBinaryOpExt for crate::mir::MirBinaryOp {
    fn is_comparison(&self) -> bool {
        matches!(
            self,
            Self::Eq | Self::Ne | Self::Lt | Self::Le | Self::Gt | Self::Ge
        )
    }
}
