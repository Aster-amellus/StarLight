use crate::error::CompileError;
use crate::mir::ssa::analysis::SsaCfg;
use crate::mir::ssa::{
    MirSsaBlockId, MirSsaCallDestination, MirSsaFunction, MirSsaOperand, MirSsaPhi, MirSsaPlace,
    MirSsaProgram, MirSsaRvalue, MirSsaStatement, MirSsaTerminator, MirSsaValueId,
    MirSsaValueOrigin,
};

pub fn verify_mir_ssa_program(program: &MirSsaProgram) -> Result<(), CompileError> {
    for function in &program.functions {
        verify_function(program, function)?;
    }
    Ok(())
}

fn verify_function(program: &MirSsaProgram, function: &MirSsaFunction) -> Result<(), CompileError> {
    if function.blocks.get(function.entry).is_none() {
        return Err(function_error(function, "entry block id is invalid"));
    }
    let cfg = SsaCfg::new(function);
    let defs = value_defs(function)?;
    for (block_id, block) in function.blocks.iter() {
        verify_phis(function, block_id, &block.phis, cfg.predecessors(), &defs)?;
        for statement in &block.statements {
            verify_statement(program, function, block_id, statement, &defs)?;
        }
        verify_terminator(program, function, block_id, &block.terminator, &defs)?;
    }
    Ok(())
}

fn verify_phis(
    function: &MirSsaFunction,
    block: MirSsaBlockId,
    phis: &[MirSsaPhi],
    predecessors: &[Vec<MirSsaBlockId>],
    defs: &[usize],
) -> Result<(), CompileError> {
    let expected = &predecessors[block.raw() as usize];
    for phi in phis {
        verify_value(function, block, phi.dst, defs)?;
        for incoming in &phi.incomings {
            verify_target(function, block, incoming.block)?;
            verify_value(function, block, incoming.value, defs)?;
        }
        for pred in expected {
            let count = phi
                .incomings
                .iter()
                .filter(|incoming| incoming.block == *pred)
                .count();
            if count != 1 {
                return Err(block_error(
                    function,
                    block,
                    format!(
                        "phi for ${} has {count} incomings from bb{}",
                        phi.dst.raw(),
                        pred.raw()
                    ),
                ));
            }
        }
        if phi.incomings.len() != expected.len() {
            return Err(block_error(
                function,
                block,
                format!(
                    "phi for ${} has incoming from a non-predecessor",
                    phi.dst.raw()
                ),
            ));
        }
    }
    Ok(())
}

fn verify_statement(
    program: &MirSsaProgram,
    function: &MirSsaFunction,
    block: MirSsaBlockId,
    statement: &MirSsaStatement,
    defs: &[usize],
) -> Result<(), CompileError> {
    match statement {
        MirSsaStatement::Assign { dst, rvalue } => {
            verify_value(function, block, *dst, defs)?;
            verify_rvalue(program, function, block, rvalue, defs)
        }
        MirSsaStatement::AssignPlace { place, rvalue } => {
            verify_place(program, function, block, place, defs)?;
            verify_rvalue(program, function, block, rvalue, defs)
        }
        MirSsaStatement::Store { address, value, .. } => {
            verify_operand(program, function, block, address, defs)?;
            verify_operand(program, function, block, value, defs)
        }
        MirSsaStatement::ZeroInit { place, .. } => {
            verify_place(program, function, block, place, defs)
        }
    }
}

fn verify_terminator(
    program: &MirSsaProgram,
    function: &MirSsaFunction,
    block: MirSsaBlockId,
    terminator: &MirSsaTerminator,
    defs: &[usize],
) -> Result<(), CompileError> {
    match terminator {
        MirSsaTerminator::Goto(target) => verify_target(function, block, *target),
        MirSsaTerminator::SwitchBool {
            discr,
            false_target,
            true_target,
        } => {
            verify_operand(program, function, block, discr, defs)?;
            verify_target(function, block, *false_target)?;
            verify_target(function, block, *true_target)
        }
        MirSsaTerminator::SwitchInt {
            discr,
            cases,
            default_target,
        } => {
            verify_operand(program, function, block, discr, defs)?;
            verify_target(function, block, *default_target)?;
            for case in cases {
                verify_target(function, block, case.target)?;
            }
            Ok(())
        }
        MirSsaTerminator::Call {
            callee,
            args,
            destination,
            target,
        } => {
            let symbol = program
                .symbols
                .get(*callee)
                .ok_or_else(|| block_error(function, block, "call callee symbol id is invalid"))?;
            let sig = symbol
                .signature
                .as_ref()
                .ok_or_else(|| block_error(function, block, "call callee has no signature"))?;
            if args.len() != sig.params.len() {
                return Err(block_error(
                    function,
                    block,
                    format!(
                        "call argument count mismatch: got {}, expected {}",
                        args.len(),
                        sig.params.len()
                    ),
                ));
            }
            for arg in args {
                verify_operand(program, function, block, arg, defs)?;
            }
            match destination {
                Some(MirSsaCallDestination::Value(value)) => {
                    verify_value(function, block, *value, defs)?
                }
                Some(MirSsaCallDestination::Place(place)) => {
                    verify_place(program, function, block, place, defs)?
                }
                None => {}
            }
            verify_target(function, block, *target)
        }
        MirSsaTerminator::Return(Some(value)) => {
            verify_operand(program, function, block, value, defs)
        }
        MirSsaTerminator::Return(None) | MirSsaTerminator::Unreachable => Ok(()),
    }
}

fn verify_rvalue(
    program: &MirSsaProgram,
    function: &MirSsaFunction,
    block: MirSsaBlockId,
    rvalue: &MirSsaRvalue,
    defs: &[usize],
) -> Result<(), CompileError> {
    match rvalue {
        MirSsaRvalue::Use(operand)
        | MirSsaRvalue::Unary { arg: operand, .. }
        | MirSsaRvalue::Cast { arg: operand, .. } => {
            verify_operand(program, function, block, operand, defs)
        }
        MirSsaRvalue::Binary { lhs, rhs, .. } => {
            verify_operand(program, function, block, lhs, defs)?;
            verify_operand(program, function, block, rhs, defs)
        }
        MirSsaRvalue::AddressOf(place) | MirSsaRvalue::Load(place) => {
            verify_place(program, function, block, place, defs)
        }
    }
}

fn verify_operand(
    program: &MirSsaProgram,
    function: &MirSsaFunction,
    block: MirSsaBlockId,
    operand: &MirSsaOperand,
    defs: &[usize],
) -> Result<(), CompileError> {
    match operand {
        MirSsaOperand::Value(value) => verify_value(function, block, *value, defs),
        MirSsaOperand::CopyPlace(place) | MirSsaOperand::MovePlace(place) => {
            verify_place(program, function, block, place, defs)
        }
        MirSsaOperand::Const(_) => Ok(()),
    }
}

fn verify_place(
    program: &MirSsaProgram,
    function: &MirSsaFunction,
    block: MirSsaBlockId,
    place: &MirSsaPlace,
    defs: &[usize],
) -> Result<(), CompileError> {
    match place {
        MirSsaPlace::Memory(object) => {
            function
                .memory_objects
                .get(*object)
                .map(|_| ())
                .ok_or_else(|| {
                    block_error(
                        function,
                        block,
                        format!("memory object %{} is invalid", object.raw()),
                    )
                })
        }
        MirSsaPlace::Global(symbol) => program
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
        MirSsaPlace::Deref(address) => verify_operand(program, function, block, address, defs),
        MirSsaPlace::Index { base, index, .. } => {
            verify_place(program, function, block, base, defs)?;
            verify_operand(program, function, block, index, defs)
        }
    }
}

fn value_defs(function: &MirSsaFunction) -> Result<Vec<usize>, CompileError> {
    let mut defs = vec![0usize; function.values.len()];
    for (value, decl) in function.values.iter() {
        if matches!(
            decl.origin,
            MirSsaValueOrigin::Param(_) | MirSsaValueOrigin::InitialZero
        ) {
            defs[value.raw() as usize] = 1;
        }
    }
    for (block, body) in function.blocks.iter() {
        for phi in &body.phis {
            add_def(function, block, phi.dst, &mut defs)?;
        }
        for statement in &body.statements {
            if let MirSsaStatement::Assign { dst, .. } = statement {
                add_def(function, block, *dst, &mut defs)?;
            }
        }
        if let MirSsaTerminator::Call {
            destination: Some(MirSsaCallDestination::Value(dst)),
            ..
        } = body.terminator
        {
            add_def(function, block, dst, &mut defs)?;
        }
    }
    Ok(defs)
}

fn add_def(
    function: &MirSsaFunction,
    block: MirSsaBlockId,
    value: MirSsaValueId,
    defs: &mut [usize],
) -> Result<(), CompileError> {
    let Some(count) = defs.get_mut(value.raw() as usize) else {
        return Err(block_error(
            function,
            block,
            format!("value ${} is invalid", value.raw()),
        ));
    };
    *count += 1;
    if *count > 1 {
        return Err(block_error(
            function,
            block,
            format!("value ${} has multiple defs", value.raw()),
        ));
    }
    Ok(())
}

fn verify_target(
    function: &MirSsaFunction,
    block: MirSsaBlockId,
    target: MirSsaBlockId,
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

fn verify_value(
    function: &MirSsaFunction,
    block: MirSsaBlockId,
    value: MirSsaValueId,
    defs: &[usize],
) -> Result<(), CompileError> {
    if function.values.get(value).is_none() {
        return Err(block_error(
            function,
            block,
            format!("value ${} is invalid", value.raw()),
        ));
    }
    if defs.get(value.raw() as usize).copied().unwrap_or(0) == 0 {
        return Err(block_error(
            function,
            block,
            format!("value ${} has no def", value.raw()),
        ));
    }
    Ok(())
}

fn function_error(function: &MirSsaFunction, message: impl Into<String>) -> CompileError {
    CompileError::new(format!(
        "SSA verifier failed in #{}: {}",
        function.symbol.raw(),
        message.into()
    ))
}

fn block_error(
    function: &MirSsaFunction,
    block: MirSsaBlockId,
    message: impl Into<String>,
) -> CompileError {
    CompileError::new(format!(
        "SSA verifier failed in #{} bb{}: {}",
        function.symbol.raw(),
        block.raw(),
        message.into()
    ))
}
