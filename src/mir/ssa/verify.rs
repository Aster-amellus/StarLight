use std::collections::HashSet;

use crate::error::CompileError;
use crate::hir::ConstValue;
use crate::mir::MirType;
use crate::mir::ssa::analysis::{SsaCfg, SsaDominatorTree, natural_loops};
use crate::mir::ssa::{
    MirSsaBlockId, MirSsaCallDestination, MirSsaFunction, MirSsaOperand, MirSsaPhi, MirSsaPhiKind,
    MirSsaPlace, MirSsaProgram, MirSsaRvalue, MirSsaStatement, MirSsaTerminator, MirSsaValueId,
    MirSsaValueOrigin,
};

#[derive(Debug, Clone, Copy)]
enum ValueDefinition {
    Entry,
    Phi(MirSsaBlockId),
    Statement(MirSsaBlockId, usize),
    Terminator(MirSsaBlockId),
}

#[derive(Debug, Clone, Copy)]
enum ValueUse {
    Statement(MirSsaBlockId, usize),
    Terminator(MirSsaBlockId),
    Edge(MirSsaBlockId),
}

pub fn verify_mir_ssa_program(program: &MirSsaProgram) -> Result<(), CompileError> {
    for function in &program.functions {
        verify_function(program, function)?;
    }
    Ok(())
}

pub fn verify_mir_ssa_lcssa(program: &MirSsaProgram) -> Result<(), CompileError> {
    for function in &program.functions {
        let defs = verify_function(program, function)?;
        let cfg = SsaCfg::new(function);
        verify_loop_closed_values(function, &cfg, &defs)?;
    }
    Ok(())
}

fn verify_function(
    program: &MirSsaProgram,
    function: &MirSsaFunction,
) -> Result<Vec<Option<ValueDefinition>>, CompileError> {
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
    verify_value_dominance(function, &defs)?;
    Ok(defs)
}

fn verify_phis(
    function: &MirSsaFunction,
    block: MirSsaBlockId,
    phis: &[MirSsaPhi],
    predecessors: &[Vec<MirSsaBlockId>],
    defs: &[Option<ValueDefinition>],
) -> Result<(), CompileError> {
    let expected = &predecessors[block.raw() as usize];
    for phi in phis {
        verify_value(function, block, phi.dst, defs)?;
        if function.values.get(phi.dst).and_then(|value| value.source) != Some(phi.source) {
            return Err(block_error(
                function,
                block,
                format!(
                    "phi ${} source local does not match its result",
                    phi.dst.raw()
                ),
            ));
        }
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

fn verify_loop_closed_values(
    function: &MirSsaFunction,
    cfg: &SsaCfg,
    defs: &[Option<ValueDefinition>],
) -> Result<(), CompileError> {
    let doms = SsaDominatorTree::new(function);
    let loops = natural_loops(cfg, &doms);
    if loops.is_empty() {
        return Ok(());
    }
    for natural_loop in loops {
        let loop_blocks = &natural_loop;
        for (block_id, block) in function.blocks.iter() {
            if loop_blocks.contains(&block_id) {
                continue;
            }
            for phi in &block.phis {
                for incoming in &phi.incomings {
                    if value_defined_in(defs, incoming.value, loop_blocks)
                        && !(phi.kind == MirSsaPhiKind::LoopExit
                            && loop_blocks.contains(&incoming.block)
                            && is_dedicated_exit(cfg, block_id, &loop_blocks))
                    {
                        return Err(block_error(
                            function,
                            block_id,
                            format!(
                                "value ${} leaves a loop through non-exit phi ${}",
                                incoming.value.raw(),
                                phi.dst.raw()
                            ),
                        ));
                    }
                }
            }

            let mut uses = Vec::new();
            for statement in &block.statements {
                collect_statement_values(statement, &mut uses);
            }
            collect_terminator_values(&block.terminator, &mut uses);
            if let Some(value) = uses
                .into_iter()
                .find(|value| value_defined_in(defs, *value, loop_blocks))
            {
                return Err(block_error(
                    function,
                    block_id,
                    format!(
                        "loop-defined value ${} is used outside without a loop-exit phi",
                        value.raw()
                    ),
                ));
            }
        }
    }
    Ok(())
}

fn is_dedicated_exit(
    cfg: &SsaCfg,
    exit: MirSsaBlockId,
    loop_blocks: &HashSet<MirSsaBlockId>,
) -> bool {
    let predecessors = &cfg.predecessors()[exit.raw() as usize];
    !predecessors.is_empty()
        && predecessors
            .iter()
            .all(|predecessor| loop_blocks.contains(predecessor))
}

fn value_defined_in(
    defs: &[Option<ValueDefinition>],
    value: MirSsaValueId,
    blocks: &HashSet<MirSsaBlockId>,
) -> bool {
    defs.get(value.raw() as usize)
        .and_then(|definition| match definition {
            Some(ValueDefinition::Phi(block))
            | Some(ValueDefinition::Statement(block, _))
            | Some(ValueDefinition::Terminator(block)) => Some(*block),
            Some(ValueDefinition::Entry) | None => None,
        })
        .is_some_and(|block| blocks.contains(&block))
}

fn collect_statement_values(statement: &MirSsaStatement, out: &mut Vec<MirSsaValueId>) {
    statement.visit_values(&mut |value| out.push(value));
}

fn collect_terminator_values(terminator: &MirSsaTerminator, out: &mut Vec<MirSsaValueId>) {
    terminator.visit_values(&mut |value| out.push(value));
}

fn verify_value_dominance(
    function: &MirSsaFunction,
    defs: &[Option<ValueDefinition>],
) -> Result<(), CompileError> {
    let doms = SsaDominatorTree::new(function);
    for (block_id, block) in function.blocks.iter() {
        for phi in &block.phis {
            for incoming in &phi.incomings {
                verify_dominating_use(
                    function,
                    block_id,
                    incoming.value,
                    ValueUse::Edge(incoming.block),
                    defs,
                    &doms,
                )?;
            }
        }
        for (index, statement) in block.statements.iter().enumerate() {
            let mut uses = Vec::new();
            collect_statement_values(statement, &mut uses);
            for value in uses {
                verify_dominating_use(
                    function,
                    block_id,
                    value,
                    ValueUse::Statement(block_id, index),
                    defs,
                    &doms,
                )?;
            }
        }
        let mut uses = Vec::new();
        collect_terminator_values(&block.terminator, &mut uses);
        for value in uses {
            verify_dominating_use(
                function,
                block_id,
                value,
                ValueUse::Terminator(block_id),
                defs,
                &doms,
            )?;
        }
    }
    Ok(())
}

fn verify_dominating_use(
    function: &MirSsaFunction,
    report_block: MirSsaBlockId,
    value: MirSsaValueId,
    usage: ValueUse,
    defs: &[Option<ValueDefinition>],
    doms: &SsaDominatorTree,
) -> Result<(), CompileError> {
    let Some(definition) = defs.get(value.raw() as usize).and_then(|site| *site) else {
        return Err(block_error(
            function,
            report_block,
            format!("value ${} has no def", value.raw()),
        ));
    };
    if definition_dominates(definition, usage, doms) {
        return Ok(());
    }
    Err(block_error(
        function,
        report_block,
        format!(
            "value ${} definition does not dominate its use",
            value.raw()
        ),
    ))
}

fn definition_dominates(
    definition: ValueDefinition,
    usage: ValueUse,
    doms: &SsaDominatorTree,
) -> bool {
    let (use_block, use_index) = match usage {
        ValueUse::Statement(block, index) => (block, Some(index)),
        ValueUse::Terminator(block) | ValueUse::Edge(block) => (block, None),
    };
    match definition {
        ValueDefinition::Entry => true,
        ValueDefinition::Phi(block) => doms.dominates(block, use_block),
        ValueDefinition::Statement(block, definition_index) if block == use_block => {
            use_index.is_none_or(|index| definition_index < index)
        }
        ValueDefinition::Terminator(block) if block == use_block => {
            matches!(usage, ValueUse::Edge(_))
        }
        ValueDefinition::Statement(block, _) | ValueDefinition::Terminator(block) => {
            doms.dominates(block, use_block)
        }
    }
}

fn verify_statement(
    program: &MirSsaProgram,
    function: &MirSsaFunction,
    block: MirSsaBlockId,
    statement: &MirSsaStatement,
    defs: &[Option<ValueDefinition>],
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
        MirSsaStatement::StorePointer {
            place,
            value,
            pointee,
        } => {
            verify_place(program, function, block, place, defs)?;
            verify_operand(program, function, block, value, defs)?;
            let pointer_ty = MirType::Pointer { pointee: *pointee };
            let place_ty = place_type(program, function, block, place, defs)?;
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
            let value_ty = operand_type(program, function, block, value, defs)?;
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
    defs: &[Option<ValueDefinition>],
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
    defs: &[Option<ValueDefinition>],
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
        MirSsaRvalue::LoadPointer { place, pointee } => {
            verify_place(program, function, block, place, defs)?;
            let pointer_ty = MirType::Pointer { pointee: *pointee };
            let place_ty = place_type(program, function, block, place, defs)?;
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
    program: &MirSsaProgram,
    function: &MirSsaFunction,
    block: MirSsaBlockId,
    operand: &MirSsaOperand,
    defs: &[Option<ValueDefinition>],
) -> Result<MirType, CompileError> {
    match operand {
        MirSsaOperand::Const(ConstValue::I32(_)) => Ok(MirType::I32),
        MirSsaOperand::Const(ConstValue::Integer { ty, .. }) => Ok(MirType::from_scalar(*ty)),
        MirSsaOperand::Const(ConstValue::F32(_)) => Ok(MirType::F32),
        MirSsaOperand::Const(ConstValue::F64(_)) => Ok(MirType::F64),
        MirSsaOperand::Value(value) => {
            verify_value(function, block, *value, defs)?;
            function
                .values
                .get(*value)
                .map(|decl| decl.ty)
                .ok_or_else(|| {
                    block_error(
                        function,
                        block,
                        format!("value ${} is invalid", value.raw()),
                    )
                })
        }
        MirSsaOperand::CopyPlace(place) | MirSsaOperand::MovePlace(place) => {
            place_type(program, function, block, place, defs)
        }
    }
}

fn place_type(
    program: &MirSsaProgram,
    function: &MirSsaFunction,
    block: MirSsaBlockId,
    place: &MirSsaPlace,
    defs: &[Option<ValueDefinition>],
) -> Result<MirType, CompileError> {
    match place {
        MirSsaPlace::Memory(object) => function
            .memory_objects
            .get(*object)
            .map(|decl| decl.ty)
            .ok_or_else(|| {
                block_error(
                    function,
                    block,
                    format!("memory object %{} is invalid", object.raw()),
                )
            }),
        MirSsaPlace::Global(symbol) => program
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
        MirSsaPlace::Deref(address) => match operand_type(program, function, block, address, defs)?
        {
            MirType::Pointer { pointee } => Ok(MirType::from_scalar(pointee)),
            ty => Err(block_error(
                function,
                block,
                format!("deref address is {}, expected pointer", ty.name()),
            )),
        },
        MirSsaPlace::Index { element, .. } => Ok(MirType::from_scalar(*element)),
        MirSsaPlace::PointerIndex { pointee, .. } => Ok(MirType::Pointer { pointee: *pointee }),
    }
}

fn verify_operand(
    program: &MirSsaProgram,
    function: &MirSsaFunction,
    block: MirSsaBlockId,
    operand: &MirSsaOperand,
    defs: &[Option<ValueDefinition>],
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
    defs: &[Option<ValueDefinition>],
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
        MirSsaPlace::PointerIndex { base, index, .. } => {
            verify_place(program, function, block, base, defs)?;
            verify_operand(program, function, block, index, defs)
        }
    }
}

fn value_defs(function: &MirSsaFunction) -> Result<Vec<Option<ValueDefinition>>, CompileError> {
    let mut defs = vec![None; function.values.len()];
    for (value, decl) in function.values.iter() {
        if matches!(
            decl.origin,
            MirSsaValueOrigin::Param(_) | MirSsaValueOrigin::InitialZero
        ) {
            defs[value.raw() as usize] = Some(ValueDefinition::Entry);
        }
    }
    for (block, body) in function.blocks.iter() {
        for phi in &body.phis {
            add_def(
                function,
                block,
                phi.dst,
                ValueDefinition::Phi(block),
                &mut defs,
            )?;
        }
        for (index, statement) in body.statements.iter().enumerate() {
            if let MirSsaStatement::Assign { dst, .. } = statement {
                add_def(
                    function,
                    block,
                    *dst,
                    ValueDefinition::Statement(block, index),
                    &mut defs,
                )?;
            }
        }
        if let MirSsaTerminator::Call {
            destination: Some(MirSsaCallDestination::Value(dst)),
            ..
        } = body.terminator
        {
            add_def(
                function,
                block,
                dst,
                ValueDefinition::Terminator(block),
                &mut defs,
            )?;
        }
    }
    Ok(defs)
}

fn add_def(
    function: &MirSsaFunction,
    block: MirSsaBlockId,
    value: MirSsaValueId,
    definition: ValueDefinition,
    defs: &mut [Option<ValueDefinition>],
) -> Result<(), CompileError> {
    let Some(slot) = defs.get_mut(value.raw() as usize) else {
        return Err(block_error(
            function,
            block,
            format!("value ${} is invalid", value.raw()),
        ));
    };
    if slot.replace(definition).is_some() {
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
    defs: &[Option<ValueDefinition>],
) -> Result<(), CompileError> {
    if function.values.get(value).is_none() {
        return Err(block_error(
            function,
            block,
            format!("value ${} is invalid", value.raw()),
        ));
    }
    if defs
        .get(value.raw() as usize)
        .and_then(|definition| *definition)
        .is_none()
    {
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
