use std::collections::{HashMap, HashSet};

use crate::collection::Arena;
use crate::error::CompileError;
use crate::mir::analysis::SsaLitePlan;
use crate::mir::{
    BasicBlockId, LocalDecl, LocalId, MirFunction, MirProgram, MirType, Operand, Place, Rvalue,
    Statement, Terminator,
};

use super::tree::{
    FrameObject, FrameObjectId, LirBlock, LirBlockId, LirFunction, LirGlobal, LirOperand, LirPlace,
    LirProgram, LirRvalue, LirStatement, LirTerminator, RematKind, VRegDecl, VRegId,
};

#[derive(Debug, Clone, Copy)]
enum LocalBinding {
    VReg(VRegId),
    Frame(FrameObjectId),
}

pub fn lower_mir_to_lir(program: &MirProgram) -> Result<LirProgram, CompileError> {
    Ok(LirProgram {
        symbols: program.symbols.clone(),
        globals: program
            .globals
            .iter()
            .map(|global| LirGlobal {
                symbol: global.symbol,
                ty: global.ty,
                object: global.object.clone(),
                init: global.init.clone(),
            })
            .collect(),
        functions: program
            .functions
            .iter()
            .map(lower_function)
            .collect::<Result<Vec<_>, _>>()?,
    })
}

fn lower_function(function: &MirFunction) -> Result<LirFunction, CompileError> {
    let ssa_plan = SsaLitePlan::new(function);
    let remat_info = detect_remat_info(function, &ssa_plan);
    let mut vregs = Arena::new();
    let mut frame_objects = Arena::new();
    let mut bindings = HashMap::<u32, LocalBinding>::new();

    for (local_id, local) in function.locals.iter() {
        let binding = if ssa_plan.is_promotable(local_id) {
            LocalBinding::VReg(vregs.push(VRegDecl {
                name: local.name.clone(),
                ty: local.ty,
                kind: local.kind,
                source: Some(local_id),
                remat: remat_info.get(&local_id.raw()).copied(),
            }))
        } else {
            LocalBinding::Frame(frame_objects.push(FrameObject {
                name: local.name.clone(),
                ty: local.ty,
                object: local.object.clone(),
                kind: local.kind,
                source: Some(local_id),
                bytes: local_size(local),
                align: 8,
            }))
        };
        bindings.insert(local_id.raw(), binding);
    }

    let mut block_map = HashMap::<u32, LirBlockId>::new();
    let mut blocks = Arena::new();
    for (block_id, _) in function.blocks.iter() {
        let lir_id = blocks.next_id();
        block_map.insert(block_id.raw(), lir_id);
        blocks.push(LirBlock {
            source: block_id,
            statements: Vec::new(),
            terminator: LirTerminator::Unreachable,
        });
    }

    for (block_id, block) in function.blocks.iter() {
        let lir_id = map_block(block_id, &block_map)?;
        let Some(lir_block) = blocks.get_mut(lir_id) else {
            return Err(CompileError::new("internal error: missing LIR block"));
        };
        lir_block.statements = block
            .statements
            .iter()
            .map(|statement| lower_statement(statement, &bindings))
            .collect::<Result<Vec<_>, _>>()?;
        lir_block.terminator = lower_terminator(&block.terminator, &bindings, &block_map)?;
    }

    Ok(LirFunction {
        symbol: function.symbol,
        sig: function.sig.clone(),
        vregs,
        frame_objects,
        blocks,
        entry: map_block(function.entry, &block_map)?,
    })
}

fn lower_statement(
    statement: &Statement,
    bindings: &HashMap<u32, LocalBinding>,
) -> Result<LirStatement, CompileError> {
    match statement {
        Statement::Assign { place, rvalue } => Ok(LirStatement::Assign {
            place: lower_place(place, bindings)?,
            rvalue: lower_rvalue(rvalue, bindings)?,
        }),
        Statement::Store { address, value, ty } => Ok(LirStatement::Store {
            address: lower_operand(address, bindings)?,
            value: lower_operand(value, bindings)?,
            ty: *ty,
        }),
        Statement::ZeroInit {
            place,
            elements,
            element,
        } => Ok(LirStatement::ZeroInit {
            place: lower_place(place, bindings)?,
            elements: *elements,
            element: *element,
        }),
    }
}

fn lower_rvalue(
    rvalue: &Rvalue,
    bindings: &HashMap<u32, LocalBinding>,
) -> Result<LirRvalue, CompileError> {
    match rvalue {
        Rvalue::Use(operand) => Ok(LirRvalue::Use(lower_operand(operand, bindings)?)),
        Rvalue::Unary { op, arg, ty } => Ok(LirRvalue::Unary {
            op: *op,
            arg: lower_operand(arg, bindings)?,
            ty: *ty,
        }),
        Rvalue::Binary { op, lhs, rhs, ty } => Ok(LirRvalue::Binary {
            op: *op,
            lhs: lower_operand(lhs, bindings)?,
            rhs: lower_operand(rhs, bindings)?,
            ty: *ty,
        }),
        Rvalue::Cast { arg, from, to } => Ok(LirRvalue::Cast {
            arg: lower_operand(arg, bindings)?,
            from: *from,
            to: *to,
        }),
        Rvalue::AddressOf(place) => Ok(LirRvalue::AddressOf(lower_place(place, bindings)?)),
        Rvalue::Load(place) => Ok(LirRvalue::Load(lower_place(place, bindings)?)),
    }
}

fn lower_terminator(
    terminator: &Terminator,
    bindings: &HashMap<u32, LocalBinding>,
    block_map: &HashMap<u32, LirBlockId>,
) -> Result<LirTerminator, CompileError> {
    match terminator {
        Terminator::Goto(target) => Ok(LirTerminator::Goto(map_block(*target, block_map)?)),
        Terminator::SwitchBool {
            discr,
            false_target,
            true_target,
        } => Ok(LirTerminator::SwitchBool {
            discr: lower_operand(discr, bindings)?,
            false_target: map_block(*false_target, block_map)?,
            true_target: map_block(*true_target, block_map)?,
        }),
        Terminator::Call {
            callee,
            args,
            destination,
            target,
        } => Ok(LirTerminator::Call {
            callee: *callee,
            args: args
                .iter()
                .map(|arg| lower_operand(arg, bindings))
                .collect::<Result<Vec<_>, _>>()?,
            destination: destination
                .as_ref()
                .map(|place| lower_place(place, bindings))
                .transpose()?,
            target: map_block(*target, block_map)?,
        }),
        Terminator::Return(Some(value)) => {
            Ok(LirTerminator::Return(Some(lower_operand(value, bindings)?)))
        }
        Terminator::Return(None) => Ok(LirTerminator::Return(None)),
        Terminator::Unreachable => Ok(LirTerminator::Unreachable),
    }
}

fn lower_operand(
    operand: &Operand,
    bindings: &HashMap<u32, LocalBinding>,
) -> Result<LirOperand, CompileError> {
    match operand {
        Operand::Const(value) => Ok(LirOperand::Const(*value)),
        Operand::Copy(place) => Ok(LirOperand::Copy(Box::new(lower_place(place, bindings)?))),
        Operand::Move(place) => Ok(LirOperand::Move(Box::new(lower_place(place, bindings)?))),
    }
}

fn lower_place(
    place: &Place,
    bindings: &HashMap<u32, LocalBinding>,
) -> Result<LirPlace, CompileError> {
    match place {
        Place::Local(local) => match local_binding(*local, bindings)? {
            LocalBinding::VReg(vreg) => Ok(LirPlace::VReg(vreg)),
            LocalBinding::Frame(frame) => Ok(LirPlace::FrameObject(frame)),
        },
        Place::Global(symbol) => Ok(LirPlace::Global(*symbol)),
        Place::Deref(local) => Ok(LirPlace::Deref(Box::new(local_operand(*local, bindings)?))),
        Place::Index {
            base,
            index,
            stride,
            element,
        } => Ok(LirPlace::Index {
            base: Box::new(lower_place(base, bindings)?),
            index: lower_operand(index, bindings)?,
            stride: *stride,
            element: *element,
        }),
    }
}

fn local_operand(
    local: LocalId,
    bindings: &HashMap<u32, LocalBinding>,
) -> Result<LirOperand, CompileError> {
    let place = match local_binding(local, bindings)? {
        LocalBinding::VReg(vreg) => LirPlace::VReg(vreg),
        LocalBinding::Frame(frame) => LirPlace::FrameObject(frame),
    };
    Ok(LirOperand::Copy(Box::new(place)))
}

fn local_binding(
    local: LocalId,
    bindings: &HashMap<u32, LocalBinding>,
) -> Result<LocalBinding, CompileError> {
    bindings
        .get(&local.raw())
        .copied()
        .ok_or_else(|| CompileError::new("internal error: missing LIR local binding"))
}

fn map_block(
    block: BasicBlockId,
    block_map: &HashMap<u32, LirBlockId>,
) -> Result<LirBlockId, CompileError> {
    block_map
        .get(&block.raw())
        .copied()
        .ok_or_else(|| CompileError::new("internal error: missing LIR block mapping"))
}

fn local_size(local: &LocalDecl) -> i64 {
    if matches!(local.ty, MirType::Pointer { .. }) {
        return 8;
    }
    if let Some(object) = &local.object {
        return (object.element_count() as i64 * 4).max(4);
    }
    match local.ty {
        MirType::Void => 0,
        MirType::I32 | MirType::F32 => 4,
        MirType::Pointer { .. } => 8,
    }
}

fn detect_remat_info(function: &MirFunction, ssa_plan: &SsaLitePlan) -> HashMap<u32, RematKind> {
    let mut remat = HashMap::new();
    let mut defined = HashSet::new();

    for (_, block) in function.blocks.iter() {
        for statement in &block.statements {
            if let Statement::Assign {
                place: Place::Local(local),
                rvalue,
            } = statement
            {
                if !ssa_plan.is_promotable(*local) {
                    continue;
                }
                if !defined.insert(local.raw()) {
                    remat.remove(&local.raw());
                    continue;
                }
                match rvalue {
                    Rvalue::Use(Operand::Const(value)) => {
                        remat.insert(local.raw(), RematKind::Const(*value));
                    }
                    Rvalue::AddressOf(Place::Global(symbol)) => {
                        remat.insert(local.raw(), RematKind::GlobalAddr(*symbol));
                    }
                    _ => {
                        remat.insert(local.raw(), RematKind::Zero);
                        remat.remove(&local.raw());
                    }
                }
            }
        }
    }

    remat
}

pub fn function_is_leaf(function: &MirFunction) -> bool {
    for (_, block) in function.blocks.iter() {
        if matches!(block.terminator, Terminator::Call { .. }) {
            return false;
        }
    }
    true
}

pub fn function_has_calls(function: &LirFunction) -> bool {
    for (_, block) in function.blocks.iter() {
        if matches!(block.terminator, LirTerminator::Call { .. }) {
            return true;
        }
    }
    false
}
