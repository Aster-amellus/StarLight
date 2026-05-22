use crate::error::CompileError;
use crate::hir::types::ScalarType;
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::{
    BasicBlock, BasicBlockId, LocalDecl, LocalId, LocalKind, MirFunction, MirGlobal, MirProgram,
    MirType, Operand, Place, Rvalue, Statement, Terminator,
};

pub struct SwapCompareReuse;

#[derive(Debug, Clone)]
struct SwapPlan {
    block: BasicBlockId,
    cond_index: usize,
    target: BasicBlockId,
    load_index: usize,
    lhs_store_index: usize,
    rhs_store_index: usize,
    temp: LocalId,
    lhs_place: Place,
    rhs_place: Place,
    ty: ScalarType,
}

impl MirPass for SwapCompareReuse {
    fn name(&self) -> &'static str {
        "swap-compare-reuse"
    }

    fn run(&mut self, program: &mut MirProgram) -> Result<(), CompileError> {
        optimize_program(program).map(|_| ())
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        let rewrites = optimize_program(program)?;
        if rewrites > 0 {
            ctx.stats.inc(self.name(), "rewritten_swaps", rewrites);
        }
        Ok(PreservedAnalyses::None)
    }
}

fn optimize_program(program: &mut MirProgram) -> Result<usize, CompileError> {
    let globals = program.globals.clone();
    let mut rewrites = 0;
    for function in &mut program.functions {
        rewrites += optimize_function(function, &globals)?;
    }
    Ok(rewrites)
}

fn optimize_function(
    function: &mut MirFunction,
    globals: &[MirGlobal],
) -> Result<usize, CompileError> {
    let pred_count = predecessor_counts(function)?;
    let block_ids = function.blocks.ids().collect::<Vec<_>>();
    let mut rewrites = 0;

    for block in block_ids {
        let Some(plan) = find_plan(function, globals, &pred_count, block)? else {
            continue;
        };
        apply_plan(function, plan)?;
        rewrites += 1;
    }

    Ok(rewrites)
}

fn find_plan(
    function: &MirFunction,
    globals: &[MirGlobal],
    pred_count: &[usize],
    block_id: BasicBlockId,
) -> Result<Option<SwapPlan>, CompileError> {
    let Some(block) = function.blocks.get(block_id) else {
        return Err(CompileError::new("internal error: missing MIR block"));
    };
    let Terminator::SwitchBool {
        discr,
        false_target,
        true_target,
    } = &block.terminator
    else {
        return Ok(None);
    };
    let Some(cond) = local_operand(discr) else {
        return Ok(None);
    };
    let Some((cond_index, lhs_place, rhs_place, ty)) =
        branch_compare_loads(function, globals, block, cond)
    else {
        return Ok(None);
    };

    for target in [*true_target, *false_target] {
        if target.raw() <= block_id.raw() {
            continue;
        }
        if pred_count.get(target.raw() as usize) != Some(&1) {
            continue;
        }
        if let Some(swap) = swap_target(function, target, &lhs_place, &rhs_place) {
            return Ok(Some(SwapPlan {
                block: block_id,
                cond_index,
                target,
                load_index: swap.load_index,
                lhs_store_index: swap.lhs_store_index,
                rhs_store_index: swap.rhs_store_index,
                temp: swap.temp,
                lhs_place,
                rhs_place,
                ty,
            }));
        }
    }

    Ok(None)
}

fn branch_compare_loads(
    function: &MirFunction,
    globals: &[MirGlobal],
    block: &BasicBlock,
    cond: LocalId,
) -> Option<(usize, Place, Place, ScalarType)> {
    let cond_index = block
        .statements
        .iter()
        .rposition(|statement| defines_local_compare(statement, cond))?;
    let Statement::Assign {
        place: Place::Local(dst),
        rvalue: Rvalue::Binary { op, lhs, rhs, ty },
    } = &block.statements[cond_index]
    else {
        return None;
    };
    if *dst != cond || !is_compare_op(*op) {
        return None;
    }

    let lhs_place = loaded_memory_place(lhs)?;
    let rhs_place = loaded_memory_place(rhs)?;
    if lhs_place == rhs_place {
        return None;
    }
    if place_scalar_type(function, globals, &lhs_place) != Some(*ty)
        || place_scalar_type(function, globals, &rhs_place) != Some(*ty)
    {
        return None;
    }
    if !suffix_is_scalar_only(block, cond_index + 1, &[&lhs_place, &rhs_place]) {
        return None;
    }

    Some((cond_index, lhs_place, rhs_place, *ty))
}

#[derive(Debug, Clone, Copy)]
struct SwapTarget {
    load_index: usize,
    lhs_store_index: usize,
    rhs_store_index: usize,
    temp: LocalId,
}

fn swap_target(
    function: &MirFunction,
    target: BasicBlockId,
    lhs_place: &Place,
    rhs_place: &Place,
) -> Option<SwapTarget> {
    let block = function.blocks.get(target)?;

    let (load_index, temp) = first_swap_load(block, lhs_place)?;
    let lhs_store_index = find_store(block, load_index + 1, lhs_place, rhs_place)?;
    let rhs_store_index = find_store_from_temp(block, lhs_store_index + 1, rhs_place, temp)?;

    Some(SwapTarget {
        load_index,
        lhs_store_index,
        rhs_store_index,
        temp,
    })
}

fn first_swap_load(block: &BasicBlock, lhs_place: &Place) -> Option<(usize, LocalId)> {
    let Statement::Assign {
        place: Place::Local(temp),
        rvalue: Rvalue::Use(value),
    } = block.statements.first()?
    else {
        return None;
    };
    if operand_loads_place(value, lhs_place) {
        Some((0, *temp))
    } else {
        None
    }
}

fn find_store(block: &BasicBlock, start: usize, dst: &Place, value: &Place) -> Option<usize> {
    for (index, statement) in block.statements.iter().enumerate().skip(start) {
        match statement {
            Statement::Assign {
                place,
                rvalue: Rvalue::Use(operand),
            } if place == dst && operand_loads_place(operand, value) => return Some(index),
            statement if statement_is_scalar_only(statement, &[]) => {}
            _ => return None,
        }
    }
    None
}

fn find_store_from_temp(
    block: &BasicBlock,
    start: usize,
    dst: &Place,
    temp: LocalId,
) -> Option<usize> {
    for (index, statement) in block.statements.iter().enumerate().skip(start) {
        match statement {
            Statement::Assign {
                place,
                rvalue: Rvalue::Use(operand),
            } if place == dst && local_operand(operand) == Some(temp) => return Some(index),
            statement if statement_is_scalar_only(statement, &[]) => {}
            _ => return None,
        }
    }
    None
}

fn apply_plan(function: &mut MirFunction, plan: SwapPlan) -> Result<(), CompileError> {
    let lhs_temp = push_temp(function, ".swap.lhs", plan.ty);
    let rhs_temp = push_temp(function, ".swap.rhs", plan.ty);

    let Some(block) = function.blocks.get_mut(plan.block) else {
        return Err(CompileError::new(
            "internal error: invalid swap compare block",
        ));
    };
    block.statements.insert(
        plan.cond_index,
        load_to_temp(lhs_temp, plan.lhs_place.clone()),
    );
    block.statements.insert(
        plan.cond_index + 1,
        load_to_temp(rhs_temp, plan.rhs_place.clone()),
    );
    let Some(Statement::Assign {
        rvalue: Rvalue::Binary { lhs, rhs, .. },
        ..
    }) = block.statements.get_mut(plan.cond_index + 2)
    else {
        return Err(CompileError::new(
            "internal error: invalid swap compare condition",
        ));
    };
    *lhs = copy_local(lhs_temp);
    *rhs = copy_local(rhs_temp);

    let Some(target) = function.blocks.get_mut(plan.target) else {
        return Err(CompileError::new("internal error: invalid swap target"));
    };
    target.statements[plan.load_index] = Statement::Assign {
        place: Place::Local(plan.temp),
        rvalue: Rvalue::Use(copy_local(lhs_temp)),
    };
    target.statements[plan.lhs_store_index] = Statement::Assign {
        place: plan.lhs_place,
        rvalue: Rvalue::Use(copy_local(rhs_temp)),
    };
    target.statements[plan.rhs_store_index] = Statement::Assign {
        place: plan.rhs_place,
        rvalue: Rvalue::Use(copy_local(lhs_temp)),
    };

    Ok(())
}

fn push_temp(function: &mut MirFunction, name: &str, ty: ScalarType) -> LocalId {
    function.locals.push(LocalDecl {
        name: Some(name.to_string()),
        ty: match ty {
            ScalarType::I32 => MirType::I32,
            ScalarType::F32 => MirType::F32,
        },
        object: None,
        kind: LocalKind::Temp,
    })
}

fn load_to_temp(local: LocalId, place: Place) -> Statement {
    Statement::Assign {
        place: Place::Local(local),
        rvalue: Rvalue::Use(Operand::Copy(Box::new(place))),
    }
}

fn is_compare_op(op: crate::mir::MirBinaryOp) -> bool {
    matches!(
        op,
        crate::mir::MirBinaryOp::Eq
            | crate::mir::MirBinaryOp::Ne
            | crate::mir::MirBinaryOp::Lt
            | crate::mir::MirBinaryOp::Le
            | crate::mir::MirBinaryOp::Gt
            | crate::mir::MirBinaryOp::Ge
    )
}

fn defines_local_compare(statement: &Statement, local: LocalId) -> bool {
    matches!(
        statement,
        Statement::Assign {
            place: Place::Local(dst),
            rvalue: Rvalue::Binary { op, .. },
        } if *dst == local && is_compare_op(*op)
    )
}

fn suffix_is_scalar_only(block: &BasicBlock, start: usize, protected_places: &[&Place]) -> bool {
    block
        .statements
        .iter()
        .skip(start)
        .all(|statement| statement_is_scalar_only(statement, protected_places))
}

fn statement_is_scalar_only(statement: &Statement, protected_places: &[&Place]) -> bool {
    let Statement::Assign {
        place: Place::Local(local),
        rvalue,
    } = statement
    else {
        return false;
    };
    if protected_places
        .iter()
        .any(|place| place_uses_local(place, *local))
    {
        return false;
    }
    rvalue_is_scalar_only(rvalue)
}

fn rvalue_is_scalar_only(rvalue: &Rvalue) -> bool {
    match rvalue {
        Rvalue::Use(operand) => operand_is_scalar_only(operand),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => operand_is_scalar_only(arg),
        Rvalue::Binary { lhs, rhs, .. } => {
            operand_is_scalar_only(lhs) && operand_is_scalar_only(rhs)
        }
        Rvalue::AddressOf(_) | Rvalue::Load(_) => false,
    }
}

fn operand_is_scalar_only(operand: &Operand) -> bool {
    matches!(operand, Operand::Const(_))
        || matches!(operand, Operand::Copy(place) | Operand::Move(place) if matches!(place.as_ref(), Place::Local(_)))
}

fn loaded_memory_place(operand: &Operand) -> Option<Place> {
    let Operand::Copy(place) = operand else {
        return None;
    };
    match place.as_ref() {
        Place::Local(_) => None,
        Place::Global(_) | Place::Deref(_) | Place::Index { .. } => Some((**place).clone()),
    }
}

fn operand_loads_place(operand: &Operand, expected: &Place) -> bool {
    matches!(operand, Operand::Copy(place) if place.as_ref() == expected)
}

fn local_operand(operand: &Operand) -> Option<LocalId> {
    match operand {
        Operand::Copy(place) | Operand::Move(place) => match place.as_ref() {
            Place::Local(local) => Some(*local),
            Place::Global(_) | Place::Deref(_) | Place::Index { .. } => None,
        },
        Operand::Const(_) => None,
    }
}

fn place_uses_local(place: &Place, local: LocalId) -> bool {
    match place {
        Place::Local(used) | Place::Deref(used) => *used == local,
        Place::Global(_) => false,
        Place::Index { base, index, .. } => {
            place_uses_local(base, local) || operand_uses_local(index, local)
        }
    }
}

fn operand_uses_local(operand: &Operand, local: LocalId) -> bool {
    match operand {
        Operand::Copy(place) | Operand::Move(place) => place_uses_local(place, local),
        Operand::Const(_) => false,
    }
}

fn place_scalar_type(
    function: &MirFunction,
    globals: &[MirGlobal],
    place: &Place,
) -> Option<ScalarType> {
    match place {
        Place::Local(local) => function.locals.get(*local)?.ty.scalar(),
        Place::Global(symbol) => globals
            .iter()
            .find(|global| global.symbol == *symbol)?
            .ty
            .scalar(),
        Place::Deref(local) => match function.locals.get(*local)?.ty {
            MirType::Pointer { pointee } => Some(pointee),
            MirType::Void | MirType::I32 | MirType::F32 => None,
        },
        Place::Index { element, .. } => Some(*element),
    }
}

fn copy_local(local: LocalId) -> Operand {
    Operand::Copy(Box::new(Place::Local(local)))
}

fn predecessor_counts(function: &MirFunction) -> Result<Vec<usize>, CompileError> {
    let mut pred_count = vec![0; function.blocks.len()];
    for (_, block) in function.blocks.iter() {
        for target in successors(block) {
            pred_count[block_index(function, target)?] += 1;
        }
    }
    Ok(pred_count)
}

fn successors(block: &BasicBlock) -> Vec<BasicBlockId> {
    match &block.terminator {
        Terminator::Goto(target) | Terminator::Call { target, .. } => vec![*target],
        Terminator::SwitchBool {
            false_target,
            true_target,
            ..
        } => vec![*false_target, *true_target],
        Terminator::Return(_) | Terminator::Unreachable => Vec::new(),
    }
}

fn block_index(function: &MirFunction, block_id: BasicBlockId) -> Result<usize, CompileError> {
    let index = block_id.raw() as usize;
    if index < function.blocks.len() {
        Ok(index)
    } else {
        Err(CompileError::new(format!(
            "internal error: MIR block bb{} is out of range",
            block_id.raw()
        )))
    }
}
