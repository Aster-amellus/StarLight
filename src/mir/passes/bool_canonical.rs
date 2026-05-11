use crate::error::CompileError;
use crate::hir::{ConstValue, ScalarType};
use crate::mir::passes::MirPass;
use crate::mir::{
    BasicBlock, BasicBlockId, LocalId, LocalKind, MirBinaryOp, MirFunction, MirProgram, MirType,
    Operand, Place, Rvalue, Statement, Terminator,
};

pub struct BoolCfgCanonicalize;

impl MirPass for BoolCfgCanonicalize {
    fn name(&self) -> &'static str {
        "bool-cfg-canonicalize"
    }

    fn run(&mut self, program: &mut MirProgram) -> Result<(), CompileError> {
        for function in &mut program.functions {
            canonicalize_function(function)?;
        }
        Ok(())
    }
}

fn canonicalize_function(function: &mut MirFunction) -> Result<(), CompileError> {
    let pred_count = predecessor_counts(function)?;
    let def_counts = temp_def_counts(function)?;
    let block_ids = function.blocks.ids().collect::<Vec<_>>();
    for block_id in block_ids {
        let Some(rewrite) =
            match_short_circuit_value(function, block_id, &pred_count, &def_counts)?
        else {
            continue;
        };
        let Some(block) = function.blocks.get_mut(block_id) else {
            return Err(CompileError::new("internal error: missing MIR block"));
        };
        block.statements.extend(rewrite.rhs_statements);
        block.statements.push(Statement::Assign {
            place: Place::Local(rewrite.lhs_norm),
            rvalue: Rvalue::Binary {
                op: MirBinaryOp::Ne,
                lhs: rewrite.lhs_discr,
                rhs: Operand::Const(ConstValue::I32(0)),
                ty: ScalarType::I32,
            },
        });
        block.statements.push(Statement::Assign {
            place: Place::Local(rewrite.rhs_norm),
            rvalue: Rvalue::Binary {
                op: MirBinaryOp::Ne,
                lhs: rewrite.rhs_discr,
                rhs: Operand::Const(ConstValue::I32(0)),
                ty: ScalarType::I32,
            },
        });
        block.statements.push(Statement::Assign {
            place: Place::Local(rewrite.dst),
            rvalue: Rvalue::Binary {
                op: rewrite.op,
                lhs: copy_local(rewrite.lhs_norm),
                rhs: copy_local(rewrite.rhs_norm),
                ty: ScalarType::I32,
            },
        });
        block.terminator = Terminator::Goto(rewrite.join);
    }
    Ok(())
}

#[derive(Debug, Clone)]
struct Rewrite {
    op: MirBinaryOp,
    dst: LocalId,
    lhs_discr: Operand,
    rhs_discr: Operand,
    rhs_statements: Vec<Statement>,
    lhs_norm: LocalId,
    rhs_norm: LocalId,
    join: BasicBlockId,
}

fn match_short_circuit_value(
    function: &mut MirFunction,
    block_id: BasicBlockId,
    pred_count: &[usize],
    def_counts: &[usize],
) -> Result<Option<Rewrite>, CompileError> {
    let Some((lhs_discr, false_target, true_target)) = switch_bool(function, block_id)? else {
        return Ok(None);
    };

    if let Some(rewrite) = match_or_shape(
        function,
        lhs_discr.clone(),
        false_target,
        true_target,
        pred_count,
        def_counts,
    )? {
        return Ok(Some(rewrite));
    }

    match_and_shape(
        function,
        lhs_discr,
        false_target,
        true_target,
        pred_count,
        def_counts,
    )
}

fn match_or_shape(
    function: &mut MirFunction,
    lhs_discr: Operand,
    rhs_block: BasicBlockId,
    true_block: BasicBlockId,
    pred_count: &[usize],
    def_counts: &[usize],
) -> Result<Option<Rewrite>, CompileError> {
    if !has_pred_count(function, rhs_block, pred_count, 1)?
        || !has_pred_count(function, true_block, pred_count, 2)?
    {
        return Ok(None);
    }
    let Some((rhs_discr, false_block, rhs_true_block)) = switch_bool(function, rhs_block)? else {
        return Ok(None);
    };
    if rhs_true_block != true_block || !has_pred_count(function, false_block, pred_count, 1)? {
        return Ok(None);
    }
    let Some(true_arm) = bool_assign_arm(function, true_block, 1)? else {
        return Ok(None);
    };
    let Some(false_arm) = bool_assign_arm(function, false_block, 0)? else {
        return Ok(None);
    };
    build_rewrite(
        function,
        BuildRewriteInput {
            op: MirBinaryOp::BitOr,
            lhs_discr,
            rhs_discr,
            rhs_block,
            true_arm,
            false_arm,
            def_counts,
        },
    )
}

fn match_and_shape(
    function: &mut MirFunction,
    lhs_discr: Operand,
    false_block: BasicBlockId,
    rhs_block: BasicBlockId,
    pred_count: &[usize],
    def_counts: &[usize],
) -> Result<Option<Rewrite>, CompileError> {
    if !has_pred_count(function, rhs_block, pred_count, 1)?
        || !has_pred_count(function, false_block, pred_count, 2)?
    {
        return Ok(None);
    }
    let Some((rhs_discr, rhs_false_block, true_block)) = switch_bool(function, rhs_block)? else {
        return Ok(None);
    };
    if rhs_false_block != false_block || !has_pred_count(function, true_block, pred_count, 1)? {
        return Ok(None);
    }
    let Some(false_arm) = bool_assign_arm(function, false_block, 0)? else {
        return Ok(None);
    };
    let Some(true_arm) = bool_assign_arm(function, true_block, 1)? else {
        return Ok(None);
    };
    build_rewrite(
        function,
        BuildRewriteInput {
            op: MirBinaryOp::BitAnd,
            lhs_discr,
            rhs_discr,
            rhs_block,
            true_arm,
            false_arm,
            def_counts,
        },
    )
}

struct BuildRewriteInput<'a> {
    op: MirBinaryOp,
    lhs_discr: Operand,
    rhs_discr: Operand,
    rhs_block: BasicBlockId,
    true_arm: BoolAssignArm,
    false_arm: BoolAssignArm,
    def_counts: &'a [usize],
}

fn build_rewrite(
    function: &mut MirFunction,
    input: BuildRewriteInput<'_>,
) -> Result<Option<Rewrite>, CompileError> {
    let BuildRewriteInput {
        op,
        lhs_discr,
        rhs_discr,
        rhs_block,
        true_arm,
        false_arm,
        def_counts,
    } = input;
    if true_arm.local != false_arm.local || true_arm.target != false_arm.target {
        return Ok(None);
    }
    let rhs_statements = block(function, rhs_block)?.statements.clone();
    if !rhs_statements
        .iter()
        .all(|statement| statement_is_safe_rhs_temp(function, statement, def_counts))
    {
        return Ok(None);
    }
    let lhs_norm = function.locals.push(temp_i32("bool.lhs"));
    let rhs_norm = function.locals.push(temp_i32("bool.rhs"));
    Ok(Some(Rewrite {
        op,
        dst: true_arm.local,
        lhs_discr,
        rhs_discr,
        rhs_statements,
        lhs_norm,
        rhs_norm,
        join: true_arm.target,
    }))
}

#[derive(Debug, Clone, Copy)]
struct BoolAssignArm {
    local: LocalId,
    target: BasicBlockId,
}

fn bool_assign_arm(
    function: &MirFunction,
    block_id: BasicBlockId,
    expected: i32,
) -> Result<Option<BoolAssignArm>, CompileError> {
    let block = block(function, block_id)?;
    if block.statements.len() != 1 {
        return Ok(None);
    }
    let Statement::Assign {
        place: Place::Local(local),
        rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(value))),
    } = &block.statements[0]
    else {
        return Ok(None);
    };
    let Terminator::Goto(target) = block.terminator else {
        return Ok(None);
    };
    if *value == expected {
        Ok(Some(BoolAssignArm {
            local: *local,
            target,
        }))
    } else {
        Ok(None)
    }
}

fn switch_bool(
    function: &MirFunction,
    block_id: BasicBlockId,
) -> Result<Option<(Operand, BasicBlockId, BasicBlockId)>, CompileError> {
    let block = block(function, block_id)?;
    Ok(match &block.terminator {
        Terminator::SwitchBool {
            discr,
            false_target,
            true_target,
        } => Some((discr.clone(), *false_target, *true_target)),
        Terminator::Goto(_)
        | Terminator::Call { .. }
        | Terminator::Return(_)
        | Terminator::Unreachable => None,
    })
}

fn statement_is_safe_rhs_temp(
    function: &MirFunction,
    statement: &Statement,
    def_counts: &[usize],
) -> bool {
    let Statement::Assign {
        place: Place::Local(local),
        rvalue,
    } = statement
    else {
        return false;
    };
    function
        .locals
        .get(*local)
        .is_some_and(|decl| decl.kind == LocalKind::Temp && decl.object.is_none())
        && def_counts
            .get(local.raw() as usize)
            .is_some_and(|count| *count == 1)
        && rvalue_is_safe_scalar(rvalue)
}

fn rvalue_is_safe_scalar(rvalue: &Rvalue) -> bool {
    match rvalue {
        Rvalue::Use(operand) => operand_is_safe_scalar(operand),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => operand_is_safe_scalar(arg),
        Rvalue::Binary { lhs, rhs, .. } => {
            operand_is_safe_scalar(lhs) && operand_is_safe_scalar(rhs)
        }
        Rvalue::AddressOf(_) | Rvalue::Load(_) => false,
    }
}

fn operand_is_safe_scalar(operand: &Operand) -> bool {
    match operand {
        Operand::Const(_) => true,
        Operand::Copy(place) => place_is_safe_scalar(place),
        Operand::Move(_) => false,
    }
}

fn place_is_safe_scalar(place: &Place) -> bool {
    matches!(place, Place::Local(_) | Place::Global(_))
}

fn temp_i32(name: &str) -> crate::mir::LocalDecl {
    crate::mir::LocalDecl {
        name: Some(name.to_string()),
        ty: MirType::I32,
        object: None,
        kind: LocalKind::Temp,
    }
}

fn temp_def_counts(function: &MirFunction) -> Result<Vec<usize>, CompileError> {
    let mut counts = vec![0; function.locals.len()];
    for (_, block) in function.blocks.iter() {
        for statement in &block.statements {
            if let Statement::Assign {
                place: Place::Local(local),
                ..
            } = statement
            {
                let Some(count) = counts.get_mut(local.raw() as usize) else {
                    return Err(CompileError::new("internal error: MIR local out of range"));
                };
                *count += 1;
            }
        }
    }
    Ok(counts)
}

fn predecessor_counts(function: &MirFunction) -> Result<Vec<usize>, CompileError> {
    let mut counts = vec![0; function.blocks.len()];
    for (_, block) in function.blocks.iter() {
        for successor in successors(block) {
            counts[block_index(function, successor)?] += 1;
        }
    }
    Ok(counts)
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

fn has_pred_count(
    function: &MirFunction,
    block_id: BasicBlockId,
    pred_count: &[usize],
    expected: usize,
) -> Result<bool, CompileError> {
    Ok(block_id != function.entry && pred_count[block_index(function, block_id)?] == expected)
}

fn block(function: &MirFunction, block_id: BasicBlockId) -> Result<&BasicBlock, CompileError> {
    function
        .blocks
        .get(block_id)
        .ok_or_else(|| CompileError::new("internal error: missing MIR block"))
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

fn copy_local(local: LocalId) -> Operand {
    Operand::Copy(Box::new(Place::Local(local)))
}
