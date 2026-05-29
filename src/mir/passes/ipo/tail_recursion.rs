use std::collections::HashMap;

use crate::error::CompileError;
use crate::hir::{ConstValue, HirType, ScalarType};
use crate::mir::analysis::Cfg;
use crate::mir::core::expr::{copy_local, operand_local};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::framework::{ChangeSet, PassInfo};
use crate::mir::{
    BasicBlock, BasicBlockId, LocalDecl, LocalId, LocalKind, MirBinaryOp, MirFunction, MirProgram,
    MirType, Operand, Place, Rvalue, Statement, Terminator,
};

pub struct TailRecursionElim;

impl MirPass for TailRecursionElim {
    fn info(&self) -> PassInfo {
        PassInfo::new("tail-recursion-elimination")
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        let mut changed_functions = 0usize;
        for function in &mut program.functions {
            if optimize_function(function)? {
                changed_functions += 1;
            }
        }
        ctx.stats
            .inc(self.info().name, "changed_functions", changed_functions);
        Ok(ChangeSet::cfg()
            .union(ChangeSet::locals())
            .preserved_if(changed_functions != 0))
    }
}

fn optimize_function(function: &mut MirFunction) -> Result<bool, CompileError> {
    let params = param_locals(function);
    if params.is_empty() {
        return Ok(false);
    }

    let tail_blocks = function
        .blocks
        .iter()
        .filter_map(|(block_id, block)| {
            let Terminator::Call {
                callee,
                args,
                destination,
                target,
            } = &block.terminator
            else {
                return None;
            };
            if *callee != function.symbol || args.len() != params.len() {
                return None;
            }
            if !tail_return_matches(function, *target, destination) {
                return None;
            }
            Some(block_id)
        })
        .collect::<Vec<_>>();
    let cfg = Cfg::new(function);
    let sibling_sites = if function.sig.ret == HirType::I32 {
        additive_sibling_recursion_sites(function, &cfg, params.len())
    } else {
        Vec::new()
    };
    if tail_blocks.is_empty() && sibling_sites.is_empty() {
        return Ok(false);
    }

    let old_entry = function.entry;
    let loop_params = create_loop_params(function, &params)?;
    let local_map = params
        .iter()
        .copied()
        .zip(loop_params.iter().copied())
        .map(|(param, loop_param)| (param.raw(), loop_param))
        .collect::<HashMap<_, _>>();
    rewrite_body_params(function, &local_map);
    let rewrites = tail_blocks
        .into_iter()
        .map(|block_id| {
            let args = match function.blocks.get(block_id) {
                Some(BasicBlock {
                    terminator: Terminator::Call { args, .. },
                    ..
                }) => args.clone(),
                _ => Vec::new(),
            };
            (block_id, args)
        })
        .collect::<Vec<_>>();
    let sibling_rewrites = sibling_sites
        .into_iter()
        .map(|site| {
            let args = match function.blocks.get(site.second_call_block) {
                Some(BasicBlock {
                    terminator: Terminator::Call { args, .. },
                    ..
                }) => args.clone(),
                _ => {
                    return Err(CompileError::new(
                        "internal error: missing sibling recursion call block",
                    ));
                }
            };
            Ok(SiblingRewrite {
                second_call_block: site.second_call_block,
                left_result: site.left_result,
                args,
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let accumulator = if sibling_rewrites.is_empty() {
        None
    } else {
        Some(create_accumulator(function))
    };
    insert_param_prologue(function, old_entry, &params, &loop_params, accumulator);

    for (block_id, args) in rewrites {
        rewrite_tail_call(function, block_id, old_entry, &loop_params, args)?;
    }
    if let Some(accumulator) = accumulator {
        for rewrite in sibling_rewrites {
            rewrite_sibling_call(
                function,
                rewrite.second_call_block,
                old_entry,
                &loop_params,
                accumulator,
                rewrite.left_result,
                rewrite.args,
            )?;
        }
        rewrite_returns_with_accumulator(function, accumulator);
    }
    Ok(true)
}

#[derive(Debug, Clone, Copy)]
struct SiblingSite {
    second_call_block: BasicBlockId,
    left_result: LocalId,
}

#[derive(Debug, Clone)]
struct SiblingRewrite {
    second_call_block: BasicBlockId,
    left_result: LocalId,
    args: Vec<Operand>,
}

fn param_locals(function: &MirFunction) -> Vec<LocalId> {
    function
        .locals
        .iter()
        .filter(|(_, local)| local.kind == LocalKind::Param)
        .map(|(local_id, _)| local_id)
        .collect()
}

fn tail_return_matches(
    function: &MirFunction,
    target: BasicBlockId,
    destination: &Option<Place>,
) -> bool {
    let Some(block) = function.blocks.get(target) else {
        return false;
    };
    if !block.statements.is_empty() {
        return false;
    }
    match (&block.terminator, destination) {
        (Terminator::Return(None), None) => true,
        (Terminator::Return(Some(Operand::Copy(value))), Some(destination))
        | (Terminator::Return(Some(Operand::Move(value))), Some(destination)) => {
            value.as_ref() == destination
        }
        _ => false,
    }
}

fn additive_sibling_recursion_sites(
    function: &MirFunction,
    cfg: &Cfg,
    param_count: usize,
) -> Vec<SiblingSite> {
    function
        .blocks
        .iter()
        .filter_map(|(block_id, block)| {
            let Terminator::Call {
                callee,
                args,
                destination,
                target: second_call_block,
            } = &block.terminator
            else {
                return None;
            };
            if *callee != function.symbol || args.len() != param_count {
                return None;
            }
            let left_result = destination_local(destination)?;
            if *second_call_block == block_id {
                return None;
            }
            if cfg.predecessors(*second_call_block) != [block_id] {
                return None;
            }
            let second_call = function.blocks.get(*second_call_block)?;
            if !second_call.statements.iter().all(is_local_assignment) {
                return None;
            }
            let Terminator::Call {
                callee,
                args,
                destination,
                target: add_return_block,
            } = &second_call.terminator
            else {
                return None;
            };
            if *callee != function.symbol || args.len() != param_count {
                return None;
            }
            let right_result = destination_local(destination)?;
            if *add_return_block == block_id || *add_return_block == *second_call_block {
                return None;
            }
            if cfg.predecessors(*add_return_block) != [*second_call_block] {
                return None;
            }
            add_return_matches(function, *add_return_block, left_result, right_result)?;
            Some(SiblingSite {
                second_call_block: *second_call_block,
                left_result,
            })
        })
        .collect()
}

fn is_local_assignment(statement: &Statement) -> bool {
    matches!(
        statement,
        Statement::Assign {
            place: Place::Local(_),
            ..
        }
    )
}

fn destination_local(destination: &Option<Place>) -> Option<LocalId> {
    match destination {
        Some(Place::Local(local)) => Some(*local),
        Some(Place::Global(_) | Place::Deref(_) | Place::Index { .. }) | None => None,
    }
}

fn add_return_matches(
    function: &MirFunction,
    block_id: BasicBlockId,
    left_result: LocalId,
    right_result: LocalId,
) -> Option<()> {
    let block = function.blocks.get(block_id)?;
    let [Statement::Assign { place, rvalue }] = block.statements.as_slice() else {
        return None;
    };
    let Place::Local(sum) = place else {
        return None;
    };
    let Rvalue::Binary {
        op: MirBinaryOp::Add,
        lhs,
        rhs,
        ty: ScalarType::I32,
    } = rvalue
    else {
        return None;
    };
    if !operands_are_locals(lhs, rhs, left_result, right_result) {
        return None;
    }
    if !terminator_returns_local(&block.terminator, *sum) {
        return None;
    }
    Some(())
}

fn operands_are_locals(lhs: &Operand, rhs: &Operand, first: LocalId, second: LocalId) -> bool {
    matches!(
        (operand_local(lhs), operand_local(rhs)),
        (Some(lhs), Some(rhs))
            if (lhs == first && rhs == second) || (lhs == second && rhs == first)
    )
}

fn terminator_returns_local(terminator: &Terminator, local: LocalId) -> bool {
    match terminator {
        Terminator::Return(Some(Operand::Copy(place)))
        | Terminator::Return(Some(Operand::Move(place))) => place.as_ref() == &Place::Local(local),
        _ => false,
    }
}

fn rewrite_tail_call(
    function: &mut MirFunction,
    block_id: BasicBlockId,
    loop_header: BasicBlockId,
    params: &[LocalId],
    args: Vec<Operand>,
) -> Result<(), CompileError> {
    let mut staged_args = Vec::with_capacity(args.len());
    for param in params {
        let param_decl = function
            .locals
            .get(*param)
            .ok_or_else(|| CompileError::new("internal error: missing tail recursion param"))?;
        let temp = function.locals.push(LocalDecl {
            name: None,
            ty: param_decl.ty,
            object: None,
            kind: LocalKind::Temp,
        });
        staged_args.push(temp);
    }

    let Some(block) = function.blocks.get_mut(block_id) else {
        return Err(CompileError::new(
            "internal error: missing tail recursion block",
        ));
    };
    for (temp, arg) in staged_args.iter().copied().zip(args) {
        block.statements.push(Statement::Assign {
            place: Place::Local(temp),
            rvalue: Rvalue::Use(arg),
        });
    }
    for (param, temp) in params.iter().copied().zip(staged_args) {
        block.statements.push(Statement::Assign {
            place: Place::Local(param),
            rvalue: Rvalue::Use(Operand::Copy(Box::new(Place::Local(temp)))),
        });
    }
    block.terminator = Terminator::Goto(loop_header);
    Ok(())
}

fn rewrite_sibling_call(
    function: &mut MirFunction,
    block_id: BasicBlockId,
    loop_header: BasicBlockId,
    params: &[LocalId],
    accumulator: LocalId,
    left_result: LocalId,
    args: Vec<Operand>,
) -> Result<(), CompileError> {
    let mut staged_args = Vec::with_capacity(args.len());
    for param in params {
        let param_decl = function
            .locals
            .get(*param)
            .ok_or_else(|| CompileError::new("internal error: missing sibling recursion param"))?;
        let temp = function.locals.push(LocalDecl {
            name: None,
            ty: param_decl.ty,
            object: None,
            kind: LocalKind::Temp,
        });
        staged_args.push(temp);
    }

    let Some(block) = function.blocks.get_mut(block_id) else {
        return Err(CompileError::new(
            "internal error: missing sibling recursion block",
        ));
    };
    block.statements.push(Statement::Assign {
        place: Place::Local(accumulator),
        rvalue: Rvalue::Binary {
            op: MirBinaryOp::Add,
            lhs: copy_local(accumulator),
            rhs: copy_local(left_result),
            ty: ScalarType::I32,
        },
    });
    for (temp, arg) in staged_args.iter().copied().zip(args) {
        block.statements.push(Statement::Assign {
            place: Place::Local(temp),
            rvalue: Rvalue::Use(arg),
        });
    }
    for (param, temp) in params.iter().copied().zip(staged_args) {
        block.statements.push(Statement::Assign {
            place: Place::Local(param),
            rvalue: Rvalue::Use(copy_local(temp)),
        });
    }
    block.terminator = Terminator::Goto(loop_header);
    Ok(())
}

fn create_loop_params(
    function: &mut MirFunction,
    params: &[LocalId],
) -> Result<Vec<LocalId>, CompileError> {
    params
        .iter()
        .map(|param| {
            let param_decl = function
                .locals
                .get(*param)
                .ok_or_else(|| CompileError::new("internal error: missing tail recursion param"))?;
            Ok(function.locals.push(LocalDecl {
                name: param_decl.name.as_ref().map(|name| format!("{name}.tail")),
                ty: param_decl.ty,
                object: param_decl.object.clone(),
                kind: LocalKind::Temp,
            }))
        })
        .collect()
}

fn create_accumulator(function: &mut MirFunction) -> LocalId {
    function.locals.push(LocalDecl {
        name: Some(".tail.acc".to_string()),
        ty: MirType::I32,
        object: None,
        kind: LocalKind::Temp,
    })
}

fn insert_param_prologue(
    function: &mut MirFunction,
    old_entry: BasicBlockId,
    params: &[LocalId],
    loop_params: &[LocalId],
    accumulator: Option<LocalId>,
) {
    let mut statements = params
        .iter()
        .copied()
        .zip(loop_params.iter().copied())
        .map(|(param, loop_param)| Statement::Assign {
            place: Place::Local(loop_param),
            rvalue: Rvalue::Use(copy_local(param)),
        })
        .collect::<Vec<_>>();
    if let Some(accumulator) = accumulator {
        statements.push(Statement::Assign {
            place: Place::Local(accumulator),
            rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(0))),
        });
    }
    let prologue = function.blocks.push(BasicBlock {
        statements,
        terminator: Terminator::Goto(old_entry),
    });
    function.entry = prologue;
}

fn rewrite_returns_with_accumulator(function: &mut MirFunction, accumulator: LocalId) {
    let returns = function
        .blocks
        .iter()
        .filter_map(|(block_id, block)| match &block.terminator {
            Terminator::Return(Some(value)) => Some((block_id, value.clone())),
            _ => None,
        })
        .collect::<Vec<_>>();
    for (block_id, value) in returns {
        let result = function.locals.push(LocalDecl {
            name: None,
            ty: MirType::I32,
            object: None,
            kind: LocalKind::Temp,
        });
        let Some(block) = function.blocks.get_mut(block_id) else {
            continue;
        };
        block.statements.push(Statement::Assign {
            place: Place::Local(result),
            rvalue: Rvalue::Binary {
                op: MirBinaryOp::Add,
                lhs: copy_local(accumulator),
                rhs: value,
                ty: ScalarType::I32,
            },
        });
        block.terminator = Terminator::Return(Some(copy_local(result)));
    }
}

fn rewrite_body_params(function: &mut MirFunction, local_map: &HashMap<u32, LocalId>) {
    for (_, block) in function.blocks.iter_mut() {
        for statement in &mut block.statements {
            rewrite_statement(statement, local_map);
        }
        rewrite_terminator(&mut block.terminator, local_map);
    }
}

fn rewrite_statement(statement: &mut Statement, local_map: &HashMap<u32, LocalId>) {
    match statement {
        Statement::Assign { place, rvalue } => {
            rewrite_place(place, local_map);
            rewrite_rvalue(rvalue, local_map);
        }
        Statement::Store { address, value, .. } => {
            rewrite_operand(address, local_map);
            rewrite_operand(value, local_map);
        }
        Statement::ZeroInit { place, .. } => rewrite_place(place, local_map),
    }
}

fn rewrite_terminator(terminator: &mut Terminator, local_map: &HashMap<u32, LocalId>) {
    match terminator {
        Terminator::Goto(_) | Terminator::Unreachable => {}
        Terminator::SwitchBool { discr, .. } => rewrite_operand(discr, local_map),
        Terminator::Call {
            args, destination, ..
        } => {
            for arg in args {
                rewrite_operand(arg, local_map);
            }
            if let Some(destination) = destination {
                rewrite_place(destination, local_map);
            }
        }
        Terminator::Return(Some(value)) => rewrite_operand(value, local_map),
        Terminator::Return(None) => {}
    }
}

fn rewrite_rvalue(rvalue: &mut Rvalue, local_map: &HashMap<u32, LocalId>) {
    match rvalue {
        Rvalue::Use(operand) => rewrite_operand(operand, local_map),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => {
            rewrite_operand(arg, local_map);
        }
        Rvalue::Binary { lhs, rhs, .. } => {
            rewrite_operand(lhs, local_map);
            rewrite_operand(rhs, local_map);
        }
        Rvalue::AddressOf(place) | Rvalue::Load(place) => rewrite_place(place, local_map),
    }
}

fn rewrite_operand(operand: &mut Operand, local_map: &HashMap<u32, LocalId>) {
    match operand {
        Operand::Const(_) => {}
        Operand::Copy(place) | Operand::Move(place) => rewrite_place(place, local_map),
    }
}

fn rewrite_place(place: &mut Place, local_map: &HashMap<u32, LocalId>) {
    match place {
        Place::Local(local) | Place::Deref(local) => {
            if let Some(mapped) = local_map.get(&local.raw()).copied() {
                *local = mapped;
            }
        }
        Place::Global(_) => {}
        Place::Index { base, index, .. } => {
            rewrite_place(base, local_map);
            rewrite_operand(index, local_map);
        }
    }
}
