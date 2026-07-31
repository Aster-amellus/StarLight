use crate::error::CompileError;
use crate::mir::core::expr::copy_local;
use crate::mir::core::remap::{remap_statement, remap_terminator};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::framework::{ChangeSet, PassInfo};
use crate::mir::{
    BasicBlock, BasicBlockId, LocalDecl, LocalId, LocalKind, MirFunction, MirProgram, Operand,
    Place, Rvalue, Statement, Terminator,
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
    if tail_blocks.is_empty() {
        return Ok(false);
    }

    let old_entry = function.entry;
    let loop_params = create_loop_params(function, &params)?;
    let local_map = params
        .iter()
        .copied()
        .zip(loop_params.iter().copied())
        .collect::<Vec<_>>();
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
    insert_param_prologue(function, old_entry, &params, &loop_params);

    for (block_id, args) in rewrites {
        rewrite_tail_call(function, block_id, old_entry, &loop_params, args)?;
    }
    Ok(true)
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
        let temp = function.push_temp(param_decl.ty);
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

fn insert_param_prologue(
    function: &mut MirFunction,
    old_entry: BasicBlockId,
    params: &[LocalId],
    loop_params: &[LocalId],
) {
    let statements = params
        .iter()
        .copied()
        .zip(loop_params.iter().copied())
        .map(|(param, loop_param)| Statement::Assign {
            place: Place::Local(loop_param),
            rvalue: Rvalue::Use(copy_local(param)),
        })
        .collect::<Vec<_>>();
    let prologue = function.blocks.push(BasicBlock {
        statements,
        terminator: Terminator::Goto(old_entry),
    });
    function.entry = prologue;
}

fn rewrite_body_params(function: &mut MirFunction, local_map: &[(LocalId, LocalId)]) {
    for (_, block) in function.blocks.iter_mut() {
        for statement in &mut block.statements {
            *statement = remap_statement(statement, local_map);
        }
        block.terminator = remap_terminator(&block.terminator, local_map);
    }
}
