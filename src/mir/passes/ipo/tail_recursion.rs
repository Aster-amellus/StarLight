use crate::error::CompileError;
use crate::mir::analysis::RecursiveRegionSummary;
use crate::mir::core::expr::{address_taken_locals, copy_local, local_address_is_taken};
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
        let mut rejected_destination = 0usize;
        let mut rejected_address_exposed_params = 0usize;
        let mut rejected_address_exposed_frame_locals = 0usize;
        for function in &mut program.functions {
            let result = optimize_function(function)?;
            if result.changed {
                changed_functions += 1;
            }
            rejected_destination += result.rejected_destination;
            rejected_address_exposed_params += result.rejected_address_exposed_params;
            rejected_address_exposed_frame_locals += result.rejected_address_exposed_frame_locals;
        }
        ctx.stats
            .inc(self.info().name, "changed_functions", changed_functions);
        ctx.stats.inc(
            self.info().name,
            "rejected_destination",
            rejected_destination,
        );
        ctx.stats.inc(
            self.info().name,
            "rejected_address_exposed_params",
            rejected_address_exposed_params,
        );
        ctx.stats.inc(
            self.info().name,
            "rejected_address_exposed_frame_locals",
            rejected_address_exposed_frame_locals,
        );
        Ok(ChangeSet::cfg()
            .union(ChangeSet::locals())
            .preserved_if(changed_functions != 0))
    }
}

#[derive(Default)]
struct TailRecursionResult {
    changed: bool,
    rejected_destination: usize,
    rejected_address_exposed_params: usize,
    rejected_address_exposed_frame_locals: usize,
}

fn optimize_function(function: &mut MirFunction) -> Result<TailRecursionResult, CompileError> {
    let summary = RecursiveRegionSummary::analyze(function);
    let params = summary.params().to_vec();
    if params.is_empty() {
        return Ok(TailRecursionResult::default());
    }

    let mut result = TailRecursionResult::default();
    let tail_blocks = summary
        .self_calls()
        .iter()
        .filter_map(|call| {
            if !call.tail || call.args.len() != params.len() {
                return None;
            }
            if !tail_destination_is_discardable(function, &call.destination) {
                result.rejected_destination += 1;
                return None;
            }
            Some(call.block)
        })
        .collect::<Vec<_>>();
    if tail_blocks.is_empty() {
        return Ok(result);
    }

    let address_taken = address_taken_locals(function);
    // The loop rewrite deliberately reuses one storage slot for every logical
    // activation. An address of a parameter distinguishes recursive frames:
    // passing `&param` to the self-call must keep observing the caller's old
    // slot after the callee parameters are initialized. Without a no-escape
    // and non-observation proof, slot reuse is not equivalent.
    if params.iter().any(|param| address_taken.contains(param)) {
        result.rejected_address_exposed_params = 1;
        return Ok(result);
    }
    // Non-parameter locals also belong to one logical recursive activation.
    // Reusing their storage is valid only when no derived address can observe
    // it from a later activation. This pass has no pointer escape/liveness
    // proof, so every directly addressed frame local is conservatively
    // rejected; Unknown must not collapse distinct frame identities.
    if address_taken.iter().any(|local| !params.contains(local)) {
        result.rejected_address_exposed_frame_locals = 1;
        return Ok(result);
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
            let Some(BasicBlock {
                terminator: Terminator::Call { args, .. },
                ..
            }) = function.blocks.get(block_id)
            else {
                return Err(CompileError::new(
                    "internal error: tail recursion call disappeared during parameter remap",
                ));
            };
            Ok((block_id, args.clone()))
        })
        .collect::<Result<Vec<_>, _>>()?;
    insert_param_prologue(function, old_entry, &params, &loop_params);

    for (block_id, args) in rewrites {
        rewrite_tail_call(function, block_id, old_entry, &loop_params, args)?;
    }
    result.changed = true;
    Ok(result)
}

fn tail_destination_is_discardable(function: &MirFunction, destination: &Option<Place>) -> bool {
    // Tail-call lowering removes the recursive return assignment. That write
    // is unobservable only for a plain scalar local whose storage cannot be
    // reached through an address; every non-local or unknown destination
    // remains a real effect and rejects the rewrite.
    match destination {
        None => true,
        Some(Place::Local(local)) => function.locals.get(*local).is_some_and(|decl| {
            decl.object.is_none()
                && matches!(
                    decl.kind,
                    LocalKind::Param | LocalKind::Source | LocalKind::Temp
                )
                && !local_address_is_taken(function, *local)
        }),
        Some(
            Place::Global(_) | Place::Deref(_) | Place::Index { .. } | Place::PointerIndex { .. },
        ) => false,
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
