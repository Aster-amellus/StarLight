use std::collections::{BTreeMap, BTreeSet};

use crate::error::CompileError;
use crate::hir::symbol::SymbolId;
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::{
    BasicBlock, BasicBlockId, LocalId, MirFunction, MirProgram, Operand, Place, Rvalue, Statement,
    Terminator,
};

pub struct PureCallCse;

#[derive(Debug, Clone)]
struct CachedCall {
    result: LocalId,
    uses: Vec<LocalId>,
}

impl MirPass for PureCallCse {
    fn name(&self) -> &'static str {
        "pure-call-cse"
    }

    fn run(&mut self, program: &mut MirProgram) -> Result<(), CompileError> {
        eliminate_program(program).map(|_| ())
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        let eliminated = eliminate_program(program)?;
        if eliminated > 0 {
            ctx.stats.inc(self.name(), "eliminated_calls", eliminated);
        }
        Ok(PreservedAnalyses::None)
    }
}

fn eliminate_program(program: &mut MirProgram) -> Result<usize, CompileError> {
    let pure = pure_function_symbols(program);
    let mut eliminated = 0;
    for function in &mut program.functions {
        eliminated += eliminate_function(function, &pure)?;
    }
    Ok(eliminated)
}

fn eliminate_function(
    function: &mut MirFunction,
    pure: &BTreeSet<u32>,
) -> Result<usize, CompileError> {
    let pred_count = predecessor_counts(function)?;
    let mut incoming = vec![None; function.blocks.len()];
    let block_ids = function.blocks.ids().collect::<Vec<_>>();
    let mut eliminated = 0;

    for block_id in block_ids {
        let index = block_index(function, block_id)?;
        let mut calls = incoming[index].take().unwrap_or_default();
        let mut insertions = Vec::<(BasicBlockId, Statement)>::new();

        let targets = {
            let Some(block) = function.blocks.get_mut(block_id) else {
                return Err(CompileError::new("internal error: missing MIR block"));
            };
            process_statements(block, &mut calls);
            eliminated += process_terminator(
                block_id,
                block,
                &pred_count,
                pure,
                &mut calls,
                &mut insertions,
            )?;
            successors(block)
        };

        for (target, statement) in insertions {
            let Some(target_block) = function.blocks.get_mut(target) else {
                return Err(CompileError::new(
                    "internal error: invalid pure-call CSE target",
                ));
            };
            target_block.statements.insert(0, statement);
        }

        for target in targets {
            let target_index = block_index(function, target)?;
            if pred_count[target_index] == 1 && target.raw() > block_id.raw() {
                incoming[target_index] = Some(calls.clone());
            }
        }
    }

    Ok(eliminated)
}

fn process_statements(block: &BasicBlock, calls: &mut BTreeMap<String, CachedCall>) {
    for statement in &block.statements {
        match statement {
            Statement::Assign { place, .. } | Statement::ZeroInit { place, .. } => {
                kill_place(place, calls);
            }
            Statement::Store { .. } => {}
        }
    }
}

fn process_terminator(
    block_id: BasicBlockId,
    block: &mut BasicBlock,
    pred_count: &[usize],
    pure: &BTreeSet<u32>,
    calls: &mut BTreeMap<String, CachedCall>,
    insertions: &mut Vec<(BasicBlockId, Statement)>,
) -> Result<usize, CompileError> {
    let Terminator::Call {
        callee,
        args,
        destination,
        target,
    } = &block.terminator
    else {
        return Ok(0);
    };

    if let Some(destination) = destination {
        kill_place(destination, calls);
    }

    let Some(dst) = destination.as_ref().and_then(local_place) else {
        return Ok(0);
    };
    let Some(key) = call_key(*callee, args) else {
        return Ok(0);
    };
    if !pure.contains(&callee.raw()) {
        return Ok(0);
    }

    if let Some(cached) = calls.get(&key) {
        let target_index = target.raw() as usize;
        if target.raw() > block_id.raw() && pred_count.get(target_index) == Some(&1) {
            insertions.push((
                *target,
                Statement::Assign {
                    place: Place::Local(dst),
                    rvalue: Rvalue::Use(copy_local(cached.result)),
                },
            ));
            block.terminator = Terminator::Goto(*target);
            return Ok(1);
        }
    } else {
        calls.insert(
            key,
            CachedCall {
                result: dst,
                uses: call_arg_uses(args),
            },
        );
    }

    Ok(0)
}

pub(crate) fn pure_function_symbols(program: &MirProgram) -> BTreeSet<u32> {
    let mut pure = program
        .functions
        .iter()
        .map(|function| function.symbol.raw())
        .collect::<BTreeSet<_>>();

    loop {
        let before = pure.clone();
        pure.retain(|symbol| {
            program
                .functions
                .iter()
                .find(|function| function.symbol.raw() == *symbol)
                .is_some_and(|function| function_is_pure(function, &before))
        });
        if pure == before {
            return pure;
        }
    }
}

fn function_is_pure(function: &MirFunction, pure: &BTreeSet<u32>) -> bool {
    function.blocks.iter().all(|(_, block)| {
        block
            .statements
            .iter()
            .all(|statement| statement_is_pure(function, statement))
            && terminator_is_pure(function, &block.terminator, pure)
    })
}

fn statement_is_pure(function: &MirFunction, statement: &Statement) -> bool {
    match statement {
        Statement::Assign {
            place: Place::Local(local),
            rvalue,
        } => local_is_scalar(function, *local) && rvalue_is_pure(rvalue),
        Statement::Assign { .. } | Statement::Store { .. } | Statement::ZeroInit { .. } => false,
    }
}

fn terminator_is_pure(
    function: &MirFunction,
    terminator: &Terminator,
    pure: &BTreeSet<u32>,
) -> bool {
    match terminator {
        Terminator::Goto(_) | Terminator::Unreachable => true,
        Terminator::SwitchBool { discr, .. } => operand_is_pure(discr),
        Terminator::Return(value) => value.as_ref().is_none_or(operand_is_pure),
        Terminator::Call {
            callee,
            args,
            destination,
            ..
        } => {
            pure.contains(&callee.raw())
                && args.iter().all(operand_is_pure)
                && destination.as_ref().is_none_or(|place| {
                    local_place(place).is_some_and(|local| local_is_scalar(function, local))
                })
        }
    }
}

fn rvalue_is_pure(rvalue: &Rvalue) -> bool {
    match rvalue {
        Rvalue::Use(operand) => operand_is_pure(operand),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => operand_is_pure(arg),
        Rvalue::Binary { lhs, rhs, .. } => operand_is_pure(lhs) && operand_is_pure(rhs),
        Rvalue::AddressOf(_) | Rvalue::Load(_) => false,
    }
}

fn operand_is_pure(operand: &Operand) -> bool {
    matches!(operand, Operand::Const(_))
        || matches!(operand, Operand::Copy(place) | Operand::Move(place) if local_place(place).is_some())
}

fn local_is_scalar(function: &MirFunction, local: LocalId) -> bool {
    function
        .locals
        .get(local)
        .is_some_and(|decl| decl.object.is_none())
}

fn call_key(callee: SymbolId, args: &[Operand]) -> Option<String> {
    let mut key = format!("call:{}", callee.raw());
    for arg in args {
        key.push(':');
        key.push_str(&operand_key(arg)?);
    }
    Some(key)
}

fn operand_key(operand: &Operand) -> Option<String> {
    match operand {
        Operand::Const(value) => Some(format!("const:{value:?}")),
        Operand::Copy(place) => local_place(place).map(|local| format!("local:{}", local.raw())),
        Operand::Move(_) => None,
    }
}

fn call_arg_uses(args: &[Operand]) -> Vec<LocalId> {
    let mut uses = Vec::new();
    for arg in args {
        if let Operand::Copy(place) = arg {
            if let Some(local) = local_place(place) {
                push_unique(&mut uses, local);
            }
        }
    }
    uses
}

fn kill_place(place: &Place, calls: &mut BTreeMap<String, CachedCall>) {
    if let Some(local) = local_place(place) {
        kill_local(local, calls);
    }
}

fn kill_local(local: LocalId, calls: &mut BTreeMap<String, CachedCall>) {
    calls.retain(|_, cached| cached.result != local && !cached.uses.contains(&local));
}

fn local_place(place: &Place) -> Option<LocalId> {
    match place {
        Place::Local(local) => Some(*local),
        Place::Global(_) | Place::Deref(_) | Place::Index { .. } => None,
    }
}

fn copy_local(local: LocalId) -> Operand {
    Operand::Copy(Box::new(Place::Local(local)))
}

fn push_unique(locals: &mut Vec<LocalId>, local: LocalId) {
    if !locals.contains(&local) {
        locals.push(local);
    }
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
