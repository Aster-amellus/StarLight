use std::collections::{BTreeMap, BTreeSet};

use crate::error::CompileError;
use crate::hir::symbol::SymbolId;
use crate::mir::core::cfg::{block_index, block_successors, predecessor_counts};
use crate::mir::core::expr::copy_local;
use crate::mir::core::visit::visit_operand_locals;
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::framework::PassInfo;
use crate::mir::{
    BasicBlock, BasicBlockId, LocalId, MirFunction, MirProgram, Operand, Place, Rvalue, Statement,
    Terminator,
};

pub struct PureCallCse;

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct CallKey {
    callee: u32,
    args: Vec<Operand>,
}

#[derive(Debug, Clone)]
struct CachedCall {
    result: LocalId,
    uses: Vec<LocalId>,
    reads_memory: bool,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct EliminationStats {
    calls: usize,
    memory_arg_calls: usize,
}

impl EliminationStats {
    fn add(&mut self, other: Self) {
        self.calls += other.calls;
        self.memory_arg_calls += other.memory_arg_calls;
    }
}

impl MirPass for PureCallCse {
    fn info(&self) -> PassInfo {
        PassInfo::new("pure-call-cse")
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        let eliminated = eliminate_program(program)?;
        if eliminated.calls > 0 {
            ctx.stats
                .inc(self.info().name, "eliminated_calls", eliminated.calls);
            ctx.stats.inc(
                self.info().name,
                "memory_arg_calls_eliminated",
                eliminated.memory_arg_calls,
            );
        }
        Ok(if eliminated.calls == 0 {
            PreservedAnalyses::All
        } else {
            PreservedAnalyses::None
        })
    }
}

fn eliminate_program(program: &mut MirProgram) -> Result<EliminationStats, CompileError> {
    let pure = pure_function_symbols(program);
    let mut eliminated = EliminationStats::default();
    for function in &mut program.functions {
        eliminated.add(eliminate_function(function, &pure)?);
    }
    Ok(eliminated)
}

fn eliminate_function(
    function: &mut MirFunction,
    pure: &BTreeSet<u32>,
) -> Result<EliminationStats, CompileError> {
    let pred_count = predecessor_counts(function)?;
    let mut incoming = vec![None; function.blocks.len()];
    let block_ids = function.blocks.ids().collect::<Vec<_>>();
    let mut eliminated = EliminationStats::default();

    for block_id in block_ids {
        let index = block_index(function, block_id)?;
        let mut calls = incoming[index].take().unwrap_or_default();
        let mut insertions = Vec::<(BasicBlockId, Statement)>::new();

        let targets = {
            let Some(block) = function.blocks.get_mut(block_id) else {
                return Err(CompileError::new("internal error: missing MIR block"));
            };
            process_statements(block, &mut calls);
            eliminated.add(process_terminator(
                block_id,
                block,
                &pred_count,
                pure,
                &mut calls,
                &mut insertions,
            )?);
            block_successors(block)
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

fn process_statements(block: &BasicBlock, calls: &mut BTreeMap<CallKey, CachedCall>) {
    for statement in &block.statements {
        match statement {
            Statement::Assign {
                place: Place::Local(local),
                ..
            } => {
                kill_local(*local, calls);
            }
            Statement::Assign { .. } | Statement::Store { .. } | Statement::ZeroInit { .. } => {
                kill_memory(calls);
            }
        }
    }
}

fn process_terminator(
    block_id: BasicBlockId,
    block: &mut BasicBlock,
    pred_count: &[usize],
    pure: &BTreeSet<u32>,
    calls: &mut BTreeMap<CallKey, CachedCall>,
    insertions: &mut Vec<(BasicBlockId, Statement)>,
) -> Result<EliminationStats, CompileError> {
    let Terminator::Call {
        callee,
        args,
        destination,
        target,
    } = &block.terminator
    else {
        return Ok(EliminationStats::default());
    };

    if let Some(destination) = destination {
        kill_written_place(destination, calls);
    }

    let Some(dst) = destination.as_ref().and_then(local_place) else {
        if !pure.contains(&callee.raw()) {
            kill_memory(calls);
        }
        return Ok(EliminationStats::default());
    };
    if !pure.contains(&callee.raw()) {
        kill_memory(calls);
        return Ok(EliminationStats::default());
    }
    let Some(key) = call_key(*callee, args) else {
        return Ok(EliminationStats::default());
    };
    let reads_memory = args.iter().any(operand_reads_memory);

    // PERF: A scalar loaded from a stable place is already the value passed to
    // the pure callee. Reusing the first result avoids cloning an expensive
    // inlined helper (03_sort's digit extraction), while the local-use and
    // memory invalidation rules below prove that every argument is unchanged.
    if let Some(cached) = calls.get(&key) {
        let target_index = target.raw() as usize;
        if target.raw() > block_id.raw() && pred_count.get(target_index) == Some(&1) {
            let memory_arg_calls = usize::from(cached.reads_memory);
            insertions.push((
                *target,
                Statement::Assign {
                    place: Place::Local(dst),
                    rvalue: Rvalue::Use(copy_local(cached.result)),
                },
            ));
            block.terminator = Terminator::Goto(*target);
            return Ok(EliminationStats {
                calls: 1,
                memory_arg_calls,
            });
        }
    } else {
        calls.insert(
            key,
            CachedCall {
                result: dst,
                uses: call_arg_uses(args),
                reads_memory,
            },
        );
    }

    Ok(EliminationStats::default())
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
        Terminator::SwitchInt { discr, .. } => operand_is_pure(discr),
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

fn call_key(callee: SymbolId, args: &[Operand]) -> Option<CallKey> {
    args.iter().all(operand_is_keyable).then(|| CallKey {
        callee: callee.raw(),
        args: args.to_vec(),
    })
}

fn operand_is_keyable(operand: &Operand) -> bool {
    match operand {
        Operand::Const(_) => true,
        Operand::Copy(place) => place_is_keyable(place),
        Operand::Move(_) => false,
    }
}

fn place_is_keyable(place: &Place) -> bool {
    match place {
        Place::Local(_) | Place::Global(_) | Place::Deref(_) => true,
        Place::Index { base, index, .. } => place_is_keyable(base) && operand_is_keyable(index),
    }
}

fn call_arg_uses(args: &[Operand]) -> Vec<LocalId> {
    let mut uses = Vec::new();
    for arg in args {
        visit_operand_locals(arg, &mut |local| push_unique(&mut uses, local));
    }
    uses
}

fn operand_reads_memory(operand: &Operand) -> bool {
    match operand {
        Operand::Const(_) => false,
        Operand::Copy(place) | Operand::Move(place) => !matches!(place.as_ref(), Place::Local(_)),
    }
}

fn kill_written_place(place: &Place, calls: &mut BTreeMap<CallKey, CachedCall>) {
    if let Some(local) = local_place(place) {
        kill_local(local, calls);
    } else {
        kill_memory(calls);
    }
}

fn kill_local(local: LocalId, calls: &mut BTreeMap<CallKey, CachedCall>) {
    calls.retain(|_, cached| cached.result != local && !cached.uses.contains(&local));
}

fn kill_memory(calls: &mut BTreeMap<CallKey, CachedCall>) {
    // A memory-valued argument denotes the value loaded at the original call.
    // Any possibly-aliasing write makes that value unsuitable for later reuse.
    calls.retain(|_, cached| !cached.reads_memory);
}

fn local_place(place: &Place) -> Option<LocalId> {
    match place {
        Place::Local(local) => Some(*local),
        Place::Global(_) | Place::Deref(_) | Place::Index { .. } => None,
    }
}

fn push_unique(locals: &mut Vec<LocalId>, local: LocalId) {
    if !locals.contains(&local) {
        locals.push(local);
    }
}
