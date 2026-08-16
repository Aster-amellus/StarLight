use std::collections::{BTreeMap, HashSet};

use crate::error::CompileError;
use crate::hir::symbol::SymbolId;
use crate::mir::analysis::FunctionEffectAnalysis;
use crate::mir::core::cfg::{block_index, block_successors, predecessor_counts};
use crate::mir::core::expr::{address_taken_locals, copy_local};
use crate::mir::core::visit::{operand_reads_memory, visit_operand_locals};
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
    args: Vec<CallArgKey>,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum CallArgKey {
    /// The value reaching an exact scalar-local argument on this forward path.
    Scalar(ScalarValue),
    /// Constants and memory-valued operands retain their structural identity.
    Structural(Operand),
}

#[derive(Debug, Clone)]
struct CachedCall {
    result: LocalId,
    location_uses: Vec<LocalId>,
    reads_memory: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct ScalarValue(u64);

#[derive(Debug, Clone, Default)]
struct ReachingScalarValues {
    values: BTreeMap<LocalId, ScalarValue>,
    next_value: u64,
}

impl ReachingScalarValues {
    fn value_for(&mut self, local: LocalId) -> Result<ScalarValue, CompileError> {
        if let Some(value) = self.values.get(&local) {
            return Ok(*value);
        }
        let value = self.fresh_value()?;
        self.values.insert(local, value);
        Ok(value)
    }

    fn assign_fresh(&mut self, local: LocalId) -> Result<(), CompileError> {
        let value = self.fresh_value()?;
        self.values.insert(local, value);
        Ok(())
    }

    fn assign_value(&mut self, local: LocalId, value: ScalarValue) {
        self.values.insert(local, value);
    }

    fn fresh_value(&mut self) -> Result<ScalarValue, CompileError> {
        let value = ScalarValue(self.next_value);
        self.next_value = self.next_value.checked_add(1).ok_or_else(|| {
            CompileError::new("internal error: pure-call CSE scalar value space exhausted")
        })?;
        Ok(value)
    }
}

#[derive(Debug, Clone, Default)]
struct PathState {
    calls: BTreeMap<CallKey, CachedCall>,
    scalar_values: ReachingScalarValues,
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
        PassInfo::disabled_by("pure-call-cse", "STARLIGHT_DISABLE_PURE_CALL_CSE")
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
    let effects = FunctionEffectAnalysis::new(program);
    let mut eliminated = EliminationStats::default();
    for function in &mut program.functions {
        eliminated.add(eliminate_function(function, &effects)?);
    }
    Ok(eliminated)
}

fn eliminate_function(
    function: &mut MirFunction,
    effects: &FunctionEffectAnalysis,
) -> Result<EliminationStats, CompileError> {
    let address_taken = address_taken_locals(function);
    let pred_count = predecessor_counts(function)?;
    let mut incoming = vec![None; function.blocks.len()];
    let block_ids = function.blocks.ids().collect::<Vec<_>>();
    let mut eliminated = EliminationStats::default();

    for block_id in block_ids {
        let index = block_index(function, block_id)?;
        let mut state = incoming[index].take().unwrap_or_default();
        let mut insertions = Vec::<(BasicBlockId, Statement)>::new();

        let targets = {
            let Some(block) = function.blocks.get_mut(block_id) else {
                return Err(CompileError::new("internal error: missing MIR block"));
            };
            process_statements(block, &address_taken, &mut state)?;
            eliminated.add(process_terminator(
                block_id,
                block,
                &pred_count,
                effects,
                &address_taken,
                &mut state,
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
                incoming[target_index] = Some(state.clone());
            }
        }
    }

    Ok(eliminated)
}

fn process_statements(
    block: &BasicBlock,
    address_taken: &HashSet<LocalId>,
    state: &mut PathState,
) -> Result<(), CompileError> {
    for statement in &block.statements {
        match statement {
            Statement::Assign {
                place: Place::Local(local),
                rvalue,
            } => {
                // Snapshot the source value before killing the destination. A
                // copy keeps the old definition alive even if its source local
                // is redefined later on this unique-predecessor path.
                let copied_value =
                    copied_scalar_value(rvalue, address_taken, &mut state.scalar_values)?;
                kill_local(*local, &mut state.calls);
                if let Some(value) = copied_value {
                    state.scalar_values.assign_value(*local, value);
                } else {
                    state.scalar_values.assign_fresh(*local)?;
                }
            }
            Statement::Assign { .. }
            | Statement::Store { .. }
            | Statement::StorePointer { .. }
            | Statement::ZeroInit { .. } => kill_memory(&mut state.calls),
        }
    }
    Ok(())
}

fn process_terminator(
    block_id: BasicBlockId,
    block: &mut BasicBlock,
    pred_count: &[usize],
    effects: &FunctionEffectAnalysis,
    address_taken: &HashSet<LocalId>,
    state: &mut PathState,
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
        kill_written_place(destination, &mut state.calls);
    }

    let Some(dst) = destination.as_ref().and_then(local_place) else {
        if !effects.is_pure(*callee) {
            kill_memory(&mut state.calls);
        }
        return Ok(EliminationStats::default());
    };
    if !effects.is_pure(*callee) {
        state.scalar_values.assign_fresh(dst)?;
        kill_memory(&mut state.calls);
        return Ok(EliminationStats::default());
    }
    let Some(key) = call_key(*callee, args, address_taken, &mut state.scalar_values)? else {
        state.scalar_values.assign_fresh(dst)?;
        return Ok(EliminationStats::default());
    };
    let reads_memory = args.iter().any(operand_reads_memory);

    // PERF: Key exact scalar arguments by the reaching definition, not their
    // temporary LocalId. This recognizes old-value snapshots such as `t = v;
    // v = next; helper(t)` and removes the duplicate digit-extraction loop in
    // 03_sort2 before inlining. Forward unique-predecessor propagation avoids
    // requiring phi/value merging; memory operands retain the stricter
    // structural-key plus clobber invalidation below.
    if let Some(cached) = state.calls.get(&key).cloned() {
        let target_index = target.raw() as usize;
        if target.raw() > block_id.raw() && pred_count.get(target_index) == Some(&1) {
            let memory_arg_calls = usize::from(cached.reads_memory);
            let cached_value = state.scalar_values.value_for(cached.result)?;
            state.scalar_values.assign_value(dst, cached_value);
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
        state.scalar_values.assign_fresh(dst)?;
        state.calls.insert(
            key,
            CachedCall {
                result: dst,
                location_uses: call_arg_location_uses(args),
                reads_memory,
            },
        );
    }

    Ok(EliminationStats::default())
}

fn call_key(
    callee: SymbolId,
    args: &[Operand],
    address_taken: &HashSet<LocalId>,
    scalar_values: &mut ReachingScalarValues,
) -> Result<Option<CallKey>, CompileError> {
    let mut keyed_args = Vec::with_capacity(args.len());
    for arg in args {
        let key = match arg {
            Operand::Copy(place) => match place.as_ref() {
                // Invariant: a reaching direct definition identifies a
                // scalar value only while no indirect write can change that
                // local. Function-wide address exposure makes that proof
                // unavailable, so Unknown rejects the call key.
                Place::Local(local) if !address_taken.contains(local) => {
                    CallArgKey::Scalar(scalar_values.value_for(*local)?)
                }
                Place::Local(_) => return Ok(None),
                _ if place_is_keyable(place) => CallArgKey::Structural(arg.clone()),
                _ => return Ok(None),
            },
            Operand::Const(_) => CallArgKey::Structural(arg.clone()),
            // Move has consumption semantics. Pure-call CSE deliberately does
            // not attempt to model it as a reusable reaching value.
            Operand::Move(_) => return Ok(None),
        };
        keyed_args.push(key);
    }
    Ok(Some(CallKey {
        callee: callee.raw(),
        args: keyed_args,
    }))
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
        Place::Index { base, index, .. } | Place::PointerIndex { base, index, .. } => {
            place_is_keyable(base) && operand_is_keyable(index)
        }
    }
}

fn call_arg_location_uses(args: &[Operand]) -> Vec<LocalId> {
    let mut uses = Vec::new();
    for arg in args {
        if matches!(arg, Operand::Copy(place) if matches!(place.as_ref(), Place::Local(_))) {
            continue;
        }
        visit_operand_locals(arg, &mut |local| push_unique(&mut uses, local));
    }
    uses
}

fn copied_scalar_value(
    rvalue: &Rvalue,
    address_taken: &HashSet<LocalId>,
    scalar_values: &mut ReachingScalarValues,
) -> Result<Option<ScalarValue>, CompileError> {
    let Rvalue::Use(Operand::Copy(place)) = rvalue else {
        return Ok(None);
    };
    let Place::Local(source) = place.as_ref() else {
        return Ok(None);
    };
    // Do not let a copy launder an address-exposed local into an apparently
    // stable scalar value number. The copy receives a fresh value identity;
    // later copies of that snapshot may still be CSE'd safely.
    if address_taken.contains(source) {
        return Ok(None);
    }
    scalar_values.value_for(*source).map(Some)
}

fn kill_written_place(place: &Place, calls: &mut BTreeMap<CallKey, CachedCall>) {
    if let Some(local) = local_place(place) {
        kill_local(local, calls);
    } else {
        kill_memory(calls);
    }
}

fn kill_local(local: LocalId, calls: &mut BTreeMap<CallKey, CachedCall>) {
    calls.retain(|_, cached| cached.result != local && !cached.location_uses.contains(&local));
}

fn kill_memory(calls: &mut BTreeMap<CallKey, CachedCall>) {
    // A memory-valued argument denotes the value loaded at the original call.
    // Any possibly-aliasing write makes that value unsuitable for later reuse.
    calls.retain(|_, cached| !cached.reads_memory);
}

fn local_place(place: &Place) -> Option<LocalId> {
    match place {
        Place::Local(local) => Some(*local),
        Place::Global(_) | Place::Deref(_) | Place::Index { .. } | Place::PointerIndex { .. } => {
            None
        }
    }
}

fn push_unique(locals: &mut Vec<LocalId>, local: LocalId) {
    if !locals.contains(&local) {
        locals.push(local);
    }
}
