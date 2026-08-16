use std::collections::{BTreeMap, BTreeSet};

use crate::error::CompileError;
use crate::hir::{HirType, ScalarType};
use crate::mir::analysis::{
    Cfg, DominatorTree, FunctionEffectAnalysis, LoopInfo, RecursiveCallSite, RecursiveRegionSummary,
};
use crate::mir::core::expr::{
    assign_i32_binary, assign_i32_const, const_i32, copied_local, copy_local,
    local_address_is_taken, local_is_plain_i32, operand_const_i32, resolve_i32_comparison,
};
use crate::mir::core::liveness::LocalLiveness;
use crate::mir::core::scalar_transfer::ScalarBlockTransfer;
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::framework::{ChangeSet, PassInfo};
use crate::mir::{
    BasicBlock, BasicBlockId, LocalDecl, LocalId, LocalKind, MirBinaryOp, MirFunction,
    MirObjectType, MirProgram, MirType, Operand, Place, Rvalue, Statement, Terminator,
};

// `i32::MIN` has the longest `/ C` chain for every positive C >= 2: exactly
// 32 nonzero activations, so indices 0..31 cover the complete descent.
const MAX_RECURSION_DEPTH: usize = 32;
const MAX_FRAME_LOCALS: usize = 4;
const MAX_FUNCTION_BLOCKS: usize = 16;
const MAX_FUNCTION_STATEMENTS: usize = 96;

pub struct StructuralRecursionElim;

#[derive(Debug, Clone, Copy)]
enum Rejection {
    Shape,
    Effect,
    Reentry,
    Ranking,
    Termination,
    State,
    Pressure,
    Profitability,
}

impl Rejection {
    fn counter(self) -> &'static str {
        match self {
            Self::Shape => "rejected_shape",
            Self::Effect => "rejected_effect",
            Self::Reentry => "rejected_reentry",
            Self::Ranking => "rejected_ranking",
            Self::Termination => "rejected_termination",
            Self::State => "rejected_state",
            Self::Pressure => "rejected_pressure",
            Self::Profitability => "rejected_profitability",
        }
    }
}

struct StructuralRecursionPlan {
    params: Vec<LocalId>,
    call: RecursiveCallSite,
    frame_locals: Vec<LocalId>,
}

enum PlanResult {
    NotApplicable,
    Rejected(Rejection),
    Ready(StructuralRecursionPlan),
}

#[derive(Debug, Clone, Copy, Default)]
struct CallFrequency {
    external_sites: usize,
    has_loop_site: bool,
}

impl MirPass for StructuralRecursionElim {
    fn info(&self) -> PassInfo {
        PassInfo::new("structural-recursion-elimination")
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        // PERF: Effect propagation and loop discovery are program-wide. Reject programs
        // without a shape-legal single-call recursion before constructing either analysis.
        let candidate_symbols = program
            .functions
            .iter()
            .filter_map(|function| {
                let summary = RecursiveRegionSummary::analyze(function);
                has_structural_shape(function, &summary).then_some(function.symbol.raw())
            })
            .collect::<BTreeSet<_>>();
        if candidate_symbols.is_empty() {
            ctx.stats.inc(self.info().name, "rewrites", 0);
            return Ok(ChangeSet::cfg()
                .union(ChangeSet::locals())
                .union(ChangeSet::memory())
                .preserved_if(false));
        }

        let effects = FunctionEffectAnalysis::new(program);
        let call_graph = direct_call_graph(program);
        let call_frequency = collect_call_frequency(program, &candidate_symbols);
        let mut rewrites = 0usize;

        for function in &mut program.functions {
            let frequency = call_frequency
                .get(&function.symbol.raw())
                .copied()
                .unwrap_or_default();
            match analyze_function(function, &effects, &call_graph, frequency) {
                PlanResult::NotApplicable => {}
                PlanResult::Rejected(reason) => {
                    ctx.stats.inc(self.info().name, reason.counter(), 1);
                }
                PlanResult::Ready(plan) => {
                    // PERF: Repeated x/C recursion has at most 32 live activations. One
                    // indexed save/load per live scalar replaces each call/return pair and
                    // its repeated prologue/epilogue; the pressure gate bounds frame traffic.
                    rewrite_function(function, &plan)?;
                    rewrites += 1;
                }
            }
        }

        ctx.stats.inc(self.info().name, "rewrites", rewrites);
        Ok(ChangeSet::cfg()
            .union(ChangeSet::locals())
            .union(ChangeSet::memory())
            .preserved_if(rewrites != 0))
    }
}

fn analyze_function(
    function: &MirFunction,
    effects: &FunctionEffectAnalysis,
    call_graph: &BTreeMap<u32, Vec<u32>>,
    frequency: CallFrequency,
) -> PlanResult {
    let summary = RecursiveRegionSummary::analyze(function);
    if summary.self_calls().is_empty() {
        return PlanResult::NotApplicable;
    }
    if !has_structural_shape(function, &summary) {
        return PlanResult::Rejected(Rejection::Shape);
    }
    let [call] = summary.self_calls() else {
        return PlanResult::Rejected(Rejection::Shape);
    };
    if !effects.is_pure(function.symbol) {
        return PlanResult::Rejected(Rejection::Effect);
    }
    if has_recursive_reentry(function.symbol.raw(), call_graph) {
        return PlanResult::Rejected(Rejection::Reentry);
    }
    if !params_are_stable(function, summary.params()) {
        return PlanResult::Rejected(Rejection::State);
    }

    let Some((rank, _divisor)) = dividing_rank(function, call, summary.params()) else {
        return PlanResult::Rejected(Rejection::Ranking);
    };
    let cfg = Cfg::new(function);
    let doms = DominatorTree::new(function, &cfg);
    if !call_is_guarded_by_nonzero_rank(function, &cfg, &doms, call.block, rank) {
        return PlanResult::Rejected(Rejection::Termination);
    }

    let Some(Place::Local(destination)) = call.destination.as_ref() else {
        return PlanResult::Rejected(Rejection::State);
    };
    if !local_is_plain_i32(function, *destination) {
        return PlanResult::Rejected(Rejection::State);
    }
    let liveness = LocalLiveness::new(function, &cfg);
    let identity_params = summary
        .params()
        .iter()
        .copied()
        .filter(|param| *param != rank)
        .collect::<BTreeSet<_>>();
    let mut frame_locals = function
        .locals
        .iter()
        .map(|(local, _)| local)
        .filter(|local| {
            *local != *destination
                && !identity_params.contains(local)
                && liveness.is_live_in(call.target, *local)
        })
        .collect::<Vec<_>>();
    frame_locals.sort_by_key(|local| local.raw());
    frame_locals.dedup();
    if !frame_locals.iter().all(|local| {
        local_is_plain_i32(function, *local) && !local_address_is_taken(function, *local)
    }) {
        return PlanResult::Rejected(Rejection::State);
    }
    if frame_locals.len() > MAX_FRAME_LOCALS {
        return PlanResult::Rejected(Rejection::Pressure);
    }
    if frequency.external_sites < 2 && !frequency.has_loop_site {
        return PlanResult::Rejected(Rejection::Profitability);
    }

    PlanResult::Ready(StructuralRecursionPlan {
        params: summary.params().to_vec(),
        call: call.clone(),
        frame_locals,
    })
}

fn has_structural_shape(function: &MirFunction, summary: &RecursiveRegionSummary) -> bool {
    let [call] = summary.self_calls() else {
        return false;
    };
    !call.tail
        && call.args.len() == summary.params().len()
        && function.sig.ret == HirType::I32
        && !summary.params().is_empty()
        && function.blocks.len() <= MAX_FUNCTION_BLOCKS
        && statement_count(function) <= MAX_FUNCTION_STATEMENTS
        && !function
            .locals
            .iter()
            .any(|(_, local)| local.object.is_some())
        && summary
            .params()
            .iter()
            .all(|param| local_is_plain_i32(function, *param))
        && all_returns_i32(function)
}

fn statement_count(function: &MirFunction) -> usize {
    function
        .blocks
        .iter()
        .map(|(_, block)| block.statements.len())
        .sum()
}

fn all_returns_i32(function: &MirFunction) -> bool {
    function
        .blocks
        .iter()
        .all(|(_, block)| !matches!(block.terminator, Terminator::Return(None)))
}

fn params_are_stable(function: &MirFunction, params: &[LocalId]) -> bool {
    params.iter().all(|param| {
        !local_address_is_taken(function, *param)
            && function.blocks.iter().all(|(_, block)| {
                !block.statements.iter().any(|statement| {
                    matches!(
                        statement,
                        Statement::Assign {
                            place: Place::Local(destination),
                            ..
                        } | Statement::ZeroInit {
                            place: Place::Local(destination),
                            ..
                        } if destination == param
                    )
                }) && !matches!(
                    block.terminator,
                    Terminator::Call {
                        destination: Some(Place::Local(destination)),
                        ..
                    } if destination == *param
                )
            })
    })
}

fn dividing_rank(
    function: &MirFunction,
    call: &RecursiveCallSite,
    params: &[LocalId],
) -> Option<(LocalId, i32)> {
    if call.args.iter().any(|arg| matches!(arg, Operand::Move(_))) {
        return None;
    }
    let block = function.blocks.get(call.block)?;
    let transfer = ScalarBlockTransfer::analyze(function, block)?;
    let mut rank = None;

    for (param, arg) in params.iter().copied().zip(&call.args) {
        if operand_is_input(arg, param, &transfer) {
            continue;
        }
        let value = transfer.output(copied_local(arg)?)?;
        let (lhs, rhs) = transfer.binary(value, MirBinaryOp::Div)?;
        if transfer.input(lhs) != Some(param) {
            return None;
        }
        let divisor = transfer.constant(rhs)?;
        if divisor < 2 || rank.is_some() {
            return None;
        }
        rank = Some((param, divisor));
    }
    rank
}

fn operand_is_input(operand: &Operand, input: LocalId, transfer: &ScalarBlockTransfer) -> bool {
    let Some(local) = copied_local(operand) else {
        return false;
    };
    local == input
        || transfer
            .output(local)
            .is_some_and(|value| transfer.input(value) == Some(input))
}

fn call_is_guarded_by_nonzero_rank(
    function: &MirFunction,
    cfg: &Cfg,
    doms: &DominatorTree,
    call_block: BasicBlockId,
    rank: LocalId,
) -> bool {
    function.blocks.iter().any(|(guard_id, guard)| {
        if !doms.dominates(guard_id, call_block) {
            return false;
        }
        let Terminator::SwitchBool {
            discr,
            false_target,
            true_target,
        } = &guard.terminator
        else {
            return false;
        };
        let Some(comparison) = resolve_i32_comparison(guard, discr, |local| {
            local_is_plain_i32(function, local) && !local_address_is_taken(function, local)
        }) else {
            return false;
        };
        let Some(underlying_truth) = comparison_truth_implies_nonzero(comparison.rvalue, rank)
        else {
            return false;
        };
        let branch_truth = underlying_truth ^ comparison.inverted;
        let (nonzero_target, other_target) = if branch_truth {
            (*true_target, *false_target)
        } else {
            (*false_target, *true_target)
        };
        reachable(cfg, nonzero_target, call_block) && !reachable(cfg, other_target, call_block)
    })
}

fn comparison_truth_implies_nonzero(rvalue: &Rvalue, rank: LocalId) -> Option<bool> {
    let Rvalue::Binary {
        op,
        lhs,
        rhs,
        ty: ScalarType::I32,
    } = rvalue
    else {
        return None;
    };
    let normalized = if copied_local(lhs) == Some(rank) && operand_const_i32(rhs) == Some(0) {
        *op
    } else if copied_local(rhs) == Some(rank) && operand_const_i32(lhs) == Some(0) {
        reverse_comparison(*op)?
    } else {
        return None;
    };
    match normalized {
        MirBinaryOp::Eq => Some(false),
        MirBinaryOp::Ne | MirBinaryOp::Lt | MirBinaryOp::Gt => Some(true),
        MirBinaryOp::Le | MirBinaryOp::Ge => Some(false),
        _ => None,
    }
}

fn reverse_comparison(op: MirBinaryOp) -> Option<MirBinaryOp> {
    match op {
        MirBinaryOp::Eq | MirBinaryOp::Ne => Some(op),
        MirBinaryOp::Lt => Some(MirBinaryOp::Gt),
        MirBinaryOp::Le => Some(MirBinaryOp::Ge),
        MirBinaryOp::Gt => Some(MirBinaryOp::Lt),
        MirBinaryOp::Ge => Some(MirBinaryOp::Le),
        _ => None,
    }
}

fn reachable(cfg: &Cfg, start: BasicBlockId, target: BasicBlockId) -> bool {
    let mut pending = vec![start];
    let mut seen = BTreeSet::new();
    while let Some(block) = pending.pop() {
        if block == target {
            return true;
        }
        if seen.insert(block) {
            pending.extend(cfg.successors(block).iter().copied());
        }
    }
    false
}

fn direct_call_graph(program: &MirProgram) -> BTreeMap<u32, Vec<u32>> {
    program
        .functions
        .iter()
        .map(|function| {
            let mut callees = function
                .blocks
                .iter()
                .filter_map(|(_, block)| match block.terminator {
                    Terminator::Call { callee, .. } => Some(callee.raw()),
                    _ => None,
                })
                .collect::<Vec<_>>();
            callees.sort_unstable();
            callees.dedup();
            (function.symbol.raw(), callees)
        })
        .collect()
}

fn has_recursive_reentry(symbol: u32, call_graph: &BTreeMap<u32, Vec<u32>>) -> bool {
    let mut pending = call_graph
        .get(&symbol)
        .into_iter()
        .flatten()
        .copied()
        .filter(|callee| *callee != symbol)
        .collect::<Vec<_>>();
    let mut seen = BTreeSet::new();
    while let Some(callee) = pending.pop() {
        if callee == symbol {
            return true;
        }
        if seen.insert(callee) {
            pending.extend(call_graph.get(&callee).into_iter().flatten().copied());
        }
    }
    false
}

fn collect_call_frequency(
    program: &MirProgram,
    candidate_symbols: &BTreeSet<u32>,
) -> BTreeMap<u32, CallFrequency> {
    let mut frequency = BTreeMap::<u32, CallFrequency>::new();
    for function in &program.functions {
        let relevant_calls = function
            .blocks
            .iter()
            .filter_map(|(block_id, block)| {
                let Terminator::Call { callee, .. } = block.terminator else {
                    return None;
                };
                (callee != function.symbol && candidate_symbols.contains(&callee.raw()))
                    .then_some((callee, block_id))
            })
            .collect::<Vec<_>>();
        if relevant_calls.is_empty() {
            continue;
        }
        let cfg = Cfg::new(function);
        let doms = DominatorTree::new(function, &cfg);
        let loops = LoopInfo::new(function, &cfg, &doms);
        for (callee, block_id) in relevant_calls {
            let entry = frequency.entry(callee.raw()).or_default();
            entry.external_sites += 1;
            entry.has_loop_site |= loops
                .loops
                .iter()
                .any(|natural_loop| natural_loop.blocks.contains(&block_id));
        }
    }
    frequency
}

fn rewrite_function(
    function: &mut MirFunction,
    plan: &StructuralRecursionPlan,
) -> Result<(), CompileError> {
    let old_entry = function.entry;
    let original_blocks = function.blocks.ids().collect::<Vec<_>>();
    let [unwind, restore, final_return, prologue] = function
        .next_block_ids::<4>()
        .ok_or_else(|| CompileError::new("internal error: structural recursion block overflow"))?;

    let depth = function.push_named_temp("recursion.depth", MirType::I32);
    let return_value = function.push_named_temp("recursion.return", MirType::I32);
    let has_parent = function.push_named_temp("recursion.has_parent", MirType::I32);
    let staged_args = plan
        .params
        .iter()
        .map(|_| function.push_named_temp("recursion.argument", MirType::I32))
        .collect::<Vec<_>>();
    let frames = plan
        .frame_locals
        .iter()
        .map(|local| {
            let name = function
                .locals
                .get(*local)
                .and_then(|decl| decl.name.as_deref())
                .map_or_else(
                    || format!("recursion.frame.{}", local.raw()),
                    |name| format!("{name}.recursion.frame"),
                );
            function.locals.push(LocalDecl {
                name: Some(name),
                ty: MirType::I32,
                object: Some(MirObjectType {
                    element: ScalarType::I32,
                    dims: vec![MAX_RECURSION_DEPTH],
                    layout: None,
                }),
                kind: LocalKind::CompilerFrame,
            })
        })
        .collect::<Vec<_>>();

    let Some(call_block) = function.blocks.get_mut(plan.call.block) else {
        return Err(CompileError::new(
            "internal error: missing structural recursion call block",
        ));
    };
    for (local, frame) in plan
        .frame_locals
        .iter()
        .copied()
        .zip(frames.iter().copied())
    {
        call_block.statements.push(Statement::Assign {
            place: frame_slot(frame, depth),
            rvalue: Rvalue::Use(copy_local(local)),
        });
    }
    for (staged, arg) in staged_args
        .iter()
        .copied()
        .zip(plan.call.args.iter().cloned())
    {
        call_block.statements.push(Statement::Assign {
            place: Place::Local(staged),
            rvalue: Rvalue::Use(arg),
        });
    }
    call_block.statements.push(assign_i32_binary(
        depth,
        MirBinaryOp::Add,
        copy_local(depth),
        const_i32(1),
    ));
    for (param, staged) in plan.params.iter().copied().zip(staged_args.iter().copied()) {
        call_block.statements.push(Statement::Assign {
            place: Place::Local(param),
            rvalue: Rvalue::Use(copy_local(staged)),
        });
    }
    call_block.terminator = Terminator::Goto(old_entry);

    for block_id in original_blocks {
        let Some(block) = function.blocks.get_mut(block_id) else {
            return Err(CompileError::new(
                "internal error: missing structural recursion return block",
            ));
        };
        let Terminator::Return(Some(value)) = &block.terminator else {
            continue;
        };
        let value = value.clone();
        block.statements.push(Statement::Assign {
            place: Place::Local(return_value),
            rvalue: Rvalue::Use(value),
        });
        block.terminator = Terminator::Goto(unwind);
    }

    function.blocks.push(BasicBlock::switch_bool(
        vec![assign_i32_binary(
            has_parent,
            MirBinaryOp::Ne,
            copy_local(depth),
            const_i32(0),
        )],
        copy_local(has_parent),
        final_return,
        restore,
    ));
    let mut restore_statements = vec![assign_i32_binary(
        depth,
        MirBinaryOp::Sub,
        copy_local(depth),
        const_i32(1),
    )];
    for (local, frame) in plan
        .frame_locals
        .iter()
        .copied()
        .zip(frames.iter().copied())
    {
        restore_statements.push(Statement::Assign {
            place: Place::Local(local),
            rvalue: Rvalue::Use(Operand::Copy(Box::new(frame_slot(frame, depth)))),
        });
    }
    let Place::Local(destination) = &plan.call.destination.as_ref().ok_or_else(|| {
        CompileError::new("internal error: missing structural recursion destination")
    })?
    else {
        return Err(CompileError::new(
            "internal error: non-local structural recursion destination",
        ));
    };
    restore_statements.push(Statement::Assign {
        place: Place::Local(*destination),
        rvalue: Rvalue::Use(copy_local(return_value)),
    });
    function
        .blocks
        .push(BasicBlock::goto(restore_statements, plan.call.target));
    function.blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(return_value))),
    });
    function.blocks.push(BasicBlock::goto(
        vec![assign_i32_const(depth, 0)],
        old_entry,
    ));
    function.entry = prologue;
    Ok(())
}

fn frame_slot(frame: LocalId, depth: LocalId) -> Place {
    Place::Index {
        base: Box::new(Place::Local(frame)),
        index: copy_local(depth),
        stride: 1,
        element: ScalarType::I32,
    }
}
