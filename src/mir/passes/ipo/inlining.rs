use std::collections::{BTreeMap, BTreeSet};

use crate::error::CompileError;
use crate::hir::{ConstValue, ScalarType};
use crate::mir::analysis::scev::ScevAnalysis;
use crate::mir::analysis::{Cfg, DominatorTree, LoopInfo, NaturalLoop};
use crate::mir::core::cfg::terminator_successors;
use crate::mir::core::expr::place_root_local;
use crate::mir::core::loop_shape::unique_goto_preheader;
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::framework::{ChangeSet, PassInfo};
use crate::mir::{
    BasicBlock, BasicBlockId, LocalDecl, LocalId, MirBinaryOp, MirFunction, MirProgram, MirType,
    Operand, Place, Rvalue, Statement, Terminator,
};

pub struct InlineSmall;
/// Partially inlines cheap recursive base-case guards at proven-hot loop calls.
pub struct InlineRecursiveGuards;
pub struct InlineSelfRecursiveOnce;

const MAX_INLINE_BLOCKS: usize = 64;
const MAX_INLINE_STATEMENTS: usize = 640;
const MAX_INLINE_ROUNDS: usize = 8;
const MAX_CALLER_BLOCKS_AFTER_INLINE: usize = 128;
const MAX_CALLER_STATEMENTS_AFTER_INLINE: usize = 1600;
const LARGE_CALLER_STATEMENTS: usize = 512;
const MAX_LOOP_CALLEE_STATEMENTS_IN_LARGE_CALLER: usize = 160;
const MAX_TINY_LEAF_STATEMENTS: usize = 6;
const MAX_TINY_LEAF_CALLER_BLOCKS_AFTER_INLINE: usize = 256;
const MAX_TINY_LEAF_CALLER_STATEMENTS_AFTER_INLINE: usize = 4096;
const MAX_RECURSIVE_GUARD_BLOCKS: usize = 2;
const MAX_RECURSIVE_GUARD_STATEMENTS: usize = 8;
const MAX_RECURSIVE_GUARD_PARAMS: usize = 8;
const MAX_RECURSIVE_GUARD_SITES: usize = 2;
const MAX_RECURSIVE_GUARD_ADDED_BLOCKS: usize = 10;
const MAX_RECURSIVE_GUARD_ADDED_LOCALS: usize = 32;
const MAX_RECURSIVE_GUARD_ADDED_STATEMENTS: usize = 32;
const MAX_RECURSIVE_GUARD_FUNCTION_LOCALS: usize = 256;
const RECURSIVE_GUARD_STATEMENT_COST: usize = 4;
const MAX_SELF_RECURSIVE_INLINE_BLOCKS: usize = 16;
const MAX_SELF_RECURSIVE_INLINE_STATEMENTS: usize = 96;
const MAX_SELF_RECURSIVE_INLINE_SITES_IN_SEED: usize = 2;
const MAX_SELF_RECURSIVE_INLINE_SITES_PER_ROUND: usize = 4;
const MAX_SELF_RECURSIVE_INLINE_ROUNDS: usize = 2;
const MAX_SELF_RECURSIVE_BLOCKS_AFTER_INLINE: usize = 96;
const MAX_SELF_RECURSIVE_STATEMENTS_AFTER_INLINE: usize = 768;

#[derive(Clone)]
struct InlineSite {
    block: BasicBlockId,
    args: Vec<Operand>,
    destination: Option<Place>,
    target: BasicBlockId,
}

#[derive(Clone)]
struct RecursiveGuardStep {
    block: BasicBlockId,
    base_on_true: bool,
    base_value: Option<Operand>,
}

struct RecursiveGuardPlan {
    steps: Vec<RecursiveGuardStep>,
    body_entry: BasicBlockId,
}

impl MirPass for InlineSmall {
    fn info(&self) -> PassInfo {
        PassInfo::new("small-function-inlining")
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        let inlined_calls = inline_small_program(program)?;
        ctx.stats
            .inc(self.info().name, "inlined_calls", inlined_calls);
        Ok(ChangeSet::cfg()
            .union(ChangeSet::locals())
            .preserved_if(inlined_calls != 0))
    }
}

impl MirPass for InlineRecursiveGuards {
    fn info(&self) -> PassInfo {
        PassInfo::disabled_by(
            "recursive-guard-partial-inlining",
            "STARLIGHT_DISABLE_RECURSIVE_GUARD_INLINE",
        )
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        let mut changed_functions = 0usize;
        let mut inlined_guards = 0usize;
        let mut rejected_profitable_full_inline = 0usize;
        let mut rejected_repeated_call_proof = 0usize;
        let mut rejected_growth = 0usize;
        let mut rejected_shape = 0usize;

        for function in &mut program.functions {
            let all_sites = self_recursive_inline_sites(function);
            if all_sites.is_empty() {
                continue;
            }
            if self_recursive_seed_is_profitable(function, &all_sites) {
                rejected_profitable_full_inline += 1;
                continue;
            }

            let seed = function.clone();
            let Some(plan) = recursive_guard_plan(&seed) else {
                rejected_shape += 1;
                continue;
            };
            let cfg = Cfg::new(&seed);
            let doms = DominatorTree::new(&seed, &cfg);
            let loops = LoopInfo::new(&seed, &cfg, &doms);
            let scev = ScevAnalysis::new_with_loop_info(&seed, &cfg, &loops);
            let sites = all_sites
                .into_iter()
                .filter(|site| !recursive_call_has_guard_wrapper(&seed, site))
                .filter(|site| {
                    recursive_call_is_proven_profitable(
                        &seed, &cfg, &doms, &loops, &scev, &plan, site,
                    )
                })
                .take(MAX_RECURSIVE_GUARD_SITES + 1)
                .collect::<Vec<_>>();
            if sites.is_empty() {
                rejected_repeated_call_proof += 1;
                continue;
            }
            if sites.len() > MAX_RECURSIVE_GUARD_SITES
                || !recursive_guard_growth_is_bounded(function, &seed, &plan, &sites)
            {
                rejected_growth += 1;
                continue;
            }
            let function_inlined = inline_recursive_guard_sites(function, &seed, &plan, &sites)?;
            if function_inlined != 0 {
                changed_functions += 1;
                inlined_guards += function_inlined;
            }
        }

        ctx.stats
            .inc(self.info().name, "changed_functions", changed_functions);
        ctx.stats
            .inc(self.info().name, "inlined_guards", inlined_guards);
        ctx.stats.inc(
            self.info().name,
            "rejected_profitable_full_inline",
            rejected_profitable_full_inline,
        );
        ctx.stats.inc(
            self.info().name,
            "rejected_repeated_call_proof",
            rejected_repeated_call_proof,
        );
        ctx.stats
            .inc(self.info().name, "rejected_growth", rejected_growth);
        ctx.stats
            .inc(self.info().name, "rejected_shape", rejected_shape);
        Ok(ChangeSet::cfg()
            .union(ChangeSet::locals())
            .preserved_if(inlined_guards != 0))
    }
}

impl MirPass for InlineSelfRecursiveOnce {
    fn info(&self) -> PassInfo {
        PassInfo::new("self-recursive-inlining")
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        let mut changed_functions = 0usize;
        let mut inlined_calls = 0usize;
        for function in &mut program.functions {
            let function_inlined = inline_self_recursive_bounded(function)?;
            if function_inlined != 0 {
                changed_functions += 1;
                inlined_calls += function_inlined;
            }
        }
        ctx.stats
            .inc(self.info().name, "changed_functions", changed_functions);
        ctx.stats
            .inc(self.info().name, "inlined_calls", inlined_calls);
        Ok(ChangeSet::cfg()
            .union(ChangeSet::locals())
            .preserved_if(inlined_calls != 0))
    }
}

fn inline_small_program(program: &mut MirProgram) -> Result<usize, CompileError> {
    let mut total_inlined = 0usize;
    for _ in 0..MAX_INLINE_ROUNDS {
        let call_graph = collect_call_graph(program);
        let candidates = program
            .functions
            .iter()
            .filter(|function| is_inline_candidate(function, &call_graph))
            .map(|function| (function.symbol.raw(), function.clone()))
            .collect::<BTreeMap<_, _>>();

        if candidates.is_empty() {
            break;
        }

        let mut round_inlined = 0usize;
        for function in &mut program.functions {
            round_inlined += inline_function(function, &candidates)?;
        }
        if round_inlined == 0 {
            break;
        }
        total_inlined += round_inlined;
    }
    Ok(total_inlined)
}

fn inline_function(
    function: &mut MirFunction,
    candidates: &BTreeMap<u32, MirFunction>,
) -> Result<usize, CompileError> {
    let mut inlined = 0usize;
    let block_ids = function.blocks.ids().collect::<Vec<_>>();
    for block_id in block_ids {
        let terminator = function
            .blocks
            .get(block_id)
            .map(|block| block.terminator.clone());
        let Some(Terminator::Call {
            callee,
            args,
            destination,
            target,
        }) = terminator
        else {
            continue;
        };
        if callee == function.symbol {
            continue;
        }
        let Some(callee_function) = candidates.get(&callee.raw()) else {
            continue;
        };
        if !inline_call_is_profitable(function, callee_function) {
            continue;
        }
        inline_call(
            function,
            block_id,
            callee_function,
            &args,
            destination.as_ref(),
            target,
        )?;
        inlined += 1;
    }
    Ok(inlined)
}

fn recursive_guard_plan(function: &MirFunction) -> Option<RecursiveGuardPlan> {
    let mut known_locals = function
        .locals
        .iter()
        .filter(|(_, local)| local.kind == crate::mir::LocalKind::Param)
        .map(|(local_id, _)| local_id.raw())
        .collect::<BTreeSet<_>>();
    let mut current = function.entry;
    let mut total_statements = 0usize;
    let mut steps = Vec::new();

    while steps.len() < MAX_RECURSIVE_GUARD_BLOCKS {
        let Some(block) = function.blocks.get(current) else {
            return None;
        };
        let mut block_known = known_locals.clone();
        if !guard_statements_are_pure(function, &block.statements, &mut block_known) {
            break;
        }
        total_statements += block.statements.len();
        if total_statements > MAX_RECURSIVE_GUARD_STATEMENTS {
            return None;
        }

        let Terminator::SwitchBool {
            discr,
            false_target,
            true_target,
        } = &block.terminator
        else {
            break;
        };
        if !guard_operand_is_known(discr, &block_known) || false_target == true_target {
            return None;
        }

        let false_return = direct_guard_return(function, *false_target, &block_known);
        let true_return = direct_guard_return(function, *true_target, &block_known);
        let (continue_target, base_on_true, base_value) = match (false_return, true_return) {
            (Some(value), None) => (*true_target, false, value),
            (None, Some(value)) => (*false_target, true, value),
            (Some(_), Some(_)) | (None, None) => break,
        };

        steps.push(RecursiveGuardStep {
            block: current,
            base_on_true,
            base_value,
        });
        known_locals = block_known;
        current = continue_target;
    }

    (!steps.is_empty()).then_some(RecursiveGuardPlan {
        steps,
        body_entry: current,
    })
}

fn recursive_call_is_proven_profitable(
    function: &MirFunction,
    cfg: &Cfg,
    doms: &DominatorTree,
    loops: &LoopInfo,
    scev: &ScevAnalysis,
    plan: &RecursiveGuardPlan,
    site: &InlineSite,
) -> bool {
    let guard_cost = function
        .locals
        .iter()
        .filter(|(_, local)| local.kind == crate::mir::LocalKind::Param)
        .count()
        .saturating_add(plan.steps.len())
        .saturating_add(
            plan.steps
                .iter()
                .filter_map(|step| function.blocks.get(step.block))
                .map(|block| block.statements.len())
                .sum::<usize>()
                .saturating_mul(RECURSIVE_GUARD_STATEMENT_COST),
        );
    loops.loops.iter().any(|natural_loop| {
        // Legality/profit invariant: membership plus dominance of the unique
        // latch makes the site execute on every completed iteration. Allowing
        // only the canonical header exit rules out break/return paths that
        // would invalidate the constant trip proof below.
        if !natural_loop.blocks.contains(&site.block)
            || loops
                .loops
                .iter()
                .filter(|candidate| candidate.header == natural_loop.header)
                .count()
                != 1
            || !doms.dominates(site.block, natural_loop.latch)
            || !loop_has_only_header_exit(function, natural_loop)
            || !body_entry_must_reach_loop(function, plan.body_entry, natural_loop.header)
        {
            return false;
        }
        let Some(repeated_calls) = counted_loop_repeated_calls(function, cfg, natural_loop, scev)
        else {
            return false;
        };
        // PERF: A terminating recursive tree whose internal nodes execute R
        // copies of this must-call loop site has at least R-1 base leaves per
        // internal node, even if every internal-child edge uses this site.
        // Charge parameter freezing plus one branch per guard. Four machine
        // instructions per cheap MIR rvalue covers small-immediate setup plus
        // compare/boolean normalization on RV64GC. This is deliberately
        // stricter than final copy propagation. For 03_sort, R=15 and the
        // conservative margin is 28-18 instructions.
        repeated_calls
            .checked_sub(1)
            .and_then(|base_leaves| base_leaves.checked_mul(2))
            .is_some_and(|saved_call_edges| saved_call_edges > guard_cost)
    })
}

fn body_entry_must_reach_loop(
    function: &MirFunction,
    body_entry: BasicBlockId,
    loop_header: BasicBlockId,
) -> bool {
    // Every non-base activation starts at `body_entry`. Reject if any CFG path
    // can return before the profitable loop; otherwise every terminating
    // non-base activation contributes the proven repeated recursive calls.
    // A closed non-terminating cycle is harmless to this cost proof because it
    // reaches neither the transformed call site nor a completed call tree.
    let mut pending = vec![body_entry];
    let mut visited = BTreeSet::new();
    while let Some(block_id) = pending.pop() {
        if block_id == loop_header || !visited.insert(block_id.raw()) {
            continue;
        }
        let Some(block) = function.blocks.get(block_id) else {
            return false;
        };
        if matches!(
            block.terminator,
            Terminator::Return(_) | Terminator::Unreachable
        ) {
            return false;
        }
        pending.extend(terminator_successors(&block.terminator));
    }
    true
}

fn loop_has_only_header_exit(function: &MirFunction, natural_loop: &NaturalLoop) -> bool {
    natural_loop.blocks.iter().all(|block_id| {
        let Some(block) = function.blocks.get(*block_id) else {
            return false;
        };
        if matches!(
            block.terminator,
            Terminator::Return(_) | Terminator::Unreachable
        ) {
            return false;
        }
        terminator_successors(&block.terminator)
            .into_iter()
            .all(|successor| {
                natural_loop.blocks.contains(&successor) || *block_id == natural_loop.header
            })
    })
}

fn counted_loop_repeated_calls(
    function: &MirFunction,
    cfg: &Cfg,
    natural_loop: &NaturalLoop,
    scev: &ScevAnalysis,
) -> Option<usize> {
    let Some((induction, upper_bound)) = canonical_lt_loop_bound(function, natural_loop) else {
        return None;
    };
    // An indirect store to an addressed induction local can invalidate both
    // SCEV's start and the exact trip count without an explicit local def.
    if local_address_is_taken(function, induction) {
        return None;
    }
    let Some(add_rec) = scev.add_rec(natural_loop.header, induction) else {
        return None;
    };
    if add_rec.latch != natural_loop.latch || add_rec.step != 1 {
        return None;
    }
    let Some(preheader) = unique_goto_preheader(function, cfg, natural_loop) else {
        return None;
    };
    let Some(start) = constant_local_at_block_end(function, cfg, preheader, induction) else {
        return None;
    };
    let repeated_calls = i64::from(upper_bound).checked_sub(i64::from(start))?;
    usize::try_from(repeated_calls)
        .ok()
        .filter(|calls| *calls >= 2)
}

fn canonical_lt_loop_bound(
    function: &MirFunction,
    natural_loop: &NaturalLoop,
) -> Option<(LocalId, i32)> {
    let header = function.blocks.get(natural_loop.header)?;
    let [
        Statement::Assign {
            place: Place::Local(comparison),
            rvalue:
                Rvalue::Binary {
                    op: MirBinaryOp::Lt,
                    lhs,
                    rhs: Operand::Const(ConstValue::I32(upper_bound)),
                    ty: ScalarType::I32,
                },
        },
    ] = header.statements.as_slice()
    else {
        return None;
    };
    let Operand::Copy(induction) = lhs else {
        return None;
    };
    let Place::Local(induction) = induction.as_ref() else {
        return None;
    };
    let Terminator::SwitchBool {
        discr: Operand::Copy(discr),
        false_target,
        true_target,
    } = &header.terminator
    else {
        return None;
    };
    if discr.as_ref() != &Place::Local(*comparison)
        || natural_loop.blocks.contains(false_target)
        || !natural_loop.blocks.contains(true_target)
    {
        return None;
    }
    Some((*induction, *upper_bound))
}

fn constant_local_at_block_end(
    function: &MirFunction,
    cfg: &Cfg,
    block: BasicBlockId,
    local: LocalId,
) -> Option<i32> {
    // LoopFirstGuardPeel puts a cloned increment in a new preheader reached
    // through the peeled call. SCEV intentionally leaves that start symbolic,
    // so trace only scalar definitions through unique predecessors. Any merge,
    // unknown definition, overflow, or potentially aliasing call rejects.
    let statement_count = function.blocks.get(block)?.statements.len();
    let mut visiting = BTreeSet::new();
    constant_local_before_statement(
        function,
        cfg,
        block,
        statement_count,
        local,
        &mut visiting,
        0,
    )
}

fn constant_local_before_statement(
    function: &MirFunction,
    cfg: &Cfg,
    block_id: BasicBlockId,
    statement_limit: usize,
    local: LocalId,
    visiting: &mut BTreeSet<(u32, usize, u32)>,
    depth: usize,
) -> Option<i32> {
    if depth > 24
        || local_address_is_taken(function, local)
        || !visiting.insert((block_id.raw(), statement_limit, local.raw()))
    {
        return None;
    }
    let block = function.blocks.get(block_id)?;
    for (index, statement) in block.statements[..statement_limit].iter().enumerate().rev() {
        let Statement::Assign {
            place: Place::Local(destination),
            rvalue,
        } = statement
        else {
            continue;
        };
        if *destination == local {
            return constant_i32_rvalue_before_statement(
                function,
                cfg,
                block_id,
                index,
                rvalue,
                visiting,
                depth + 1,
            );
        }
    }

    let [predecessor] = cfg.predecessors(block_id) else {
        return None;
    };
    let predecessor_block = function.blocks.get(*predecessor)?;
    if let Terminator::Call { destination, .. } = &predecessor_block.terminator {
        if matches!(destination, Some(Place::Local(destination)) if *destination == local) {
            return None;
        }
    }
    constant_local_before_statement(
        function,
        cfg,
        *predecessor,
        predecessor_block.statements.len(),
        local,
        visiting,
        depth + 1,
    )
}

fn constant_i32_rvalue_before_statement(
    function: &MirFunction,
    cfg: &Cfg,
    block: BasicBlockId,
    statement_index: usize,
    rvalue: &Rvalue,
    visiting: &mut BTreeSet<(u32, usize, u32)>,
    depth: usize,
) -> Option<i32> {
    match rvalue {
        Rvalue::Use(operand) => constant_i32_operand_before_statement(
            function,
            cfg,
            block,
            statement_index,
            operand,
            visiting,
            depth,
        ),
        Rvalue::Binary {
            op: MirBinaryOp::Add | MirBinaryOp::Sub,
            lhs,
            rhs,
            ty: ScalarType::I32,
        } => {
            let lhs = constant_i32_operand_before_statement(
                function,
                cfg,
                block,
                statement_index,
                lhs,
                visiting,
                depth,
            )?;
            let rhs = constant_i32_operand_before_statement(
                function,
                cfg,
                block,
                statement_index,
                rhs,
                visiting,
                depth,
            )?;
            match rvalue {
                Rvalue::Binary {
                    op: MirBinaryOp::Add,
                    ..
                } => lhs.checked_add(rhs),
                Rvalue::Binary {
                    op: MirBinaryOp::Sub,
                    ..
                } => lhs.checked_sub(rhs),
                _ => None,
            }
        }
        Rvalue::Unary { .. }
        | Rvalue::Binary { .. }
        | Rvalue::Cast { .. }
        | Rvalue::AddressOf(_)
        | Rvalue::Load(_) => None,
    }
}

fn constant_i32_operand_before_statement(
    function: &MirFunction,
    cfg: &Cfg,
    block: BasicBlockId,
    statement_index: usize,
    operand: &Operand,
    visiting: &mut BTreeSet<(u32, usize, u32)>,
    depth: usize,
) -> Option<i32> {
    match operand {
        Operand::Const(ConstValue::I32(value)) => Some(*value),
        Operand::Copy(place) | Operand::Move(place) => {
            let Place::Local(local) = place.as_ref() else {
                return None;
            };
            constant_local_before_statement(
                function,
                cfg,
                block,
                statement_index,
                *local,
                visiting,
                depth + 1,
            )
        }
        Operand::Const(ConstValue::F32(_)) => None,
    }
}

fn local_address_is_taken(function: &MirFunction, local: LocalId) -> bool {
    function.blocks.iter().any(|(_, block)| {
        block.statements.iter().any(|statement| {
            matches!(
                statement,
                Statement::Assign {
                    rvalue: Rvalue::AddressOf(place),
                    ..
                } if place_root_local(place) == Some(local)
            )
        })
    })
}

fn recursive_call_has_guard_wrapper(function: &MirFunction, site: &InlineSite) -> bool {
    let Some(call_block) = function.blocks.get(site.block) else {
        return false;
    };
    if !call_block.statements.is_empty() {
        return false;
    }

    let predecessors = function
        .blocks
        .iter()
        .filter_map(|(block_id, block)| {
            terminator_successors(&block.terminator)
                .contains(&site.block)
                .then_some(block_id)
        })
        .collect::<Vec<_>>();
    let [guard_block_id] = predecessors.as_slice() else {
        return false;
    };
    let Some(guard_block) = function.blocks.get(*guard_block_id) else {
        return false;
    };
    let Terminator::SwitchBool {
        false_target,
        true_target,
        ..
    } = &guard_block.terminator
    else {
        return false;
    };
    let base_block_id = match (*false_target == site.block, *true_target == site.block) {
        (true, false) => *true_target,
        (false, true) => *false_target,
        (true, true) | (false, false) => return false,
    };
    let Some(base_block) = function.blocks.get(base_block_id) else {
        return false;
    };
    let base_value_is_valid = match (&site.destination, base_block.statements.as_slice()) {
        (None, statements) => statements.is_empty(),
        (
            Some(destination),
            [
                Statement::Assign {
                    place,
                    rvalue: Rvalue::Use(_),
                },
            ],
        ) => place == destination,
        (Some(_), _) => false,
    };
    base_value_is_valid
        && matches!(base_block.terminator, Terminator::Goto(target) if target == site.target)
}

fn recursive_guard_growth_is_bounded(
    function: &MirFunction,
    seed: &MirFunction,
    plan: &RecursiveGuardPlan,
    sites: &[InlineSite],
) -> bool {
    let params = seed
        .locals
        .iter()
        .filter(|(_, local)| local.kind == crate::mir::LocalKind::Param)
        .count();
    if params > MAX_RECURSIVE_GUARD_PARAMS {
        return false;
    }
    let guard_statements = plan
        .steps
        .iter()
        .filter_map(|step| seed.blocks.get(step.block))
        .map(|block| block.statements.len())
        .sum::<usize>();
    let base_assignments = plan
        .steps
        .iter()
        .filter(|step| step.base_value.is_some())
        .count();
    let Some(added_blocks) = plan
        .steps
        .len()
        .checked_mul(2)
        .and_then(|blocks| blocks.checked_add(1))
        .and_then(|blocks| blocks.checked_mul(sites.len()))
    else {
        return false;
    };
    let Some(added_locals) = params
        .checked_add(guard_statements)
        .and_then(|locals| locals.checked_mul(sites.len()))
    else {
        return false;
    };
    let Some(added_statements) = params
        .checked_add(guard_statements)
        .and_then(|statements| statements.checked_add(base_assignments))
        .and_then(|statements| statements.checked_mul(sites.len()))
    else {
        return false;
    };

    added_blocks <= MAX_RECURSIVE_GUARD_ADDED_BLOCKS
        && added_locals <= MAX_RECURSIVE_GUARD_ADDED_LOCALS
        && added_statements <= MAX_RECURSIVE_GUARD_ADDED_STATEMENTS
        && function.blocks.len().saturating_add(added_blocks)
            <= MAX_SELF_RECURSIVE_BLOCKS_AFTER_INLINE
        && function.locals.len().saturating_add(added_locals) <= MAX_RECURSIVE_GUARD_FUNCTION_LOCALS
        && function_statement_count(function).saturating_add(added_statements)
            <= MAX_SELF_RECURSIVE_STATEMENTS_AFTER_INLINE
}

fn guard_statements_are_pure(
    function: &MirFunction,
    statements: &[Statement],
    known_locals: &mut BTreeSet<u32>,
) -> bool {
    for statement in statements {
        let Statement::Assign {
            place: Place::Local(dst),
            rvalue,
        } = statement
        else {
            return false;
        };
        let Some(local) = function.locals.get(*dst) else {
            return false;
        };
        if local.object.is_some()
            || local.ty != MirType::I32
            || !guard_rvalue_is_cheap(rvalue, known_locals)
        {
            return false;
        }
        known_locals.insert(dst.raw());
    }
    true
}

fn guard_rvalue_is_cheap(rvalue: &Rvalue, known_locals: &BTreeSet<u32>) -> bool {
    match rvalue {
        Rvalue::Use(operand) => guard_operand_is_known(operand, known_locals),
        Rvalue::Unary {
            arg,
            ty: ScalarType::I32,
            ..
        } => guard_operand_is_known(arg, known_locals),
        Rvalue::Binary {
            op:
                MirBinaryOp::Or
                | MirBinaryOp::And
                | MirBinaryOp::Eq
                | MirBinaryOp::Ne
                | MirBinaryOp::Lt
                | MirBinaryOp::Le
                | MirBinaryOp::Gt
                | MirBinaryOp::Ge
                | MirBinaryOp::Add
                | MirBinaryOp::Sub
                | MirBinaryOp::BitAnd
                | MirBinaryOp::BitOr
                | MirBinaryOp::BitXor
                | MirBinaryOp::Shl
                | MirBinaryOp::Shr,
            lhs,
            rhs,
            ty: ScalarType::I32,
        } => guard_operand_is_known(lhs, known_locals) && guard_operand_is_known(rhs, known_locals),
        // The profitability proof charges one instruction per guard rvalue.
        // Reject multiply/divide/remainder and all FP/cast forms rather than
        // hiding their BOOM latency behind that deliberately simple bound.
        Rvalue::Unary { .. }
        | Rvalue::Binary { .. }
        | Rvalue::Cast { .. }
        | Rvalue::AddressOf(_)
        | Rvalue::Load(_) => false,
    }
}

fn guard_operand_is_known(operand: &Operand, known_locals: &BTreeSet<u32>) -> bool {
    match operand {
        // Keep the one-MIR-op/one-machine-op profitability charge valid.
        // Larger immediates and all FP constants may require materialization.
        Operand::Const(ConstValue::I32(value)) => (-2048..=2047).contains(value),
        Operand::Const(ConstValue::F32(_)) => false,
        Operand::Copy(place) => {
            matches!(place.as_ref(), Place::Local(local) if known_locals.contains(&local.raw()))
        }
        // Replaying a guard before a residual call must not consume a moved
        // value twice. Call arguments are materialized separately below, but
        // callee-internal moves remain outside this deliberately strict shape.
        Operand::Move(_) => false,
    }
}

fn direct_guard_return(
    function: &MirFunction,
    block_id: BasicBlockId,
    known_locals: &BTreeSet<u32>,
) -> Option<Option<Operand>> {
    let block = function.blocks.get(block_id)?;
    if !block.statements.is_empty() {
        return None;
    }
    let Terminator::Return(value) = &block.terminator else {
        return None;
    };
    if value
        .as_ref()
        .is_some_and(|value| !guard_operand_is_known(value, known_locals))
    {
        return None;
    }
    Some(value.clone())
}

fn inline_recursive_guard_sites(
    function: &mut MirFunction,
    seed: &MirFunction,
    plan: &RecursiveGuardPlan,
    sites: &[InlineSite],
) -> Result<usize, CompileError> {
    // PERF: For branching recursion, base leaves outnumber internal nodes.
    // Clone only the bounded pure entry guards so those leaves bypass the ABI
    // call/return path; non-base edges retain the original function and frame.
    // On 03_sort, 93.75% of calls are base leaves: each bypass removes two ABI
    // moves plus call/ret, while a non-base edge repeats four final guard
    // instructions. The accepted rewrite grows final RV64GC text by only 20 B.
    let mut inlined = 0usize;
    for site in sites {
        if !guard_returns_match_destination(plan, site.destination.as_ref()) {
            continue;
        }
        inline_recursive_guard_site(function, seed, plan, site)?;
        inlined += 1;
    }
    Ok(inlined)
}

fn guard_returns_match_destination(plan: &RecursiveGuardPlan, destination: Option<&Place>) -> bool {
    plan.steps.iter().all(|step| match &step.base_value {
        Some(_) => destination.is_some(),
        None => destination.is_none(),
    })
}

fn inline_recursive_guard_site(
    caller: &mut MirFunction,
    seed: &MirFunction,
    plan: &RecursiveGuardPlan,
    site: &InlineSite,
) -> Result<(), CompileError> {
    let params = seed
        .locals
        .iter()
        .filter(|(_, local)| local.kind == crate::mir::LocalKind::Param)
        .collect::<Vec<_>>();
    if params.len() != site.args.len() {
        return Err(CompileError::new(
            "internal error: recursive guard argument count does not match params",
        ));
    }

    let mut local_map = BTreeMap::<u32, LocalId>::new();
    let mut parameter_assignments = Vec::with_capacity(params.len());
    let mut residual_args = Vec::with_capacity(params.len());
    for ((param_id, param), arg) in params.into_iter().zip(site.args.iter()) {
        let mapped = caller.locals.push(clone_inline_local(param));
        local_map.insert(param_id.raw(), mapped);
        parameter_assignments.push(Statement::Assign {
            place: Place::Local(mapped),
            rvalue: Rvalue::Use(arg.clone()),
        });
        residual_args.push(Operand::Copy(Box::new(Place::Local(mapped))));
    }

    let guard_blocks = plan
        .steps
        .iter()
        .map(|_| push_unreachable_block(caller))
        .collect::<Vec<_>>();
    let base_blocks = plan
        .steps
        .iter()
        .map(|_| push_unreachable_block(caller))
        .collect::<Vec<_>>();
    let residual_block = push_unreachable_block(caller);

    for (index, step) in plan.steps.iter().enumerate() {
        let Some(seed_block) = seed.blocks.get(step.block) else {
            return Err(CompileError::new(
                "internal error: missing recursive guard seed block",
            ));
        };
        let mut statements = Vec::with_capacity(seed_block.statements.len());
        for statement in &seed_block.statements {
            statements.push(map_guard_statement(
                statement,
                seed,
                caller,
                &mut local_map,
            )?);
        }
        let Terminator::SwitchBool { discr, .. } = &seed_block.terminator else {
            return Err(CompileError::new(
                "internal error: recursive guard seed lost switch",
            ));
        };
        let discr = map_guard_operand(discr, &local_map)?;
        let continue_block = guard_blocks
            .get(index + 1)
            .copied()
            .unwrap_or(residual_block);
        let terminator = if step.base_on_true {
            Terminator::SwitchBool {
                discr,
                false_target: continue_block,
                true_target: base_blocks[index],
            }
        } else {
            Terminator::SwitchBool {
                discr,
                false_target: base_blocks[index],
                true_target: continue_block,
            }
        };
        replace_block(
            caller,
            guard_blocks[index],
            BasicBlock {
                statements,
                terminator,
            },
        )?;

        let mut base_statements = Vec::new();
        if let (Some(value), Some(destination)) = (&step.base_value, &site.destination) {
            base_statements.push(Statement::Assign {
                place: destination.clone(),
                rvalue: Rvalue::Use(map_guard_operand(value, &local_map)?),
            });
        }
        replace_block(
            caller,
            base_blocks[index],
            BasicBlock {
                statements: base_statements,
                terminator: Terminator::Goto(site.target),
            },
        )?;
    }

    replace_block(
        caller,
        residual_block,
        BasicBlock {
            statements: Vec::new(),
            terminator: Terminator::Call {
                callee: seed.symbol,
                args: residual_args,
                destination: site.destination.clone(),
                target: site.target,
            },
        },
    )?;
    let Some(call_block) = caller.blocks.get_mut(site.block) else {
        return Err(CompileError::new(
            "internal error: missing recursive guard call block",
        ));
    };
    call_block.statements.extend(parameter_assignments);
    call_block.terminator = Terminator::Goto(guard_blocks[0]);
    Ok(())
}

fn push_unreachable_block(function: &mut MirFunction) -> BasicBlockId {
    function.blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Unreachable,
    })
}

fn replace_block(
    function: &mut MirFunction,
    block_id: BasicBlockId,
    block: BasicBlock,
) -> Result<(), CompileError> {
    let Some(destination) = function.blocks.get_mut(block_id) else {
        return Err(CompileError::new(
            "internal error: missing recursive guard destination block",
        ));
    };
    *destination = block;
    Ok(())
}

fn map_guard_statement(
    statement: &Statement,
    seed: &MirFunction,
    caller: &mut MirFunction,
    local_map: &mut BTreeMap<u32, LocalId>,
) -> Result<Statement, CompileError> {
    let Statement::Assign {
        place: Place::Local(dst),
        rvalue,
    } = statement
    else {
        return Err(CompileError::new(
            "internal error: non-scalar statement in recursive guard",
        ));
    };
    let Some(local) = seed.locals.get(*dst) else {
        return Err(CompileError::new(
            "internal error: missing recursive guard local",
        ));
    };
    let mapped = caller.locals.push(clone_inline_local(local));
    let mapped_rvalue = map_guard_rvalue(rvalue, local_map)?;
    local_map.insert(dst.raw(), mapped);
    Ok(Statement::Assign {
        place: Place::Local(mapped),
        rvalue: mapped_rvalue,
    })
}

fn map_guard_rvalue(
    rvalue: &Rvalue,
    local_map: &BTreeMap<u32, LocalId>,
) -> Result<Rvalue, CompileError> {
    match rvalue {
        Rvalue::Use(operand) => Ok(Rvalue::Use(map_guard_operand(operand, local_map)?)),
        Rvalue::Unary { op, arg, ty } => Ok(Rvalue::Unary {
            op: *op,
            arg: map_guard_operand(arg, local_map)?,
            ty: *ty,
        }),
        Rvalue::Binary { op, lhs, rhs, ty } => Ok(Rvalue::Binary {
            op: *op,
            lhs: map_guard_operand(lhs, local_map)?,
            rhs: map_guard_operand(rhs, local_map)?,
            ty: *ty,
        }),
        Rvalue::Cast { arg, from, to } => Ok(Rvalue::Cast {
            arg: map_guard_operand(arg, local_map)?,
            from: *from,
            to: *to,
        }),
        Rvalue::AddressOf(_) | Rvalue::Load(_) => Err(CompileError::new(
            "internal error: impure rvalue in recursive guard",
        )),
    }
}

fn map_guard_operand(
    operand: &Operand,
    local_map: &BTreeMap<u32, LocalId>,
) -> Result<Operand, CompileError> {
    match operand {
        Operand::Const(value) => Ok(Operand::Const(*value)),
        Operand::Copy(place) => {
            let Place::Local(local) = place.as_ref() else {
                return Err(CompileError::new(
                    "internal error: non-local operand in recursive guard",
                ));
            };
            let Some(mapped) = local_map.get(&local.raw()).copied() else {
                return Err(CompileError::new(
                    "internal error: unmapped recursive guard operand",
                ));
            };
            Ok(Operand::Copy(Box::new(Place::Local(mapped))))
        }
        Operand::Move(_) => Err(CompileError::new(
            "internal error: move operand in recursive guard",
        )),
    }
}

fn inline_self_recursive_bounded(function: &mut MirFunction) -> Result<usize, CompileError> {
    let seed_sites = self_recursive_inline_sites(function);
    if !self_recursive_seed_is_profitable(function, &seed_sites) {
        return Ok(0);
    }

    // Reuse the original frame as the seed. Inlining the already-expanded
    // function would square the body size instead of deepening one level.
    let seed = function.clone();
    let seed_statements = function_statement_count(&seed);
    let mut inlined = 0usize;
    for _ in 0..MAX_SELF_RECURSIVE_INLINE_ROUNDS {
        let sites = self_recursive_inline_sites(function);
        if sites.is_empty() {
            break;
        }
        let sites = sites
            .into_iter()
            .take(MAX_SELF_RECURSIVE_INLINE_SITES_PER_ROUND)
            .collect::<Vec<_>>();
        if !self_recursive_round_is_profitable(function, &seed, seed_statements, sites.len()) {
            break;
        }
        for site in sites {
            inline_call(
                function,
                site.block,
                &seed,
                &site.args,
                site.destination.as_ref(),
                site.target,
            )?;
            inlined += 1;
        }
    }
    Ok(inlined)
}

fn self_recursive_inline_sites(function: &MirFunction) -> Vec<InlineSite> {
    function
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
            (*callee == function.symbol).then(|| InlineSite {
                block: block_id,
                args: args.clone(),
                destination: destination.clone(),
                target: *target,
            })
        })
        .collect()
}

fn self_recursive_seed_is_profitable(function: &MirFunction, sites: &[InlineSite]) -> bool {
    if sites.is_empty() || sites.len() > MAX_SELF_RECURSIVE_INLINE_SITES_IN_SEED {
        return false;
    }
    if function.blocks.len() > MAX_SELF_RECURSIVE_INLINE_BLOCKS {
        return false;
    }
    if function
        .locals
        .iter()
        .any(|(_, local)| local.object.is_some())
    {
        return false;
    }
    if function_has_memory_write(function) || function_calls_non_self(function) {
        return false;
    }

    let statements = function_statement_count(function);
    if statements > MAX_SELF_RECURSIVE_INLINE_STATEMENTS {
        return false;
    }
    self_recursive_round_is_profitable(function, function, statements, sites.len())
}

fn self_recursive_round_is_profitable(
    function: &MirFunction,
    seed: &MirFunction,
    seed_statements: usize,
    site_count: usize,
) -> bool {
    if site_count == 0 || site_count > MAX_SELF_RECURSIVE_INLINE_SITES_PER_ROUND {
        return false;
    }
    let added_blocks = seed.blocks.len().saturating_mul(site_count);
    let added_statements = seed_statements.saturating_mul(site_count);
    function.blocks.len() + added_blocks <= MAX_SELF_RECURSIVE_BLOCKS_AFTER_INLINE
        && function_statement_count(function) + added_statements
            <= MAX_SELF_RECURSIVE_STATEMENTS_AFTER_INLINE
}

fn inline_call_is_profitable(caller: &MirFunction, callee: &MirFunction) -> bool {
    let caller_statements = function_statement_count(caller);
    let callee_statements = function_statement_count(callee);
    if is_tiny_leaf_candidate(callee, callee_statements) {
        return caller.blocks.len() + callee.blocks.len()
            <= MAX_TINY_LEAF_CALLER_BLOCKS_AFTER_INLINE
            && caller_statements + callee_statements
                <= MAX_TINY_LEAF_CALLER_STATEMENTS_AFTER_INLINE;
    }
    if caller.blocks.len() + callee.blocks.len() > MAX_CALLER_BLOCKS_AFTER_INLINE {
        return false;
    }
    if caller_statements + callee_statements > MAX_CALLER_STATEMENTS_AFTER_INLINE {
        return false;
    }
    if caller_statements > LARGE_CALLER_STATEMENTS
        && function_has_backedge(callee)
        && callee_statements > MAX_LOOP_CALLEE_STATEMENTS_IN_LARGE_CALLER
    {
        return false;
    }
    true
}

fn function_has_memory_write(function: &MirFunction) -> bool {
    function.blocks.iter().any(|(_, block)| {
        block.statements.iter().any(|statement| match statement {
            Statement::Assign { place, .. } => !matches!(place, Place::Local(_)),
            Statement::Store { .. } | Statement::ZeroInit { .. } => true,
        })
    })
}

fn function_calls_non_self(function: &MirFunction) -> bool {
    function.blocks.iter().any(|(_, block)| {
        matches!(
            block.terminator,
            Terminator::Call { callee, .. } if callee != function.symbol
        )
    })
}

fn is_tiny_leaf_candidate(function: &MirFunction, statement_count: usize) -> bool {
    if function.blocks.len() != 1 || statement_count > MAX_TINY_LEAF_STATEMENTS {
        return false;
    }
    if function
        .locals
        .iter()
        .any(|(_, local)| local.object.is_some())
    {
        return false;
    }
    let Some(block) = function.blocks.get(function.entry) else {
        return false;
    };
    if !terminator_is_tiny_leaf_return(&block.terminator) {
        return false;
    }
    block.statements.iter().all(statement_is_tiny_leaf_scalar)
}

fn terminator_is_tiny_leaf_return(terminator: &Terminator) -> bool {
    match terminator {
        Terminator::Return(None) | Terminator::Return(Some(Operand::Const(_))) => true,
        Terminator::Return(Some(Operand::Copy(place) | Operand::Move(place))) => {
            matches!(place.as_ref(), Place::Local(_))
        }
        Terminator::Goto(_)
        | Terminator::SwitchBool { .. }
        | Terminator::SwitchInt { .. }
        | Terminator::Call { .. }
        | Terminator::Unreachable => false,
    }
}

fn statement_is_tiny_leaf_scalar(statement: &Statement) -> bool {
    match statement {
        Statement::Assign { place, rvalue } => {
            matches!(place, Place::Local(_)) && rvalue_is_tiny_leaf_scalar(rvalue)
        }
        Statement::Store { .. } | Statement::ZeroInit { .. } => false,
    }
}

fn rvalue_is_tiny_leaf_scalar(rvalue: &Rvalue) -> bool {
    match rvalue {
        Rvalue::Use(operand) => operand_is_tiny_leaf_scalar(operand),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => operand_is_tiny_leaf_scalar(arg),
        Rvalue::Binary { lhs, rhs, .. } => {
            operand_is_tiny_leaf_scalar(lhs) && operand_is_tiny_leaf_scalar(rhs)
        }
        Rvalue::AddressOf(_) | Rvalue::Load(_) => false,
    }
}

fn operand_is_tiny_leaf_scalar(operand: &Operand) -> bool {
    match operand {
        Operand::Const(_) => true,
        Operand::Copy(place) | Operand::Move(place) => matches!(place.as_ref(), Place::Local(_)),
    }
}

fn inline_call(
    caller: &mut MirFunction,
    call_block: BasicBlockId,
    callee: &MirFunction,
    args: &[Operand],
    destination: Option<&Place>,
    continuation: BasicBlockId,
) -> Result<(), CompileError> {
    let mut local_map = BTreeMap::<u32, LocalId>::new();
    for (local_id, local) in callee.locals.iter() {
        let mapped = caller.locals.push(clone_inline_local(local));
        local_map.insert(local_id.raw(), mapped);
    }

    let mut block_map = BTreeMap::<u32, BasicBlockId>::new();
    for block_id in callee.blocks.ids() {
        let mapped = caller.blocks.push(BasicBlock {
            statements: Vec::new(),
            terminator: Terminator::Unreachable,
        });
        block_map.insert(block_id.raw(), mapped);
    }

    for (block_id, block) in callee.blocks.iter() {
        let mapped_id = mapped_block(&block_map, block_id)?;
        let mapped = if let Some(return_block) =
            map_return_block(block, &local_map, destination, continuation)?
        {
            return_block
        } else {
            BasicBlock {
                statements: block
                    .statements
                    .iter()
                    .map(|statement| map_statement(statement, &local_map))
                    .collect::<Result<Vec<_>, _>>()?,
                terminator: map_inline_terminator(&block.terminator, &local_map, &block_map)?,
            }
        };
        let Some(mapped_block) = caller.blocks.get_mut(mapped_id) else {
            return Err(CompileError::new(
                "internal error: missing inlined MIR block",
            ));
        };
        *mapped_block = mapped;
    }

    let entry = mapped_block(&block_map, callee.entry)?;
    let param_locals = callee
        .locals
        .iter()
        .filter(|(_, local)| local.kind == crate::mir::LocalKind::Param)
        .map(|(local_id, _)| mapped_local(&local_map, local_id))
        .collect::<Result<Vec<_>, _>>()?;
    if param_locals.len() != args.len() {
        return Err(CompileError::new(
            "internal error: inline argument count does not match callee params",
        ));
    }

    let Some(block) = caller.blocks.get_mut(call_block) else {
        return Err(CompileError::new(
            "internal error: missing call block during inline",
        ));
    };
    for (param, arg) in param_locals.into_iter().zip(args.iter()) {
        block.statements.push(Statement::Assign {
            place: Place::Local(param),
            rvalue: Rvalue::Use(arg.clone()),
        });
    }
    block.terminator = Terminator::Goto(entry);
    Ok(())
}

fn collect_call_graph(program: &MirProgram) -> BTreeMap<u32, Vec<u32>> {
    program
        .functions
        .iter()
        .map(|function| {
            let mut callees = Vec::new();
            for (_, block) in function.blocks.iter() {
                if let Terminator::Call { callee, .. } = block.terminator {
                    let callee = callee.raw();
                    if !callees.contains(&callee) {
                        callees.push(callee);
                    }
                }
            }
            (function.symbol.raw(), callees)
        })
        .collect()
}

fn is_inline_candidate(function: &MirFunction, call_graph: &BTreeMap<u32, Vec<u32>>) -> bool {
    if function.blocks.len() > MAX_INLINE_BLOCKS {
        return false;
    }
    if function_is_recursive(function.symbol.raw(), call_graph) {
        return false;
    }
    let mut statement_count = 0usize;
    for (_, block) in function.blocks.iter() {
        statement_count += block.statements.len();
        if statement_count > MAX_INLINE_STATEMENTS {
            return false;
        }
    }
    true
}

fn function_statement_count(function: &MirFunction) -> usize {
    function
        .blocks
        .iter()
        .map(|(_, block)| block.statements.len())
        .sum()
}

fn function_has_backedge(function: &MirFunction) -> bool {
    function.blocks.iter().any(|(block_id, block)| {
        terminator_successors(&block.terminator)
            .into_iter()
            .any(|successor| successor.raw() <= block_id.raw())
    })
}

fn function_is_recursive(symbol: u32, call_graph: &BTreeMap<u32, Vec<u32>>) -> bool {
    let mut stack = call_graph.get(&symbol).cloned().unwrap_or_default();
    let mut seen = BTreeSet::new();
    while let Some(callee) = stack.pop() {
        if callee == symbol {
            return true;
        }
        if !seen.insert(callee) {
            continue;
        }
        if let Some(next) = call_graph.get(&callee) {
            stack.extend(next.iter().copied());
        }
    }
    false
}

fn clone_inline_local(local: &LocalDecl) -> LocalDecl {
    LocalDecl {
        name: local.name.clone(),
        ty: local.ty,
        object: local.object.clone(),
        kind: match local.kind {
            crate::mir::LocalKind::Param | crate::mir::LocalKind::ReturnSlot => {
                crate::mir::LocalKind::Temp
            }
            other => other,
        },
    }
}

fn map_statement(
    statement: &Statement,
    local_map: &BTreeMap<u32, LocalId>,
) -> Result<Statement, CompileError> {
    match statement {
        Statement::Assign { place, rvalue } => Ok(Statement::Assign {
            place: map_place(place, local_map)?,
            rvalue: map_rvalue(rvalue, local_map)?,
        }),
        Statement::Store { address, value, ty } => Ok(Statement::Store {
            address: map_operand(address, local_map)?,
            value: map_operand(value, local_map)?,
            ty: *ty,
        }),
        Statement::ZeroInit {
            place,
            elements,
            element,
        } => Ok(Statement::ZeroInit {
            place: map_place(place, local_map)?,
            elements: *elements,
            element: *element,
        }),
    }
}

fn map_inline_terminator(
    terminator: &Terminator,
    local_map: &BTreeMap<u32, LocalId>,
    block_map: &BTreeMap<u32, BasicBlockId>,
) -> Result<Terminator, CompileError> {
    match terminator {
        Terminator::Goto(target) => Ok(Terminator::Goto(mapped_block(block_map, *target)?)),
        Terminator::SwitchBool {
            discr,
            false_target,
            true_target,
        } => Ok(Terminator::SwitchBool {
            discr: map_operand(discr, local_map)?,
            false_target: mapped_block(block_map, *false_target)?,
            true_target: mapped_block(block_map, *true_target)?,
        }),
        Terminator::SwitchInt {
            discr,
            cases,
            default_target,
        } => Ok(Terminator::SwitchInt {
            discr: map_operand(discr, local_map)?,
            cases: cases
                .iter()
                .map(|case| {
                    Ok(crate::mir::SwitchIntCase {
                        value: case.value,
                        target: mapped_block(block_map, case.target)?,
                    })
                })
                .collect::<Result<Vec<_>, CompileError>>()?,
            default_target: mapped_block(block_map, *default_target)?,
        }),
        Terminator::Call {
            callee,
            args,
            destination,
            target,
        } => Ok(Terminator::Call {
            callee: *callee,
            args: args
                .iter()
                .map(|arg| map_operand(arg, local_map))
                .collect::<Result<Vec<_>, _>>()?,
            destination: destination
                .as_ref()
                .map(|place| map_place(place, local_map))
                .transpose()?,
            target: mapped_block(block_map, *target)?,
        }),
        Terminator::Return(_) => Err(CompileError::new(
            "internal error: inline return must be handled by block rewrite",
        )),
        Terminator::Unreachable => Ok(Terminator::Unreachable),
    }
}

fn map_return_block(
    block: &BasicBlock,
    local_map: &BTreeMap<u32, LocalId>,
    destination: Option<&Place>,
    continuation: BasicBlockId,
) -> Result<Option<BasicBlock>, CompileError> {
    let Terminator::Return(value) = &block.terminator else {
        return Ok(None);
    };
    let mut mapped = BasicBlock {
        statements: block
            .statements
            .iter()
            .map(|statement| map_statement(statement, local_map))
            .collect::<Result<Vec<_>, _>>()?,
        terminator: Terminator::Goto(continuation),
    };
    if let (Some(destination), Some(value)) = (destination, value) {
        mapped.statements.push(Statement::Assign {
            place: destination.clone(),
            rvalue: Rvalue::Use(map_operand(value, local_map)?),
        });
    }
    Ok(Some(mapped))
}

fn map_rvalue(rvalue: &Rvalue, local_map: &BTreeMap<u32, LocalId>) -> Result<Rvalue, CompileError> {
    match rvalue {
        Rvalue::Use(operand) => Ok(Rvalue::Use(map_operand(operand, local_map)?)),
        Rvalue::Unary { op, arg, ty } => Ok(Rvalue::Unary {
            op: *op,
            arg: map_operand(arg, local_map)?,
            ty: *ty,
        }),
        Rvalue::Binary { op, lhs, rhs, ty } => Ok(Rvalue::Binary {
            op: *op,
            lhs: map_operand(lhs, local_map)?,
            rhs: map_operand(rhs, local_map)?,
            ty: *ty,
        }),
        Rvalue::Cast { arg, from, to } => Ok(Rvalue::Cast {
            arg: map_operand(arg, local_map)?,
            from: *from,
            to: *to,
        }),
        Rvalue::AddressOf(place) => Ok(Rvalue::AddressOf(map_place(place, local_map)?)),
        Rvalue::Load(place) => Ok(Rvalue::Load(map_place(place, local_map)?)),
    }
}

fn map_operand(
    operand: &Operand,
    local_map: &BTreeMap<u32, LocalId>,
) -> Result<Operand, CompileError> {
    match operand {
        Operand::Const(value) => Ok(Operand::Const(*value)),
        Operand::Copy(place) => Ok(Operand::Copy(Box::new(map_place(place, local_map)?))),
        Operand::Move(place) => Ok(Operand::Move(Box::new(map_place(place, local_map)?))),
    }
}

fn map_place(place: &Place, local_map: &BTreeMap<u32, LocalId>) -> Result<Place, CompileError> {
    match place {
        Place::Local(local) => Ok(Place::Local(mapped_local(local_map, *local)?)),
        Place::Global(symbol) => Ok(Place::Global(*symbol)),
        Place::Deref(local) => Ok(Place::Deref(mapped_local(local_map, *local)?)),
        Place::Index {
            base,
            index,
            stride,
            element,
        } => Ok(Place::Index {
            base: Box::new(map_place(base, local_map)?),
            index: map_operand(index, local_map)?,
            stride: *stride,
            element: *element,
        }),
    }
}

fn mapped_local(
    local_map: &BTreeMap<u32, LocalId>,
    local: LocalId,
) -> Result<LocalId, CompileError> {
    local_map
        .get(&local.raw())
        .copied()
        .ok_or_else(|| CompileError::new("internal error: missing inline local map entry"))
}

fn mapped_block(
    block_map: &BTreeMap<u32, BasicBlockId>,
    block: BasicBlockId,
) -> Result<BasicBlockId, CompileError> {
    block_map
        .get(&block.raw())
        .copied()
        .ok_or_else(|| CompileError::new("internal error: missing inline block map entry"))
}
