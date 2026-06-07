use std::collections::{HashMap, HashSet};

use crate::error::CompileError;
use crate::hir::{ConstValue, ScalarType};
use crate::mir::analysis::scev::ScevAnalysis;
use crate::mir::analysis::{Cfg, NaturalLoop};
use crate::mir::core::expr::operand_const_i32 as const_i32;
use crate::mir::core::loop_facts::{loop_contains_call, loop_local_def_counts};
use crate::mir::core::loop_shape::unique_goto_preheader;
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::counters::PassCounters;
use crate::mir::passes::framework::{
    AnalysisSnapshot, AnalysisUsage, ChangeSet, FunctionPassDriver, PassInfo,
};
use crate::mir::{
    BasicBlockId, LocalDecl, LocalId, LocalKind, MirBinaryOp, MirFunction, MirProgram, MirType,
    Operand, Place, Rvalue, Statement, Terminator,
};

pub struct LoopScalarStrengthReduce;

impl MirPass for LoopScalarStrengthReduce {
    fn info(&self) -> PassInfo {
        PassInfo::disabled_by(
            "scalar-strength-reduction",
            "STARLIGHT_DISABLE_LOOP_SCALAR_STRENGTH_REDUCE",
        )
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        FunctionPassDriver::new(self.info(), AnalysisUsage::scev_loops()).run(
            program,
            ctx,
            |function, analyses, counters| {
                optimize_function_with_analyses(function, analyses, counters)
            },
        )
    }
}

fn optimize_function_with_analyses(
    function: &mut MirFunction,
    analyses: &AnalysisSnapshot,
    counters: &mut PassCounters,
) -> Result<ChangeSet, CompileError> {
    let cfg = analyses.cfg();
    let scev = analyses.scev();
    let mut changed = false;
    for natural_loop in &analyses.loops().loops {
        counters.inc("loops_seen");
        changed |= optimize_loop(function, cfg, scev, natural_loop, counters)?;
    }
    Ok(if changed {
        ChangeSet::address_values().union(ChangeSet::locals())
    } else {
        ChangeSet::none()
    })
}

fn optimize_loop(
    function: &mut MirFunction,
    cfg: &Cfg,
    scev: &ScevAnalysis,
    natural_loop: &NaturalLoop,
    counters: &mut PassCounters,
) -> Result<bool, CompileError> {
    let Some(preheader) = unique_goto_preheader(function, cfg, natural_loop) else {
        counters.inc("rejected_no_preheader");
        return Ok(false);
    };

    let loop_blocks = natural_loop.blocks.iter().copied().collect::<HashSet<_>>();
    if loop_exit_reaches_loop_without_preheader(cfg, &loop_blocks, preheader) {
        counters.inc("rejected_reentry");
        return Ok(false);
    }
    if loop_contains_call(function, &loop_blocks) {
        counters.inc("rejected_call");
        return Ok(false);
    }

    let def_counts = loop_local_def_counts(function, &loop_blocks)?;
    let inductions = scev
        .loop_add_recs(natural_loop.header, natural_loop.latch)
        .map(|add_rec| (add_rec.local, add_rec.step))
        .collect::<Vec<_>>();
    if inductions.is_empty() {
        counters.inc("rejected_no_induction");
        return Ok(false);
    }

    let mut candidates = Vec::new();
    for (induction, step) in inductions {
        candidates.extend(collect_candidates(
            function,
            natural_loop,
            &loop_blocks,
            &def_counts,
            induction,
            step,
        ));
    }

    if candidates.is_empty() {
        counters.inc("rejected_no_candidate");
        return Ok(false);
    }

    counters.add("candidates_applied", candidates.len());
    apply_candidates(function, preheader, natural_loop.latch, candidates)?;
    Ok(true)
}

#[derive(Debug, Clone)]
struct Candidate {
    block: BasicBlockId,
    statement_index: usize,
    dst: LocalId,
    rec: LocalId,
    init: Rvalue,
    delta: i32,
}

fn collect_candidates(
    function: &mut MirFunction,
    natural_loop: &NaturalLoop,
    loop_blocks: &HashSet<BasicBlockId>,
    def_counts: &HashMap<LocalId, usize>,
    induction: LocalId,
    step: i32,
) -> Vec<Candidate> {
    let mut candidates = Vec::new();
    for block_id in &natural_loop.blocks {
        let Some(block) = function.blocks.get(*block_id) else {
            continue;
        };
        for (statement_index, statement) in block.statements.iter().enumerate() {
            let Some((dst, scale, init)) =
                scalar_mul_candidate(function, statement, def_counts, induction)
            else {
                continue;
            };
            if statement_after_induction_update(block, statement_index, induction) {
                continue;
            }
            if !candidate_uses_are_local_to_definition(
                function,
                loop_blocks,
                *block_id,
                statement_index,
                dst,
            ) {
                continue;
            }
            let rec = function.locals.push(LocalDecl {
                name: Some("mul.rec".to_string()),
                ty: MirType::I32,
                object: None,
                kind: LocalKind::Temp,
            });
            candidates.push(Candidate {
                block: *block_id,
                statement_index,
                dst,
                rec,
                init,
                delta: step.wrapping_mul(scale),
            });
        }
    }
    candidates
}

fn scalar_mul_candidate(
    function: &MirFunction,
    statement: &Statement,
    def_counts: &HashMap<LocalId, usize>,
    induction: LocalId,
) -> Option<(LocalId, i32, Rvalue)> {
    let Statement::Assign {
        place: Place::Local(dst),
        rvalue:
            Rvalue::Binary {
                op: MirBinaryOp::Mul,
                lhs,
                rhs,
                ty: ScalarType::I32,
            },
    } = statement
    else {
        return None;
    };
    let local = function.locals.get(*dst)?;
    if local.kind != LocalKind::Temp || local.ty != MirType::I32 || local.object.is_some() {
        return None;
    }
    if def_counts.get(dst).copied().unwrap_or(0) != 1 {
        return None;
    }

    let scale = if operand_is_local(lhs, induction) {
        const_i32(rhs)?
    } else if operand_is_local(rhs, induction) {
        const_i32(lhs)?
    } else {
        return None;
    };
    if scale == 0 || scale == 1 {
        return None;
    }

    Some((
        *dst,
        scale,
        Rvalue::Binary {
            op: MirBinaryOp::Mul,
            lhs: lhs.clone(),
            rhs: rhs.clone(),
            ty: ScalarType::I32,
        },
    ))
}

fn statement_after_induction_update(
    block: &crate::mir::BasicBlock,
    statement_index: usize,
    induction: LocalId,
) -> bool {
    block
        .statements
        .iter()
        .take(statement_index)
        .any(|statement| statement_defines_exact_local(statement, induction))
}

fn statement_defines_exact_local(statement: &Statement, local: LocalId) -> bool {
    matches!(
        statement,
        Statement::Assign {
            place: Place::Local(assigned),
            ..
        } | Statement::ZeroInit {
            place: Place::Local(assigned),
            ..
        } if *assigned == local
    )
}

fn candidate_uses_are_local_to_definition(
    function: &MirFunction,
    loop_blocks: &HashSet<BasicBlockId>,
    candidate_block: BasicBlockId,
    candidate_statement_index: usize,
    dst: LocalId,
) -> bool {
    let mut uses = 0usize;
    for (block_id, block) in function.blocks.iter() {
        let in_loop = loop_blocks.contains(&block_id);
        for (statement_index, statement) in block.statements.iter().enumerate() {
            if statement_uses_local(statement, dst) {
                if !in_loop
                    || block_id != candidate_block
                    || statement_index <= candidate_statement_index
                {
                    return false;
                }
                uses += 1;
            }
        }
        if terminator_uses_local(&block.terminator, dst) {
            if !in_loop || block_id != candidate_block {
                return false;
            }
            uses += 1;
        }
    }
    uses > 0
}

fn apply_candidates(
    function: &mut MirFunction,
    preheader: BasicBlockId,
    latch: BasicBlockId,
    candidates: Vec<Candidate>,
) -> Result<(), CompileError> {
    let replacements = candidates
        .iter()
        .map(|candidate| (candidate.dst, candidate.rec))
        .collect::<HashMap<_, _>>();

    let preheader_block = function
        .blocks
        .get_mut(preheader)
        .ok_or_else(|| CompileError::new("internal error: invalid loop preheader"))?;
    for candidate in &candidates {
        preheader_block.statements.push(Statement::Assign {
            place: Place::Local(candidate.rec),
            rvalue: candidate.init.clone(),
        });
    }

    for (_, block) in function.blocks.iter_mut() {
        for statement in &mut block.statements {
            rewrite_statement_uses(statement, &replacements);
        }
        rewrite_terminator_uses(&mut block.terminator, &replacements);
    }

    let mut by_block = HashMap::<BasicBlockId, Vec<usize>>::new();
    for candidate in &candidates {
        by_block
            .entry(candidate.block)
            .or_default()
            .push(candidate.statement_index);
    }
    for (block_id, mut indices) in by_block {
        let Some(block) = function.blocks.get_mut(block_id) else {
            continue;
        };
        indices.sort_unstable_by(|lhs, rhs| rhs.cmp(lhs));
        for index in indices {
            block.statements.remove(index);
        }
    }

    let latch_block = function
        .blocks
        .get_mut(latch)
        .ok_or_else(|| CompileError::new("internal error: invalid loop latch"))?;
    for candidate in &candidates {
        if candidate.delta == 0 {
            continue;
        }
        latch_block.statements.push(Statement::Assign {
            place: Place::Local(candidate.rec),
            rvalue: Rvalue::Binary {
                op: MirBinaryOp::Add,
                lhs: Operand::Copy(Box::new(Place::Local(candidate.rec))),
                rhs: Operand::Const(ConstValue::I32(candidate.delta)),
                ty: ScalarType::I32,
            },
        });
    }

    Ok(())
}

fn loop_exit_reaches_loop_without_preheader(
    cfg: &Cfg,
    loop_blocks: &HashSet<BasicBlockId>,
    preheader: BasicBlockId,
) -> bool {
    for block in loop_blocks {
        for successor in cfg.successors(*block) {
            if loop_blocks.contains(successor) {
                continue;
            }
            if outside_reaches_loop_without_preheader(cfg, *successor, loop_blocks, preheader) {
                return true;
            }
        }
    }
    false
}

fn outside_reaches_loop_without_preheader(
    cfg: &Cfg,
    start: BasicBlockId,
    loop_blocks: &HashSet<BasicBlockId>,
    preheader: BasicBlockId,
) -> bool {
    let mut stack = vec![start];
    let mut visited = HashSet::new();
    while let Some(block) = stack.pop() {
        if !visited.insert(block) {
            continue;
        }
        if block == preheader {
            continue;
        }
        if loop_blocks.contains(&block) {
            return true;
        }
        stack.extend(cfg.successors(block).iter().copied());
    }
    false
}

fn statement_uses_local(statement: &Statement, local: LocalId) -> bool {
    match statement {
        Statement::Assign { place, rvalue } => {
            place_uses_local(place, local) || rvalue_uses_local(rvalue, local)
        }
        Statement::Store { address, value, .. } => {
            operand_uses_local(address, local) || operand_uses_local(value, local)
        }
        Statement::ZeroInit { place, .. } => place_uses_local(place, local),
    }
}

fn terminator_uses_local(terminator: &Terminator, local: LocalId) -> bool {
    match terminator {
        Terminator::SwitchBool { discr, .. } => operand_uses_local(discr, local),
        Terminator::SwitchInt { discr, .. } => operand_uses_local(discr, local),
        Terminator::Call { args, .. } => args.iter().any(|arg| operand_uses_local(arg, local)),
        Terminator::Return(Some(value)) => operand_uses_local(value, local),
        Terminator::Goto(_) | Terminator::Return(None) | Terminator::Unreachable => false,
    }
}

fn rvalue_uses_local(rvalue: &Rvalue, local: LocalId) -> bool {
    match rvalue {
        Rvalue::Use(operand) => operand_uses_local(operand, local),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => operand_uses_local(arg, local),
        Rvalue::Binary { lhs, rhs, .. } => {
            operand_uses_local(lhs, local) || operand_uses_local(rhs, local)
        }
        Rvalue::AddressOf(place) | Rvalue::Load(place) => place_uses_local(place, local),
    }
}

fn place_uses_local(place: &Place, local: LocalId) -> bool {
    match place {
        Place::Local(_) | Place::Global(_) => false,
        Place::Deref(pointer) => *pointer == local,
        Place::Index { base, index, .. } => {
            place_uses_local(base, local) || operand_uses_local(index, local)
        }
    }
}

fn operand_uses_local(operand: &Operand, local: LocalId) -> bool {
    matches!(
        operand,
        Operand::Copy(place) | Operand::Move(place) if place_contains_local(place, local)
    )
}

fn place_contains_local(place: &Place, local: LocalId) -> bool {
    match place {
        Place::Local(value) | Place::Deref(value) => *value == local,
        Place::Index { base, index, .. } => {
            place_contains_local(base, local) || operand_uses_local(index, local)
        }
        Place::Global(_) => false,
    }
}

fn rewrite_statement_uses(statement: &mut Statement, replacements: &HashMap<LocalId, LocalId>) {
    match statement {
        Statement::Assign { place, rvalue } => {
            rewrite_place_uses(place, replacements);
            rewrite_rvalue_uses(rvalue, replacements);
        }
        Statement::Store { address, value, .. } => {
            rewrite_operand_uses(address, replacements);
            rewrite_operand_uses(value, replacements);
        }
        Statement::ZeroInit { place, .. } => rewrite_place_uses(place, replacements),
    }
}

fn rewrite_terminator_uses(terminator: &mut Terminator, replacements: &HashMap<LocalId, LocalId>) {
    match terminator {
        Terminator::SwitchBool { discr, .. } => rewrite_operand_uses(discr, replacements),
        Terminator::SwitchInt { discr, .. } => rewrite_operand_uses(discr, replacements),
        Terminator::Call { args, .. } => {
            for arg in args {
                rewrite_operand_uses(arg, replacements);
            }
        }
        Terminator::Return(Some(value)) => rewrite_operand_uses(value, replacements),
        Terminator::Goto(_) | Terminator::Return(None) | Terminator::Unreachable => {}
    }
}

fn rewrite_rvalue_uses(rvalue: &mut Rvalue, replacements: &HashMap<LocalId, LocalId>) {
    match rvalue {
        Rvalue::Use(operand) => rewrite_operand_uses(operand, replacements),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => {
            rewrite_operand_uses(arg, replacements);
        }
        Rvalue::Binary { lhs, rhs, .. } => {
            rewrite_operand_uses(lhs, replacements);
            rewrite_operand_uses(rhs, replacements);
        }
        Rvalue::AddressOf(place) | Rvalue::Load(place) => {
            rewrite_place_uses(place, replacements);
        }
    }
}

fn rewrite_operand_uses(operand: &mut Operand, replacements: &HashMap<LocalId, LocalId>) {
    if let Operand::Copy(place) | Operand::Move(place) = operand {
        rewrite_place_uses(place, replacements);
    }
}

fn rewrite_place_uses(place: &mut Place, replacements: &HashMap<LocalId, LocalId>) {
    match place {
        Place::Local(local) | Place::Deref(local) => {
            if let Some(replacement) = replacements.get(local) {
                *local = *replacement;
            }
        }
        Place::Index { base, index, .. } => {
            rewrite_place_uses(base, replacements);
            rewrite_operand_uses(index, replacements);
        }
        Place::Global(_) => {}
    }
}

fn operand_is_local(operand: &Operand, local: LocalId) -> bool {
    matches!(operand, Operand::Copy(place) if place.as_ref() == &Place::Local(local))
}
