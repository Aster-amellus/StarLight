use std::collections::{HashMap, HashSet};

use crate::error::CompileError;
use crate::hir::types::ScalarType;
use crate::mir::analysis::{Cfg, DominatorTree, LoopInfo, NaturalLoop};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::{
    BasicBlockId, LocalDecl, LocalId, LocalKind, MirBinaryOp, MirFunction, MirProgram, MirType,
    Operand, Place, Rvalue, Statement, Terminator,
};

pub struct LoopRotate;

#[derive(Default)]
struct LoopRotateStats {
    candidates: usize,
    rotated: usize,
    rejected_shape: usize,
    rejected_entry: usize,
    rejected_header_effects: usize,
    rejected_body_effects: usize,
}

impl LoopRotateStats {
    fn record_to_context(&self, pass_name: &str, ctx: &mut MirPassContext) {
        record_counter(ctx, pass_name, "candidates", self.candidates);
        record_counter(ctx, pass_name, "rotated", self.rotated);
        record_counter(ctx, pass_name, "rejected_shape", self.rejected_shape);
        record_counter(ctx, pass_name, "rejected_entry", self.rejected_entry);
        record_counter(
            ctx,
            pass_name,
            "rejected_header_effects",
            self.rejected_header_effects,
        );
        record_counter(
            ctx,
            pass_name,
            "rejected_body_effects",
            self.rejected_body_effects,
        );
    }
}

fn record_counter(ctx: &mut MirPassContext, pass_name: &str, counter: &str, value: usize) {
    if value > 0 {
        ctx.stats.inc(pass_name, counter, value);
    }
}

impl MirPass for LoopRotate {
    fn name(&self) -> &'static str {
        "loop-rotate"
    }

    fn run(&mut self, program: &mut MirProgram) -> Result<(), CompileError> {
        for function in &mut program.functions {
            optimize_function(function)?;
        }
        Ok(())
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        let mut stats = LoopRotateStats::default();
        for function in &mut program.functions {
            let function_stats = optimize_function(function)?;
            stats.candidates += function_stats.candidates;
            stats.rotated += function_stats.rotated;
            stats.rejected_shape += function_stats.rejected_shape;
            stats.rejected_entry += function_stats.rejected_entry;
            stats.rejected_header_effects += function_stats.rejected_header_effects;
            stats.rejected_body_effects += function_stats.rejected_body_effects;
        }
        stats.record_to_context(self.name(), ctx);
        if stats.rotated > 0 {
            Ok(PreservedAnalyses::None)
        } else {
            Ok(PreservedAnalyses::All)
        }
    }
}

fn optimize_function(function: &mut MirFunction) -> Result<LoopRotateStats, CompileError> {
    let mut stats = LoopRotateStats::default();
    if function
        .locals
        .iter()
        .any(|(_, local)| local.object.is_some())
    {
        return Ok(stats);
    }
    loop {
        let cfg = Cfg::new(function);
        let doms = DominatorTree::new(function, &cfg);
        let loops = LoopInfo::new(function, &cfg, &doms);
        let mut changed = false;

        for natural_loop in &loops.loops {
            match try_rotate_loop(function, &cfg, natural_loop) {
                Ok(true) => {
                    stats.candidates += 1;
                    stats.rotated += 1;
                    changed = true;
                    break;
                }
                Ok(false) => {}
                Err(reject) => match reject {
                    LoopRotateReject::NotCandidate => {}
                    LoopRotateReject::Shape => {
                        stats.candidates += 1;
                        stats.rejected_shape += 1;
                    }
                    LoopRotateReject::Entry => {
                        stats.candidates += 1;
                        stats.rejected_entry += 1;
                    }
                    LoopRotateReject::HeaderEffects => {
                        stats.candidates += 1;
                        stats.rejected_header_effects += 1;
                    }
                    LoopRotateReject::BodyEffects => {
                        stats.candidates += 1;
                        stats.rejected_body_effects += 1;
                    }
                },
            }
        }

        if !changed {
            return Ok(stats);
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum LoopRotateReject {
    NotCandidate,
    Shape,
    Entry,
    HeaderEffects,
    BodyEffects,
}

fn try_rotate_loop(
    function: &mut MirFunction,
    cfg: &Cfg,
    natural_loop: &NaturalLoop,
) -> Result<bool, LoopRotateReject> {
    let loop_blocks = natural_loop.blocks.iter().copied().collect::<HashSet<_>>();
    let header = function
        .blocks
        .get(natural_loop.header)
        .ok_or(LoopRotateReject::Shape)?;
    let Terminator::SwitchBool {
        discr,
        false_target,
        true_target,
    } = &header.terminator
    else {
        return Err(LoopRotateReject::NotCandidate);
    };

    let (false_target, true_target) = (*false_target, *true_target);
    let discr = discr.clone();
    let header_statements = header.statements.clone();

    if !has_single_loop_entry(function, cfg, natural_loop, &loop_blocks) {
        return Err(LoopRotateReject::Entry);
    }
    if !has_single_backedge_to_header(cfg, natural_loop, &loop_blocks) {
        return Err(LoopRotateReject::Shape);
    }

    let false_in_loop = loop_blocks.contains(&false_target);
    let true_in_loop = loop_blocks.contains(&true_target);
    if false_in_loop == true_in_loop {
        return Err(LoopRotateReject::Shape);
    }
    let loop_target = if true_in_loop {
        true_target
    } else {
        false_target
    };
    if loop_target == natural_loop.header {
        return Err(LoopRotateReject::Shape);
    }

    let latch = function
        .blocks
        .get(natural_loop.latch)
        .ok_or(LoopRotateReject::Shape)?;
    if !matches!(latch.terminator, Terminator::Goto(target) if target == natural_loop.header) {
        return Err(LoopRotateReject::Shape);
    }
    if !loop_body_is_scalar_only(function, natural_loop, &loop_blocks) {
        return Err(LoopRotateReject::BodyEffects);
    }

    let Some(latch_guard) = build_latch_guard(function, &discr, &header_statements) else {
        return Err(LoopRotateReject::HeaderEffects);
    };

    let latch = function
        .blocks
        .get_mut(natural_loop.latch)
        .ok_or(LoopRotateReject::Shape)?;
    latch.statements.extend(latch_guard.statements);
    latch.terminator = Terminator::SwitchBool {
        discr: latch_guard.discr,
        false_target,
        true_target,
    };
    Ok(true)
}

fn loop_body_is_scalar_only(
    function: &MirFunction,
    natural_loop: &NaturalLoop,
    loop_blocks: &HashSet<BasicBlockId>,
) -> bool {
    for block_id in loop_blocks {
        let Some(block) = function.blocks.get(*block_id) else {
            return false;
        };
        if *block_id != natural_loop.header
            && !block.statements.iter().all(statement_is_scalar_only)
        {
            return false;
        }
        if matches!(
            block.terminator,
            Terminator::Call { .. } | Terminator::Return(_) | Terminator::Unreachable
        ) {
            return false;
        }
    }
    true
}

fn statement_is_scalar_only(statement: &Statement) -> bool {
    match statement {
        Statement::Assign { place, rvalue } => {
            matches!(place, Place::Local(_)) && rvalue_is_scalar_only(rvalue)
        }
        Statement::Store { .. } | Statement::ZeroInit { .. } => false,
    }
}

fn rvalue_is_scalar_only(rvalue: &Rvalue) -> bool {
    match rvalue {
        Rvalue::Use(operand) => operand_is_scalar_only(operand),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => operand_is_scalar_only(arg),
        Rvalue::Binary { lhs, rhs, .. } => {
            operand_is_scalar_only(lhs) && operand_is_scalar_only(rhs)
        }
        Rvalue::AddressOf(_) | Rvalue::Load(_) => false,
    }
}

fn operand_is_scalar_only(operand: &Operand) -> bool {
    match operand {
        Operand::Copy(place) | Operand::Move(place) => place_is_scalar_only(place),
        Operand::Const(_) => true,
    }
}

fn place_is_scalar_only(place: &Place) -> bool {
    matches!(place, Place::Local(_))
}

struct LatchGuard {
    statements: Vec<Statement>,
    discr: Operand,
}

fn build_latch_guard(
    function: &mut MirFunction,
    discr: &Operand,
    header_statements: &[Statement],
) -> Option<LatchGuard> {
    if header_statements.is_empty() || header_statements.len() > 4 {
        return None;
    }
    if !header_statements.iter().any(statement_has_fusable_compare) {
        return None;
    }

    let assigned = assigned_header_locals(header_statements)?;
    for local in &assigned {
        if count_local_uses(function, *local)
            != count_header_local_uses(header_statements, discr, *local)
        {
            return None;
        }
        let original = function.locals.get(*local)?;
        if original.ty != MirType::I32 || original.object.is_some() {
            return None;
        }
    }

    let mut replacements = HashMap::new();
    for local in &assigned {
        let name = function
            .locals
            .get(*local)
            .and_then(|decl| decl.name.as_ref())
            .map(|name| format!("{name}.rot"));
        let latch_local = function.locals.push(LocalDecl {
            name,
            ty: MirType::I32,
            object: None,
            kind: LocalKind::Temp,
        });
        replacements.insert(local.raw(), latch_local);
    }

    let statements = header_statements
        .iter()
        .map(|statement| clone_statement_with_replacements(statement, &replacements))
        .collect::<Option<Vec<_>>>()?;
    let discr = clone_operand_with_replacements(discr, &replacements);

    Some(LatchGuard { statements, discr })
}

fn assigned_header_locals(statements: &[Statement]) -> Option<Vec<LocalId>> {
    let mut assigned = Vec::new();
    let mut seen = HashSet::new();
    for statement in statements {
        let Statement::Assign {
            place: Place::Local(local),
            rvalue,
        } = statement
        else {
            return None;
        };
        if rvalue_has_unsupported_effect(rvalue) || !seen.insert(local.raw()) {
            return None;
        }
        assigned.push(*local);
    }
    Some(assigned)
}

fn statement_has_fusable_compare(statement: &Statement) -> bool {
    matches!(
        statement,
        Statement::Assign {
            rvalue:
                Rvalue::Binary {
                    op,
                    ty: ScalarType::I32,
                    ..
                },
            ..
        } if is_comparison_op(*op)
    )
}

fn is_comparison_op(op: MirBinaryOp) -> bool {
    matches!(
        op,
        MirBinaryOp::Eq
            | MirBinaryOp::Ne
            | MirBinaryOp::Lt
            | MirBinaryOp::Le
            | MirBinaryOp::Gt
            | MirBinaryOp::Ge
    )
}

fn rvalue_has_unsupported_effect(rvalue: &Rvalue) -> bool {
    match rvalue {
        Rvalue::Use(operand) => operand_has_move(operand),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => operand_has_move(arg),
        Rvalue::Binary { lhs, rhs, .. } => operand_has_move(lhs) || operand_has_move(rhs),
        Rvalue::AddressOf(_) | Rvalue::Load(_) => true,
    }
}

fn clone_statement_with_replacements(
    statement: &Statement,
    replacements: &HashMap<u32, LocalId>,
) -> Option<Statement> {
    match statement {
        Statement::Assign { place, rvalue } => Some(Statement::Assign {
            place: clone_place_with_replacements(place, replacements),
            rvalue: clone_rvalue_with_replacements(rvalue, replacements),
        }),
        Statement::Store { .. } | Statement::ZeroInit { .. } => None,
    }
}

fn clone_rvalue_with_replacements(rvalue: &Rvalue, replacements: &HashMap<u32, LocalId>) -> Rvalue {
    match rvalue {
        Rvalue::Use(operand) => Rvalue::Use(clone_operand_with_replacements(operand, replacements)),
        Rvalue::Unary { op, arg, ty } => Rvalue::Unary {
            op: *op,
            arg: clone_operand_with_replacements(arg, replacements),
            ty: *ty,
        },
        Rvalue::Binary { op, lhs, rhs, ty } => Rvalue::Binary {
            op: *op,
            lhs: clone_operand_with_replacements(lhs, replacements),
            rhs: clone_operand_with_replacements(rhs, replacements),
            ty: *ty,
        },
        Rvalue::Cast { arg, from, to } => Rvalue::Cast {
            arg: clone_operand_with_replacements(arg, replacements),
            from: *from,
            to: *to,
        },
        Rvalue::AddressOf(place) => {
            Rvalue::AddressOf(clone_place_with_replacements(place, replacements))
        }
        Rvalue::Load(place) => Rvalue::Load(clone_place_with_replacements(place, replacements)),
    }
}

fn clone_operand_with_replacements(
    operand: &Operand,
    replacements: &HashMap<u32, LocalId>,
) -> Operand {
    match operand {
        Operand::Copy(place) => {
            Operand::Copy(Box::new(clone_place_with_replacements(place, replacements)))
        }
        Operand::Move(place) => {
            Operand::Move(Box::new(clone_place_with_replacements(place, replacements)))
        }
        Operand::Const(value) => Operand::Const(*value),
    }
}

fn clone_place_with_replacements(place: &Place, replacements: &HashMap<u32, LocalId>) -> Place {
    match place {
        Place::Local(local) => {
            Place::Local(replacements.get(&local.raw()).copied().unwrap_or(*local))
        }
        Place::Global(symbol) => Place::Global(*symbol),
        Place::Deref(local) => {
            Place::Deref(replacements.get(&local.raw()).copied().unwrap_or(*local))
        }
        Place::Index {
            base,
            index,
            stride,
            element,
        } => Place::Index {
            base: Box::new(clone_place_with_replacements(base, replacements)),
            index: clone_operand_with_replacements(index, replacements),
            stride: *stride,
            element: *element,
        },
    }
}

fn operand_has_move(operand: &Operand) -> bool {
    match operand {
        Operand::Move(_) => true,
        Operand::Copy(place) => place_has_move(place),
        Operand::Const(_) => false,
    }
}

fn place_has_move(place: &Place) -> bool {
    match place {
        Place::Local(_) | Place::Global(_) | Place::Deref(_) => false,
        Place::Index { base, index, .. } => place_has_move(base) || operand_has_move(index),
    }
}

fn has_single_loop_entry(
    function: &MirFunction,
    cfg: &Cfg,
    natural_loop: &NaturalLoop,
    loop_blocks: &HashSet<BasicBlockId>,
) -> bool {
    let outside_preds = cfg
        .predecessors(natural_loop.header)
        .iter()
        .copied()
        .filter(|pred| !loop_blocks.contains(pred))
        .collect::<Vec<_>>();
    let [preheader] = outside_preds.as_slice() else {
        return false;
    };
    if !function.blocks.get(*preheader).is_some_and(
        |block| matches!(block.terminator, Terminator::Goto(target) if target == natural_loop.header),
    ) {
        return false;
    }

    for block in loop_blocks {
        if *block == natural_loop.header {
            continue;
        }
        if cfg
            .predecessors(*block)
            .iter()
            .any(|pred| !loop_blocks.contains(pred))
        {
            return false;
        }
    }
    true
}

fn has_single_backedge_to_header(
    cfg: &Cfg,
    natural_loop: &NaturalLoop,
    loop_blocks: &HashSet<BasicBlockId>,
) -> bool {
    let inside_preds = cfg
        .predecessors(natural_loop.header)
        .iter()
        .copied()
        .filter(|pred| loop_blocks.contains(pred))
        .collect::<Vec<_>>();
    inside_preds.len() == 1 && inside_preds[0] == natural_loop.latch
}

fn count_local_uses(function: &MirFunction, local: LocalId) -> usize {
    let mut uses = 0;
    for (_, block) in function.blocks.iter() {
        for statement in &block.statements {
            uses += count_statement_local_uses(statement, local);
        }
        uses += count_terminator_local_uses(&block.terminator, local);
    }
    uses
}

fn count_header_local_uses(
    header_statements: &[Statement],
    discr: &Operand,
    local: LocalId,
) -> usize {
    header_statements
        .iter()
        .map(|statement| count_statement_local_uses(statement, local))
        .sum::<usize>()
        + count_operand_local_uses(discr, local)
}

fn count_statement_local_uses(statement: &Statement, local: LocalId) -> usize {
    match statement {
        Statement::Assign { rvalue, .. } => count_rvalue_local_uses(rvalue, local),
        Statement::Store { address, value, .. } => {
            count_operand_local_uses(address, local) + count_operand_local_uses(value, local)
        }
        Statement::ZeroInit { place, .. } => count_place_local_uses(place, local),
    }
}

fn count_terminator_local_uses(terminator: &Terminator, local: LocalId) -> usize {
    match terminator {
        Terminator::SwitchBool { discr, .. } | Terminator::Return(Some(discr)) => {
            count_operand_local_uses(discr, local)
        }
        Terminator::Call {
            args, destination, ..
        } => {
            args.iter()
                .map(|arg| count_operand_local_uses(arg, local))
                .sum::<usize>()
                + destination
                    .as_ref()
                    .map_or(0, |place| count_place_local_uses(place, local))
        }
        Terminator::Goto(_) | Terminator::Return(None) | Terminator::Unreachable => 0,
    }
}

fn count_rvalue_local_uses(rvalue: &Rvalue, local: LocalId) -> usize {
    match rvalue {
        Rvalue::Use(operand) => count_operand_local_uses(operand, local),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => {
            count_operand_local_uses(arg, local)
        }
        Rvalue::Binary { lhs, rhs, .. } => {
            count_operand_local_uses(lhs, local) + count_operand_local_uses(rhs, local)
        }
        Rvalue::AddressOf(place) | Rvalue::Load(place) => count_place_local_uses(place, local),
    }
}

fn count_operand_local_uses(operand: &Operand, local: LocalId) -> usize {
    match operand {
        Operand::Copy(place) | Operand::Move(place) => count_place_local_uses(place, local),
        Operand::Const(_) => 0,
    }
}

fn count_place_local_uses(place: &Place, local: LocalId) -> usize {
    match place {
        Place::Local(id) if *id == local => 1,
        Place::Local(_) | Place::Global(_) => 0,
        Place::Deref(base) if *base == local => 1,
        Place::Deref(_) => 0,
        Place::Index { base, index, .. } => {
            count_place_local_uses(base, local) + count_operand_local_uses(index, local)
        }
    }
}
