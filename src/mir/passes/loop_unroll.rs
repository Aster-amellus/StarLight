use std::collections::{BTreeMap, HashMap, HashSet};

use crate::error::CompileError;
use crate::hir::{ConstValue, ScalarType};
use crate::mir::analysis::{Cfg, DominatorTree, LoopInfo, NaturalLoop};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::{
    BasicBlock, BasicBlockId, LocalDecl, LocalId, LocalKind, MirBinaryOp, MirFunction, MirProgram,
    MirType, Operand, Place, Rvalue, Statement, Terminator,
};

pub struct LoopUnroll;

const MAX_BODY_STATEMENTS: usize = 12;

#[derive(Default)]
struct LoopUnrollStats {
    candidates: usize,
    unrolled: usize,
    rejected_no_preheader: usize,
    rejected_no_induction: usize,
    rejected_shape: usize,
    rejected_size: usize,
    rejected_memory: usize,
    rejected_scalar_recurrence: usize,
    rejected_call: usize,
    rejected_rewrite: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LoopUnrollReject {
    NoPreheader,
    NoInduction,
    UnsupportedShape,
    Size,
    Memory,
    ScalarRecurrence,
    Call,
    Rewrite,
}

impl LoopUnrollStats {
    fn record_reject(&mut self, reason: LoopUnrollReject) {
        match reason {
            LoopUnrollReject::NoPreheader => self.rejected_no_preheader += 1,
            LoopUnrollReject::NoInduction => self.rejected_no_induction += 1,
            LoopUnrollReject::UnsupportedShape => self.rejected_shape += 1,
            LoopUnrollReject::Size => self.rejected_size += 1,
            LoopUnrollReject::Memory => self.rejected_memory += 1,
            LoopUnrollReject::ScalarRecurrence => self.rejected_scalar_recurrence += 1,
            LoopUnrollReject::Call => self.rejected_call += 1,
            LoopUnrollReject::Rewrite => self.rejected_rewrite += 1,
        }
    }

    fn record_to_context(&self, pass_name: &str, ctx: &mut MirPassContext) {
        record_counter(ctx, pass_name, "candidates", self.candidates);
        record_counter(ctx, pass_name, "unrolled", self.unrolled);
        record_counter(
            ctx,
            pass_name,
            "rejected_no_preheader",
            self.rejected_no_preheader,
        );
        record_counter(
            ctx,
            pass_name,
            "rejected_no_induction",
            self.rejected_no_induction,
        );
        record_counter(ctx, pass_name, "rejected_shape", self.rejected_shape);
        record_counter(ctx, pass_name, "rejected_size", self.rejected_size);
        record_counter(ctx, pass_name, "rejected_memory", self.rejected_memory);
        record_counter(
            ctx,
            pass_name,
            "rejected_scalar_recurrence",
            self.rejected_scalar_recurrence,
        );
        record_counter(ctx, pass_name, "rejected_call", self.rejected_call);
        record_counter(ctx, pass_name, "rejected_rewrite", self.rejected_rewrite);
    }
}

fn record_counter(ctx: &mut MirPassContext, pass_name: &str, counter: &str, value: usize) {
    if value > 0 {
        ctx.stats.inc(pass_name, counter, value);
    }
}

impl MirPass for LoopUnroll {
    fn name(&self) -> &'static str {
        "loop-unroll"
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
        let mut stats = LoopUnrollStats::default();
        for function in &mut program.functions {
            let function_stats = optimize_function(function)?;
            stats.candidates += function_stats.candidates;
            stats.unrolled += function_stats.unrolled;
            stats.rejected_no_preheader += function_stats.rejected_no_preheader;
            stats.rejected_no_induction += function_stats.rejected_no_induction;
            stats.rejected_shape += function_stats.rejected_shape;
            stats.rejected_size += function_stats.rejected_size;
            stats.rejected_memory += function_stats.rejected_memory;
            stats.rejected_scalar_recurrence += function_stats.rejected_scalar_recurrence;
            stats.rejected_call += function_stats.rejected_call;
            stats.rejected_rewrite += function_stats.rejected_rewrite;
        }
        stats.record_to_context(self.name(), ctx);
        Ok(PreservedAnalyses::None)
    }
}

fn optimize_function(function: &mut MirFunction) -> Result<LoopUnrollStats, CompileError> {
    let cfg = Cfg::new(function);
    let doms = DominatorTree::new(function, &cfg);
    let loops = LoopInfo::new(function, &cfg, &doms);
    let mut stats = LoopUnrollStats::default();

    for natural_loop in &loops.loops {
        stats.candidates += 1;
        match try_unroll_loop(function, &cfg, natural_loop) {
            Ok(()) => stats.unrolled += 1,
            Err(reason) => stats.record_reject(reason),
        }
    }
    Ok(stats)
}

fn try_unroll_loop(
    function: &mut MirFunction,
    cfg: &Cfg,
    natural_loop: &NaturalLoop,
) -> Result<(), LoopUnrollReject> {
    let Some(_preheader) = unique_goto_preheader(function, cfg, natural_loop)
        .map_err(|_| LoopUnrollReject::NoPreheader)?
    else {
        return Err(LoopUnrollReject::NoPreheader);
    };

    let loop_blocks = natural_loop.blocks.iter().copied().collect::<HashSet<_>>();
    let induction = find_step_one_induction(function, natural_loop, &loop_blocks)
        .map_err(|_| LoopUnrollReject::NoInduction)?;
    let loop_shape = analyze_loop_shape(function, natural_loop, &loop_blocks, induction)
        .map_err(|_| LoopUnrollReject::UnsupportedShape)?;

    let body_size: usize = natural_loop
        .blocks
        .iter()
        .filter_map(|b| function.blocks.get(*b))
        .map(|b| b.statements.len())
        .sum();
    if body_size > MAX_BODY_STATEMENTS || body_size == 0 {
        return Err(LoopUnrollReject::Size);
    }

    if loop_touches_memory(function, &loop_blocks) {
        return Err(LoopUnrollReject::Memory);
    }
    if matches!(
        &loop_shape,
        LoopShape::HeaderTest(info)
            if is_simple_scalar_recurrence_body(function, info.body_target, induction.local)
    ) {
        return Err(LoopUnrollReject::ScalarRecurrence);
    }

    for block_id in &natural_loop.blocks {
        let Some(block) = function.blocks.get(*block_id) else {
            continue;
        };
        if matches!(block.terminator, Terminator::Call { .. }) {
            return Err(LoopUnrollReject::Call);
        }
    }

    unroll_by_two(function, natural_loop, loop_shape).map_err(|_| LoopUnrollReject::Rewrite)
}

/// Unroll by 2 by duplicating one loop iteration in the CFG.
///
/// Before: header -> body -> latch(cond -> header | exit)
/// After:  header -> body -> latch(cond -> cloned_header | exit)
///         cloned_header -> body' -> cloned_latch(cond -> header | exit)
fn unroll_by_two(
    function: &mut MirFunction,
    natural_loop: &NaturalLoop,
    loop_shape: LoopShape,
) -> Result<(), CompileError> {
    match loop_shape {
        LoopShape::HeaderTest(info) => {
            return unroll_header_test_by_two(function, natural_loop, info);
        }
        LoopShape::BottomTest => {}
    }

    let mut block_map = BTreeMap::<u32, BasicBlockId>::new();
    let local_map = BTreeMap::<u32, LocalId>::new();

    for block_id in &natural_loop.blocks {
        let new_id = function.blocks.push(BasicBlock {
            statements: Vec::new(),
            terminator: Terminator::Unreachable,
        });
        block_map.insert(block_id.raw(), new_id);
    }

    for block_id in &natural_loop.blocks {
        let Some(original) = function.blocks.get(*block_id).cloned() else {
            continue;
        };
        let cloned_id = block_map[&block_id.raw()];
        let cloned_block = BasicBlock {
            statements: original
                .statements
                .iter()
                .map(|s| remap_statement(s, &local_map))
                .collect(),
            terminator: remap_terminator(&original.terminator, &block_map, &local_map),
        };
        if let Some(b) = function.blocks.get_mut(cloned_id) {
            *b = cloned_block;
        }
    }

    let cloned_header = block_map[&natural_loop.header.raw()];
    let cloned_latch = block_map[&natural_loop.latch.raw()];
    retarget_original_continue(function, natural_loop, LoopShape::BottomTest, cloned_header)?;
    retarget_cloned_backedge(
        function,
        natural_loop,
        LoopShape::BottomTest,
        cloned_latch,
        cloned_header,
    )?;

    Ok(())
}

#[derive(Debug, Clone)]
enum LoopShape {
    BottomTest,
    HeaderTest(HeaderTestInfo),
}

#[derive(Debug, Clone)]
struct HeaderTestInfo {
    body_target: BasicBlockId,
    exit_target: BasicBlockId,
    bound: Operand,
    induction: LocalId,
}

#[derive(Debug, Clone, Copy)]
struct InductionInfo {
    local: LocalId,
    step: i32,
}

fn analyze_loop_shape(
    function: &MirFunction,
    natural_loop: &NaturalLoop,
    loop_blocks: &HashSet<BasicBlockId>,
    induction: InductionInfo,
) -> Result<LoopShape, CompileError> {
    if analyze_bottom_test_loop(function, natural_loop).is_ok() {
        return Ok(LoopShape::BottomTest);
    }
    analyze_header_test_loop(function, natural_loop, loop_blocks, induction)
}

fn analyze_bottom_test_loop(
    function: &MirFunction,
    natural_loop: &NaturalLoop,
) -> Result<(), CompileError> {
    let latch = function
        .blocks
        .get(natural_loop.latch)
        .ok_or_else(|| CompileError::new("missing latch"))?;

    let Terminator::SwitchBool {
        false_target,
        true_target,
        ..
    } = &latch.terminator
    else {
        return Err(CompileError::new("latch is not conditional"));
    };

    if *true_target == natural_loop.header || *false_target == natural_loop.header {
        Ok(())
    } else {
        Err(CompileError::new("latch doesn't branch to header"))
    }
}

fn analyze_header_test_loop(
    function: &MirFunction,
    natural_loop: &NaturalLoop,
    loop_blocks: &HashSet<BasicBlockId>,
    induction: InductionInfo,
) -> Result<LoopShape, CompileError> {
    let header = function
        .blocks
        .get(natural_loop.header)
        .ok_or_else(|| CompileError::new("missing header"))?;
    let Terminator::SwitchBool {
        false_target,
        true_target,
        ..
    } = &header.terminator
    else {
        return Err(CompileError::new("header not conditional"));
    };

    let latch = function
        .blocks
        .get(natural_loop.latch)
        .ok_or_else(|| CompileError::new("missing latch"))?;
    if !matches!(latch.terminator, Terminator::Goto(target) if target == natural_loop.header) {
        return Err(CompileError::new("latch not goto header"));
    }

    if !loop_blocks.contains(true_target) || loop_blocks.contains(false_target) {
        return Err(CompileError::new("unsupported header targets"));
    }
    if loop_blocks.len() != 2 || *true_target != natural_loop.latch {
        return Err(CompileError::new("unsupported header-tested body"));
    }
    if induction.step != 1 {
        return Err(CompileError::new("unsupported header-tested induction"));
    }
    let bound = header_test_bound(function, natural_loop.header, loop_blocks, induction.local)?;
    Ok(LoopShape::HeaderTest(HeaderTestInfo {
        body_target: *true_target,
        exit_target: *false_target,
        bound,
        induction: induction.local,
    }))
}

fn header_test_bound(
    function: &MirFunction,
    header_id: BasicBlockId,
    loop_blocks: &HashSet<BasicBlockId>,
    induction: LocalId,
) -> Result<Operand, CompileError> {
    let loop_defined = loop_defined_locals(function, loop_blocks);
    let header = function
        .blocks
        .get(header_id)
        .ok_or_else(|| CompileError::new("missing header"))?;
    let Terminator::SwitchBool { discr, .. } = &header.terminator else {
        return Err(CompileError::new("header not conditional"));
    };

    let Some(condition) = header_condition_bound(header, discr, induction) else {
        return Err(CompileError::new("unsupported header condition"));
    };
    if !header_condition_is_self_contained(header, &condition.locals) {
        return Err(CompileError::new("unsupported header condition statements"));
    }
    if !safe_header_bound(&condition.bound, &loop_defined) {
        return Err(CompileError::new("header bound is loop-defined"));
    }
    Ok(condition.bound)
}

#[derive(Debug, Clone)]
struct HeaderCondition {
    bound: Operand,
    locals: HashSet<LocalId>,
}

fn header_condition_bound(
    header: &BasicBlock,
    discr: &Operand,
    induction: LocalId,
) -> Option<HeaderCondition> {
    let discr_local = operand_local(discr)?;
    let mut locals = HashSet::new();
    let bound = header_condition_bound_from_local(header, discr_local, induction, &mut locals)?;
    Some(HeaderCondition { bound, locals })
}

fn header_condition_bound_from_local(
    header: &BasicBlock,
    local: LocalId,
    induction: LocalId,
    locals: &mut HashSet<LocalId>,
) -> Option<Operand> {
    if !locals.insert(local) {
        return None;
    }
    for statement in header.statements.iter().rev() {
        let Statement::Assign {
            place: Place::Local(def),
            rvalue,
        } = statement
        else {
            continue;
        };
        if *def != local {
            continue;
        }
        match rvalue {
            Rvalue::Binary {
                op: MirBinaryOp::Lt,
                lhs,
                rhs,
                ty: ScalarType::I32,
            } if operand_local(lhs) == Some(induction) => return Some(rhs.clone()),
            Rvalue::Binary {
                op: MirBinaryOp::Ne,
                lhs,
                rhs,
                ty: ScalarType::I32,
            } if is_i32_zero(rhs) => {
                return header_condition_bound_from_local(
                    header,
                    operand_local(lhs)?,
                    induction,
                    locals,
                );
            }
            Rvalue::Binary {
                op: MirBinaryOp::Ne,
                lhs,
                rhs,
                ty: ScalarType::I32,
            } if is_i32_zero(lhs) => {
                return header_condition_bound_from_local(
                    header,
                    operand_local(rhs)?,
                    induction,
                    locals,
                );
            }
            Rvalue::Use(operand) => {
                return header_condition_bound_from_local(
                    header,
                    operand_local(operand)?,
                    induction,
                    locals,
                );
            }
            _ => return None,
        }
    }
    None
}

fn header_condition_is_self_contained(
    header: &BasicBlock,
    condition_locals: &HashSet<LocalId>,
) -> bool {
    header.statements.iter().all(|statement| {
        matches!(
            statement,
            Statement::Assign {
                place: Place::Local(local),
                ..
            } if condition_locals.contains(local)
        )
    })
}

fn safe_header_bound(bound: &Operand, loop_defined: &HashSet<LocalId>) -> bool {
    match bound {
        Operand::Const(_) => true,
        Operand::Copy(place) | Operand::Move(place) => {
            matches!(place.as_ref(), Place::Local(local) if !loop_defined.contains(local))
        }
    }
}

fn is_i32_zero(operand: &Operand) -> bool {
    matches!(operand, Operand::Const(ConstValue::I32(0)))
}

fn unroll_header_test_by_two(
    function: &mut MirFunction,
    natural_loop: &NaturalLoop,
    info: HeaderTestInfo,
) -> Result<(), CompileError> {
    let original_body = function
        .blocks
        .get(info.body_target)
        .cloned()
        .ok_or_else(|| CompileError::new("missing header-tested body"))?;
    if !matches!(original_body.terminator, Terminator::Goto(target) if target == natural_loop.header)
    {
        return Err(CompileError::new("header-tested body not goto header"));
    }

    let first_cmp = push_temp(function, ".unroll.first_cmp", MirType::I32);
    let next_iv = push_temp(function, ".unroll.next_iv", MirType::I32);
    let second_cmp = push_temp(function, ".unroll.second_cmp", MirType::I32);
    let pair_cmp = push_temp(function, ".unroll.pair_cmp", MirType::I32);
    let remainder_cmp = push_temp(function, ".unroll.remainder_cmp", MirType::I32);

    let second_body = function.blocks.push(BasicBlock {
        statements: original_body.statements.clone(),
        terminator: Terminator::Goto(natural_loop.header),
    });
    let remainder_header = function.blocks.push(BasicBlock {
        statements: vec![assign_binary_i32(
            remainder_cmp,
            MirBinaryOp::Lt,
            copy_local(info.induction),
            info.bound.clone(),
        )],
        terminator: Terminator::SwitchBool {
            discr: copy_local(remainder_cmp),
            false_target: info.exit_target,
            true_target: BasicBlockId::from_raw(0),
        },
    });
    let remainder_body = function.blocks.push(BasicBlock {
        statements: original_body.statements,
        terminator: Terminator::Goto(info.exit_target),
    });

    let Some(header) = function.blocks.get_mut(natural_loop.header) else {
        return Err(CompileError::new("missing header"));
    };
    header.statements = vec![
        assign_binary_i32(
            first_cmp,
            MirBinaryOp::Lt,
            copy_local(info.induction),
            info.bound.clone(),
        ),
        assign_binary_i32(
            next_iv,
            MirBinaryOp::Add,
            copy_local(info.induction),
            const_i32(1),
        ),
        assign_binary_i32(
            second_cmp,
            MirBinaryOp::Lt,
            copy_local(next_iv),
            info.bound.clone(),
        ),
        assign_binary_i32(
            pair_cmp,
            MirBinaryOp::BitAnd,
            copy_local(first_cmp),
            copy_local(second_cmp),
        ),
    ];
    header.terminator = Terminator::SwitchBool {
        discr: copy_local(pair_cmp),
        false_target: remainder_header,
        true_target: info.body_target,
    };

    let Some(body) = function.blocks.get_mut(info.body_target) else {
        return Err(CompileError::new("missing header-tested body"));
    };
    body.terminator = Terminator::Goto(second_body);

    let Some(block) = function.blocks.get_mut(remainder_header) else {
        return Err(CompileError::new("missing remainder header"));
    };
    if let Terminator::SwitchBool { true_target, .. } = &mut block.terminator {
        *true_target = remainder_body;
    }

    Ok(())
}

fn retarget_original_continue(
    function: &mut MirFunction,
    natural_loop: &NaturalLoop,
    loop_shape: LoopShape,
    cloned_header: BasicBlockId,
) -> Result<(), CompileError> {
    let Some(block) = function.blocks.get_mut(natural_loop.latch) else {
        return Err(CompileError::new("missing latch"));
    };
    match (&mut block.terminator, loop_shape) {
        (
            Terminator::SwitchBool {
                false_target,
                true_target,
                ..
            },
            LoopShape::BottomTest,
        ) => {
            if *true_target == natural_loop.header {
                *true_target = cloned_header;
                Ok(())
            } else if *false_target == natural_loop.header {
                *false_target = cloned_header;
                Ok(())
            } else {
                Err(CompileError::new("latch doesn't branch to header"))
            }
        }
        (Terminator::Goto(target), LoopShape::HeaderTest(_)) if *target == natural_loop.header => {
            *target = cloned_header;
            Ok(())
        }
        (_, LoopShape::BottomTest) => Err(CompileError::new("latch not conditional")),
        (_, LoopShape::HeaderTest(_)) => Err(CompileError::new("latch not goto header")),
    }
}

fn retarget_cloned_backedge(
    function: &mut MirFunction,
    natural_loop: &NaturalLoop,
    loop_shape: LoopShape,
    cloned_latch: BasicBlockId,
    cloned_header: BasicBlockId,
) -> Result<(), CompileError> {
    let Some(block) = function.blocks.get_mut(cloned_latch) else {
        return Err(CompileError::new("missing cloned latch"));
    };
    match (&mut block.terminator, loop_shape) {
        (
            Terminator::SwitchBool {
                false_target,
                true_target,
                ..
            },
            LoopShape::BottomTest,
        ) => {
            if *true_target == cloned_header {
                *true_target = natural_loop.header;
            }
            if *false_target == cloned_header {
                *false_target = natural_loop.header;
            }
            Ok(())
        }
        (Terminator::Goto(target), LoopShape::HeaderTest(_)) if *target == cloned_header => {
            *target = natural_loop.header;
            Ok(())
        }
        (_, LoopShape::BottomTest) => Err(CompileError::new("cloned latch not conditional")),
        (_, LoopShape::HeaderTest(_)) => {
            Err(CompileError::new("cloned latch not goto cloned header"))
        }
    }
}

fn find_step_one_induction(
    function: &MirFunction,
    natural_loop: &NaturalLoop,
    loop_blocks: &HashSet<BasicBlockId>,
) -> Result<InductionInfo, CompileError> {
    let mut def_counts = HashMap::<LocalId, usize>::new();
    for block_id in loop_blocks {
        let Some(block) = function.blocks.get(*block_id) else {
            continue;
        };
        for statement in &block.statements {
            if let Statement::Assign {
                place: Place::Local(local),
                ..
            } = statement
            {
                *def_counts.entry(*local).or_default() += 1;
            }
        }
    }

    let latch = function
        .blocks
        .get(natural_loop.latch)
        .ok_or_else(|| CompileError::new("missing latch"))?;

    for (index, statement) in latch.statements.iter().enumerate() {
        let Statement::Assign {
            place: Place::Local(local),
            rvalue,
        } = statement
        else {
            if let Some(induction) = temp_induction(
                latch.statements.get(index),
                latch.statements.get(index + 1),
                &def_counts,
            ) {
                return Ok(induction);
            }
            continue;
        };
        if def_counts.get(local).copied().unwrap_or(0) == 1 {
            if let Some(step @ (1 | -1)) = induction_step(*local, rvalue) {
                return Ok(InductionInfo {
                    local: *local,
                    step,
                });
            }
        }
        if let Some(induction) = temp_induction(
            latch.statements.get(index),
            latch.statements.get(index + 1),
            &def_counts,
        ) {
            return Ok(induction);
        }
    }
    Err(CompileError::new("no step-1 induction"))
}

fn loop_touches_memory(function: &MirFunction, loop_blocks: &HashSet<BasicBlockId>) -> bool {
    for block_id in loop_blocks {
        let Some(block) = function.blocks.get(*block_id) else {
            continue;
        };
        for statement in &block.statements {
            if statement_touches_memory(statement) {
                return true;
            }
        }
        if terminator_touches_memory(&block.terminator) {
            return true;
        }
    }
    false
}

fn is_simple_scalar_recurrence_body(
    function: &MirFunction,
    body: BasicBlockId,
    induction: LocalId,
) -> bool {
    let Some(block) = function.blocks.get(body) else {
        return false;
    };
    let mut state_defs = 0usize;
    for statement in &block.statements {
        match statement {
            Statement::Assign {
                place: Place::Local(dst),
                rvalue,
            } if simple_scalar_recurrence_rvalue(rvalue) => {
                if *dst != induction {
                    state_defs += 1;
                }
            }
            _ => return false,
        }
    }

    !block.statements.is_empty() && state_defs >= 2
}

fn simple_scalar_recurrence_rvalue(rvalue: &Rvalue) -> bool {
    match rvalue {
        Rvalue::Use(operand) => recurrence_operand(operand),
        Rvalue::Binary {
            op: MirBinaryOp::Add | MirBinaryOp::Sub,
            lhs,
            rhs,
            ty: ScalarType::I32,
        } => recurrence_operand(lhs) && recurrence_operand(rhs),
        _ => false,
    }
}

fn recurrence_operand(operand: &Operand) -> bool {
    matches!(
        operand,
        Operand::Const(ConstValue::I32(_)) | Operand::Copy(_) | Operand::Move(_)
    )
}

fn statement_touches_memory(statement: &Statement) -> bool {
    match statement {
        Statement::Assign { place, rvalue } => {
            place_value_touches_memory(place) || rvalue_touches_memory(rvalue)
        }
        Statement::Store { .. } | Statement::ZeroInit { .. } => true,
    }
}

fn terminator_touches_memory(terminator: &Terminator) -> bool {
    match terminator {
        Terminator::SwitchBool { discr, .. } => operand_touches_memory(discr),
        Terminator::Call {
            args, destination, ..
        } => {
            args.iter().any(operand_touches_memory)
                || destination.as_ref().is_some_and(place_value_touches_memory)
        }
        Terminator::Return(Some(value)) => operand_touches_memory(value),
        Terminator::Goto(_) | Terminator::Return(None) | Terminator::Unreachable => false,
    }
}

fn rvalue_touches_memory(rvalue: &Rvalue) -> bool {
    match rvalue {
        Rvalue::Use(operand) => operand_touches_memory(operand),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => operand_touches_memory(arg),
        Rvalue::Binary { lhs, rhs, .. } => {
            operand_touches_memory(lhs) || operand_touches_memory(rhs)
        }
        Rvalue::AddressOf(place) => place_address_touches_memory(place),
        Rvalue::Load(_) => true,
    }
}

fn operand_touches_memory(operand: &Operand) -> bool {
    match operand {
        Operand::Copy(place) | Operand::Move(place) => {
            place_value_touches_memory(place) || place_address_touches_memory(place)
        }
        Operand::Const(_) => false,
    }
}

fn place_value_touches_memory(place: &Place) -> bool {
    match place {
        Place::Local(_) => false,
        Place::Global(_) | Place::Deref(_) | Place::Index { .. } => true,
    }
}

fn place_address_touches_memory(place: &Place) -> bool {
    match place {
        Place::Index { base, index, .. } => {
            place_address_touches_memory(base) || operand_touches_memory(index)
        }
        Place::Local(_) | Place::Global(_) | Place::Deref(_) => false,
    }
}

fn loop_defined_locals(
    function: &MirFunction,
    loop_blocks: &HashSet<BasicBlockId>,
) -> HashSet<LocalId> {
    let mut locals = HashSet::new();
    for block_id in loop_blocks {
        let Some(block) = function.blocks.get(*block_id) else {
            continue;
        };
        for statement in &block.statements {
            if let Statement::Assign {
                place: Place::Local(local),
                ..
            } = statement
            {
                locals.insert(*local);
            }
        }
    }
    locals
}

fn temp_induction(
    first: Option<&Statement>,
    second: Option<&Statement>,
    def_counts: &HashMap<LocalId, usize>,
) -> Option<InductionInfo> {
    let Statement::Assign {
        place: Place::Local(temp),
        rvalue,
    } = first?
    else {
        return None;
    };
    let Statement::Assign {
        place: Place::Local(local),
        rvalue: Rvalue::Use(Operand::Copy(value)),
    } = second?
    else {
        return None;
    };
    if value.as_ref() != &Place::Local(*temp) {
        return None;
    }
    if def_counts.get(local).copied().unwrap_or(0) != 1 {
        return None;
    }
    let step = induction_step(*local, rvalue)?;
    if !matches!(step, 1 | -1) {
        return None;
    }
    Some(InductionInfo {
        local: *local,
        step,
    })
}

fn push_temp(function: &mut MirFunction, name: &str, ty: MirType) -> LocalId {
    function.locals.push(LocalDecl {
        name: Some(name.to_string()),
        ty,
        object: None,
        kind: LocalKind::Temp,
    })
}

fn assign_binary_i32(local: LocalId, op: MirBinaryOp, lhs: Operand, rhs: Operand) -> Statement {
    Statement::Assign {
        place: Place::Local(local),
        rvalue: Rvalue::Binary {
            op,
            lhs,
            rhs,
            ty: ScalarType::I32,
        },
    }
}

fn copy_local(local: LocalId) -> Operand {
    Operand::Copy(Box::new(Place::Local(local)))
}

fn const_i32(value: i32) -> Operand {
    Operand::Const(ConstValue::I32(value))
}

fn induction_step(local: LocalId, rvalue: &Rvalue) -> Option<i32> {
    let Rvalue::Binary {
        op,
        lhs,
        rhs,
        ty: ScalarType::I32,
    } = rvalue
    else {
        return None;
    };
    match op {
        MirBinaryOp::Add => {
            if operand_local(lhs) == Some(local) {
                operand_const_i32(rhs)
            } else if operand_local(rhs) == Some(local) {
                operand_const_i32(lhs)
            } else {
                None
            }
        }
        MirBinaryOp::Sub if operand_local(lhs) == Some(local) => operand_const_i32(rhs).map(|v| -v),
        _ => None,
    }
}

fn unique_goto_preheader(
    function: &MirFunction,
    cfg: &Cfg,
    natural_loop: &NaturalLoop,
) -> Result<Option<BasicBlockId>, CompileError> {
    let loop_blocks = natural_loop.blocks.iter().copied().collect::<HashSet<_>>();
    let outside_preds = cfg
        .predecessors(natural_loop.header)
        .iter()
        .copied()
        .filter(|pred| !loop_blocks.contains(pred))
        .collect::<Vec<_>>();
    let [preheader] = outside_preds.as_slice() else {
        return Ok(None);
    };
    let Some(block) = function.blocks.get(*preheader) else {
        return Ok(None);
    };
    Ok(
        matches!(block.terminator, Terminator::Goto(target) if target == natural_loop.header)
            .then_some(*preheader),
    )
}

fn remap_statement(statement: &Statement, local_map: &BTreeMap<u32, LocalId>) -> Statement {
    match statement {
        Statement::Assign { place, rvalue } => Statement::Assign {
            place: remap_place(place, local_map),
            rvalue: remap_rvalue(rvalue, local_map),
        },
        Statement::Store { address, value, ty } => Statement::Store {
            address: remap_operand(address, local_map),
            value: remap_operand(value, local_map),
            ty: *ty,
        },
        Statement::ZeroInit {
            place,
            elements,
            element,
        } => Statement::ZeroInit {
            place: remap_place(place, local_map),
            elements: *elements,
            element: *element,
        },
    }
}

fn remap_terminator(
    terminator: &Terminator,
    block_map: &BTreeMap<u32, BasicBlockId>,
    local_map: &BTreeMap<u32, LocalId>,
) -> Terminator {
    match terminator {
        Terminator::Goto(target) => Terminator::Goto(remap_block(*target, block_map)),
        Terminator::SwitchBool {
            discr,
            false_target,
            true_target,
        } => Terminator::SwitchBool {
            discr: remap_operand(discr, local_map),
            false_target: remap_block(*false_target, block_map),
            true_target: remap_block(*true_target, block_map),
        },
        Terminator::Return(value) => {
            Terminator::Return(value.as_ref().map(|v| remap_operand(v, local_map)))
        }
        Terminator::Call {
            callee,
            args,
            destination,
            target,
        } => Terminator::Call {
            callee: *callee,
            args: args.iter().map(|a| remap_operand(a, local_map)).collect(),
            destination: destination.as_ref().map(|p| remap_place(p, local_map)),
            target: remap_block(*target, block_map),
        },
        Terminator::Unreachable => Terminator::Unreachable,
    }
}

fn remap_block(block: BasicBlockId, block_map: &BTreeMap<u32, BasicBlockId>) -> BasicBlockId {
    block_map.get(&block.raw()).copied().unwrap_or(block)
}

fn remap_place(place: &Place, local_map: &BTreeMap<u32, LocalId>) -> Place {
    match place {
        Place::Local(local) => Place::Local(remap_local(*local, local_map)),
        Place::Global(symbol) => Place::Global(*symbol),
        Place::Deref(local) => Place::Deref(remap_local(*local, local_map)),
        Place::Index {
            base,
            index,
            stride,
            element,
        } => Place::Index {
            base: Box::new(remap_place(base, local_map)),
            index: remap_operand(index, local_map),
            stride: *stride,
            element: *element,
        },
    }
}

fn remap_operand(operand: &Operand, local_map: &BTreeMap<u32, LocalId>) -> Operand {
    match operand {
        Operand::Const(value) => Operand::Const(*value),
        Operand::Copy(place) => Operand::Copy(Box::new(remap_place(place, local_map))),
        Operand::Move(place) => Operand::Move(Box::new(remap_place(place, local_map))),
    }
}

fn remap_rvalue(rvalue: &Rvalue, local_map: &BTreeMap<u32, LocalId>) -> Rvalue {
    match rvalue {
        Rvalue::Use(operand) => Rvalue::Use(remap_operand(operand, local_map)),
        Rvalue::Unary { op, arg, ty } => Rvalue::Unary {
            op: *op,
            arg: remap_operand(arg, local_map),
            ty: *ty,
        },
        Rvalue::Binary { op, lhs, rhs, ty } => Rvalue::Binary {
            op: *op,
            lhs: remap_operand(lhs, local_map),
            rhs: remap_operand(rhs, local_map),
            ty: *ty,
        },
        Rvalue::Cast { arg, from, to } => Rvalue::Cast {
            arg: remap_operand(arg, local_map),
            from: *from,
            to: *to,
        },
        Rvalue::AddressOf(place) => Rvalue::AddressOf(remap_place(place, local_map)),
        Rvalue::Load(place) => Rvalue::Load(remap_place(place, local_map)),
    }
}

fn remap_local(local: LocalId, local_map: &BTreeMap<u32, LocalId>) -> LocalId {
    local_map.get(&local.raw()).copied().unwrap_or(local)
}

fn operand_local(operand: &Operand) -> Option<LocalId> {
    match operand {
        Operand::Copy(place) | Operand::Move(place) => match place.as_ref() {
            Place::Local(local) => Some(*local),
            _ => None,
        },
        Operand::Const(_) => None,
    }
}

fn operand_const_i32(operand: &Operand) -> Option<i32> {
    match operand {
        Operand::Const(ConstValue::I32(value)) => Some(*value),
        _ => None,
    }
}
