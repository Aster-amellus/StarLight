use std::collections::{BTreeMap, BTreeSet};

use crate::error::CompileError;
use crate::hir::{ConstValue, HirType, ScalarType};
use crate::mir::analysis::range::{RangeFacts, RangeState};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::{
    BasicBlockId, LocalDecl, LocalId, LocalKind, MirBinaryOp, MirFunction, MirProgram, MirType,
    Operand, Place, Rvalue, Statement, Terminator,
};

pub struct BitLoopCallSimplify;

impl MirPass for BitLoopCallSimplify {
    fn name(&self) -> &'static str {
        "bit-loop-call-simplify"
    }

    fn run(&mut self, program: &mut MirProgram) -> Result<(), CompileError> {
        let candidates = collect_bit_loop_candidates(program);
        if candidates.is_empty() {
            return Ok(());
        }
        let range_facts = collect_range_facts(program);
        rewrite_program(program, &candidates, &range_facts)?;
        Ok(())
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        let candidates = collect_bit_loop_candidates(program);
        if candidates.is_empty() {
            return Ok(PreservedAnalyses::All);
        }
        ctx.stats
            .inc(self.name(), "candidate_functions", candidates.len());
        let range_facts = program
            .functions
            .iter()
            .map(|function| {
                (
                    function.symbol.raw(),
                    ctx.analyses.range_facts(function).clone(),
                )
            })
            .collect::<BTreeMap<_, _>>();
        let stats = rewrite_program(program, &candidates, &range_facts)?;
        stats.record(ctx, self.name());
        if stats.total() > 0 {
            Ok(PreservedAnalyses::None)
        } else {
            Ok(PreservedAnalyses::All)
        }
    }
}

fn rewrite_program(
    program: &mut MirProgram,
    candidates: &BTreeMap<u32, BitLoopKind>,
    range_facts: &BTreeMap<u32, RangeFacts>,
) -> Result<RewriteStats, CompileError> {
    let mut stats = RewriteStats::default();
    for function in &mut program.functions {
        let facts = range_facts
            .get(&function.symbol.raw())
            .unwrap_or_else(|| unreachable!("range facts were built for every function"));
        stats += rewrite_function(function, candidates, facts)?;
    }
    Ok(stats)
}

fn collect_bit_loop_candidates(program: &MirProgram) -> BTreeMap<u32, BitLoopKind> {
    program
        .functions
        .iter()
        .filter_map(|function| {
            classify_bit_loop_candidate(function).map(|kind| (function.symbol.raw(), kind))
        })
        .collect()
}

fn collect_range_facts(program: &MirProgram) -> BTreeMap<u32, RangeFacts> {
    program
        .functions
        .iter()
        .map(|function| (function.symbol.raw(), RangeFacts::new(function)))
        .collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BitLoopKind {
    LowMaskAnd,
    Xor,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct RewriteStats {
    low_mask_and_calls: usize,
    xor_calls: usize,
}

impl RewriteStats {
    fn total(self) -> usize {
        self.low_mask_and_calls + self.xor_calls
    }

    fn record(self, ctx: &mut MirPassContext, pass_name: &str) {
        if self.total() > 0 {
            ctx.stats.inc(pass_name, "calls_rewritten", self.total());
        }
        if self.low_mask_and_calls > 0 {
            ctx.stats
                .inc(pass_name, "low_mask_and_calls", self.low_mask_and_calls);
        }
        if self.xor_calls > 0 {
            ctx.stats.inc(pass_name, "xor_calls", self.xor_calls);
        }
    }
}

impl std::ops::AddAssign for RewriteStats {
    fn add_assign(&mut self, rhs: Self) {
        self.low_mask_and_calls += rhs.low_mask_and_calls;
        self.xor_calls += rhs.xor_calls;
    }
}

fn classify_bit_loop_candidate(function: &MirFunction) -> Option<BitLoopKind> {
    if is_low_mask_and_candidate(function) {
        Some(BitLoopKind::LowMaskAnd)
    } else if is_xor_candidate(function) {
        Some(BitLoopKind::Xor)
    } else {
        None
    }
}

fn is_bit_loop_signature(function: &MirFunction) -> bool {
    if function.sig.ret != HirType::I32
        || function.sig.params.len() != 2
        || function
            .sig
            .params
            .iter()
            .any(|param| param.ty != HirType::I32)
        || function
            .locals
            .iter()
            .any(|(_, local)| local.object.is_some())
    {
        return false;
    }
    true
}

fn is_low_mask_and_candidate(function: &MirFunction) -> bool {
    if !is_bit_loop_signature(function) {
        return false;
    }

    let params = param_locals(function);
    let [lhs_param, rhs_param] = params.as_slice() else {
        return false;
    };

    let Some(entry) = function.blocks.get(function.entry) else {
        return false;
    };
    let Some((len, result, power, header)) = match_low_mask_entry(entry) else {
        return false;
    };
    let Some((body, exit)) = match_low_mask_header(function, header, len) else {
        return false;
    };
    if !matches!(
        function.blocks.get(exit).map(|block| &block.terminator),
        Some(Terminator::Return(Some(Operand::Copy(place) | Operand::Move(place))))
            if matches!(place.as_ref(), Place::Local(local) if *local == result)
    ) {
        return false;
    }

    let Some(body_block) = function.blocks.get(body) else {
        return false;
    };
    let body_origins = block_origins(body_block, *lhs_param, *rhs_param);
    let Some((next, check_rhs)) =
        match_low_mask_body(body_block, &body_origins, *lhs_param, *rhs_param)
    else {
        return false;
    };

    let Some(next_block) = function.blocks.get(next) else {
        return false;
    };
    if !match_low_mask_next(next_block, power, len, header) {
        return false;
    }

    let Some(rhs_block) = function.blocks.get(check_rhs) else {
        return false;
    };
    let rhs_origins = block_origins_from(rhs_block, &body_origins, *lhs_param, *rhs_param);
    let Some(add_result) = match_low_mask_rhs_check(rhs_block, &rhs_origins, next) else {
        return false;
    };

    let Some(add_block) = function.blocks.get(add_result) else {
        return false;
    };
    match_low_mask_add(add_block, result, power, next)
}

fn is_xor_candidate(function: &MirFunction) -> bool {
    if !is_bit_loop_signature(function) {
        return false;
    }

    let params = param_locals(function);
    let [lhs_param, rhs_param] = params.as_slice() else {
        return false;
    };

    let Some(entry) = function.blocks.get(function.entry) else {
        return false;
    };
    let Some((len, result, power, header)) = match_low_mask_entry(entry) else {
        return false;
    };
    let Some((body, exit)) = match_low_mask_header(function, header, len) else {
        return false;
    };
    if !matches!(
        function.blocks.get(exit).map(|block| &block.terminator),
        Some(Terminator::Return(Some(Operand::Copy(place) | Operand::Move(place))))
            if matches!(place.as_ref(), Place::Local(local) if *local == result)
    ) {
        return false;
    }

    let Some(body_block) = function.blocks.get(body) else {
        return false;
    };
    let body_origins = block_origins(body_block, *lhs_param, *rhs_param);
    let Some((next, add_result)) =
        match_xor_body(body_block, &body_origins, *lhs_param, *rhs_param)
    else {
        return false;
    };

    let Some(next_block) = function.blocks.get(next) else {
        return false;
    };
    if !match_low_mask_next(next_block, power, len, header) {
        return false;
    }

    let Some(add_block) = function.blocks.get(add_result) else {
        return false;
    };
    match_low_mask_add(add_block, result, power, next)
}

fn param_locals(function: &MirFunction) -> Vec<LocalId> {
    function
        .locals
        .iter()
        .filter(|(_, local)| local.kind == LocalKind::Param && local.ty == MirType::I32)
        .map(|(local, _)| local)
        .collect()
}

fn match_low_mask_entry(
    block: &crate::mir::BasicBlock,
) -> Option<(LocalId, LocalId, LocalId, BasicBlockId)> {
    let Terminator::Goto(header) = block.terminator else {
        return None;
    };
    let mut len = None;
    let mut result = None;
    let mut power = None;
    for statement in &block.statements {
        let (local, value) = const_assign(statement)?;
        match value {
            32 => len = Some(local),
            0 => result = Some(local),
            1 => power = Some(local),
            _ => {}
        }
    }
    Some((len?, result?, power?, header))
}

fn match_low_mask_header(
    function: &MirFunction,
    header: BasicBlockId,
    len: LocalId,
) -> Option<(BasicBlockId, BasicBlockId)> {
    let block = function.blocks.get(header)?;
    let Terminator::SwitchBool {
        discr,
        false_target,
        true_target,
    } = &block.terminator
    else {
        return None;
    };
    let mut origins = BTreeMap::new();
    for statement in &block.statements {
        transfer_origin(statement, &mut origins, None, None);
    }
    if !operand_origin(discr, &origins)
        .is_some_and(|origin| matches!(origin, Origin::CompareLenNonZero(local) if local == len))
    {
        return None;
    }
    Some((*true_target, *false_target))
}

fn match_low_mask_body(
    block: &crate::mir::BasicBlock,
    origins: &BTreeMap<u32, Origin>,
    lhs_param: LocalId,
    rhs_param: LocalId,
) -> Option<(BasicBlockId, BasicBlockId)> {
    if !updates_param_with_div2(block, origins, lhs_param, Origin::DivParam(0))
        || !updates_param_with_div2(block, origins, rhs_param, Origin::DivParam(1))
    {
        return None;
    }
    let Terminator::SwitchBool {
        discr,
        false_target,
        true_target,
    } = &block.terminator
    else {
        return None;
    };
    if !operand_origin(discr, origins)
        .is_some_and(|origin| matches!(origin, Origin::RemParamEqOne(0)))
    {
        return None;
    }
    Some((*false_target, *true_target))
}

fn match_xor_body(
    block: &crate::mir::BasicBlock,
    origins: &BTreeMap<u32, Origin>,
    lhs_param: LocalId,
    rhs_param: LocalId,
) -> Option<(BasicBlockId, BasicBlockId)> {
    if !updates_param_with_div2(block, origins, lhs_param, Origin::DivParam(0))
        || !updates_param_with_div2(block, origins, rhs_param, Origin::DivParam(1))
    {
        return None;
    }
    let Terminator::SwitchBool {
        discr,
        false_target,
        true_target,
    } = &block.terminator
    else {
        return None;
    };
    if !operand_origin(discr, origins).is_some_and(|origin| matches!(origin, Origin::RemParamsNe)) {
        return None;
    }
    Some((*false_target, *true_target))
}

fn match_low_mask_next(
    block: &crate::mir::BasicBlock,
    power: LocalId,
    len: LocalId,
    header: BasicBlockId,
) -> bool {
    if !matches!(block.terminator, Terminator::Goto(target) if target == header) {
        return false;
    }
    block_updates_from_local_const_binary(block, power, MirBinaryOp::Mul, power, 2)
        && block_updates_from_local_const_binary(block, len, MirBinaryOp::Sub, len, 1)
}

fn match_low_mask_rhs_check(
    block: &crate::mir::BasicBlock,
    origins: &BTreeMap<u32, Origin>,
    next: BasicBlockId,
) -> Option<BasicBlockId> {
    let Terminator::SwitchBool {
        discr,
        false_target,
        true_target,
    } = &block.terminator
    else {
        return None;
    };
    if *false_target != next
        || !operand_origin(discr, origins)
            .is_some_and(|origin| matches!(origin, Origin::RemParamEqOne(1)))
    {
        return None;
    }
    Some(*true_target)
}

fn match_low_mask_add(
    block: &crate::mir::BasicBlock,
    result: LocalId,
    power: LocalId,
    next: BasicBlockId,
) -> bool {
    matches!(block.terminator, Terminator::Goto(target) if target == next)
        && block_updates_from_local_pair_add(block, result, result, power)
}

fn block_updates_from_local_const_binary(
    block: &crate::mir::BasicBlock,
    target: LocalId,
    expected_op: MirBinaryOp,
    lhs_local: LocalId,
    rhs_const: i32,
) -> bool {
    let mut temps = BTreeSet::new();
    for statement in &block.statements {
        let Statement::Assign {
            place: Place::Local(local),
            rvalue,
        } = statement
        else {
            continue;
        };
        if matches!(
            rvalue,
            Rvalue::Binary {
                op,
                lhs,
                rhs,
                ty: ScalarType::I32,
            } if *op == expected_op
                && operand_local(lhs) == Some(lhs_local)
                && operand_const_i32(rhs) == Some(rhs_const)
        ) {
            if *local == target {
                return true;
            }
            temps.insert(local.raw());
            continue;
        }
        if *local == target
            && matches!(rvalue, Rvalue::Use(operand) if operand_local(operand).is_some_and(|source| temps.contains(&source.raw())))
        {
            return true;
        }
    }
    false
}

fn block_updates_from_local_pair_add(
    block: &crate::mir::BasicBlock,
    target: LocalId,
    lhs_local: LocalId,
    rhs_local: LocalId,
) -> bool {
    let mut temps = BTreeSet::new();
    for statement in &block.statements {
        let Statement::Assign {
            place: Place::Local(local),
            rvalue,
        } = statement
        else {
            continue;
        };
        if matches!(
            rvalue,
            Rvalue::Binary {
                op: MirBinaryOp::Add,
                lhs,
                rhs,
                ty: ScalarType::I32,
            } if (operand_local(lhs) == Some(lhs_local) && operand_local(rhs) == Some(rhs_local))
                || (operand_local(lhs) == Some(rhs_local) && operand_local(rhs) == Some(lhs_local))
        ) {
            if *local == target {
                return true;
            }
            temps.insert(local.raw());
            continue;
        }
        if *local == target
            && matches!(rvalue, Rvalue::Use(operand) if operand_local(operand).is_some_and(|source| temps.contains(&source.raw())))
        {
            return true;
        }
    }
    false
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Origin {
    RemParam(usize),
    DivParam(usize),
    RemParamEqOne(usize),
    RemParamsNe,
    CompareLenNonZero(LocalId),
}

fn block_origins(
    block: &crate::mir::BasicBlock,
    lhs_param: LocalId,
    rhs_param: LocalId,
) -> BTreeMap<u32, Origin> {
    block_origins_from(block, &BTreeMap::new(), lhs_param, rhs_param)
}

fn block_origins_from(
    block: &crate::mir::BasicBlock,
    incoming: &BTreeMap<u32, Origin>,
    lhs_param: LocalId,
    rhs_param: LocalId,
) -> BTreeMap<u32, Origin> {
    let mut origins = incoming.clone();
    for statement in &block.statements {
        transfer_origin(statement, &mut origins, Some(lhs_param), Some(rhs_param));
    }
    origins
}

fn transfer_origin(
    statement: &Statement,
    origins: &mut BTreeMap<u32, Origin>,
    lhs_param: Option<LocalId>,
    rhs_param: Option<LocalId>,
) {
    let Statement::Assign {
        place: Place::Local(dst),
        rvalue,
    } = statement
    else {
        return;
    };
    let origin = match rvalue {
        Rvalue::Use(operand) => operand_origin(operand, origins),
        Rvalue::Binary {
            op: MirBinaryOp::Rem,
            lhs,
            rhs,
            ty: ScalarType::I32,
        } if operand_const_i32(rhs) == Some(2) => match operand_local(lhs) {
            Some(local) if Some(local) == lhs_param => Some(Origin::RemParam(0)),
            Some(local) if Some(local) == rhs_param => Some(Origin::RemParam(1)),
            _ => None,
        },
        Rvalue::Binary {
            op: MirBinaryOp::Div,
            lhs,
            rhs,
            ty: ScalarType::I32,
        } if operand_const_i32(rhs) == Some(2) => match operand_local(lhs) {
            Some(local) if Some(local) == lhs_param => Some(Origin::DivParam(0)),
            Some(local) if Some(local) == rhs_param => Some(Origin::DivParam(1)),
            _ => None,
        },
        Rvalue::Binary {
            op: MirBinaryOp::Eq,
            lhs,
            rhs,
            ty: ScalarType::I32,
        } if operand_const_i32(rhs) == Some(1) => match operand_origin(lhs, origins) {
            Some(Origin::RemParam(index)) => Some(Origin::RemParamEqOne(index)),
            _ => None,
        },
        Rvalue::Binary {
            op: MirBinaryOp::Ne,
            lhs,
            rhs,
            ty: ScalarType::I32,
        } if matches!(
            (operand_origin(lhs, origins), operand_origin(rhs, origins)),
            (Some(Origin::RemParam(0)), Some(Origin::RemParam(1)))
                | (Some(Origin::RemParam(1)), Some(Origin::RemParam(0)))
        ) =>
        {
            Some(Origin::RemParamsNe)
        }
        Rvalue::Binary {
            op: MirBinaryOp::Ne,
            lhs,
            rhs,
            ty: ScalarType::I32,
        } if operand_const_i32(rhs) == Some(0) => match operand_origin(lhs, origins) {
            Some(Origin::RemParamEqOne(index)) => Some(Origin::RemParamEqOne(index)),
            Some(Origin::RemParamsNe) => Some(Origin::RemParamsNe),
            Some(Origin::CompareLenNonZero(local)) => Some(Origin::CompareLenNonZero(local)),
            _ => operand_local(lhs).map(Origin::CompareLenNonZero),
        },
        Rvalue::Unary { .. }
        | Rvalue::Binary { .. }
        | Rvalue::Cast { .. }
        | Rvalue::AddressOf(_)
        | Rvalue::Load(_) => None,
    };
    if let Some(origin) = origin {
        origins.insert(dst.raw(), origin);
    } else {
        origins.remove(&dst.raw());
    }
}

fn updates_param_with_div2(
    block: &crate::mir::BasicBlock,
    origins: &BTreeMap<u32, Origin>,
    param: LocalId,
    expected: Origin,
) -> bool {
    block.statements.iter().any(|statement| {
        matches!(
            statement,
            Statement::Assign {
                place: Place::Local(local),
                rvalue: Rvalue::Use(operand),
            } if *local == param && operand_origin(operand, origins) == Some(expected)
        )
    })
}

fn rewrite_function(
    function: &mut MirFunction,
    candidates: &BTreeMap<u32, BitLoopKind>,
    range_facts: &RangeFacts,
) -> Result<RewriteStats, CompileError> {
    let mut stats = RewriteStats::default();
    let block_ids = function.blocks.ids().collect::<Vec<_>>();
    for block_id in block_ids {
        let range_state = block_exit_range_state(function, range_facts, block_id);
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
        let Some(kind) = candidates.get(&callee.raw()).copied() else {
            continue;
        };
        if args.len() != 2 {
            continue;
        };
        let Some(destination) = destination else {
            let Some(block) = function.blocks.get_mut(block_id) else {
                return Err(CompileError::new(
                    "internal error: missing bit-loop call block",
                ));
            };
            block.terminator = Terminator::Goto(target);
            match kind {
                BitLoopKind::LowMaskAnd => stats.low_mask_and_calls += 1,
                BitLoopKind::Xor => stats.xor_calls += 1,
            }
            continue;
        };
        match kind {
            BitLoopKind::LowMaskAnd => {
                let Some((dynamic, mask)) = low_mask_call_args(&args) else {
                    continue;
                };
                rewrite_low_mask_call(function, block_id, dynamic, mask, destination, target)?;
                stats.low_mask_and_calls += 1;
            }
            BitLoopKind::Xor => {
                let Some((nonnegative, other)) = nonnegative_xor_call_args(&args, &range_state)
                else {
                    continue;
                };
                rewrite_xor_call(function, block_id, nonnegative, other, destination, target)?;
                stats.xor_calls += 1;
            }
        }
    }
    Ok(stats)
}

fn block_exit_range_state(
    function: &MirFunction,
    range_facts: &RangeFacts,
    block_id: BasicBlockId,
) -> RangeState {
    let mut state = range_facts
        .in_state(function, block_id)
        .cloned()
        .unwrap_or_else(|| RangeState::unknown(function.locals.len()));
    if let Some(block) = function.blocks.get(block_id) {
        for statement in &block.statements {
            state.transfer_statement(statement);
        }
    }
    state
}

fn low_mask_call_args(args: &[Operand]) -> Option<(Operand, i32)> {
    match (
        args.first().and_then(operand_const_i32),
        args.get(1).and_then(operand_const_i32),
    ) {
        (Some(mask), _) if is_positive_low_mask(mask) => Some((args[1].clone(), mask)),
        (_, Some(mask)) if is_positive_low_mask(mask) => Some((args[0].clone(), mask)),
        _ => None,
    }
}

fn is_positive_low_mask(value: i32) -> bool {
    let value = i64::from(value);
    value > 0 && ((value + 1) & value) == 0
}

fn nonnegative_xor_call_args(
    args: &[Operand],
    range_state: &RangeState,
) -> Option<(Operand, Operand)> {
    let lhs = args.first()?;
    let rhs = args.get(1)?;
    if range_state.operand_is_nonnegative(lhs) {
        Some((lhs.clone(), rhs.clone()))
    } else if range_state.operand_is_nonnegative(rhs) {
        Some((rhs.clone(), lhs.clone()))
    } else {
        None
    }
}

fn rewrite_low_mask_call(
    function: &mut MirFunction,
    block_id: BasicBlockId,
    dynamic: Operand,
    mask: i32,
    destination: Place,
    target: BasicBlockId,
) -> Result<(), CompileError> {
    let arg = push_temp(function, "bitmask.arg");
    let positive = push_temp(function, "bitmask.positive");
    let low = push_temp(function, "bitmask.low");
    let keep = push_temp(function, "bitmask.keep");
    let value = push_temp(function, "bitmask.value");
    let Some(block) = function.blocks.get_mut(block_id) else {
        return Err(CompileError::new(
            "internal error: missing bit-loop rewrite block",
        ));
    };
    block.statements.extend([
        assign(arg, Rvalue::Use(dynamic)),
        assign(
            positive,
            binary(MirBinaryOp::Gt, copy_local(arg), const_i32(0)),
        ),
        assign(
            low,
            binary(MirBinaryOp::BitAnd, copy_local(arg), const_i32(mask)),
        ),
        assign(
            keep,
            binary(MirBinaryOp::Sub, const_i32(0), copy_local(positive)),
        ),
        assign(
            value,
            binary(MirBinaryOp::BitAnd, copy_local(low), copy_local(keep)),
        ),
        Statement::Assign {
            place: destination,
            rvalue: Rvalue::Use(copy_local(value)),
        },
    ]);
    block.terminator = Terminator::Goto(target);
    Ok(())
}

fn rewrite_xor_call(
    function: &mut MirFunction,
    block_id: BasicBlockId,
    nonnegative: Operand,
    other: Operand,
    destination: Place,
    target: BasicBlockId,
) -> Result<(), CompileError> {
    let lhs = push_temp(function, "bitxor.nonnegative");
    let rhs = push_temp(function, "bitxor.other");
    let other_negative = push_temp(function, "bitxor.other_negative");
    let positive_xor = push_temp(function, "bitxor.positive_xor");
    let negative_other = push_temp(function, "bitxor.negative_other");
    let negative_or = push_temp(function, "bitxor.negative_or");
    let mask = push_temp(function, "bitxor.mask");
    let inverse_mask = push_temp(function, "bitxor.inverse_mask");
    let positive_part = push_temp(function, "bitxor.positive_part");
    let negative_part = push_temp(function, "bitxor.negative_part");
    let value = push_temp(function, "bitxor.value");
    let Some(block) = function.blocks.get_mut(block_id) else {
        return Err(CompileError::new(
            "internal error: missing bit-loop xor rewrite block",
        ));
    };
    block.statements.extend([
        assign(lhs, Rvalue::Use(nonnegative)),
        assign(rhs, Rvalue::Use(other)),
        assign(
            other_negative,
            binary(MirBinaryOp::Lt, copy_local(rhs), const_i32(0)),
        ),
        assign(
            positive_xor,
            binary(MirBinaryOp::BitXor, copy_local(lhs), copy_local(rhs)),
        ),
        assign(
            negative_other,
            binary(MirBinaryOp::Sub, const_i32(0), copy_local(rhs)),
        ),
        assign(
            negative_or,
            binary(
                MirBinaryOp::BitOr,
                copy_local(lhs),
                copy_local(negative_other),
            ),
        ),
        assign(
            mask,
            binary(MirBinaryOp::Sub, const_i32(0), copy_local(other_negative)),
        ),
        assign(
            inverse_mask,
            binary(MirBinaryOp::BitXor, copy_local(mask), const_i32(-1)),
        ),
        assign(
            positive_part,
            binary(
                MirBinaryOp::BitAnd,
                copy_local(positive_xor),
                copy_local(inverse_mask),
            ),
        ),
        assign(
            negative_part,
            binary(
                MirBinaryOp::BitAnd,
                copy_local(negative_or),
                copy_local(mask),
            ),
        ),
        assign(
            value,
            binary(
                MirBinaryOp::BitOr,
                copy_local(positive_part),
                copy_local(negative_part),
            ),
        ),
        Statement::Assign {
            place: destination,
            rvalue: Rvalue::Use(copy_local(value)),
        },
    ]);
    block.terminator = Terminator::Goto(target);
    Ok(())
}

fn push_temp(function: &mut MirFunction, name: &str) -> LocalId {
    function.locals.push(LocalDecl {
        name: Some(name.to_string()),
        ty: MirType::I32,
        object: None,
        kind: LocalKind::Temp,
    })
}

fn assign(local: LocalId, rvalue: Rvalue) -> Statement {
    Statement::Assign {
        place: Place::Local(local),
        rvalue,
    }
}

fn binary(op: MirBinaryOp, lhs: Operand, rhs: Operand) -> Rvalue {
    Rvalue::Binary {
        op,
        lhs,
        rhs,
        ty: ScalarType::I32,
    }
}

fn const_assign(statement: &Statement) -> Option<(LocalId, i32)> {
    let Statement::Assign {
        place: Place::Local(local),
        rvalue: Rvalue::Use(Operand::Const(value)),
    } = statement
    else {
        return None;
    };
    Some((*local, value.to_i32()))
}

fn copy_local(local: LocalId) -> Operand {
    Operand::Copy(Box::new(Place::Local(local)))
}

fn const_i32(value: i32) -> Operand {
    Operand::Const(ConstValue::I32(value))
}

fn operand_local(operand: &Operand) -> Option<LocalId> {
    match operand {
        Operand::Copy(place) | Operand::Move(place) => match place.as_ref() {
            Place::Local(local) => Some(*local),
            Place::Global(_) | Place::Deref(_) | Place::Index { .. } => None,
        },
        Operand::Const(_) => None,
    }
}

fn operand_const_i32(operand: &Operand) -> Option<i32> {
    match operand {
        Operand::Const(value) => Some(value.to_i32()),
        Operand::Copy(_) | Operand::Move(_) => None,
    }
}

fn operand_origin(operand: &Operand, origins: &BTreeMap<u32, Origin>) -> Option<Origin> {
    operand_local(operand).and_then(|local| origins.get(&local.raw()).copied())
}
