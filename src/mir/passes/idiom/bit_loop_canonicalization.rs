use std::collections::{BTreeMap, BTreeSet};

use crate::error::CompileError;
use crate::hir::{ConstValue, GlobalInit, HirType, ScalarType, SymbolId};
use crate::mir::analysis::range::{RangeFacts, RangeState};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::call_cse::pure_function_symbols;
use crate::mir::passes::framework::{AnalysisUsage, PassInfo};
use crate::mir::{
    BasicBlock, BasicBlockId, LocalDecl, LocalId, LocalKind, MirBinaryOp, MirFunction, MirGlobal,
    MirProgram, MirType, MirUnaryOp, Operand, Place, Rvalue, Statement, Terminator,
};

pub struct BitLoopCanonicalize;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BitLoopKind {
    And,
    Or,
    Xor,
}

impl MirPass for BitLoopCanonicalize {
    fn info(&self) -> PassInfo {
        PassInfo::disabled_by(
            "bit-loop-canonicalization",
            "STARLIGHT_DISABLE_BIT_LOOP_CANONICALIZE",
        )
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

        let pass_name = self.info().name;
        ctx.stats
            .inc(pass_name, "candidate_functions", candidates.len());
        let range_facts = program
            .functions
            .iter()
            .map(|function| {
                let snapshot = ctx.snapshot_function(
                    function,
                    AnalysisUsage {
                        range: true,
                        ..AnalysisUsage::none()
                    },
                );
                (
                    function.symbol,
                    snapshot
                        .range
                        .expect("bit-loop canonicalization requested range facts"),
                )
            })
            .collect::<BTreeMap<_, _>>();

        let stats = rewrite_program(program, &candidates, &range_facts)?;
        stats.record(ctx, pass_name);
        if stats.total() == 0 {
            Ok(PreservedAnalyses::All)
        } else {
            Ok(PreservedAnalyses::None)
        }
    }
}

fn rewrite_program(
    program: &mut MirProgram,
    candidates: &BTreeMap<SymbolId, BitLoopKind>,
    range_facts: &BTreeMap<SymbolId, RangeFacts>,
) -> Result<RewriteStats, CompileError> {
    let mut stats = RewriteStats::default();
    let nonnegative_globals = collect_nonnegative_globals(program, range_facts);
    for function in &mut program.functions {
        let facts = range_facts
            .get(&function.symbol)
            .unwrap_or_else(|| unreachable!("range facts were built for every function"));
        stats += rewrite_function(function, candidates, facts, &nonnegative_globals)?;
    }
    Ok(stats)
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct RewriteStats {
    and_calls: usize,
    low_mask_and_calls: usize,
    or_calls: usize,
    xor_calls: usize,
}

impl RewriteStats {
    fn total(self) -> usize {
        self.and_calls + self.low_mask_and_calls + self.or_calls + self.xor_calls
    }

    fn record(self, ctx: &mut MirPassContext, pass_name: &str) {
        if self.total() > 0 {
            ctx.stats.inc(pass_name, "calls_rewritten", self.total());
        }
        if self.low_mask_and_calls > 0 {
            ctx.stats
                .inc(pass_name, "low_mask_and_calls", self.low_mask_and_calls);
        }
        if self.and_calls > 0 {
            ctx.stats.inc(pass_name, "and_calls", self.and_calls);
        }
        if self.or_calls > 0 {
            ctx.stats.inc(pass_name, "or_calls", self.or_calls);
        }
        if self.xor_calls > 0 {
            ctx.stats.inc(pass_name, "xor_calls", self.xor_calls);
        }
    }
}

impl std::ops::AddAssign for RewriteStats {
    fn add_assign(&mut self, rhs: Self) {
        self.and_calls += rhs.and_calls;
        self.low_mask_and_calls += rhs.low_mask_and_calls;
        self.or_calls += rhs.or_calls;
        self.xor_calls += rhs.xor_calls;
    }
}

fn rewrite_function(
    function: &mut MirFunction,
    candidates: &BTreeMap<SymbolId, BitLoopKind>,
    range_facts: &RangeFacts,
    nonnegative_globals: &BTreeSet<u32>,
) -> Result<RewriteStats, CompileError> {
    let mut stats = RewriteStats::default();
    let block_ids = function.blocks.ids().collect::<Vec<_>>();
    for block_id in block_ids {
        let range_state =
            block_exit_range_state(function, range_facts, block_id, nonnegative_globals);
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
        let Some(kind) = candidates.get(&callee).copied() else {
            continue;
        };
        if args.len() != 2 {
            continue;
        }
        let Some(destination) = destination else {
            let Some(block) = function.blocks.get_mut(block_id) else {
                return Err(CompileError::new(
                    "internal error: missing bit-loop call block",
                ));
            };
            block.terminator = Terminator::Goto(target);
            match kind {
                BitLoopKind::And => stats.and_calls += 1,
                BitLoopKind::Or => stats.or_calls += 1,
                BitLoopKind::Xor => stats.xor_calls += 1,
            }
            continue;
        };
        match kind {
            BitLoopKind::And => {
                if let Some((dynamic, mask)) = low_mask_call_args(&args) {
                    rewrite_low_mask_call(function, block_id, dynamic, mask, destination, target)?;
                    stats.low_mask_and_calls += 1;
                } else {
                    rewrite_signed_filtered_binary_call(
                        function,
                        block_id,
                        MirBinaryOp::BitAnd,
                        args[0].clone(),
                        args[1].clone(),
                        destination,
                        target,
                        &range_state,
                        nonnegative_globals,
                    )?;
                    stats.and_calls += 1;
                }
            }
            BitLoopKind::Or => {
                rewrite_signed_filtered_binary_call(
                    function,
                    block_id,
                    MirBinaryOp::BitOr,
                    args[0].clone(),
                    args[1].clone(),
                    destination,
                    target,
                    &range_state,
                    nonnegative_globals,
                )?;
                stats.or_calls += 1;
            }
            BitLoopKind::Xor => {
                let Some((nonnegative, other)) =
                    nonnegative_xor_call_args(&args, &range_state, nonnegative_globals)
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
    nonnegative_globals: &BTreeSet<u32>,
) -> RangeState {
    let mut state = range_facts
        .in_state(block_id)
        .cloned()
        .unwrap_or_else(|| RangeState::unknown(function.locals.len()));
    if let Some(block) = function.blocks.get(block_id) {
        for statement in &block.statements {
            state.transfer_statement(statement);
            apply_nonnegative_global_load(statement, &mut state, nonnegative_globals);
        }
    }
    state
}

fn apply_nonnegative_global_load(
    statement: &Statement,
    state: &mut RangeState,
    nonnegative_globals: &BTreeSet<u32>,
) {
    let Statement::Assign {
        place: Place::Local(dst),
        rvalue,
    } = statement
    else {
        return;
    };
    if rvalue_global_load(rvalue).is_some_and(|symbol| nonnegative_globals.contains(&symbol.raw()))
    {
        state.mark_local_nonnegative(*dst);
    }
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
    nonnegative_globals: &BTreeSet<u32>,
) -> Option<(Operand, Operand)> {
    let lhs = args.first()?;
    let rhs = args.get(1)?;
    if operand_is_nonnegative(lhs, range_state, nonnegative_globals) {
        Some((lhs.clone(), rhs.clone()))
    } else if operand_is_nonnegative(rhs, range_state, nonnegative_globals) {
        Some((rhs.clone(), lhs.clone()))
    } else {
        None
    }
}

fn operand_is_nonnegative(
    operand: &Operand,
    range_state: &RangeState,
    nonnegative_globals: &BTreeSet<u32>,
) -> bool {
    range_state.operand_is_nonnegative(operand)
        || operand_global_load(operand)
            .is_some_and(|symbol| nonnegative_globals.contains(&symbol.raw()))
}

fn collect_bit_loop_candidates(program: &MirProgram) -> BTreeMap<SymbolId, BitLoopKind> {
    let pure = pure_function_symbols(program);
    program
        .functions
        .iter()
        .filter_map(|function| {
            if !pure.contains(&function.symbol.raw()) {
                return None;
            }
            classify_bit_loop_candidate(function).map(|kind| (function.symbol, kind))
        })
        .collect()
}

fn classify_bit_loop_candidate(function: &MirFunction) -> Option<BitLoopKind> {
    if is_and_candidate(function) {
        Some(BitLoopKind::And)
    } else if is_or_candidate(function) {
        Some(BitLoopKind::Or)
    } else if is_xor_candidate(function) {
        Some(BitLoopKind::Xor)
    } else {
        None
    }
}

fn is_bit_loop_signature(function: &MirFunction) -> bool {
    function.sig.ret == HirType::I32
        && function.sig.params.len() == 2
        && function
            .sig
            .params
            .iter()
            .all(|param| param.ty == HirType::I32)
        && function
            .locals
            .iter()
            .all(|(_, local)| local.object.is_none())
}

fn is_and_candidate(function: &MirFunction) -> bool {
    let Some(shape) = match_bit_loop_shape(function) else {
        return false;
    };
    let body_origins = block_origins(shape.body, shape.lhs_param, shape.rhs_param);
    let Some((next, check_rhs)) =
        match_low_mask_body(shape.body, &body_origins, shape.lhs_param, shape.rhs_param)
    else {
        return false;
    };
    let Some(next_block) = function.blocks.get(next) else {
        return false;
    };
    if !match_bit_loop_next(next_block, shape.power, shape.len, shape.header) {
        return false;
    }
    let Some(rhs_block) = function.blocks.get(check_rhs) else {
        return false;
    };
    let rhs_origins =
        block_origins_from(rhs_block, &body_origins, shape.lhs_param, shape.rhs_param);
    let Some(add_result) = match_low_mask_rhs_check(rhs_block, &rhs_origins, next) else {
        return false;
    };
    function
        .blocks
        .get(add_result)
        .is_some_and(|block| match_result_add(block, shape.result, shape.power, next))
}

fn is_or_candidate(function: &MirFunction) -> bool {
    let Some(shape) = match_bit_loop_shape(function) else {
        return false;
    };
    let body_origins = block_origins(shape.body, shape.lhs_param, shape.rhs_param);
    let Some((rhs_check, add_result)) =
        match_or_body(shape.body, &body_origins, shape.lhs_param, shape.rhs_param)
    else {
        return false;
    };
    let Some(rhs_block) = function.blocks.get(rhs_check) else {
        return false;
    };
    let rhs_origins =
        block_origins_from(rhs_block, &body_origins, shape.lhs_param, shape.rhs_param);
    let Some((next, rhs_add_result)) = match_or_rhs_check(rhs_block, &rhs_origins) else {
        return false;
    };
    if rhs_add_result != add_result {
        return false;
    }
    let Some(next_block) = function.blocks.get(next) else {
        return false;
    };
    match_bit_loop_next(next_block, shape.power, shape.len, shape.header)
        && function
            .blocks
            .get(add_result)
            .is_some_and(|block| match_result_add(block, shape.result, shape.power, next))
}

fn is_xor_candidate(function: &MirFunction) -> bool {
    let Some(shape) = match_bit_loop_shape(function) else {
        return false;
    };
    let body_origins = block_origins(shape.body, shape.lhs_param, shape.rhs_param);
    let Some((next, add_result)) =
        match_xor_body(shape.body, &body_origins, shape.lhs_param, shape.rhs_param)
    else {
        return false;
    };
    let Some(next_block) = function.blocks.get(next) else {
        return false;
    };
    match_bit_loop_next(next_block, shape.power, shape.len, shape.header)
        && function
            .blocks
            .get(add_result)
            .is_some_and(|block| match_result_add(block, shape.result, shape.power, next))
}

struct BitLoopShape<'a> {
    lhs_param: LocalId,
    rhs_param: LocalId,
    len: LocalId,
    result: LocalId,
    power: LocalId,
    header: BasicBlockId,
    body: &'a BasicBlock,
}

fn match_bit_loop_shape(function: &MirFunction) -> Option<BitLoopShape<'_>> {
    if !is_bit_loop_signature(function) {
        return None;
    }
    let params = param_locals(function);
    let [lhs_param, rhs_param] = params.as_slice() else {
        return None;
    };
    let entry = function.blocks.get(function.entry)?;
    let (len, result, power, header) = match_bit_loop_entry(entry)?;
    let (body, exit) = match_bit_loop_header(function, header, len)?;
    if !returns_local(function, exit, result) {
        return None;
    }
    Some(BitLoopShape {
        lhs_param: *lhs_param,
        rhs_param: *rhs_param,
        len,
        result,
        power,
        header,
        body: function.blocks.get(body)?,
    })
}

fn param_locals(function: &MirFunction) -> Vec<LocalId> {
    function
        .locals
        .iter()
        .filter(|(_, local)| local.kind == LocalKind::Param && local.ty == MirType::I32)
        .map(|(local, _)| local)
        .collect()
}

fn match_bit_loop_entry(block: &BasicBlock) -> Option<(LocalId, LocalId, LocalId, BasicBlockId)> {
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

fn match_bit_loop_header(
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

fn returns_local(function: &MirFunction, block_id: BasicBlockId, result: LocalId) -> bool {
    matches!(
        function.blocks.get(block_id).map(|block| &block.terminator),
        Some(Terminator::Return(Some(Operand::Copy(place) | Operand::Move(place))))
            if matches!(place.as_ref(), Place::Local(local) if *local == result)
    )
}

fn match_low_mask_body(
    block: &BasicBlock,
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
    block: &BasicBlock,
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

fn match_or_body(
    block: &BasicBlock,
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

fn match_bit_loop_next(
    block: &BasicBlock,
    power: LocalId,
    len: LocalId,
    header: BasicBlockId,
) -> bool {
    matches!(block.terminator, Terminator::Goto(target) if target == header)
        && block_updates_from_local_const_binary(block, power, MirBinaryOp::Mul, power, 2)
        && block_updates_from_local_const_binary(block, len, MirBinaryOp::Sub, len, 1)
}

fn match_low_mask_rhs_check(
    block: &BasicBlock,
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

fn match_or_rhs_check(
    block: &BasicBlock,
    origins: &BTreeMap<u32, Origin>,
) -> Option<(BasicBlockId, BasicBlockId)> {
    let Terminator::SwitchBool {
        discr,
        false_target,
        true_target,
    } = &block.terminator
    else {
        return None;
    };
    if !operand_origin(discr, origins)
        .is_some_and(|origin| matches!(origin, Origin::RemParamEqOne(1)))
    {
        return None;
    }
    Some((*false_target, *true_target))
}

fn match_result_add(
    block: &BasicBlock,
    result: LocalId,
    power: LocalId,
    next: BasicBlockId,
) -> bool {
    matches!(block.terminator, Terminator::Goto(target) if target == next)
        && block_updates_from_local_pair_add(block, result, result, power)
}

fn block_updates_from_local_const_binary(
    block: &BasicBlock,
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
    block: &BasicBlock,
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
    block: &BasicBlock,
    lhs_param: LocalId,
    rhs_param: LocalId,
) -> BTreeMap<u32, Origin> {
    block_origins_from(block, &BTreeMap::new(), lhs_param, rhs_param)
}

fn block_origins_from(
    block: &BasicBlock,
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
    block: &BasicBlock,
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

fn collect_nonnegative_globals(
    program: &MirProgram,
    range_facts: &BTreeMap<SymbolId, RangeFacts>,
) -> BTreeSet<u32> {
    let mut globals = program
        .globals
        .iter()
        .filter(|global| global_is_i32_storage(global) && global_init_is_nonnegative(&global.init))
        .map(|global| global.symbol.raw())
        .collect::<BTreeSet<_>>();
    if globals.is_empty() {
        return globals;
    }

    for function in &program.functions {
        let Some(facts) = range_facts.get(&function.symbol) else {
            globals.clear();
            return globals;
        };
        let block_ids = function.blocks.ids().collect::<Vec<_>>();
        let nonnegative_in = nonnegative_in_states(function);
        for block_id in block_ids {
            if globals.is_empty() {
                return globals;
            }
            let mut state = facts
                .in_state(block_id)
                .cloned()
                .unwrap_or_else(|| RangeState::unknown(function.locals.len()));
            let Some(block) = function.blocks.get(block_id) else {
                continue;
            };
            let mut local_nonnegative = nonnegative_in
                .get(block_id.raw() as usize)
                .and_then(Clone::clone)
                .unwrap_or_else(|| vec![false; function.locals.len()]);
            for statement in &block.statements {
                update_nonnegative_globals_for_statement(
                    &mut globals,
                    statement,
                    &state,
                    &local_nonnegative,
                );
                state.transfer_statement(statement);
                transfer_nonnegative_statement(statement, &mut local_nonnegative);
            }
        }
    }

    globals
}

fn update_nonnegative_globals_for_statement(
    globals: &mut BTreeSet<u32>,
    statement: &Statement,
    state: &RangeState,
    local_nonnegative: &[bool],
) {
    match statement {
        Statement::Assign { place, rvalue } => {
            remove_addressed_globals(globals, rvalue);
            if let Some(symbol) = place_root_global(place) {
                let raw = symbol.raw();
                if globals.contains(&raw)
                    && !state.rvalue_is_nonnegative(rvalue)
                    && !rvalue_is_nonnegative(rvalue, local_nonnegative)
                {
                    globals.remove(&raw);
                }
            }
        }
        Statement::Store { .. } => {}
        Statement::ZeroInit { place, element, .. } => {
            if *element != ScalarType::I32 {
                if let Some(symbol) = place_root_global(place) {
                    globals.remove(&symbol.raw());
                }
            }
        }
    }
}

fn nonnegative_in_states(function: &MirFunction) -> Vec<Option<Vec<bool>>> {
    let mut in_states = vec![None; function.blocks.len()];
    let entry = function.entry.raw() as usize;
    if entry >= in_states.len() {
        return in_states;
    }
    in_states[entry] = Some(vec![false; function.locals.len()]);
    let mut worklist = vec![function.entry];

    while let Some(block_id) = worklist.pop() {
        let Some(mut state) = in_states
            .get(block_id.raw() as usize)
            .and_then(Clone::clone)
        else {
            continue;
        };
        let Some(block) = function.blocks.get(block_id) else {
            continue;
        };
        for statement in &block.statements {
            transfer_nonnegative_statement(statement, &mut state);
        }
        for (target, outgoing) in nonnegative_successors(&block.terminator, &state) {
            let index = target.raw() as usize;
            if index >= in_states.len() {
                continue;
            }
            if merge_nonnegative_state(&mut in_states[index], &outgoing) {
                worklist.push(target);
            }
        }
    }

    in_states
}

fn nonnegative_successors(
    terminator: &Terminator,
    state: &[bool],
) -> Vec<(BasicBlockId, Vec<bool>)> {
    match terminator {
        Terminator::Goto(target) => vec![(*target, state.to_vec())],
        Terminator::SwitchBool {
            false_target,
            true_target,
            ..
        } => vec![
            (*false_target, state.to_vec()),
            (*true_target, state.to_vec()),
        ],
        Terminator::Call {
            destination,
            target,
            ..
        } => {
            let mut next = state.to_vec();
            if let Some(Place::Local(local)) = destination {
                set_nonnegative(&mut next, *local, false);
            }
            vec![(*target, next)]
        }
        Terminator::Return(_) | Terminator::Unreachable => Vec::new(),
    }
}

fn merge_nonnegative_state(slot: &mut Option<Vec<bool>>, incoming: &[bool]) -> bool {
    let Some(current) = slot else {
        *slot = Some(incoming.to_vec());
        return true;
    };
    let mut changed = false;
    for (current, incoming) in current.iter_mut().zip(incoming.iter().copied()) {
        let next = *current && incoming;
        if *current != next {
            *current = next;
            changed = true;
        }
    }
    changed
}

fn transfer_nonnegative_statement(statement: &Statement, state: &mut [bool]) {
    match statement {
        Statement::Assign { place, rvalue } => {
            if let Place::Local(local) = place {
                set_nonnegative(state, *local, rvalue_is_nonnegative(rvalue, state));
            }
        }
        Statement::ZeroInit {
            place: Place::Local(local),
            element: ScalarType::I32,
            ..
        } => set_nonnegative(state, *local, true),
        Statement::Store { .. } | Statement::ZeroInit { .. } => {}
    }
}

fn set_nonnegative(state: &mut [bool], local: LocalId, value: bool) {
    if let Some(slot) = state.get_mut(local.raw() as usize) {
        *slot = value;
    }
}

fn rvalue_is_nonnegative(rvalue: &Rvalue, state: &[bool]) -> bool {
    match rvalue {
        Rvalue::Use(operand) | Rvalue::Cast { arg: operand, .. } => {
            operand_is_nonnegative_local(operand, state)
        }
        Rvalue::Unary {
            op: MirUnaryOp::Not,
            ..
        } => true,
        Rvalue::Unary {
            op: MirUnaryOp::Pos,
            arg,
            ..
        } => operand_is_nonnegative_local(arg, state),
        Rvalue::Unary {
            op: MirUnaryOp::Neg,
            arg,
            ..
        } => operand_const_i32(arg).is_some_and(|value| value <= 0),
        Rvalue::Binary { op, lhs, rhs, .. } => match op {
            MirBinaryOp::And
            | MirBinaryOp::Or
            | MirBinaryOp::Eq
            | MirBinaryOp::Ne
            | MirBinaryOp::Lt
            | MirBinaryOp::Le
            | MirBinaryOp::Gt
            | MirBinaryOp::Ge => true,
            MirBinaryOp::Add | MirBinaryOp::Mul | MirBinaryOp::BitAnd | MirBinaryOp::BitOr => {
                operand_is_nonnegative_local(lhs, state) && operand_is_nonnegative_local(rhs, state)
            }
            MirBinaryOp::Div | MirBinaryOp::Rem | MirBinaryOp::Shr => {
                operand_is_nonnegative_local(lhs, state)
                    && operand_const_i32(rhs).is_some_and(|value| value > 0)
            }
            MirBinaryOp::Sub | MirBinaryOp::BitXor | MirBinaryOp::Shl => false,
        },
        Rvalue::AddressOf(_) | Rvalue::Load(_) => false,
    }
}

fn operand_is_nonnegative_local(operand: &Operand, state: &[bool]) -> bool {
    match operand {
        Operand::Const(ConstValue::I32(value)) => *value >= 0,
        Operand::Const(ConstValue::F32(_)) => false,
        Operand::Copy(place) | Operand::Move(place) => match place.as_ref() {
            Place::Local(local) => state.get(local.raw() as usize).copied().unwrap_or(false),
            Place::Global(_) | Place::Deref(_) | Place::Index { .. } => false,
        },
    }
}

fn remove_addressed_globals(globals: &mut BTreeSet<u32>, rvalue: &Rvalue) {
    let Rvalue::AddressOf(place) = rvalue else {
        return;
    };
    if let Some(symbol) = place_root_global(place) {
        globals.remove(&symbol.raw());
    }
}

fn global_is_i32_storage(global: &MirGlobal) -> bool {
    if global.ty == MirType::I32 {
        return true;
    }
    global
        .object
        .as_ref()
        .is_some_and(|object| object.element == ScalarType::I32)
}

fn global_init_is_nonnegative(init: &GlobalInit) -> bool {
    match init {
        GlobalInit::Zero => true,
        GlobalInit::ConstWords(words) => words.iter().all(|word| (*word as i32) >= 0),
    }
}

fn operand_global_load(operand: &Operand) -> Option<SymbolId> {
    match operand {
        Operand::Copy(place) | Operand::Move(place) => place_root_global(place),
        Operand::Const(_) => None,
    }
}

fn rvalue_global_load(rvalue: &Rvalue) -> Option<SymbolId> {
    match rvalue {
        Rvalue::Use(operand) => operand_global_load(operand),
        Rvalue::Load(place) => place_root_global(place),
        Rvalue::Unary { .. }
        | Rvalue::Binary { .. }
        | Rvalue::Cast { .. }
        | Rvalue::AddressOf(_) => None,
    }
}

fn place_root_global(place: &Place) -> Option<SymbolId> {
    match place {
        Place::Global(symbol) => Some(*symbol),
        Place::Index { base, .. } => place_root_global(base),
        Place::Local(_) | Place::Deref(_) => None,
    }
}

fn rewrite_signed_filtered_binary_call(
    function: &mut MirFunction,
    block_id: BasicBlockId,
    op: MirBinaryOp,
    lhs: Operand,
    rhs: Operand,
    destination: Place,
    target: BasicBlockId,
    range_state: &RangeState,
    nonnegative_globals: &BTreeSet<u32>,
) -> Result<(), CompileError> {
    let lhs_nonnegative = operand_is_nonnegative(&lhs, range_state, nonnegative_globals);
    let rhs_nonnegative = operand_is_nonnegative(&rhs, range_state, nonnegative_globals);
    let lhs_value = push_temp(function, "bitloop.lhs");
    let rhs_value = push_temp(function, "bitloop.rhs");
    let mut statements = vec![
        assign(lhs_value, Rvalue::Use(lhs)),
        assign(rhs_value, Rvalue::Use(rhs)),
    ];
    let lhs_filtered = append_positive_filter(
        function,
        &mut statements,
        lhs_value,
        lhs_nonnegative,
        "bitloop.lhs",
    );
    let rhs_filtered = append_positive_filter(
        function,
        &mut statements,
        rhs_value,
        rhs_nonnegative,
        "bitloop.rhs",
    );
    let value = push_temp(function, "bitloop.value");
    statements.extend([
        assign(
            value,
            binary(op, copy_local(lhs_filtered), copy_local(rhs_filtered)),
        ),
        Statement::Assign {
            place: destination,
            rvalue: Rvalue::Use(copy_local(value)),
        },
    ]);

    let Some(block) = function.blocks.get_mut(block_id) else {
        return Err(CompileError::new(
            "internal error: missing bit-loop binary rewrite block",
        ));
    };
    block.statements.extend(statements);
    block.terminator = Terminator::Goto(target);
    Ok(())
}

fn append_positive_filter(
    function: &mut MirFunction,
    statements: &mut Vec<Statement>,
    value: LocalId,
    known_nonnegative: bool,
    prefix: &str,
) -> LocalId {
    if known_nonnegative {
        return value;
    }
    let positive = push_temp(function, &format!("{prefix}.positive"));
    let keep = push_temp(function, &format!("{prefix}.keep"));
    let filtered = push_temp(function, &format!("{prefix}.filtered"));
    // The helper loops use signed `/ 2`: negative inputs reach zero without
    // ever producing a `% 2 == 1` bit, so native bitwise ops must see 0 there.
    statements.extend([
        assign(
            positive,
            binary(MirBinaryOp::Gt, copy_local(value), const_i32(0)),
        ),
        assign(
            keep,
            binary(MirBinaryOp::Sub, const_i32(0), copy_local(positive)),
        ),
        assign(
            filtered,
            binary(MirBinaryOp::BitAnd, copy_local(value), copy_local(keep)),
        ),
    ]);
    filtered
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
    // SysY signed division makes negative inputs differ from native bitwise and.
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
    // A proven nonnegative side lets the 32-round remainder loop collapse to
    // either native xor or the signed-negative fallback selected by a mask.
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

fn copy_local(local: LocalId) -> Operand {
    Operand::Copy(Box::new(Place::Local(local)))
}

fn const_i32(value: i32) -> Operand {
    Operand::Const(crate::hir::ConstValue::I32(value))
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
