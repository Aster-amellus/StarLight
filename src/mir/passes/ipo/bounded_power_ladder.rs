use std::collections::BTreeSet;

use crate::collection::Arena;
use crate::error::CompileError;
use crate::hir::HirType;
use crate::mir::core::expr::{assign_local, binary_i32, const_i32, copy_local, operand_local};
use crate::mir::core::scalar_transfer::{ScalarBlockTransfer, ScalarValue, ScalarValueId};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::counters::{PassCounters, RejectClass, RejectReason};
use crate::mir::passes::framework::{ChangeSet, PassInfo};
use crate::mir::{
    BasicBlock, BasicBlockId, LocalDecl, LocalId, LocalKind, MirBinaryOp, MirFunction, MirProgram,
    MirType, Terminator,
};

/// Reduces a complete small return ladder selecting multiplication or signed
/// division by consecutive powers of two to a range guard plus one operation.
///
/// Scalar block transfers provide the legality proof independently of
/// temporary names, copy depth, or dead total expressions: every block in the
/// function must belong to the ladder, every case from `1..=K` must be present,
/// and the only observable operation is the selected return expression.
pub struct BoundedPowerLadderReduction;

const PASS_NAME: &str = "bounded-power-ladder-reduction";
const MIN_PROFITABLE_CASES: usize = 4;
const MAX_SHIFT: usize = 30;

impl MirPass for BoundedPowerLadderReduction {
    fn info(&self) -> PassInfo {
        PassInfo::new(PASS_NAME)
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        let mut counters = PassCounters::default();
        let mut changed = false;

        for function in &mut program.functions {
            // PERF: The signature, local-kind, block-count, and first-switch
            // prefilter keeps the pass linear and avoids reporting every
            // ordinary two-argument function as a rejected optimization.
            if !has_structural_candidate(function) {
                continue;
            }
            counters.inc("candidates_seen");

            let plan = match discover_ladder(function) {
                Ok(plan) => plan,
                Err(reason) => {
                    counters.reject(reason);
                    continue;
                }
            };

            rewrite_ladder(function, plan)?;
            counters.inc("ladders_reduced");
            counters.add("cases_removed", plan.case_count);
            match plan.operation {
                LadderOperation::Multiply => counters.inc("multiply_ladders_reduced"),
                LadderOperation::SignedDivide => counters.inc("signed_divide_ladders_reduced"),
            }
            changed = true;
        }

        counters.record(PASS_NAME, ctx);
        Ok(ChangeSet::cfg()
            .union(ChangeSet::locals())
            .preserved_if(changed))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LadderOperation {
    Multiply,
    SignedDivide,
}

#[derive(Debug, Clone, Copy)]
struct LadderPlan {
    operation: LadderOperation,
    x: LocalId,
    n: LocalId,
    first_param: LocalId,
    second_param: LocalId,
    case_count: usize,
}

#[derive(Debug, Clone, Copy)]
struct TestBlock {
    n: LocalId,
    case_value: i32,
    false_target: BasicBlockId,
    true_target: BasicBlockId,
}

#[derive(Debug, Clone, Copy)]
struct ReturnArm {
    operation: LadderOperation,
    x: LocalId,
}

#[derive(Debug, Clone, Copy)]
enum Reject {
    ControlShape,
    CaseSequence,
    ReturnArm,
    DefaultValue,
    CaseCount,
    IncompleteCfg,
}

impl RejectReason for Reject {
    fn class(self) -> RejectClass {
        match self {
            Self::ControlShape
            | Self::CaseSequence
            | Self::ReturnArm
            | Self::DefaultValue
            | Self::CaseCount
            | Self::IncompleteCfg => RejectClass::Capability,
        }
    }

    fn counter_name(self) -> &'static str {
        match self {
            Self::ControlShape => "rejected_control_shape",
            Self::CaseSequence => "rejected_case_sequence",
            Self::ReturnArm => "rejected_return_arm",
            Self::DefaultValue => "rejected_default_value",
            Self::CaseCount => "rejected_case_count",
            Self::IncompleteCfg => "rejected_incomplete_cfg",
        }
    }
}

fn has_structural_candidate(function: &MirFunction) -> bool {
    if function.sig.ret != HirType::I32
        || function.sig.params.len() != 2
        || function
            .sig
            .params
            .iter()
            .any(|param| param.ty != HirType::I32 || param.array.is_some())
        || function.blocks.len() < MIN_PROFITABLE_CASES * 2 + 1
    {
        return false;
    }

    let mut params = 0usize;
    for (_, local) in function.locals.iter() {
        if local.ty != MirType::I32 || local.object.is_some() {
            return false;
        }
        match local.kind {
            LocalKind::Param => params += 1,
            LocalKind::Temp => {}
            LocalKind::Source | LocalKind::ReturnSlot => return false,
        }
    }
    if params != 2 {
        return false;
    }

    let parameters = function
        .locals
        .iter()
        .filter_map(|(local, decl)| (decl.kind == LocalKind::Param).then_some(local))
        .collect::<Vec<_>>();
    let [first, second] = parameters.as_slice() else {
        return false;
    };
    function.blocks.get(function.entry).is_some_and(|block| {
        parse_test_block(function, block, [*first, *second])
            .is_some_and(|test| test.case_value == 1)
    })
}

fn discover_ladder(function: &MirFunction) -> Result<LadderPlan, Reject> {
    let mut params = function
        .locals
        .iter()
        .filter_map(|(id, local)| (local.kind == LocalKind::Param).then_some(id));
    let first_param = params.next().ok_or(Reject::ControlShape)?;
    let second_param = params.next().ok_or(Reject::ControlShape)?;
    if params.next().is_some() {
        return Err(Reject::ControlShape);
    }

    let mut seen = BTreeSet::new();
    let mut current = function.entry;
    let mut expected_case = 1i32;
    let mut n = None;
    let mut x = None;
    let mut operation = None;

    loop {
        if expected_case as usize > MAX_SHIFT || !seen.insert(current) {
            return Err(Reject::IncompleteCfg);
        }
        let block = function.blocks.get(current).ok_or(Reject::ControlShape)?;
        let test = parse_test_block(function, block, [first_param, second_param])
            .ok_or(Reject::ControlShape)?;
        if test.case_value != expected_case {
            return Err(Reject::CaseSequence);
        }
        if let Some(expected_n) = n {
            if test.n != expected_n {
                return Err(Reject::CaseSequence);
            }
        } else {
            n = Some(test.n);
        }

        if !seen.insert(test.true_target) {
            return Err(Reject::IncompleteCfg);
        }
        let arm_block = function
            .blocks
            .get(test.true_target)
            .ok_or(Reject::ReturnArm)?;
        let arm = parse_return_arm(function, arm_block, expected_case).ok_or(Reject::ReturnArm)?;
        if let Some(expected_x) = x {
            if arm.x != expected_x {
                return Err(Reject::ReturnArm);
            }
        } else {
            x = Some(arm.x);
        }
        if let Some(expected_operation) = operation {
            if arm.operation != expected_operation {
                return Err(Reject::ReturnArm);
            }
        } else {
            operation = Some(arm.operation);
        }

        current = test.false_target;
        expected_case += 1;

        let x = x.ok_or(Reject::ReturnArm)?;
        let next = function.blocks.get(current).ok_or(Reject::ControlShape)?;
        if is_default_return(function, next, x) {
            if !seen.insert(current) {
                return Err(Reject::IncompleteCfg);
            }
            break;
        }
        if expected_case as usize > MAX_SHIFT {
            return Err(Reject::DefaultValue);
        }
    }

    let case_count = (expected_case - 1) as usize;
    if case_count < MIN_PROFITABLE_CASES || case_count > MAX_SHIFT || !case_count.is_power_of_two()
    {
        return Err(Reject::CaseCount);
    }
    if seen.len() != function.blocks.len() {
        return Err(Reject::IncompleteCfg);
    }

    let x = x.ok_or(Reject::ReturnArm)?;
    let n = n.ok_or(Reject::CaseSequence)?;
    if x == n
        || !matches!(x, id if id == first_param || id == second_param)
        || !matches!(n, id if id == first_param || id == second_param)
    {
        return Err(Reject::ReturnArm);
    }

    Ok(LadderPlan {
        operation: operation.ok_or(Reject::ReturnArm)?,
        x,
        n,
        first_param,
        second_param,
        case_count,
    })
}

fn parse_test_block(
    function: &MirFunction,
    block: &BasicBlock,
    parameters: [LocalId; 2],
) -> Option<TestBlock> {
    let Terminator::SwitchBool {
        discr,
        false_target,
        true_target,
    } = &block.terminator
    else {
        return None;
    };
    let transfer = ScalarBlockTransfer::analyze(function, block)?;
    if parameters
        .into_iter()
        .any(|parameter| !preserves_input(&transfer, parameter))
    {
        return None;
    }
    let condition = transfer.output(operand_local(discr)?)?;
    let equality = strip_ne_zero(&transfer, condition).unwrap_or(condition);
    let (lhs, rhs) = binary(&transfer, equality, MirBinaryOp::Eq)?;
    let (n, case_value) = input_and_constant(&transfer, lhs, rhs)?;
    Some(TestBlock {
        n,
        case_value,
        false_target: *false_target,
        true_target: *true_target,
    })
}

fn parse_return_arm(
    function: &MirFunction,
    block: &BasicBlock,
    case_value: i32,
) -> Option<ReturnArm> {
    let Terminator::Return(Some(returned)) = &block.terminator else {
        return None;
    };
    let transfer = ScalarBlockTransfer::analyze(function, block)?;
    let result = transfer.output(operand_local(returned)?)?;
    let expected_power = 1i32.checked_shl(case_value as u32)?;
    let (operation, x, power) = match transfer.value(result) {
        ScalarValue::Binary {
            op: MirBinaryOp::Mul,
            lhs,
            rhs,
        } => {
            let (x, power) = input_and_constant(&transfer, lhs, rhs)?;
            (LadderOperation::Multiply, x, power)
        }
        ScalarValue::Binary {
            op: MirBinaryOp::Div,
            lhs,
            rhs,
        } => (
            LadderOperation::SignedDivide,
            input(&transfer, lhs)?,
            constant(&transfer, rhs)?,
        ),
        _ => return None,
    };
    (power == expected_power).then_some(())?;
    Some(ReturnArm { operation, x })
}

fn is_default_return(function: &MirFunction, block: &BasicBlock, x: LocalId) -> bool {
    let Terminator::Return(Some(value)) = &block.terminator else {
        return false;
    };
    let Some(returned) = operand_local(value) else {
        return false;
    };
    ScalarBlockTransfer::analyze(function, block).is_some_and(|transfer| {
        preserves_input(&transfer, x)
            && (returned == x
                || transfer
                    .output(returned)
                    .is_some_and(|value| input(&transfer, value) == Some(x)))
    })
}

fn strip_ne_zero(transfer: &ScalarBlockTransfer, value: ScalarValueId) -> Option<ScalarValueId> {
    let (lhs, rhs) = binary(transfer, value, MirBinaryOp::Ne)?;
    match (constant(transfer, lhs), constant(transfer, rhs)) {
        (Some(0), None) => Some(rhs),
        (None, Some(0)) => Some(lhs),
        _ => None,
    }
}

fn preserves_input(transfer: &ScalarBlockTransfer, local: LocalId) -> bool {
    transfer
        .output(local)
        .is_none_or(|value| input(transfer, value) == Some(local))
}

fn input_and_constant(
    transfer: &ScalarBlockTransfer,
    lhs: ScalarValueId,
    rhs: ScalarValueId,
) -> Option<(LocalId, i32)> {
    match (input(transfer, lhs), constant(transfer, rhs)) {
        (Some(local), Some(value)) => Some((local, value)),
        _ => match (constant(transfer, lhs), input(transfer, rhs)) {
            (Some(value), Some(local)) => Some((local, value)),
            _ => None,
        },
    }
}

fn binary(
    transfer: &ScalarBlockTransfer,
    value: ScalarValueId,
    expected: MirBinaryOp,
) -> Option<(ScalarValueId, ScalarValueId)> {
    match transfer.value(value) {
        ScalarValue::Binary { op, lhs, rhs } if op == expected => Some((lhs, rhs)),
        _ => None,
    }
}

fn input(transfer: &ScalarBlockTransfer, value: ScalarValueId) -> Option<LocalId> {
    match transfer.value(value) {
        ScalarValue::Input(local) => Some(local),
        _ => None,
    }
}

fn constant(transfer: &ScalarBlockTransfer, value: ScalarValueId) -> Option<i32> {
    match transfer.value(value) {
        ScalarValue::Const(value) => Some(value),
        _ => None,
    }
}

fn rewrite_ladder(function: &mut MirFunction, plan: LadderPlan) -> Result<(), CompileError> {
    let first_decl = function
        .locals
        .get(plan.first_param)
        .cloned()
        .ok_or_else(|| CompileError::new("internal error: missing first ladder parameter"))?;
    let second_decl = function
        .locals
        .get(plan.second_param)
        .cloned()
        .ok_or_else(|| CompileError::new("internal error: missing second ladder parameter"))?;

    let mut locals = Arena::new();
    let new_first = locals.push(first_decl);
    let new_second = locals.push(second_decl);
    let new_x = remap_parameter(plan.x, plan, new_first, new_second)?;
    let new_n = remap_parameter(plan.n, plan, new_first, new_second)?;

    let offset = push_temp(&mut locals);
    let bucket = push_temp(&mut locals);
    let in_range = push_temp(&mut locals);
    let result = push_temp(&mut locals);

    let mut guard_statements = vec![
        assign_local(
            offset,
            binary_i32(MirBinaryOp::Sub, copy_local(new_n), const_i32(1)),
        ),
        assign_local(
            bucket,
            binary_i32(
                MirBinaryOp::Shr,
                copy_local(offset),
                const_i32(plan.case_count.ilog2() as i32),
            ),
        ),
        assign_local(
            in_range,
            binary_i32(MirBinaryOp::Eq, copy_local(bucket), const_i32(0)),
        ),
    ];

    let fast_statements = match plan.operation {
        LadderOperation::Multiply => vec![assign_local(
            result,
            binary_i32(MirBinaryOp::Shl, copy_local(new_x), copy_local(new_n)),
        )],
        LadderOperation::SignedDivide => {
            let power = push_temp(&mut locals);
            let mask = push_temp(&mut locals);
            let sign = push_temp(&mut locals);
            let bias = push_temp(&mut locals);
            let adjusted = push_temp(&mut locals);

            // Signed division truncates toward zero, whereas MIR `Shr` is an
            // arithmetic shift rounding negative inputs toward minus infinity.
            // Adding `(x >> 31) & ((1 << n) - 1)` before the shift is exactly
            // the missing truncation bias for every admitted `1 <= n <= K`.
            vec![
                assign_local(
                    power,
                    binary_i32(MirBinaryOp::Shl, const_i32(1), copy_local(new_n)),
                ),
                assign_local(
                    mask,
                    binary_i32(MirBinaryOp::Sub, copy_local(power), const_i32(1)),
                ),
                assign_local(
                    sign,
                    binary_i32(MirBinaryOp::Shr, copy_local(new_x), const_i32(31)),
                ),
                assign_local(
                    bias,
                    binary_i32(MirBinaryOp::BitAnd, copy_local(sign), copy_local(mask)),
                ),
                assign_local(
                    adjusted,
                    binary_i32(MirBinaryOp::Add, copy_local(new_x), copy_local(bias)),
                ),
                assign_local(
                    result,
                    binary_i32(MirBinaryOp::Shr, copy_local(adjusted), copy_local(new_n)),
                ),
            ]
        }
    };

    let mut blocks = Arena::new();
    let guard = blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Unreachable,
    });
    let default = blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(new_x))),
    });
    let fast = blocks.push(BasicBlock {
        statements: fast_statements,
        terminator: Terminator::Return(Some(copy_local(result))),
    });

    // PERF: `(n wrapping_sub 1) >> log2(K) == 0` is an exact one-comparison
    // membership test for `1..=K` when K is a power of two. It rejects zero,
    // negatives (including the INT_MIN wrap case), and values above K before
    // any variable shift executes, replacing up to K dependent branches.
    let Some(guard_block) = blocks.get_mut(guard) else {
        return Err(CompileError::new(
            "internal error: missing reconstructed ladder guard",
        ));
    };
    guard_block.statements.append(&mut guard_statements);
    guard_block.terminator = Terminator::SwitchBool {
        discr: copy_local(in_range),
        false_target: default,
        true_target: fast,
    };

    function.locals = locals;
    function.blocks = blocks;
    function.entry = guard;
    Ok(())
}

fn remap_parameter(
    original: LocalId,
    plan: LadderPlan,
    new_first: LocalId,
    new_second: LocalId,
) -> Result<LocalId, CompileError> {
    if original == plan.first_param {
        Ok(new_first)
    } else if original == plan.second_param {
        Ok(new_second)
    } else {
        Err(CompileError::new(
            "internal error: ladder operand is not a parameter",
        ))
    }
}

fn push_temp(locals: &mut Arena<LocalDecl>) -> LocalId {
    locals.push(LocalDecl::temp(MirType::I32))
}
