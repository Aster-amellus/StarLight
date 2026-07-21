use std::collections::BTreeSet;

use crate::collection::Arena;
use crate::error::CompileError;
use crate::hir::{ConstValue, HirType, ScalarType};
use crate::mir::core::expr::{assign_local, binary_i32, const_i32, copy_local, operand_local};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::counters::{PassCounters, RejectClass, RejectReason};
use crate::mir::passes::framework::{ChangeSet, PassInfo};
use crate::mir::{
    BasicBlock, BasicBlockId, LocalDecl, LocalId, LocalKind, MirBinaryOp, MirFunction, MirProgram,
    MirType, Operand, Place, Rvalue, Statement, Terminator,
};

/// Reduces a complete small return ladder selecting multiplication or signed
/// division by consecutive powers of two to a range guard plus one operation.
///
/// The deliberately exact matcher is the legality proof: every block in the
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

impl LadderOperation {
    fn from_mir(op: MirBinaryOp) -> Option<Self> {
        match op {
            MirBinaryOp::Mul => Some(Self::Multiply),
            MirBinaryOp::Div => Some(Self::SignedDivide),
            _ => None,
        }
    }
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

    function.blocks.get(function.entry).is_some_and(|block| {
        parse_test_block(function, block).is_some_and(|test| test.case_value == 1)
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
        let test = parse_test_block(function, block).ok_or(Reject::ControlShape)?;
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
        if is_default_return(next, x) {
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

fn parse_test_block(function: &MirFunction, block: &BasicBlock) -> Option<TestBlock> {
    let Terminator::SwitchBool {
        discr,
        false_target,
        true_target,
    } = &block.terminator
    else {
        return None;
    };

    let (eq_result, n, case_value) = match block.statements.as_slice() {
        [statement] => parse_equality(function, statement)?,
        [equality, normalization] => {
            let (eq_result, n, case_value) = parse_equality(function, equality)?;
            let Statement::Assign {
                place: Place::Local(normalized),
                rvalue:
                    Rvalue::Binary {
                        op: MirBinaryOp::Ne,
                        lhs,
                        rhs: Operand::Const(ConstValue::I32(0)),
                        ty: ScalarType::I32,
                    },
            } = normalization
            else {
                return None;
            };
            if operand_local(lhs) != Some(eq_result)
                || !is_temp_i32_local(function, *normalized)
                || operand_local(discr) != Some(*normalized)
            {
                return None;
            }
            return Some(TestBlock {
                n,
                case_value,
                false_target: *false_target,
                true_target: *true_target,
            });
        }
        _ => return None,
    };

    (operand_local(discr) == Some(eq_result)).then_some(TestBlock {
        n,
        case_value,
        false_target: *false_target,
        true_target: *true_target,
    })
}

fn parse_equality(
    function: &MirFunction,
    statement: &Statement,
) -> Option<(LocalId, LocalId, i32)> {
    let Statement::Assign {
        place: Place::Local(result),
        rvalue:
            Rvalue::Binary {
                op: MirBinaryOp::Eq,
                lhs,
                rhs,
                ty: ScalarType::I32,
            },
    } = statement
    else {
        return None;
    };
    // Equality is commutative. Accept both frontend/canonicalizer operand
    // orders while still requiring exactly one local and one i32 constant.
    let (n, case_value) = local_and_i32_constant(lhs, rhs)?;
    // The comparison executes on the false path, so writing it into x/n would
    // change the values observed by every later case. Exact Temp destinations
    // make the ladder's parameter values invariant until a returning arm.
    (is_temp_i32_local(function, *result) && is_scalar_i32_local(function, n))
        .then_some((*result, n, case_value))
}

fn parse_return_arm(
    function: &MirFunction,
    block: &BasicBlock,
    case_value: i32,
) -> Option<ReturnArm> {
    let [
        Statement::Assign {
            place: Place::Local(result),
            rvalue:
                Rvalue::Binary {
                    op,
                    lhs,
                    rhs,
                    ty: ScalarType::I32,
                },
        },
    ] = block.statements.as_slice()
    else {
        return None;
    };
    let Terminator::Return(Some(returned)) = &block.terminator else {
        return None;
    };
    let expected_power = 1i32.checked_shl(case_value as u32)?;
    let operation = LadderOperation::from_mir(*op)?;
    let x = match operation {
        LadderOperation::Multiply => {
            let (x, power) = local_and_i32_constant(lhs, rhs)?;
            (power == expected_power).then_some(x)?
        }
        LadderOperation::SignedDivide => {
            let Operand::Const(ConstValue::I32(power)) = rhs else {
                return None;
            };
            (*power == expected_power).then_some(operand_local(lhs)?)?
        }
    };
    if operand_local(returned) != Some(*result)
        || !is_scalar_i32_local(function, *result)
        || !is_scalar_i32_local(function, x)
    {
        return None;
    }
    Some(ReturnArm { operation, x })
}

fn local_and_i32_constant(lhs: &Operand, rhs: &Operand) -> Option<(LocalId, i32)> {
    match (lhs, rhs) {
        (local, Operand::Const(ConstValue::I32(value))) => {
            operand_local(local).map(|local| (local, *value))
        }
        (Operand::Const(ConstValue::I32(value)), local) => {
            operand_local(local).map(|local| (local, *value))
        }
        _ => None,
    }
}

fn is_default_return(block: &BasicBlock, x: LocalId) -> bool {
    block.statements.is_empty()
        && matches!(
            &block.terminator,
            Terminator::Return(Some(value)) if operand_local(value) == Some(x)
        )
}

fn is_scalar_i32_local(function: &MirFunction, local: LocalId) -> bool {
    function
        .locals
        .get(local)
        .is_some_and(|decl| decl.ty == MirType::I32 && decl.object.is_none())
}

fn is_temp_i32_local(function: &MirFunction, local: LocalId) -> bool {
    function.locals.get(local).is_some_and(|decl| {
        decl.kind == LocalKind::Temp && decl.ty == MirType::I32 && decl.object.is_none()
    })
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
    locals.push(LocalDecl {
        name: None,
        ty: MirType::I32,
        object: None,
        kind: LocalKind::Temp,
    })
}
