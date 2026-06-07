use std::collections::{BTreeMap, BTreeSet};

use crate::error::CompileError;
use crate::hir::{ConstValue, ScalarType};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::counters::PassCounters;
use crate::mir::passes::framework::{
    AnalysisSnapshot, AnalysisUsage, ChangeSet, FunctionPassDriver, PassInfo,
};
use crate::mir::{
    BasicBlock, BasicBlockId, MirBinaryOp, MirFunction, MirProgram, Operand, Place, Rvalue,
    Statement, SwitchIntCase, Terminator,
};

const MIN_SWITCH_CASES: usize = 4;
const MAX_SWITCH_SPAN: usize = 256;
const MIN_DENSITY_NUM: usize = 2;
const MIN_DENSITY_DEN: usize = 5;

pub struct IfToSwitch;

impl MirPass for IfToSwitch {
    fn info(&self) -> PassInfo {
        PassInfo::new("if-to-switch")
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        FunctionPassDriver::new(self.info(), AnalysisUsage::loops()).run(
            program,
            ctx,
            convert_function,
        )
    }
}

#[derive(Debug, Clone)]
struct SwitchPlan {
    discr: Operand,
    cases: Vec<SwitchIntCase>,
    default_target: BasicBlockId,
    chain_blocks: Vec<BasicBlockId>,
}

fn convert_function(
    function: &mut MirFunction,
    analyses: &AnalysisSnapshot,
    counters: &mut PassCounters,
) -> Result<ChangeSet, CompileError> {
    let loop_blocks = analyses
        .loops()
        .loops
        .iter()
        .flat_map(|natural_loop| natural_loop.blocks.iter().map(|block| block.raw()))
        .collect::<BTreeSet<_>>();
    let mut changed = false;
    let mut skip = BTreeSet::new();
    let block_ids = function.blocks.ids().collect::<Vec<_>>();
    for block_id in block_ids {
        if skip.contains(&block_id.raw()) || loop_blocks.contains(&block_id.raw()) {
            continue;
        }
        let Some(plan) = find_switch_plan(function, block_id)? else {
            continue;
        };
        let Some(block) = function.blocks.get_mut(block_id) else {
            continue;
        };
        block.terminator = Terminator::SwitchInt {
            discr: plan.discr,
            cases: plan.cases.clone(),
            default_target: plan.default_target,
        };
        for chain_block in &plan.chain_blocks {
            if *chain_block != block_id {
                skip.insert(chain_block.raw());
            }
        }
        counters.add("converted_chains", 1);
        counters.add("converted_cases", plan.cases.len());
        changed = true;
    }
    Ok(if changed {
        ChangeSet::cfg()
    } else {
        ChangeSet::none()
    })
}

fn find_switch_plan(
    function: &MirFunction,
    start: BasicBlockId,
) -> Result<Option<SwitchPlan>, CompileError> {
    let mut current = start;
    let mut discr = None::<Operand>;
    let mut cases = Vec::<SwitchIntCase>::new();
    let mut seen_values = BTreeMap::<i32, BasicBlockId>::new();
    let mut chain_blocks = Vec::<BasicBlockId>::new();
    let mut seen_blocks = BTreeSet::<u32>::new();

    loop {
        if !seen_blocks.insert(current.raw()) {
            return Ok(None);
        }
        let Some(block) = function.blocks.get(current) else {
            return Ok(None);
        };
        let Some(step) = eq_chain_step(block) else {
            break;
        };
        if let Some(existing) = &discr {
            if existing != &step.discr {
                return Ok(None);
            }
        } else {
            discr = Some(step.discr.clone());
        }
        if seen_values.insert(step.value, step.true_target).is_some() {
            return Ok(None);
        }
        chain_blocks.push(current);
        cases.push(SwitchIntCase {
            value: step.value,
            target: step.true_target,
        });
        current = step.false_target;
    }

    if !switch_is_profitable(&seen_values) {
        return Ok(None);
    }
    let chain_set = chain_blocks
        .iter()
        .map(|block| block.raw())
        .collect::<BTreeSet<_>>();
    if cases
        .iter()
        .any(|case| chain_set.contains(&case.target.raw()))
    {
        return Ok(None);
    }

    cases.sort_by_key(|case| case.value);
    Ok(Some(SwitchPlan {
        discr: discr.expect("profitable switch has at least one case"),
        cases,
        default_target: current,
        chain_blocks,
    }))
}

#[derive(Debug, Clone)]
struct EqChainStep {
    discr: Operand,
    value: i32,
    false_target: BasicBlockId,
    true_target: BasicBlockId,
}

fn eq_chain_step(block: &BasicBlock) -> Option<EqChainStep> {
    let [Statement::Assign { place, rvalue }] = block.statements.as_slice() else {
        return None;
    };
    let Place::Local(flag) = place else {
        return None;
    };
    let Rvalue::Binary {
        op: MirBinaryOp::Eq,
        lhs,
        rhs,
        ty: ScalarType::I32,
    } = rvalue
    else {
        return None;
    };
    let Terminator::SwitchBool {
        discr,
        false_target,
        true_target,
    } = &block.terminator
    else {
        return None;
    };
    if !matches!(discr, Operand::Copy(place) if matches!(place.as_ref(), Place::Local(local) if *local == *flag))
    {
        return None;
    }

    let (discr, value) = eq_const_operand(lhs, rhs)?;
    Some(EqChainStep {
        discr,
        value,
        false_target: *false_target,
        true_target: *true_target,
    })
}

fn eq_const_operand(lhs: &Operand, rhs: &Operand) -> Option<(Operand, i32)> {
    match (lhs, rhs) {
        (Operand::Const(ConstValue::I32(value)), other)
        | (other, Operand::Const(ConstValue::I32(value))) => Some((other.clone(), *value)),
        _ => None,
    }
}

fn switch_is_profitable(cases: &BTreeMap<i32, BasicBlockId>) -> bool {
    if cases.len() < MIN_SWITCH_CASES {
        return false;
    }
    let Some(min) = cases.keys().next().copied() else {
        return false;
    };
    let Some(max) = cases.keys().next_back().copied() else {
        return false;
    };
    let span_i64 = i64::from(max) - i64::from(min) + 1;
    if span_i64 <= 0 {
        return false;
    }
    let Ok(span) = usize::try_from(span_i64) else {
        return false;
    };
    span <= MAX_SWITCH_SPAN && cases.len() * MIN_DENSITY_DEN >= span * MIN_DENSITY_NUM
}
