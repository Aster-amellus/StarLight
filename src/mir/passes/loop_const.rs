use std::collections::{BTreeMap, HashSet};

use crate::error::CompileError;
use crate::hir::{ConstValue, ScalarType};
use crate::mir::analysis::{Cfg, DominatorTree, LoopInfo, NaturalLoop};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::{
    BasicBlockId, LocalDecl, LocalId, LocalKind, MirBinaryOp, MirFunction, MirProgram, MirType,
    Operand, Rvalue, Statement, Terminator,
};

pub struct LoopConstMaterialize;

impl MirPass for LoopConstMaterialize {
    fn name(&self) -> &'static str {
        "loop-const-materialize"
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
        let analyses = program
            .functions
            .iter()
            .map(|function| {
                let cfg = ctx.analyses.cfg(function).clone();
                let loops = ctx.analyses.loop_info(function).clone();
                (function.symbol, cfg, loops)
            })
            .collect::<Vec<_>>();

        let mut materialized = 0usize;
        for function in &mut program.functions {
            let Some((_, cfg, loops)) = analyses
                .iter()
                .find(|(symbol, _, _)| *symbol == function.symbol)
            else {
                unreachable!("loop-const analyses were built for every function");
            };
            materialized += optimize_function_with_analyses(function, cfg, loops)?;
        }
        if materialized > 0 {
            ctx.stats
                .inc(self.name(), "constants_materialized", materialized);
        }

        Ok(PreservedAnalyses::None)
    }
}

fn optimize_function(function: &mut MirFunction) -> Result<(), CompileError> {
    let cfg = Cfg::new(function);
    let doms = DominatorTree::new(function, &cfg);
    let loops = LoopInfo::new(function, &cfg, &doms);
    optimize_function_with_analyses(function, &cfg, &loops)?;
    Ok(())
}

fn optimize_function_with_analyses(
    function: &mut MirFunction,
    cfg: &Cfg,
    loops: &LoopInfo,
) -> Result<usize, CompileError> {
    let mut loop_order = loops.loops.clone();
    loop_order.sort_by(|lhs, rhs| {
        rhs.blocks
            .len()
            .cmp(&lhs.blocks.len())
            .then(lhs.header.raw().cmp(&rhs.header.raw()))
    });

    let mut materialized = 0usize;
    for natural_loop in &loop_order {
        materialized += optimize_loop(function, cfg, natural_loop)?;
    }
    Ok(materialized)
}

fn optimize_loop(
    function: &mut MirFunction,
    cfg: &Cfg,
    natural_loop: &NaturalLoop,
) -> Result<usize, CompileError> {
    let Some(preheader) = unique_goto_preheader(function, cfg, natural_loop) else {
        return Ok(0);
    };
    let loop_blocks = natural_loop.blocks.iter().copied().collect::<HashSet<_>>();
    if loop_contains_call(function, &loop_blocks) {
        return Ok(0);
    }

    let constants = loop_materializable_constants(function, &loop_blocks);
    if constants.is_empty() {
        return Ok(0);
    }

    let mut replacements = BTreeMap::<i32, LocalId>::new();
    let mut preheader_statements = Vec::new();
    for value in constants {
        let temp = function.locals.push(LocalDecl {
            name: Some("loop.const".to_string()),
            ty: MirType::I32,
            object: None,
            kind: LocalKind::Temp,
        });
        replacements.insert(value, temp);
        preheader_statements.push(Statement::Assign {
            place: crate::mir::Place::Local(temp),
            rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(value))),
        });
    }

    let preheader_block = function
        .blocks
        .get_mut(preheader)
        .ok_or_else(|| CompileError::new("internal error: invalid loop const preheader"))?;
    preheader_block.statements.extend(preheader_statements);

    for block_id in &natural_loop.blocks {
        let Some(block) = function.blocks.get_mut(*block_id) else {
            continue;
        };
        for statement in &mut block.statements {
            rewrite_statement_constants(statement, &replacements);
        }
    }

    Ok(replacements.len())
}

fn loop_materializable_constants(
    function: &MirFunction,
    loop_blocks: &HashSet<BasicBlockId>,
) -> Vec<i32> {
    let mut counts = BTreeMap::<i32, usize>::new();
    for block_id in loop_blocks {
        let Some(block) = function.blocks.get(*block_id) else {
            continue;
        };
        for statement in &block.statements {
            collect_statement_constants(statement, &mut counts);
        }
    }
    counts
        .into_iter()
        .filter_map(|(value, count)| (count >= 2).then_some(value))
        .collect()
}

fn collect_statement_constants(statement: &Statement, counts: &mut BTreeMap<i32, usize>) {
    if let Statement::Assign { rvalue, .. } = statement {
        collect_rvalue_constants(rvalue, counts);
    }
}

fn collect_rvalue_constants(rvalue: &Rvalue, counts: &mut BTreeMap<i32, usize>) {
    let Rvalue::Binary {
        op,
        lhs,
        rhs,
        ty: ScalarType::I32,
    } = rvalue
    else {
        return;
    };
    if !is_comparison(*op) {
        return;
    }
    if let Some(value) = const_i32(lhs).filter(|value| should_hoist_const(*op, *value)) {
        *counts.entry(value).or_default() += 1;
    }
    if let Some(value) = const_i32(rhs).filter(|value| should_hoist_const(*op, *value)) {
        *counts.entry(value).or_default() += 1;
    }
}

fn rewrite_statement_constants(statement: &mut Statement, replacements: &BTreeMap<i32, LocalId>) {
    if let Statement::Assign { rvalue, .. } = statement {
        rewrite_rvalue_constants(rvalue, replacements);
    }
}

fn rewrite_rvalue_constants(rvalue: &mut Rvalue, replacements: &BTreeMap<i32, LocalId>) {
    let Rvalue::Binary {
        op,
        lhs,
        rhs,
        ty: ScalarType::I32,
    } = rvalue
    else {
        return;
    };
    if !is_comparison(*op) {
        return;
    }
    rewrite_operand_constant(*op, lhs, replacements);
    rewrite_operand_constant(*op, rhs, replacements);
}

fn rewrite_operand_constant(
    op: MirBinaryOp,
    operand: &mut Operand,
    replacements: &BTreeMap<i32, LocalId>,
) {
    let Some(value) = const_i32(operand).filter(|value| should_hoist_const(op, *value)) else {
        return;
    };
    let Some(local) = replacements.get(&value) else {
        return;
    };
    *operand = Operand::Copy(Box::new(crate::mir::Place::Local(*local)));
}

fn is_comparison(op: MirBinaryOp) -> bool {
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

fn should_hoist_const(op: MirBinaryOp, value: i32) -> bool {
    match op {
        MirBinaryOp::Eq
        | MirBinaryOp::Ne
        | MirBinaryOp::Lt
        | MirBinaryOp::Le
        | MirBinaryOp::Gt
        | MirBinaryOp::Ge => value != 0,
        MirBinaryOp::Mul | MirBinaryOp::Div | MirBinaryOp::Rem => false,
        MirBinaryOp::Or
        | MirBinaryOp::And
        | MirBinaryOp::Add
        | MirBinaryOp::Sub
        | MirBinaryOp::BitAnd
        | MirBinaryOp::BitOr
        | MirBinaryOp::BitXor
        | MirBinaryOp::Shl
        | MirBinaryOp::Shr => false,
    }
}

fn unique_goto_preheader(
    function: &MirFunction,
    cfg: &Cfg,
    natural_loop: &NaturalLoop,
) -> Option<BasicBlockId> {
    let loop_blocks = natural_loop.blocks.iter().copied().collect::<HashSet<_>>();
    let outside_preds = cfg
        .predecessors(natural_loop.header)
        .iter()
        .copied()
        .filter(|pred| !loop_blocks.contains(pred))
        .collect::<Vec<_>>();
    let [preheader] = outside_preds.as_slice() else {
        return None;
    };
    let block = function.blocks.get(*preheader)?;
    matches!(block.terminator, Terminator::Goto(target) if target == natural_loop.header)
        .then_some(*preheader)
}

fn loop_contains_call(function: &MirFunction, loop_blocks: &HashSet<BasicBlockId>) -> bool {
    loop_blocks.iter().any(|block_id| {
        function
            .blocks
            .get(*block_id)
            .map(|block| matches!(block.terminator, Terminator::Call { .. }))
            .unwrap_or(false)
    })
}

fn const_i32(operand: &Operand) -> Option<i32> {
    match operand {
        Operand::Const(ConstValue::I32(value)) => Some(*value),
        Operand::Const(ConstValue::F32(_)) | Operand::Copy(_) | Operand::Move(_) => None,
    }
}
