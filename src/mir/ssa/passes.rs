use std::collections::{BTreeMap, BTreeSet};

use crate::collection::Arena;
use crate::error::CompileError;
use crate::hir::{ConstValue, ScalarType};
use crate::mir::core::expr::{
    binary_operation_is_total_for_i32_rhs, fold_binary_const, fold_unary_const,
};
use crate::mir::ssa::analysis::{SsaCfg, SsaDominatorTree, SsaNaturalLoop, natural_loops};
use crate::mir::ssa::pass_manager::{
    MirSsaPass, MirSsaPassContext, MirSsaPassDebugOptions, SsaPassInfo, SsaPassResult,
    SsaPassStats, run_one_ssa_pass, run_ssa_pipeline,
};
use crate::mir::ssa::{
    MirSsaBlock, MirSsaBlockId, MirSsaCallDestination, MirSsaFunction, MirSsaIncoming,
    MirSsaOperand, MirSsaPhi, MirSsaPhiKind, MirSsaPlace, MirSsaProgram, MirSsaRvalue,
    MirSsaStatement, MirSsaTerminator, MirSsaValueId,
};
use crate::mir::{MirBinaryOp, MirType, MirUnaryOp};

pub const MAX_SSA_OPT_ROUNDS: usize = 4;

pub fn optimize_ssa(program: &mut MirSsaProgram) {
    optimize_ssa_with_debug(program, MirSsaPassDebugOptions::default())
        .expect("SSA optimizer without verifier cannot fail");
}

pub fn optimize_ssa_with_debug(
    program: &mut MirSsaProgram,
    debug: MirSsaPassDebugOptions,
) -> Result<SsaPassStats, CompileError> {
    let mut passes = ssa_o1_pipeline();
    let mut ctx = MirSsaPassContext::new(debug);
    run_ssa_pipeline(program, &mut passes, &mut ctx)?;
    Ok(ctx.stats)
}

/// Leaves loop-closed SSA immediately before lowering to LIR.
///
/// No SSA optimization may run after this boundary. Removing only trivial
/// loop-exit phis lets CFG cleanup fold dedicated exit bridges without exposing
/// loop-defined values to the SSA optimizer.
pub(crate) fn deconstruct_lcssa(program: &mut MirSsaProgram) {
    for function in &mut program.functions {
        eliminate_trivial_phis_matching(function, |phi| phi.kind == MirSsaPhiKind::LoopExit);
        simplify_cfg_after_lcssa_deconstruction(function);
    }
}

fn ssa_o1_pipeline() -> Vec<Box<dyn MirSsaPass>> {
    vec![Box::new(SsaFixedPointGroup)]
}

struct SsaFixedPointGroup;

impl MirSsaPass for SsaFixedPointGroup {
    fn info(&self) -> SsaPassInfo {
        SsaPassInfo::new("ssa-fixed-point")
    }

    fn run_with_context(
        &mut self,
        program: &mut MirSsaProgram,
        ctx: &mut MirSsaPassContext,
    ) -> Result<SsaPassResult, CompileError> {
        let group_name = self.info().name;
        let mut rounds = 0usize;
        for round in 0..MAX_SSA_OPT_ROUNDS {
            rounds += 1;
            let mut changed = false;
            for mut pass in ssa_fixed_point_passes() {
                let child_name = pass.info().name;
                let result = run_one_ssa_pass(program, pass.as_mut(), ctx)?;
                changed |= result.changed;
                ctx.stats.inc(
                    group_name,
                    &format!("child.{child_name}.changed"),
                    result.changed as usize,
                );
            }
            ctx.stats.inc(
                group_name,
                &format!("round{round}.changed"),
                changed as usize,
            );
            if !changed {
                break;
            }
        }
        ctx.stats.inc(group_name, "rounds", rounds);
        Ok(SsaPassResult::changed(false))
    }
}

fn ssa_fixed_point_passes() -> Vec<Box<dyn MirSsaPass>> {
    vec![
        ssa_function_pass("ssa-trivial-phi-elim", eliminate_trivial_phis),
        ssa_function_pass("ssa-sccp", sparse_conditional_constant_propagation),
        ssa_function_pass("ssa-inst-simplify", simplify_statements),
        ssa_function_pass("ssa-simplify-cfg", simplify_cfg_preserving_lcssa),
        ssa_function_pass("ssa-global-cse", global_cse),
        ssa_function_pass("ssa-dce", eliminate_dead_code),
    ]
}

struct SsaFunctionPass {
    info: SsaPassInfo,
    pass: fn(&mut MirSsaFunction) -> bool,
}

impl MirSsaPass for SsaFunctionPass {
    fn info(&self) -> SsaPassInfo {
        self.info
    }

    fn run_with_context(
        &mut self,
        program: &mut MirSsaProgram,
        _ctx: &mut MirSsaPassContext,
    ) -> Result<SsaPassResult, CompileError> {
        Ok(SsaPassResult::changed(run_function_pass(
            program, self.pass,
        )))
    }
}

fn ssa_function_pass(
    name: &'static str,
    pass: fn(&mut MirSsaFunction) -> bool,
) -> Box<dyn MirSsaPass> {
    Box::new(SsaFunctionPass {
        info: SsaPassInfo::new(name),
        pass,
    })
}

fn run_function_pass(
    program: &mut MirSsaProgram,
    mut pass: impl FnMut(&mut MirSsaFunction) -> bool,
) -> bool {
    let mut changed = false;
    for function in &mut program.functions {
        changed |= pass(function);
    }
    changed
}

fn eliminate_trivial_phis(function: &mut MirSsaFunction) -> bool {
    eliminate_trivial_phis_matching(function, |phi| phi.kind != MirSsaPhiKind::LoopExit)
}

fn eliminate_trivial_phis_matching(
    function: &mut MirSsaFunction,
    removable: impl Fn(&MirSsaPhi) -> bool,
) -> bool {
    let mut replacements = BTreeMap::<u32, MirSsaOperand>::new();
    for (_, block) in function.blocks.iter_mut() {
        block.phis.retain(|phi| {
            if !removable(phi) {
                return true;
            }
            let Some(value) = trivial_phi_value(phi) else {
                return true;
            };
            replacements.insert(phi.dst.raw(), MirSsaOperand::Value(value));
            false
        });
    }
    if replacements.is_empty() {
        return false;
    }
    rewrite_function(function, &replacements);
    true
}

fn trivial_phi_value(phi: &MirSsaPhi) -> Option<MirSsaValueId> {
    let mut value = None;
    for incoming in &phi.incomings {
        if incoming.value == phi.dst {
            continue;
        }
        match value {
            Some(value) if value != incoming.value => return None,
            Some(_) => {}
            None => value = Some(incoming.value),
        }
    }
    value
}

fn simplify_statements(function: &mut MirSsaFunction) -> bool {
    let mut changed = false;
    let mut replacements = BTreeMap::<u32, MirSsaOperand>::new();
    let phi_incomings = phi_incoming_values(function);

    for (_, block) in function.blocks.iter_mut() {
        let mut exprs = BTreeMap::<SsaExprKey, MirSsaValueId>::new();
        let mut rewritten = Vec::with_capacity(block.statements.len());
        let old_len = block.statements.len();
        for mut statement in block.statements.drain(..) {
            rewrite_statement(&mut statement, &replacements);
            match statement {
                MirSsaStatement::Assign { dst, mut rvalue } => {
                    rewrite_rvalue(&mut rvalue, &replacements);
                    if let Some(value) = fold_rvalue(&rvalue) {
                        let replacement = MirSsaOperand::Const(value);
                        replacements.insert(dst.raw(), replacement.clone());
                        if replacement_needs_phi_def(dst, &replacement, &phi_incomings) {
                            rewritten.push(MirSsaStatement::Assign {
                                dst,
                                rvalue: MirSsaRvalue::Use(replacement),
                            });
                            changed |= !matches!(rvalue, MirSsaRvalue::Use(_));
                        } else {
                            changed = true;
                        }
                        continue;
                    }
                    if let MirSsaRvalue::Use(
                        operand @ (MirSsaOperand::Const(_) | MirSsaOperand::Value(_)),
                    ) = &rvalue
                    {
                        replacements.insert(dst.raw(), operand.clone());
                        if replacement_needs_phi_def(dst, operand, &phi_incomings) {
                            rewritten.push(MirSsaStatement::Assign { dst, rvalue });
                        } else {
                            changed = true;
                        }
                        continue;
                    }
                    if let Some(key) = local_rvalue_key(&rvalue) {
                        if let Some(existing) = exprs.get(&key).copied() {
                            let replacement = MirSsaOperand::Value(existing);
                            replacements.insert(dst.raw(), replacement);
                            changed = true;
                            continue;
                        }
                        exprs.insert(key, dst);
                    }
                    rewritten.push(MirSsaStatement::Assign { dst, rvalue });
                }
                MirSsaStatement::AssignPlace { place, rvalue } => {
                    rewritten.push(MirSsaStatement::AssignPlace { place, rvalue });
                    exprs.clear();
                }
                MirSsaStatement::Store { address, value, ty } => {
                    rewritten.push(MirSsaStatement::Store { address, value, ty });
                    exprs.clear();
                }
                MirSsaStatement::StorePointer {
                    place,
                    value,
                    pointee,
                } => {
                    rewritten.push(MirSsaStatement::StorePointer {
                        place,
                        value,
                        pointee,
                    });
                    exprs.clear();
                }
                MirSsaStatement::ZeroInit {
                    place,
                    elements,
                    element,
                } => {
                    rewritten.push(MirSsaStatement::ZeroInit {
                        place,
                        elements,
                        element,
                    });
                    exprs.clear();
                }
            }
        }
        if rewritten.len() != old_len {
            changed = true;
        }
        block.statements = rewritten;
        rewrite_terminator(&mut block.terminator, &replacements);
    }

    if !replacements.is_empty() {
        changed |= eliminate_replaced_phis(function, &mut replacements);
        rewrite_function(function, &replacements);
    }
    changed
}

fn phi_incoming_values(function: &MirSsaFunction) -> BTreeSet<u32> {
    let mut values = BTreeSet::new();
    for (_, block) in function.blocks.iter() {
        for phi in &block.phis {
            for incoming in &phi.incomings {
                values.insert(incoming.value.raw());
            }
        }
    }
    values
}

fn replacement_needs_phi_def(
    dst: MirSsaValueId,
    replacement: &MirSsaOperand,
    phi_incomings: &BTreeSet<u32>,
) -> bool {
    phi_incomings.contains(&dst.raw()) && !matches!(replacement, MirSsaOperand::Value(_))
}

fn sparse_conditional_constant_propagation(function: &mut MirSsaFunction) -> bool {
    let mut solver = SsaSccpSolver::new(function);
    solver.solve(function);
    let mut replacements = solver.constant_replacements();
    if replacements.is_empty() {
        return false;
    }

    let mut changed = eliminate_replaced_phis(function, &mut replacements);
    changed |= rewrite_function(function, &replacements);
    changed
}

#[derive(Debug, Clone)]
struct SsaSccpSolver {
    values: Vec<SccpValue>,
    executable_blocks: Vec<bool>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum SccpValue {
    Unknown,
    Const(ConstValue),
    Overdefined,
}

impl SsaSccpSolver {
    fn new(function: &MirSsaFunction) -> Self {
        let mut values = vec![SccpValue::Unknown; function.values.len()];
        for (value, decl) in function.values.iter() {
            let state = match decl.origin {
                crate::mir::ssa::MirSsaValueOrigin::Param(_)
                | crate::mir::ssa::MirSsaValueOrigin::Call => SccpValue::Overdefined,
                crate::mir::ssa::MirSsaValueOrigin::InitialZero => {
                    initial_zero_sccp_value(&decl.ty)
                }
                crate::mir::ssa::MirSsaValueOrigin::Phi { .. }
                | crate::mir::ssa::MirSsaValueOrigin::Statement => SccpValue::Unknown,
            };
            values[value.raw() as usize] = state;
        }
        Self {
            values,
            executable_blocks: vec![false; function.blocks.len()],
        }
    }

    fn solve(&mut self, function: &MirSsaFunction) {
        let entry = function.entry.raw() as usize;
        if entry >= self.executable_blocks.len() {
            return;
        }
        self.executable_blocks[entry] = true;

        let mut changed = true;
        while changed {
            changed = false;
            for (block_id, block) in function.blocks.iter() {
                if !self.block_executable(block_id) {
                    continue;
                }
                for phi in &block.phis {
                    let value = self.eval_phi(phi);
                    changed |= self.merge_value(phi.dst, value);
                }
                for statement in &block.statements {
                    changed |= self.transfer_statement(statement);
                }
                changed |= self.transfer_terminator(&block.terminator);
            }
        }
    }

    fn constant_replacements(&self) -> BTreeMap<u32, MirSsaOperand> {
        self.values
            .iter()
            .enumerate()
            .filter_map(|(index, value)| {
                if let SccpValue::Const(value) = value {
                    Some((index as u32, MirSsaOperand::Const(*value)))
                } else {
                    None
                }
            })
            .collect()
    }

    fn block_executable(&self, block: MirSsaBlockId) -> bool {
        self.executable_blocks
            .get(block.raw() as usize)
            .copied()
            .unwrap_or(false)
    }

    fn mark_executable(&mut self, block: MirSsaBlockId) -> bool {
        let index = block.raw() as usize;
        let Some(slot) = self.executable_blocks.get_mut(index) else {
            return false;
        };
        let changed = !*slot;
        *slot = true;
        changed
    }

    fn value_state(&self, value: MirSsaValueId) -> SccpValue {
        self.values
            .get(value.raw() as usize)
            .copied()
            .unwrap_or(SccpValue::Overdefined)
    }

    fn merge_value(&mut self, value: MirSsaValueId, incoming: SccpValue) -> bool {
        let Some(slot) = self.values.get_mut(value.raw() as usize) else {
            return false;
        };
        let next = merge_sccp_value(*slot, incoming);
        let changed = next != *slot;
        *slot = next;
        changed
    }

    fn eval_phi(&self, phi: &MirSsaPhi) -> SccpValue {
        let mut value = SccpValue::Unknown;
        for incoming in &phi.incomings {
            if !self.block_executable(incoming.block) {
                continue;
            }
            value = merge_sccp_value(value, self.value_state(incoming.value));
        }
        value
    }

    fn transfer_statement(&mut self, statement: &MirSsaStatement) -> bool {
        let MirSsaStatement::Assign { dst, rvalue } = statement else {
            return false;
        };
        let value = self.eval_rvalue(rvalue);
        self.merge_value(*dst, value)
    }

    fn transfer_terminator(&mut self, terminator: &MirSsaTerminator) -> bool {
        match terminator {
            MirSsaTerminator::Goto(target) => self.mark_executable(*target),
            MirSsaTerminator::SwitchBool {
                discr,
                false_target,
                true_target,
            } => match self.eval_operand(discr) {
                SccpValue::Const(value) => self.mark_executable(if value.is_true() {
                    *true_target
                } else {
                    *false_target
                }),
                SccpValue::Overdefined => {
                    let mut changed = self.mark_executable(*false_target);
                    changed |= self.mark_executable(*true_target);
                    changed
                }
                SccpValue::Unknown => false,
            },
            MirSsaTerminator::SwitchInt {
                discr,
                cases,
                default_target,
            } => match self.eval_operand(discr) {
                SccpValue::Const(ConstValue::I32(value)) => {
                    let target = cases
                        .iter()
                        .find(|case| case.value == value)
                        .map(|case| case.target)
                        .unwrap_or(*default_target);
                    self.mark_executable(target)
                }
                SccpValue::Const(
                    ConstValue::F32(_) | ConstValue::F64(_) | ConstValue::Integer { .. },
                ) => false,
                SccpValue::Overdefined => {
                    let mut changed = self.mark_executable(*default_target);
                    for case in cases {
                        changed |= self.mark_executable(case.target);
                    }
                    changed
                }
                SccpValue::Unknown => false,
            },
            MirSsaTerminator::Call {
                destination,
                target,
                ..
            } => {
                let mut changed = false;
                if let Some(MirSsaCallDestination::Value(value)) = destination {
                    changed |= self.merge_value(*value, SccpValue::Overdefined);
                }
                changed |= self.mark_executable(*target);
                changed
            }
            MirSsaTerminator::Return(_) | MirSsaTerminator::Unreachable => false,
        }
    }

    fn eval_rvalue(&self, rvalue: &MirSsaRvalue) -> SccpValue {
        match rvalue {
            MirSsaRvalue::Use(operand) => self.eval_operand(operand),
            MirSsaRvalue::Unary { op, arg, ty } => {
                self.eval_unary(*op, self.eval_operand(arg), *ty)
            }
            MirSsaRvalue::Binary { op, lhs, rhs, ty } => {
                self.eval_binary(*op, self.eval_operand(lhs), self.eval_operand(rhs), *ty)
            }
            MirSsaRvalue::Cast { arg, to, .. } => self.eval_cast(self.eval_operand(arg), *to),
            MirSsaRvalue::AddressOf(_)
            | MirSsaRvalue::Load(_)
            | MirSsaRvalue::LoadPointer { .. } => SccpValue::Overdefined,
        }
    }

    fn eval_operand(&self, operand: &MirSsaOperand) -> SccpValue {
        match operand {
            MirSsaOperand::Const(value) => SccpValue::Const(*value),
            MirSsaOperand::Value(value) => self.value_state(*value),
            MirSsaOperand::CopyPlace(_) | MirSsaOperand::MovePlace(_) => SccpValue::Overdefined,
        }
    }

    fn eval_unary(&self, op: MirUnaryOp, arg: SccpValue, ty: ScalarType) -> SccpValue {
        match arg {
            SccpValue::Const(value) => fold_unary_const(op, value, ty)
                .map(SccpValue::Const)
                .unwrap_or(SccpValue::Overdefined),
            SccpValue::Overdefined => SccpValue::Overdefined,
            SccpValue::Unknown => SccpValue::Unknown,
        }
    }

    fn eval_binary(
        &self,
        op: MirBinaryOp,
        lhs: SccpValue,
        rhs: SccpValue,
        ty: ScalarType,
    ) -> SccpValue {
        match (lhs, rhs) {
            (SccpValue::Const(lhs), SccpValue::Const(rhs)) => fold_binary_const(op, lhs, rhs, ty)
                .map(SccpValue::Const)
                .unwrap_or(SccpValue::Overdefined),
            (SccpValue::Overdefined, _) | (_, SccpValue::Overdefined) => SccpValue::Overdefined,
            (SccpValue::Unknown, _) | (_, SccpValue::Unknown) => SccpValue::Unknown,
        }
    }

    fn eval_cast(&self, arg: SccpValue, to: ScalarType) -> SccpValue {
        match arg {
            SccpValue::Const(value) => SccpValue::Const(value.cast_to(to)),
            SccpValue::Overdefined => SccpValue::Overdefined,
            SccpValue::Unknown => SccpValue::Unknown,
        }
    }
}

fn initial_zero_sccp_value(ty: &MirType) -> SccpValue {
    match ty {
        MirType::I32 => SccpValue::Const(ConstValue::I32(0)),
        MirType::CInteger(kind) => {
            SccpValue::Const(ConstValue::zero(crate::hir::ScalarType::CInteger(*kind)))
        }
        MirType::F32 => SccpValue::Const(ConstValue::F32(0.0f32.to_bits())),
        MirType::F64 => SccpValue::Const(ConstValue::F64(0.0f64.to_bits())),
        MirType::Void | MirType::Pointer { .. } | MirType::Vector(_) | MirType::Mask(_) => {
            SccpValue::Overdefined
        }
    }
}

fn merge_sccp_value(current: SccpValue, incoming: SccpValue) -> SccpValue {
    match (current, incoming) {
        (SccpValue::Overdefined, _) | (_, SccpValue::Overdefined) => SccpValue::Overdefined,
        (SccpValue::Unknown, value) | (value, SccpValue::Unknown) => value,
        (SccpValue::Const(a), SccpValue::Const(b)) if a == b => SccpValue::Const(a),
        (SccpValue::Const(_), SccpValue::Const(_)) => SccpValue::Overdefined,
    }
}

fn global_cse(function: &mut MirSsaFunction) -> bool {
    let cfg = SsaCfg::new(function);
    let doms = SsaDominatorTree::new(function);
    let dom_children = doms.children();
    let loops = natural_loops(&cfg, &doms);
    let memory_readonly = function_memory_readonly(function);
    let mut replacements = BTreeMap::<u32, MirSsaOperand>::new();
    let mut exprs = BTreeMap::<SsaExprKey, (MirSsaValueId, MirSsaBlockId)>::new();
    let mut memory = SsaMemoryState::default();
    let mut changed = false;

    global_cse_block(
        function,
        function.entry,
        &dom_children,
        &loops,
        memory_readonly,
        &mut exprs,
        &mut memory,
        &mut replacements,
        &mut changed,
    );

    if !replacements.is_empty() {
        changed |= eliminate_replaced_phis(function, &mut replacements);
        rewrite_function(function, &replacements);
    }
    changed
}

fn simplify_cfg_preserving_lcssa(function: &mut MirSsaFunction) -> bool {
    simplify_cfg(function, true)
}

fn simplify_cfg_after_lcssa_deconstruction(function: &mut MirSsaFunction) -> bool {
    simplify_cfg(function, false)
}

fn simplify_cfg(function: &mut MirSsaFunction, preserve_lcssa: bool) -> bool {
    let mut changed = fold_constant_branches(function, preserve_lcssa);
    changed |= remove_unreachable_blocks(function);
    if changed {
        changed |= prune_phi_incomings_to_cfg(function);
    }
    changed
}

fn prune_phi_incomings_to_cfg(function: &mut MirSsaFunction) -> bool {
    let cfg = SsaCfg::new(function);
    let mut changed = false;
    for (block_id, block) in function.blocks.iter_mut() {
        let predecessors = &cfg.predecessors()[block_id.raw() as usize];
        for phi in &mut block.phis {
            let old_len = phi.incomings.len();
            phi.incomings
                .retain(|incoming| predecessors.contains(&incoming.block));
            changed |= phi.incomings.len() != old_len;
        }
    }
    changed
}

fn fold_constant_branches(function: &mut MirSsaFunction, preserve_lcssa: bool) -> bool {
    let mut changed = false;
    // PERF: Keep the current loop memberships across accepted folds and rebuild
    // them only after a candidate removes a real CFG successor. This bounds the
    // guard to one dominator/loop analysis per structural branch fold.
    let mut loop_memberships = preserve_lcssa.then(|| current_natural_loop_memberships(function));
    let block_ids = function.blocks.ids().collect::<Vec<_>>();
    for block_id in block_ids {
        let Some(terminator) = function
            .blocks
            .get(block_id)
            .map(|block| block.terminator.clone())
        else {
            continue;
        };
        let target = match &terminator {
            MirSsaTerminator::SwitchBool {
                discr,
                false_target,
                true_target,
            } => {
                if false_target == true_target && ssa_operand_evaluation_is_discardable(discr) {
                    Some(*false_target)
                } else if let MirSsaOperand::Const(value) = discr {
                    Some(if value.is_true() {
                        *true_target
                    } else {
                        *false_target
                    })
                } else {
                    None
                }
            }
            MirSsaTerminator::SwitchInt {
                discr,
                cases,
                default_target,
            } => {
                if cases.is_empty() && ssa_operand_evaluation_is_discardable(discr) {
                    Some(*default_target)
                } else if let MirSsaOperand::Const(ConstValue::I32(value)) = discr {
                    Some(
                        cases
                            .iter()
                            .find(|case| case.value == *value)
                            .map(|case| case.target)
                            .unwrap_or(*default_target),
                    )
                } else {
                    None
                }
            }
            MirSsaTerminator::Goto(_)
            | MirSsaTerminator::Call { .. }
            | MirSsaTerminator::Return(_)
            | MirSsaTerminator::Unreachable => None,
        };

        if let Some(target) = target {
            let removed_successors = removed_constant_branch_successors(&terminator, target);
            if let Some(block) = function.blocks.get_mut(block_id) {
                block.terminator = MirSsaTerminator::Goto(target);
            }
            if !removed_successors.is_empty() {
                if let Some(before) = &mut loop_memberships {
                    let after = current_natural_loop_memberships(function);
                    // LCSSA was built and verified for every existing loop
                    // membership. Edge deletion may remove such loops, but it must
                    // not create a new membership by shrinking a natural loop or by
                    // turning a multi-entry cycle into a natural loop. Either case
                    // introduces exit-phi obligations that this CFG fold cannot
                    // repair.
                    if after
                        .iter()
                        .any(|next| !before.iter().any(|current| current == next))
                    {
                        if let Some(block) = function.blocks.get_mut(block_id) {
                            block.terminator = terminator;
                        }
                        continue;
                    }
                    *before = after;
                }
            }
            changed = true;
        }
    }
    changed
}

fn current_natural_loop_memberships(function: &MirSsaFunction) -> Vec<SsaNaturalLoop> {
    let cfg = SsaCfg::new(function);
    let doms = SsaDominatorTree::new(function);
    natural_loops(&cfg, &doms)
}

fn removed_constant_branch_successors(
    terminator: &MirSsaTerminator,
    target: MirSsaBlockId,
) -> Vec<MirSsaBlockId> {
    let mut successors = Vec::new();
    match terminator {
        MirSsaTerminator::SwitchBool {
            false_target,
            true_target,
            ..
        } => {
            push_removed_successor(&mut successors, *false_target, target);
            push_removed_successor(&mut successors, *true_target, target);
        }
        MirSsaTerminator::SwitchInt {
            cases,
            default_target,
            ..
        } => {
            push_removed_successor(&mut successors, *default_target, target);
            for case in cases {
                push_removed_successor(&mut successors, case.target, target);
            }
        }
        MirSsaTerminator::Goto(_)
        | MirSsaTerminator::Call { .. }
        | MirSsaTerminator::Return(_)
        | MirSsaTerminator::Unreachable => {}
    }
    successors
}

fn push_removed_successor(
    successors: &mut Vec<MirSsaBlockId>,
    successor: MirSsaBlockId,
    retained: MirSsaBlockId,
) {
    if successor != retained && !successors.contains(&successor) {
        successors.push(successor);
    }
}

fn remove_unreachable_blocks(function: &mut MirSsaFunction) -> bool {
    let cfg = SsaCfg::new(function);
    let reachable = cfg.reachable();
    if reachable.iter().all(|is_reachable| *is_reachable) {
        return false;
    }

    let mut old_to_new = vec![None; function.blocks.len()];
    let mut blocks = Arena::<MirSsaBlock>::new();
    for old_id in function.blocks.ids() {
        if !reachable[old_id.raw() as usize] {
            continue;
        }
        let Some(block) = function.blocks.get(old_id).cloned() else {
            continue;
        };
        let new_id = blocks.push(block);
        old_to_new[old_id.raw() as usize] = Some(new_id);
    }

    let Some(entry) = remap_block(function.entry, &old_to_new) else {
        return false;
    };
    for (_, block) in blocks.iter_mut() {
        rewrite_block_targets(block, &old_to_new);
    }
    function.blocks = blocks;
    function.entry = entry;
    true
}

fn rewrite_block_targets(block: &mut MirSsaBlock, old_to_new: &[Option<MirSsaBlockId>]) {
    for phi in &mut block.phis {
        let mut incomings = Vec::with_capacity(phi.incomings.len());
        for incoming in &phi.incomings {
            if let Some(block) = remap_block(incoming.block, old_to_new) {
                incomings.push(MirSsaIncoming {
                    block,
                    value: incoming.value,
                });
            }
        }
        phi.incomings = incomings;
    }

    match &mut block.terminator {
        MirSsaTerminator::Goto(target) => {
            if let Some(next) = remap_block(*target, old_to_new) {
                *target = next;
            }
        }
        MirSsaTerminator::SwitchBool {
            false_target,
            true_target,
            ..
        } => {
            if let Some(next) = remap_block(*false_target, old_to_new) {
                *false_target = next;
            }
            if let Some(next) = remap_block(*true_target, old_to_new) {
                *true_target = next;
            }
        }
        MirSsaTerminator::SwitchInt {
            cases,
            default_target,
            ..
        } => {
            if let Some(next) = remap_block(*default_target, old_to_new) {
                *default_target = next;
            }
            for case in cases {
                if let Some(next) = remap_block(case.target, old_to_new) {
                    case.target = next;
                }
            }
        }
        MirSsaTerminator::Call { target, .. } => {
            if let Some(next) = remap_block(*target, old_to_new) {
                *target = next;
            }
        }
        MirSsaTerminator::Return(_) | MirSsaTerminator::Unreachable => {}
    }
}

fn remap_block(
    block: MirSsaBlockId,
    old_to_new: &[Option<MirSsaBlockId>],
) -> Option<MirSsaBlockId> {
    old_to_new.get(block.raw() as usize).copied().flatten()
}

#[allow(clippy::too_many_arguments)]
fn global_cse_block(
    function: &mut MirSsaFunction,
    block_id: MirSsaBlockId,
    dom_children: &[Vec<MirSsaBlockId>],
    loops: &[SsaNaturalLoop],
    memory_readonly: bool,
    exprs: &mut BTreeMap<SsaExprKey, (MirSsaValueId, MirSsaBlockId)>,
    memory: &mut SsaMemoryState,
    replacements: &mut BTreeMap<u32, MirSsaOperand>,
    changed: &mut bool,
) {
    let Some(block) = function.blocks.get_mut(block_id) else {
        return;
    };

    let old_len = block.statements.len();
    let mut rewritten = Vec::with_capacity(old_len);
    for mut statement in block.statements.drain(..) {
        rewrite_statement(&mut statement, replacements);
        match statement {
            MirSsaStatement::Assign { dst, mut rvalue } => {
                rewrite_rvalue(&mut rvalue, replacements);
                let Some(key) = global_rvalue_key(&rvalue, memory, memory_readonly) else {
                    rewritten.push(MirSsaStatement::Assign { dst, rvalue });
                    continue;
                };
                if let Some((existing, definition)) = exprs.get(&key).copied() {
                    if cse_reuse_preserves_lcssa(loops, definition, block_id) {
                        let replacement = MirSsaOperand::Value(existing);
                        replacements.insert(dst.raw(), replacement);
                        *changed = true;
                        continue;
                    }
                }
                exprs.insert(key, (dst, block_id));
                rewritten.push(MirSsaStatement::Assign { dst, rvalue });
            }
            MirSsaStatement::AssignPlace { place, rvalue } => {
                memory.bump_place_write(&place);
                rewritten.push(MirSsaStatement::AssignPlace { place, rvalue });
            }
            MirSsaStatement::Store { address, value, ty } => {
                memory.bump_unknown();
                rewritten.push(MirSsaStatement::Store { address, value, ty });
            }
            MirSsaStatement::StorePointer {
                place,
                value,
                pointee,
            } => {
                memory.bump_place_write(&place);
                rewritten.push(MirSsaStatement::StorePointer {
                    place,
                    value,
                    pointee,
                });
            }
            MirSsaStatement::ZeroInit {
                place,
                elements,
                element,
            } => {
                memory.bump_place_write(&place);
                rewritten.push(MirSsaStatement::ZeroInit {
                    place,
                    elements,
                    element,
                });
            }
        }
    }
    if rewritten.len() != old_len {
        *changed = true;
    }
    block.statements = rewritten;
    rewrite_terminator(&mut block.terminator, replacements);
    memory.bump_terminator_effect(&block.terminator);

    let children = dom_children
        .get(block_id.raw() as usize)
        .cloned()
        .unwrap_or_default();
    for child in children {
        let mut child_exprs = exprs.clone();
        let mut child_memory = memory.clone();
        global_cse_block(
            function,
            child,
            dom_children,
            loops,
            memory_readonly,
            &mut child_exprs,
            &mut child_memory,
            replacements,
            changed,
        );
    }
}

fn cse_reuse_preserves_lcssa(
    loops: &[SsaNaturalLoop],
    definition: MirSsaBlockId,
    use_block: MirSsaBlockId,
) -> bool {
    loops.iter().all(|natural_loop| {
        !natural_loop.contains(&definition) || natural_loop.contains(&use_block)
    })
}

fn function_memory_readonly(function: &MirSsaFunction) -> bool {
    function.blocks.iter().all(|(_, block)| {
        block
            .statements
            .iter()
            .all(|statement| matches!(statement, MirSsaStatement::Assign { .. }))
            && !matches!(block.terminator, MirSsaTerminator::Call { .. })
    })
}

fn eliminate_dead_code(function: &mut MirSsaFunction) -> bool {
    let live = live_values(function);
    let mut changed = false;

    for (_, block) in function.blocks.iter_mut() {
        let old_phi_len = block.phis.len();
        block.phis.retain(|phi| value_is_live(phi.dst, &live));
        changed |= block.phis.len() != old_phi_len;

        let old_statement_len = block.statements.len();
        block.statements.retain(|statement| {
            !matches!(
                statement,
                MirSsaStatement::Assign { dst, rvalue }
                    if !value_is_live(*dst, &live)
                        && removable_rvalue(rvalue)
            )
        });
        changed |= block.statements.len() != old_statement_len;
    }

    changed
}

fn live_values(function: &MirSsaFunction) -> Vec<bool> {
    let defs = ssa_value_defs(function);
    let mut live = vec![false; function.values.len()];
    let mut worklist = Vec::new();

    for (_, block) in function.blocks.iter() {
        for statement in &block.statements {
            mark_side_effect_statement_roots(statement, &mut live, &mut worklist);
        }
        mark_terminator_roots(&block.terminator, &mut live, &mut worklist);
    }

    while let Some(value) = worklist.pop() {
        let Some(def) = defs.get(value.raw() as usize).and_then(Option::as_ref) else {
            continue;
        };
        match *def {
            SsaValueDef::Phi { block, index } => {
                let Some(phi) = function
                    .blocks
                    .get(block)
                    .and_then(|block| block.phis.get(index))
                else {
                    continue;
                };
                for incoming in &phi.incomings {
                    mark_value_live(incoming.value, &mut live, &mut worklist);
                }
            }
            SsaValueDef::Assign { block, index } => {
                let Some(MirSsaStatement::Assign { rvalue, .. }) = function
                    .blocks
                    .get(block)
                    .and_then(|block| block.statements.get(index))
                else {
                    continue;
                };
                rvalue.visit_values(&mut |value| mark_value_live(value, &mut live, &mut worklist));
            }
        }
    }

    live
}

#[derive(Debug, Clone, Copy)]
enum SsaValueDef {
    Phi { block: MirSsaBlockId, index: usize },
    Assign { block: MirSsaBlockId, index: usize },
}

fn ssa_value_defs(function: &MirSsaFunction) -> Vec<Option<SsaValueDef>> {
    let mut defs = vec![None; function.values.len()];
    for (block_id, block) in function.blocks.iter() {
        for (index, phi) in block.phis.iter().enumerate() {
            set_value_def(
                phi.dst,
                SsaValueDef::Phi {
                    block: block_id,
                    index,
                },
                &mut defs,
            );
        }
        for (index, statement) in block.statements.iter().enumerate() {
            if let MirSsaStatement::Assign { dst, .. } = statement {
                set_value_def(
                    *dst,
                    SsaValueDef::Assign {
                        block: block_id,
                        index,
                    },
                    &mut defs,
                );
            }
        }
    }
    defs
}

fn set_value_def(value: MirSsaValueId, def: SsaValueDef, defs: &mut [Option<SsaValueDef>]) {
    if let Some(slot) = defs.get_mut(value.raw() as usize) {
        *slot = Some(def);
    }
}

fn mark_side_effect_statement_roots(
    statement: &MirSsaStatement,
    live: &mut [bool],
    worklist: &mut Vec<MirSsaValueId>,
) {
    if !matches!(
        statement,
        MirSsaStatement::Assign { rvalue, .. } if removable_rvalue(rvalue)
    ) {
        statement.visit_values(&mut |value| mark_value_live(value, live, worklist));
    }
}

fn mark_terminator_roots(
    terminator: &MirSsaTerminator,
    live: &mut [bool],
    worklist: &mut Vec<MirSsaValueId>,
) {
    terminator.visit_values(&mut |value| mark_value_live(value, live, worklist));
}

fn mark_value_live(value: MirSsaValueId, live: &mut [bool], worklist: &mut Vec<MirSsaValueId>) {
    let index = value.raw() as usize;
    let Some(slot) = live.get_mut(index) else {
        return;
    };
    if *slot {
        return;
    }
    *slot = true;
    worklist.push(value);
}

fn value_is_live(value: MirSsaValueId, live: &[bool]) -> bool {
    live.get(value.raw() as usize).copied().unwrap_or(false)
}

fn removable_rvalue(rvalue: &MirSsaRvalue) -> bool {
    match rvalue {
        MirSsaRvalue::Use(operand) => ssa_operand_evaluation_is_discardable(operand),
        MirSsaRvalue::Unary { arg, .. } | MirSsaRvalue::Cast { arg, .. } => {
            ssa_operand_evaluation_is_discardable(arg)
        }
        MirSsaRvalue::Binary {
            op, lhs, rhs, ty, ..
        } => {
            let rhs_i32 = match rhs {
                MirSsaOperand::Const(ConstValue::I32(value)) => Some(*value),
                MirSsaOperand::Const(
                    ConstValue::F32(_) | ConstValue::F64(_) | ConstValue::Integer { .. },
                )
                | MirSsaOperand::Value(_)
                | MirSsaOperand::CopyPlace(_)
                | MirSsaOperand::MovePlace(_) => None,
            };
            ssa_operand_evaluation_is_discardable(lhs)
                && ssa_operand_evaluation_is_discardable(rhs)
                && binary_operation_is_total_for_i32_rhs(*op, *ty, rhs_i32)
        }
        // SSA CopyPlace operands follow MIR's replaceable-read contract. A
        // consuming MovePlace or memory-valued address input cannot be dropped.
        MirSsaRvalue::AddressOf(place) => {
            !ssa_place_address_reads_memory(place) && !ssa_place_contains_move(place)
        }
        MirSsaRvalue::Load(_) | MirSsaRvalue::LoadPointer { .. } => false,
    }
}

fn ssa_operand_evaluation_is_discardable(operand: &MirSsaOperand) -> bool {
    match operand {
        MirSsaOperand::Const(_) | MirSsaOperand::Value(_) => true,
        MirSsaOperand::CopyPlace(place) => !ssa_place_contains_move(place),
        MirSsaOperand::MovePlace(_) => false,
    }
}

fn ssa_place_contains_move(place: &MirSsaPlace) -> bool {
    match place {
        MirSsaPlace::Deref(address) => !ssa_operand_evaluation_is_discardable(address),
        MirSsaPlace::Index { base, index, .. } | MirSsaPlace::PointerIndex { base, index, .. } => {
            ssa_place_contains_move(base) || !ssa_operand_evaluation_is_discardable(index)
        }
        MirSsaPlace::Memory(_) | MirSsaPlace::Global(_) => false,
    }
}

fn ssa_operand_reads_memory(operand: &MirSsaOperand) -> bool {
    matches!(
        operand,
        MirSsaOperand::CopyPlace(_) | MirSsaOperand::MovePlace(_)
    )
}

fn ssa_place_address_reads_memory(place: &MirSsaPlace) -> bool {
    match place {
        MirSsaPlace::Memory(_) | MirSsaPlace::Global(_) => false,
        MirSsaPlace::Deref(address) => ssa_operand_reads_memory(address),
        MirSsaPlace::Index { base, index, .. } | MirSsaPlace::PointerIndex { base, index, .. } => {
            ssa_place_address_reads_memory(base) || ssa_operand_reads_memory(index)
        }
    }
}

fn eliminate_replaced_phis(
    function: &mut MirSsaFunction,
    replacements: &mut BTreeMap<u32, MirSsaOperand>,
) -> bool {
    let mut changed = false;
    let phi_incomings = phi_incoming_values(function);
    for (_, block) in function.blocks.iter_mut() {
        let old_len = block.phis.len();
        block.phis.retain(|phi| {
            let Some(operand) = replaced_phi_operand(phi, replacements) else {
                return true;
            };
            if phi.kind == MirSsaPhiKind::LoopExit && matches!(operand, MirSsaOperand::Value(_)) {
                return true;
            }
            // Phi incomings store only value IDs, so a constant replacement cannot rewrite an
            // incoming. Keep its definition until the phi user can be eliminated.
            let keep_definition = replacement_needs_phi_def(phi.dst, &operand, &phi_incomings);
            replacements.insert(phi.dst.raw(), operand);
            keep_definition
        });
        changed |= block.phis.len() != old_len;
    }
    changed
}

fn replaced_phi_operand(
    phi: &MirSsaPhi,
    replacements: &BTreeMap<u32, MirSsaOperand>,
) -> Option<MirSsaOperand> {
    let mut value = None;
    for incoming in &phi.incomings {
        let operand = replacement_operand(incoming.value, replacements)
            .unwrap_or(MirSsaOperand::Value(incoming.value));
        if operand == MirSsaOperand::Value(phi.dst) {
            continue;
        }
        match &value {
            Some(value) if value != &operand => return None,
            Some(_) => {}
            None => value = Some(operand),
        }
    }
    value
}

fn rewrite_function(
    function: &mut MirSsaFunction,
    replacements: &BTreeMap<u32, MirSsaOperand>,
) -> bool {
    let mut changed = false;
    for (_, block) in function.blocks.iter_mut() {
        for phi in &mut block.phis {
            for incoming in &mut phi.incomings {
                let value = replacement_value(incoming.value, replacements);
                changed |= value != incoming.value;
                incoming.value = value;
            }
        }
        for statement in &mut block.statements {
            changed |= rewrite_statement(statement, replacements);
        }
        changed |= rewrite_terminator(&mut block.terminator, replacements);
    }
    changed
}

fn rewrite_statement(
    statement: &mut MirSsaStatement,
    replacements: &BTreeMap<u32, MirSsaOperand>,
) -> bool {
    let mut changed = false;
    statement
        .visit_operands_mut(&mut |operand| changed |= rewrite_value_operand(operand, replacements));
    changed
}

fn rewrite_terminator(
    terminator: &mut MirSsaTerminator,
    replacements: &BTreeMap<u32, MirSsaOperand>,
) -> bool {
    let mut changed = false;
    terminator
        .visit_operands_mut(&mut |operand| changed |= rewrite_value_operand(operand, replacements));
    changed
}

fn rewrite_rvalue(rvalue: &mut MirSsaRvalue, replacements: &BTreeMap<u32, MirSsaOperand>) -> bool {
    let mut changed = false;
    rvalue
        .visit_operands_mut(&mut |operand| changed |= rewrite_value_operand(operand, replacements));
    changed
}

fn rewrite_value_operand(
    operand: &mut MirSsaOperand,
    replacements: &BTreeMap<u32, MirSsaOperand>,
) -> bool {
    let MirSsaOperand::Value(value) = operand else {
        return false;
    };
    if let Some(replacement) = replacement_operand(*value, replacements) {
        let changed = *operand != replacement;
        *operand = replacement;
        changed
    } else {
        false
    }
}

fn replacement_value(
    value: MirSsaValueId,
    replacements: &BTreeMap<u32, MirSsaOperand>,
) -> MirSsaValueId {
    match replacement_operand(value, replacements) {
        Some(MirSsaOperand::Value(value)) => value,
        Some(MirSsaOperand::Const(_))
        | Some(MirSsaOperand::CopyPlace(_))
        | Some(MirSsaOperand::MovePlace(_))
        | None => value,
    }
}

fn replacement_operand(
    value: MirSsaValueId,
    replacements: &BTreeMap<u32, MirSsaOperand>,
) -> Option<MirSsaOperand> {
    let mut current = value;
    let mut seen = Vec::new();
    loop {
        if seen.contains(&current.raw()) {
            return Some(MirSsaOperand::Value(current));
        }
        seen.push(current.raw());
        match replacements.get(&current.raw()).cloned() {
            Some(MirSsaOperand::Value(next)) => current = next,
            Some(other) => return Some(other),
            None => {
                return if current == value {
                    None
                } else {
                    Some(MirSsaOperand::Value(current))
                };
            }
        }
    }
}

fn fold_rvalue(rvalue: &MirSsaRvalue) -> Option<ConstValue> {
    match rvalue {
        MirSsaRvalue::Use(operand) => operand_const(operand),
        MirSsaRvalue::Unary { op, arg, ty } => fold_unary_const(*op, operand_const(arg)?, *ty),
        MirSsaRvalue::Binary { op, lhs, rhs, ty } => {
            fold_binary_const(*op, operand_const(lhs)?, operand_const(rhs)?, *ty)
        }
        MirSsaRvalue::Cast { arg, to, .. } => Some(operand_const(arg)?.cast_to(*to)),
        MirSsaRvalue::AddressOf(_) | MirSsaRvalue::Load(_) | MirSsaRvalue::LoadPointer { .. } => {
            None
        }
    }
}

fn local_rvalue_key(rvalue: &MirSsaRvalue) -> Option<SsaExprKey> {
    scalar_rvalue_key(rvalue, local_operand_keyable).map(SsaExprKey::Rvalue)
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum SsaExprKey {
    Rvalue(MirSsaRvalue),
    Load {
        place: MirSsaPlace,
        stamp: MemoryStamp,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct MemoryStamp {
    unknown: u32,
    class: u8,
    id: u32,
    version: u32,
}

#[derive(Debug, Clone, Default)]
struct SsaMemoryState {
    unknown: u32,
    globals: BTreeMap<u32, u32>,
    locals: BTreeMap<u32, u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MemoryClass {
    Global(u32),
    Memory(u32),
    Unknown,
}

impl SsaMemoryState {
    fn read_stamp(&self, place: &MirSsaPlace) -> MemoryStamp {
        match memory_class(place) {
            MemoryClass::Global(symbol) => MemoryStamp {
                unknown: self.unknown,
                class: 1,
                id: symbol,
                version: self.globals.get(&symbol).copied().unwrap_or(0),
            },
            MemoryClass::Memory(local) => MemoryStamp {
                unknown: self.unknown,
                class: 2,
                id: local,
                version: self.locals.get(&local).copied().unwrap_or(0),
            },
            MemoryClass::Unknown => MemoryStamp {
                unknown: self.unknown,
                class: 0,
                id: 0,
                version: 0,
            },
        }
    }

    fn bump_place_write(&mut self, place: &MirSsaPlace) {
        match memory_class(place) {
            MemoryClass::Global(symbol) => {
                *self.globals.entry(symbol).or_default() += 1;
            }
            MemoryClass::Memory(local) => {
                *self.locals.entry(local).or_default() += 1;
            }
            MemoryClass::Unknown => self.bump_unknown(),
        }
    }

    fn bump_unknown(&mut self) {
        self.unknown = self.unknown.wrapping_add(1);
    }

    fn bump_terminator_effect(&mut self, terminator: &MirSsaTerminator) {
        if let MirSsaTerminator::Call { destination, .. } = terminator {
            self.bump_unknown();
            if let Some(MirSsaCallDestination::Place(place)) = destination {
                self.bump_place_write(place);
            }
        }
    }
}

fn memory_class(place: &MirSsaPlace) -> MemoryClass {
    match place {
        MirSsaPlace::Global(symbol) => MemoryClass::Global(symbol.raw()),
        MirSsaPlace::Memory(local) => MemoryClass::Memory(local.raw()),
        MirSsaPlace::Index { base, .. } | MirSsaPlace::PointerIndex { base, .. } => {
            memory_class(base)
        }
        MirSsaPlace::Deref(_) => MemoryClass::Unknown,
    }
}

fn global_rvalue_key(
    rvalue: &MirSsaRvalue,
    memory: &SsaMemoryState,
    memory_readonly: bool,
) -> Option<SsaExprKey> {
    match rvalue {
        MirSsaRvalue::Unary { .. } | MirSsaRvalue::Binary { .. } | MirSsaRvalue::Cast { .. } => {
            scalar_rvalue_key(rvalue, global_operand_keyable).map(SsaExprKey::Rvalue)
        }
        MirSsaRvalue::AddressOf(place) if global_place_keyable(place) => {
            Some(SsaExprKey::Rvalue(rvalue.clone()))
        }
        MirSsaRvalue::Load(place) if memory_readonly => Some(SsaExprKey::Load {
            place: global_place(place)?,
            stamp: memory.read_stamp(place),
        }),
        MirSsaRvalue::Use(_)
        | MirSsaRvalue::AddressOf(_)
        | MirSsaRvalue::Load(_)
        | MirSsaRvalue::LoadPointer { .. } => None,
    }
}

fn scalar_rvalue_key(
    rvalue: &MirSsaRvalue,
    operand_keyable: fn(&MirSsaOperand) -> bool,
) -> Option<MirSsaRvalue> {
    match rvalue {
        MirSsaRvalue::Unary { arg, .. } | MirSsaRvalue::Cast { arg, .. }
            if operand_keyable(arg) =>
        {
            Some(rvalue.clone())
        }
        MirSsaRvalue::Binary { op, lhs, rhs, ty } => {
            if !operand_keyable(lhs) || !operand_keyable(rhs) {
                return None;
            }
            let mut lhs = lhs.clone();
            let mut rhs = rhs.clone();
            if is_commutative(*op) && rhs < lhs {
                std::mem::swap(&mut lhs, &mut rhs);
            }
            Some(MirSsaRvalue::Binary {
                op: *op,
                lhs,
                rhs,
                ty: *ty,
            })
        }
        MirSsaRvalue::Unary { .. }
        | MirSsaRvalue::Cast { .. }
        | MirSsaRvalue::Use(_)
        | MirSsaRvalue::AddressOf(_)
        | MirSsaRvalue::Load(_)
        | MirSsaRvalue::LoadPointer { .. } => None,
    }
}

fn is_commutative(op: MirBinaryOp) -> bool {
    matches!(
        op,
        MirBinaryOp::Eq
            | MirBinaryOp::Ne
            | MirBinaryOp::Add
            | MirBinaryOp::Mul
            | MirBinaryOp::BitAnd
            | MirBinaryOp::BitOr
            | MirBinaryOp::BitXor
    )
}

fn global_operand_keyable(operand: &MirSsaOperand) -> bool {
    match operand {
        MirSsaOperand::Const(_) | MirSsaOperand::Value(_) => true,
        MirSsaOperand::CopyPlace(_) | MirSsaOperand::MovePlace(_) => false,
    }
}

fn local_operand_keyable(operand: &MirSsaOperand) -> bool {
    match operand {
        MirSsaOperand::Const(_) | MirSsaOperand::Value(_) => true,
        MirSsaOperand::CopyPlace(place) => global_place_keyable(place),
        MirSsaOperand::MovePlace(_) => false,
    }
}

fn global_place(place: &MirSsaPlace) -> Option<MirSsaPlace> {
    global_place_keyable(place).then(|| place.clone())
}

fn global_place_keyable(place: &MirSsaPlace) -> bool {
    match place {
        MirSsaPlace::Memory(_) | MirSsaPlace::Global(_) => true,
        MirSsaPlace::Deref(address) => global_operand_keyable(address),
        MirSsaPlace::Index { base, index, .. } | MirSsaPlace::PointerIndex { base, index, .. } => {
            global_place_keyable(base) && global_operand_keyable(index)
        }
    }
}

fn operand_const(operand: &MirSsaOperand) -> Option<ConstValue> {
    match operand {
        MirSsaOperand::Const(value) => Some(*value),
        MirSsaOperand::Value(_) | MirSsaOperand::CopyPlace(_) | MirSsaOperand::MovePlace(_) => None,
    }
}
