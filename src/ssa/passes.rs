use std::collections::{BTreeMap, BTreeSet};

use crate::collection::Arena;
use crate::hir::{ConstValue, ScalarType};
use crate::mir::{MirBinaryOp, MirType, MirUnaryOp};
use crate::ssa::{
    SsaBlock, SsaBlockId, SsaCallDestination, SsaFunction, SsaIncoming, SsaOperand, SsaPhi,
    SsaPlace, SsaProgram, SsaRvalue, SsaStatement, SsaTerminator, SsaValueId,
};

pub fn optimize_ssa(program: &mut SsaProgram) {
    for function in &mut program.functions {
        optimize_function(function);
    }
}

fn optimize_function(function: &mut SsaFunction) {
    loop {
        let mut changed = false;
        changed |= eliminate_trivial_phis(function);
        changed |= sparse_conditional_constant_propagation(function);
        changed |= simplify_statements(function);
        changed |= simplify_cfg(function);
        changed |= global_cse(function);
        changed |= eliminate_dead_code(function);
        if !changed {
            break;
        }
    }
}

fn eliminate_trivial_phis(function: &mut SsaFunction) -> bool {
    let mut replacements = BTreeMap::<u32, SsaOperand>::new();
    for (_, block) in function.blocks.iter_mut() {
        let old_len = block.phis.len();
        block.phis.retain(|phi| {
            let Some(value) = trivial_phi_value(phi) else {
                return true;
            };
            replacements.insert(phi.dst.raw(), SsaOperand::Value(value));
            false
        });
        if block.phis.len() != old_len {
            continue;
        }
    }
    if replacements.is_empty() {
        return false;
    }
    rewrite_function(function, &replacements);
    true
}

fn trivial_phi_value(phi: &SsaPhi) -> Option<SsaValueId> {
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

fn simplify_statements(function: &mut SsaFunction) -> bool {
    let mut changed = false;
    let mut replacements = BTreeMap::<u32, SsaOperand>::new();
    let phi_incomings = phi_incoming_values(function);

    for (_, block) in function.blocks.iter_mut() {
        let mut exprs = BTreeMap::<String, SsaValueId>::new();
        let mut rewritten = Vec::with_capacity(block.statements.len());
        let old_len = block.statements.len();
        for mut statement in block.statements.drain(..) {
            rewrite_statement(&mut statement, &replacements);
            match statement {
                SsaStatement::Assign { dst, mut rvalue } => {
                    rewrite_rvalue(&mut rvalue, &replacements);
                    if let Some(value) = fold_rvalue(&rvalue) {
                        let replacement = SsaOperand::Const(value);
                        if phi_incomings.contains(&dst.raw()) {
                            let folded = SsaRvalue::Use(replacement.clone());
                            replacements.insert(dst.raw(), replacement);
                            if rvalue != folded {
                                changed = true;
                            }
                            rewritten.push(SsaStatement::Assign {
                                dst,
                                rvalue: folded,
                            });
                        } else {
                            replacements.insert(dst.raw(), replacement);
                            changed = true;
                        }
                        continue;
                    }
                    if let SsaRvalue::Use(operand @ (SsaOperand::Const(_) | SsaOperand::Value(_))) =
                        &rvalue
                    {
                        if phi_incomings.contains(&dst.raw()) {
                            replacements.insert(dst.raw(), operand.clone());
                            rewritten.push(SsaStatement::Assign { dst, rvalue });
                        } else {
                            replacements.insert(dst.raw(), operand.clone());
                            changed = true;
                        }
                        continue;
                    }
                    if let Some(key) = local_rvalue_key(&rvalue) {
                        if let Some(existing) = exprs.get(&key).copied() {
                            let replacement = SsaOperand::Value(existing);
                            replacements.insert(dst.raw(), replacement.clone());
                            changed = true;
                            if phi_incomings.contains(&dst.raw()) {
                                rewritten.push(SsaStatement::Assign {
                                    dst,
                                    rvalue: SsaRvalue::Use(replacement),
                                });
                            }
                            continue;
                        }
                        exprs.insert(key, dst);
                    }
                    rewritten.push(SsaStatement::Assign { dst, rvalue });
                }
                SsaStatement::AssignPlace { place, rvalue } => {
                    rewritten.push(SsaStatement::AssignPlace { place, rvalue });
                    exprs.clear();
                }
                SsaStatement::Store { address, value, ty } => {
                    rewritten.push(SsaStatement::Store { address, value, ty });
                    exprs.clear();
                }
                SsaStatement::ZeroInit {
                    place,
                    elements,
                    element,
                } => {
                    rewritten.push(SsaStatement::ZeroInit {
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

fn phi_incoming_values(function: &SsaFunction) -> std::collections::BTreeSet<u32> {
    let mut values = std::collections::BTreeSet::new();
    for (_, block) in function.blocks.iter() {
        for phi in &block.phis {
            for incoming in &phi.incomings {
                values.insert(incoming.value.raw());
            }
        }
    }
    values
}

fn sparse_conditional_constant_propagation(function: &mut SsaFunction) -> bool {
    let mut solver = SsaSccpSolver::new(function);
    solver.solve(function);
    let mut replacements = solver.constant_replacements();
    if replacements.is_empty() {
        return false;
    }

    let has_rewrite = function_has_replacement_use(function, &replacements);
    let changed = eliminate_replaced_phis(function, &mut replacements);
    if !has_rewrite && !changed {
        return false;
    }
    rewrite_function(function, &replacements);
    true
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
    fn new(function: &SsaFunction) -> Self {
        let mut values = vec![SccpValue::Unknown; function.values.len()];
        for (value, decl) in function.values.iter() {
            let state = match decl.origin {
                crate::ssa::SsaValueOrigin::Param(_) | crate::ssa::SsaValueOrigin::Call => {
                    SccpValue::Overdefined
                }
                crate::ssa::SsaValueOrigin::InitialZero => initial_zero_sccp_value(&decl.ty),
                crate::ssa::SsaValueOrigin::Phi { .. } | crate::ssa::SsaValueOrigin::Statement => {
                    SccpValue::Unknown
                }
            };
            values[value.raw() as usize] = state;
        }
        Self {
            values,
            executable_blocks: vec![false; function.blocks.len()],
        }
    }

    fn solve(&mut self, function: &SsaFunction) {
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

    fn constant_replacements(&self) -> BTreeMap<u32, SsaOperand> {
        self.values
            .iter()
            .enumerate()
            .filter_map(|(index, value)| {
                if let SccpValue::Const(value) = value {
                    Some((index as u32, SsaOperand::Const(*value)))
                } else {
                    None
                }
            })
            .collect()
    }

    fn block_executable(&self, block: SsaBlockId) -> bool {
        self.executable_blocks
            .get(block.raw() as usize)
            .copied()
            .unwrap_or(false)
    }

    fn mark_executable(&mut self, block: SsaBlockId) -> bool {
        let index = block.raw() as usize;
        let Some(slot) = self.executable_blocks.get_mut(index) else {
            return false;
        };
        let changed = !*slot;
        *slot = true;
        changed
    }

    fn value_state(&self, value: SsaValueId) -> SccpValue {
        self.values
            .get(value.raw() as usize)
            .copied()
            .unwrap_or(SccpValue::Overdefined)
    }

    fn merge_value(&mut self, value: SsaValueId, incoming: SccpValue) -> bool {
        let Some(slot) = self.values.get_mut(value.raw() as usize) else {
            return false;
        };
        let next = merge_sccp_value(*slot, incoming);
        let changed = next != *slot;
        *slot = next;
        changed
    }

    fn eval_phi(&self, phi: &SsaPhi) -> SccpValue {
        let mut value = SccpValue::Unknown;
        for incoming in &phi.incomings {
            if !self.block_executable(incoming.block) {
                continue;
            }
            value = merge_sccp_value(value, self.value_state(incoming.value));
        }
        value
    }

    fn transfer_statement(&mut self, statement: &SsaStatement) -> bool {
        let SsaStatement::Assign { dst, rvalue } = statement else {
            return false;
        };
        let value = self.eval_rvalue(rvalue);
        self.merge_value(*dst, value)
    }

    fn transfer_terminator(&mut self, terminator: &SsaTerminator) -> bool {
        match terminator {
            SsaTerminator::Goto(target) => self.mark_executable(*target),
            SsaTerminator::SwitchBool {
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
            SsaTerminator::Call {
                destination,
                target,
                ..
            } => {
                let mut changed = false;
                if let Some(SsaCallDestination::Value(value)) = destination {
                    changed |= self.merge_value(*value, SccpValue::Overdefined);
                }
                changed |= self.mark_executable(*target);
                changed
            }
            SsaTerminator::Return(_) | SsaTerminator::Unreachable => false,
        }
    }

    fn eval_rvalue(&self, rvalue: &SsaRvalue) -> SccpValue {
        match rvalue {
            SsaRvalue::Use(operand) => self.eval_operand(operand),
            SsaRvalue::Unary { op, arg, ty } => self.eval_unary(*op, self.eval_operand(arg), *ty),
            SsaRvalue::Binary { op, lhs, rhs, ty } => {
                self.eval_binary(*op, self.eval_operand(lhs), self.eval_operand(rhs), *ty)
            }
            SsaRvalue::Cast { arg, to, .. } => self.eval_cast(self.eval_operand(arg), *to),
            SsaRvalue::AddressOf(_) | SsaRvalue::Load(_) => SccpValue::Overdefined,
        }
    }

    fn eval_operand(&self, operand: &SsaOperand) -> SccpValue {
        match operand {
            SsaOperand::Const(value) => SccpValue::Const(*value),
            SsaOperand::Value(value) => self.value_state(*value),
            SsaOperand::CopyPlace(_) | SsaOperand::MovePlace(_) => SccpValue::Overdefined,
        }
    }

    fn eval_unary(&self, op: MirUnaryOp, arg: SccpValue, ty: ScalarType) -> SccpValue {
        match arg {
            SccpValue::Const(value) => fold_unary(op, value, ty)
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
            (SccpValue::Const(lhs), SccpValue::Const(rhs)) => fold_binary(op, lhs, rhs, ty)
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
        MirType::F32 => SccpValue::Const(ConstValue::F32(0.0f32.to_bits())),
        MirType::Void | MirType::Pointer { .. } => SccpValue::Overdefined,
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

fn function_has_replacement_use(
    function: &SsaFunction,
    replacements: &BTreeMap<u32, SsaOperand>,
) -> bool {
    function.blocks.iter().any(|(_, block)| {
        block
            .statements
            .iter()
            .any(|statement| statement_has_replacement_use(statement, replacements))
            || terminator_has_replacement_use(&block.terminator, replacements)
    })
}

fn statement_has_replacement_use(
    statement: &SsaStatement,
    replacements: &BTreeMap<u32, SsaOperand>,
) -> bool {
    match statement {
        SsaStatement::Assign { rvalue, .. } => rvalue_has_replacement_use(rvalue, replacements),
        SsaStatement::AssignPlace { place, rvalue } => {
            place_has_replacement_use(place, replacements)
                || rvalue_has_replacement_use(rvalue, replacements)
        }
        SsaStatement::Store { address, value, .. } => {
            operand_has_replacement_use(address, replacements)
                || operand_has_replacement_use(value, replacements)
        }
        SsaStatement::ZeroInit { place, .. } => place_has_replacement_use(place, replacements),
    }
}

fn terminator_has_replacement_use(
    terminator: &SsaTerminator,
    replacements: &BTreeMap<u32, SsaOperand>,
) -> bool {
    match terminator {
        SsaTerminator::SwitchBool { discr, .. } => operand_has_replacement_use(discr, replacements),
        SsaTerminator::Call {
            args, destination, ..
        } => {
            args.iter()
                .any(|arg| operand_has_replacement_use(arg, replacements))
                || matches!(
                    destination,
                    Some(SsaCallDestination::Place(place))
                        if place_has_replacement_use(place, replacements)
                )
        }
        SsaTerminator::Return(Some(value)) => operand_has_replacement_use(value, replacements),
        SsaTerminator::Goto(_) | SsaTerminator::Return(None) | SsaTerminator::Unreachable => false,
    }
}

fn rvalue_has_replacement_use(
    rvalue: &SsaRvalue,
    replacements: &BTreeMap<u32, SsaOperand>,
) -> bool {
    match rvalue {
        SsaRvalue::Use(operand) => operand_has_replacement_use(operand, replacements),
        SsaRvalue::Unary { arg, .. } | SsaRvalue::Cast { arg, .. } => {
            operand_has_replacement_use(arg, replacements)
        }
        SsaRvalue::Binary { lhs, rhs, .. } => {
            operand_has_replacement_use(lhs, replacements)
                || operand_has_replacement_use(rhs, replacements)
        }
        SsaRvalue::AddressOf(place) | SsaRvalue::Load(place) => {
            place_has_replacement_use(place, replacements)
        }
    }
}

fn operand_has_replacement_use(
    operand: &SsaOperand,
    replacements: &BTreeMap<u32, SsaOperand>,
) -> bool {
    match operand {
        SsaOperand::Value(value) => replacements.contains_key(&value.raw()),
        SsaOperand::CopyPlace(place) | SsaOperand::MovePlace(place) => {
            place_has_replacement_use(place, replacements)
        }
        SsaOperand::Const(_) => false,
    }
}

fn place_has_replacement_use(place: &SsaPlace, replacements: &BTreeMap<u32, SsaOperand>) -> bool {
    match place {
        SsaPlace::Deref(address) => operand_has_replacement_use(address, replacements),
        SsaPlace::Index { base, index, .. } => {
            place_has_replacement_use(base, replacements)
                || operand_has_replacement_use(index, replacements)
        }
        SsaPlace::Local(_) | SsaPlace::Global(_) => false,
    }
}

fn global_cse(function: &mut SsaFunction) -> bool {
    let doms = SsaDominatorTree::new(function);
    let dom_children = doms.children();
    let phi_incomings = phi_incoming_values(function);
    let memory_readonly = function_memory_readonly(function);
    let mut replacements = BTreeMap::<u32, SsaOperand>::new();
    let mut exprs = BTreeMap::<SsaExprKey, SsaValueId>::new();
    let mut memory = SsaMemoryState::default();
    let mut changed = false;

    global_cse_block(
        function,
        function.entry,
        &dom_children,
        &phi_incomings,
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

fn simplify_cfg(function: &mut SsaFunction) -> bool {
    let mut changed = fold_constant_branches(function);
    changed |= remove_unreachable_blocks(function);
    changed
}

fn fold_constant_branches(function: &mut SsaFunction) -> bool {
    let mut changed = false;
    for (_, block) in function.blocks.iter_mut() {
        let SsaTerminator::SwitchBool {
            discr,
            false_target,
            true_target,
        } = &block.terminator
        else {
            continue;
        };

        let target = if false_target == true_target {
            Some(*false_target)
        } else if let SsaOperand::Const(value) = discr {
            Some(if value.is_true() {
                *true_target
            } else {
                *false_target
            })
        } else {
            None
        };

        if let Some(target) = target {
            block.terminator = SsaTerminator::Goto(target);
            changed = true;
        }
    }
    changed
}

fn remove_unreachable_blocks(function: &mut SsaFunction) -> bool {
    let successors = ssa_successors(function);
    let entry = function.entry.raw() as usize;
    if entry >= successors.len() {
        return false;
    }

    let reachable = ssa_reachable(entry, &successors);
    if reachable.iter().all(|is_reachable| *is_reachable) {
        return false;
    }

    let mut old_to_new = vec![None; function.blocks.len()];
    let mut blocks = Arena::<SsaBlock>::new();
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

fn rewrite_block_targets(block: &mut SsaBlock, old_to_new: &[Option<SsaBlockId>]) {
    for phi in &mut block.phis {
        let mut incomings = Vec::with_capacity(phi.incomings.len());
        for incoming in &phi.incomings {
            if let Some(block) = remap_block(incoming.block, old_to_new) {
                incomings.push(SsaIncoming {
                    block,
                    value: incoming.value,
                });
            }
        }
        phi.incomings = incomings;
    }

    match &mut block.terminator {
        SsaTerminator::Goto(target) => {
            if let Some(next) = remap_block(*target, old_to_new) {
                *target = next;
            }
        }
        SsaTerminator::SwitchBool {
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
        SsaTerminator::Call { target, .. } => {
            if let Some(next) = remap_block(*target, old_to_new) {
                *target = next;
            }
        }
        SsaTerminator::Return(_) | SsaTerminator::Unreachable => {}
    }
}

fn remap_block(block: SsaBlockId, old_to_new: &[Option<SsaBlockId>]) -> Option<SsaBlockId> {
    old_to_new.get(block.raw() as usize).copied().flatten()
}

#[allow(clippy::too_many_arguments)]
fn global_cse_block(
    function: &mut SsaFunction,
    block_id: SsaBlockId,
    dom_children: &[Vec<SsaBlockId>],
    phi_incomings: &BTreeSet<u32>,
    memory_readonly: bool,
    exprs: &mut BTreeMap<SsaExprKey, SsaValueId>,
    memory: &mut SsaMemoryState,
    replacements: &mut BTreeMap<u32, SsaOperand>,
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
            SsaStatement::Assign { dst, mut rvalue } => {
                rewrite_rvalue(&mut rvalue, replacements);
                let Some(key) = global_rvalue_key(&rvalue, memory, memory_readonly) else {
                    rewritten.push(SsaStatement::Assign { dst, rvalue });
                    continue;
                };
                if let Some(existing) = exprs.get(&key).copied() {
                    let replacement = SsaOperand::Value(existing);
                    replacements.insert(dst.raw(), replacement.clone());
                    *changed = true;
                    if phi_incomings.contains(&dst.raw()) {
                        rewritten.push(SsaStatement::Assign {
                            dst,
                            rvalue: SsaRvalue::Use(replacement),
                        });
                    }
                    continue;
                }
                exprs.insert(key, dst);
                rewritten.push(SsaStatement::Assign { dst, rvalue });
            }
            SsaStatement::AssignPlace { place, rvalue } => {
                memory.bump_place_write(&place);
                rewritten.push(SsaStatement::AssignPlace { place, rvalue });
            }
            SsaStatement::Store { address, value, ty } => {
                memory.bump_unknown();
                rewritten.push(SsaStatement::Store { address, value, ty });
            }
            SsaStatement::ZeroInit {
                place,
                elements,
                element,
            } => {
                memory.bump_place_write(&place);
                rewritten.push(SsaStatement::ZeroInit {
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
            phi_incomings,
            memory_readonly,
            &mut child_exprs,
            &mut child_memory,
            replacements,
            changed,
        );
    }
}

fn function_memory_readonly(function: &SsaFunction) -> bool {
    function.blocks.iter().all(|(_, block)| {
        block
            .statements
            .iter()
            .all(|statement| matches!(statement, SsaStatement::Assign { .. }))
            && !matches!(block.terminator, SsaTerminator::Call { .. })
    })
}

fn eliminate_dead_code(function: &mut SsaFunction) -> bool {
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
                SsaStatement::Assign { dst, rvalue }
                    if !value_is_live(*dst, &live)
                        && removable_rvalue(rvalue)
            )
        });
        changed |= block.statements.len() != old_statement_len;
    }

    changed
}

fn live_values(function: &SsaFunction) -> Vec<bool> {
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
                let Some(SsaStatement::Assign { rvalue, .. }) = function
                    .blocks
                    .get(block)
                    .and_then(|block| block.statements.get(index))
                else {
                    continue;
                };
                mark_rvalue_live(rvalue, &mut live, &mut worklist);
            }
        }
    }

    live
}

#[derive(Debug, Clone, Copy)]
enum SsaValueDef {
    Phi { block: SsaBlockId, index: usize },
    Assign { block: SsaBlockId, index: usize },
}

fn ssa_value_defs(function: &SsaFunction) -> Vec<Option<SsaValueDef>> {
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
            if let SsaStatement::Assign { dst, .. } = statement {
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

fn set_value_def(value: SsaValueId, def: SsaValueDef, defs: &mut [Option<SsaValueDef>]) {
    if let Some(slot) = defs.get_mut(value.raw() as usize) {
        *slot = Some(def);
    }
}

fn mark_side_effect_statement_roots(
    statement: &SsaStatement,
    live: &mut [bool],
    worklist: &mut Vec<SsaValueId>,
) {
    match statement {
        SsaStatement::Assign { rvalue, .. } if !removable_rvalue(rvalue) => {
            mark_rvalue_live(rvalue, live, worklist);
        }
        SsaStatement::Assign { .. } => {}
        SsaStatement::AssignPlace { place, rvalue } => {
            mark_place_live(place, live, worklist);
            mark_rvalue_live(rvalue, live, worklist);
        }
        SsaStatement::Store { address, value, .. } => {
            mark_operand_live(address, live, worklist);
            mark_operand_live(value, live, worklist);
        }
        SsaStatement::ZeroInit { place, .. } => {
            mark_place_live(place, live, worklist);
        }
    }
}

fn mark_terminator_roots(
    terminator: &SsaTerminator,
    live: &mut [bool],
    worklist: &mut Vec<SsaValueId>,
) {
    match terminator {
        SsaTerminator::SwitchBool { discr, .. } => mark_operand_live(discr, live, worklist),
        SsaTerminator::Call {
            args, destination, ..
        } => {
            for arg in args {
                mark_operand_live(arg, live, worklist);
            }
            if let Some(SsaCallDestination::Place(place)) = destination {
                mark_place_live(place, live, worklist);
            }
        }
        SsaTerminator::Return(Some(value)) => mark_operand_live(value, live, worklist),
        SsaTerminator::Goto(_) | SsaTerminator::Return(None) | SsaTerminator::Unreachable => {}
    }
}

fn mark_rvalue_live(rvalue: &SsaRvalue, live: &mut [bool], worklist: &mut Vec<SsaValueId>) {
    match rvalue {
        SsaRvalue::Use(operand) => mark_operand_live(operand, live, worklist),
        SsaRvalue::Unary { arg, .. } | SsaRvalue::Cast { arg, .. } => {
            mark_operand_live(arg, live, worklist);
        }
        SsaRvalue::Binary { lhs, rhs, .. } => {
            mark_operand_live(lhs, live, worklist);
            mark_operand_live(rhs, live, worklist);
        }
        SsaRvalue::AddressOf(place) | SsaRvalue::Load(place) => {
            mark_place_live(place, live, worklist);
        }
    }
}

fn mark_operand_live(operand: &SsaOperand, live: &mut [bool], worklist: &mut Vec<SsaValueId>) {
    match operand {
        SsaOperand::Value(value) => mark_value_live(*value, live, worklist),
        SsaOperand::CopyPlace(place) | SsaOperand::MovePlace(place) => {
            mark_place_live(place, live, worklist);
        }
        SsaOperand::Const(_) => {}
    }
}

fn mark_place_live(place: &SsaPlace, live: &mut [bool], worklist: &mut Vec<SsaValueId>) {
    match place {
        SsaPlace::Deref(address) => mark_operand_live(address, live, worklist),
        SsaPlace::Index { base, index, .. } => {
            mark_place_live(base, live, worklist);
            mark_operand_live(index, live, worklist);
        }
        SsaPlace::Local(_) | SsaPlace::Global(_) => {}
    }
}

fn mark_value_live(value: SsaValueId, live: &mut [bool], worklist: &mut Vec<SsaValueId>) {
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

fn value_is_live(value: SsaValueId, live: &[bool]) -> bool {
    live.get(value.raw() as usize).copied().unwrap_or(false)
}

fn removable_rvalue(rvalue: &SsaRvalue) -> bool {
    matches!(
        rvalue,
        SsaRvalue::Use(_)
            | SsaRvalue::Unary { .. }
            | SsaRvalue::Binary { .. }
            | SsaRvalue::Cast { .. }
            | SsaRvalue::AddressOf(_)
    )
}

#[derive(Debug, Clone)]
struct SsaDominatorTree {
    doms: Vec<Vec<bool>>,
    entry: SsaBlockId,
}

impl SsaDominatorTree {
    fn new(function: &SsaFunction) -> Self {
        let len = function.blocks.len();
        let entry = function.entry.raw() as usize;
        let successors = ssa_successors(function);
        let predecessors = ssa_predecessors(len, &successors);
        let reachable = ssa_reachable(entry, &successors);
        let mut doms = vec![vec![false; len]; len];

        for block in 0..len {
            if !reachable[block] || block == entry {
                doms[block][block] = true;
            } else {
                doms[block][..len].copy_from_slice(&reachable[..len]);
            }
        }

        let mut changed = true;
        while changed {
            changed = false;
            for block in 0..len {
                if block == entry || !reachable[block] {
                    continue;
                }
                let preds = predecessors[block]
                    .iter()
                    .copied()
                    .filter(|pred| reachable[*pred])
                    .collect::<Vec<_>>();
                if preds.is_empty() {
                    continue;
                }

                let mut next = vec![true; len];
                for pred in preds {
                    for (index, value) in next.iter_mut().enumerate() {
                        *value &= doms[pred][index];
                    }
                }
                next[block] = true;

                if next != doms[block] {
                    doms[block] = next;
                    changed = true;
                }
            }
        }

        Self {
            doms,
            entry: function.entry,
        }
    }

    fn children(&self) -> Vec<Vec<SsaBlockId>> {
        let mut children = vec![Vec::new(); self.doms.len()];
        for block in 0..self.doms.len() {
            let block_id = SsaBlockId::from_raw(block as u32);
            if block_id == self.entry {
                continue;
            }
            if let Some(idom) = self.immediate_dominator(block_id) {
                children[idom.raw() as usize].push(block_id);
            }
        }
        children
    }

    fn immediate_dominator(&self, block: SsaBlockId) -> Option<SsaBlockId> {
        let block_index = block.raw() as usize;
        let strict_doms = (0..self.doms.len())
            .filter(|dom| *dom != block_index && self.doms[block_index][*dom])
            .collect::<Vec<_>>();
        for candidate in &strict_doms {
            if strict_doms
                .iter()
                .all(|other| *other == *candidate || self.doms[*candidate][*other])
            {
                return Some(SsaBlockId::from_raw(*candidate as u32));
            }
        }
        None
    }
}

fn ssa_successors(function: &SsaFunction) -> Vec<Vec<usize>> {
    let mut successors = vec![Vec::new(); function.blocks.len()];
    let block_count = successors.len();
    for (block_id, block) in function.blocks.iter() {
        let index = block_id.raw() as usize;
        push_terminator_successors(&block.terminator, &mut successors[index], block_count);
    }
    successors
}

fn ssa_predecessors(len: usize, successors: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let mut predecessors = vec![Vec::new(); len];
    for (block, block_successors) in successors.iter().enumerate() {
        for successor in block_successors {
            if !predecessors[*successor].contains(&block) {
                predecessors[*successor].push(block);
            }
        }
    }
    predecessors
}

fn ssa_reachable(entry: usize, successors: &[Vec<usize>]) -> Vec<bool> {
    let mut reachable = vec![false; successors.len()];
    let mut worklist = vec![entry];
    let mut cursor = 0usize;
    while cursor < worklist.len() {
        let block = worklist[cursor];
        cursor += 1;
        if block >= successors.len() || reachable[block] {
            continue;
        }
        reachable[block] = true;
        for successor in &successors[block] {
            worklist.push(*successor);
        }
    }
    reachable
}

fn push_terminator_successors(
    terminator: &SsaTerminator,
    out: &mut Vec<usize>,
    block_count: usize,
) {
    match terminator {
        SsaTerminator::Goto(target) | SsaTerminator::Call { target, .. } => {
            push_successor(out, *target, block_count);
        }
        SsaTerminator::SwitchBool {
            false_target,
            true_target,
            ..
        } => {
            push_successor(out, *false_target, block_count);
            push_successor(out, *true_target, block_count);
        }
        SsaTerminator::Return(_) | SsaTerminator::Unreachable => {}
    }
}

fn push_successor(out: &mut Vec<usize>, block: SsaBlockId, block_count: usize) {
    let index = block.raw() as usize;
    if index < block_count && !out.contains(&index) {
        out.push(index);
    }
}

fn eliminate_replaced_phis(
    function: &mut SsaFunction,
    replacements: &mut BTreeMap<u32, SsaOperand>,
) -> bool {
    let mut changed = false;
    for (_, block) in function.blocks.iter_mut() {
        let old_len = block.phis.len();
        block.phis.retain(|phi| {
            let Some(operand) = replaced_phi_operand(phi, replacements) else {
                return true;
            };
            replacements.insert(phi.dst.raw(), operand);
            false
        });
        changed |= block.phis.len() != old_len;
    }
    changed
}

fn replaced_phi_operand(
    phi: &SsaPhi,
    replacements: &BTreeMap<u32, SsaOperand>,
) -> Option<SsaOperand> {
    let mut value = None;
    for incoming in &phi.incomings {
        let operand = replacement_operand(incoming.value, replacements)
            .unwrap_or(SsaOperand::Value(incoming.value));
        if operand == SsaOperand::Value(phi.dst) {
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

fn rewrite_function(function: &mut SsaFunction, replacements: &BTreeMap<u32, SsaOperand>) {
    for (_, block) in function.blocks.iter_mut() {
        for phi in &mut block.phis {
            for incoming in &mut phi.incomings {
                incoming.value = replacement_value(incoming.value, replacements);
            }
        }
        for statement in &mut block.statements {
            rewrite_statement(statement, replacements);
        }
        rewrite_terminator(&mut block.terminator, replacements);
    }
}

fn rewrite_statement(statement: &mut SsaStatement, replacements: &BTreeMap<u32, SsaOperand>) {
    match statement {
        SsaStatement::Assign { rvalue, .. } => rewrite_rvalue(rvalue, replacements),
        SsaStatement::AssignPlace { place, rvalue } => {
            rewrite_place(place, replacements);
            rewrite_rvalue(rvalue, replacements);
        }
        SsaStatement::Store { address, value, .. } => {
            rewrite_operand(address, replacements);
            rewrite_operand(value, replacements);
        }
        SsaStatement::ZeroInit { place, .. } => rewrite_place(place, replacements),
    }
}

fn rewrite_terminator(terminator: &mut SsaTerminator, replacements: &BTreeMap<u32, SsaOperand>) {
    match terminator {
        SsaTerminator::SwitchBool { discr, .. } => rewrite_operand(discr, replacements),
        SsaTerminator::Call {
            args, destination, ..
        } => {
            for arg in args {
                rewrite_operand(arg, replacements);
            }
            if let Some(SsaCallDestination::Place(place)) = destination {
                rewrite_place(place, replacements);
            }
        }
        SsaTerminator::Return(Some(value)) => rewrite_operand(value, replacements),
        SsaTerminator::Goto(_) | SsaTerminator::Return(None) | SsaTerminator::Unreachable => {}
    }
}

fn rewrite_rvalue(rvalue: &mut SsaRvalue, replacements: &BTreeMap<u32, SsaOperand>) {
    match rvalue {
        SsaRvalue::Use(operand) => rewrite_operand(operand, replacements),
        SsaRvalue::Unary { arg, .. } | SsaRvalue::Cast { arg, .. } => {
            rewrite_operand(arg, replacements);
        }
        SsaRvalue::Binary { lhs, rhs, .. } => {
            rewrite_operand(lhs, replacements);
            rewrite_operand(rhs, replacements);
        }
        SsaRvalue::AddressOf(place) | SsaRvalue::Load(place) => rewrite_place(place, replacements),
    }
}

fn rewrite_operand(operand: &mut SsaOperand, replacements: &BTreeMap<u32, SsaOperand>) {
    match operand {
        SsaOperand::Value(value) => {
            if let Some(replacement) = replacement_operand(*value, replacements) {
                *operand = replacement;
            }
        }
        SsaOperand::CopyPlace(place) | SsaOperand::MovePlace(place) => {
            rewrite_place(place, replacements);
        }
        SsaOperand::Const(_) => {}
    }
}

fn rewrite_place(place: &mut SsaPlace, replacements: &BTreeMap<u32, SsaOperand>) {
    match place {
        SsaPlace::Deref(address) => rewrite_operand(address, replacements),
        SsaPlace::Index { base, index, .. } => {
            rewrite_place(base, replacements);
            rewrite_operand(index, replacements);
        }
        SsaPlace::Local(_) | SsaPlace::Global(_) => {}
    }
}

fn replacement_value(value: SsaValueId, replacements: &BTreeMap<u32, SsaOperand>) -> SsaValueId {
    match replacement_operand(value, replacements) {
        Some(SsaOperand::Value(value)) => value,
        Some(SsaOperand::Const(_))
        | Some(SsaOperand::CopyPlace(_))
        | Some(SsaOperand::MovePlace(_))
        | None => value,
    }
}

fn replacement_operand(
    value: SsaValueId,
    replacements: &BTreeMap<u32, SsaOperand>,
) -> Option<SsaOperand> {
    let mut current = value;
    let mut seen = Vec::new();
    loop {
        if seen.contains(&current.raw()) {
            return Some(SsaOperand::Value(current));
        }
        seen.push(current.raw());
        match replacements.get(&current.raw()).cloned() {
            Some(SsaOperand::Value(next)) => current = next,
            Some(other) => return Some(other),
            None => {
                return if current == value {
                    None
                } else {
                    Some(SsaOperand::Value(current))
                };
            }
        }
    }
}

fn fold_rvalue(rvalue: &SsaRvalue) -> Option<ConstValue> {
    match rvalue {
        SsaRvalue::Use(operand) => operand_const(operand),
        SsaRvalue::Unary { op, arg, ty } => fold_unary(*op, operand_const(arg)?, *ty),
        SsaRvalue::Binary { op, lhs, rhs, ty } => {
            fold_binary(*op, operand_const(lhs)?, operand_const(rhs)?, *ty)
        }
        SsaRvalue::Cast { arg, to, .. } => Some(operand_const(arg)?.cast_to(*to)),
        SsaRvalue::AddressOf(_) | SsaRvalue::Load(_) => None,
    }
}

fn fold_unary(op: MirUnaryOp, value: ConstValue, ty: ScalarType) -> Option<ConstValue> {
    match (op, ty) {
        (MirUnaryOp::Pos, _) => Some(value),
        (MirUnaryOp::Neg, ScalarType::I32) => Some(ConstValue::I32(value.to_i32().wrapping_neg())),
        (MirUnaryOp::Neg, ScalarType::F32) => Some(ConstValue::F32((-value.to_f32()).to_bits())),
        (MirUnaryOp::Not, _) => Some(ConstValue::I32(i32::from(!value.is_true()))),
    }
}

fn fold_binary(
    op: MirBinaryOp,
    lhs: ConstValue,
    rhs: ConstValue,
    ty: ScalarType,
) -> Option<ConstValue> {
    let use_float = ty == ScalarType::F32;
    match op {
        MirBinaryOp::Or => Some(ConstValue::I32(i32::from(lhs.is_true() || rhs.is_true()))),
        MirBinaryOp::And => Some(ConstValue::I32(i32::from(lhs.is_true() && rhs.is_true()))),
        MirBinaryOp::Eq if use_float => {
            Some(ConstValue::I32(i32::from(lhs.to_f32() == rhs.to_f32())))
        }
        MirBinaryOp::Ne if use_float => {
            Some(ConstValue::I32(i32::from(lhs.to_f32() != rhs.to_f32())))
        }
        MirBinaryOp::Lt if use_float => {
            Some(ConstValue::I32(i32::from(lhs.to_f32() < rhs.to_f32())))
        }
        MirBinaryOp::Le if use_float => {
            Some(ConstValue::I32(i32::from(lhs.to_f32() <= rhs.to_f32())))
        }
        MirBinaryOp::Gt if use_float => {
            Some(ConstValue::I32(i32::from(lhs.to_f32() > rhs.to_f32())))
        }
        MirBinaryOp::Ge if use_float => {
            Some(ConstValue::I32(i32::from(lhs.to_f32() >= rhs.to_f32())))
        }
        MirBinaryOp::Add if use_float => {
            Some(ConstValue::F32((lhs.to_f32() + rhs.to_f32()).to_bits()))
        }
        MirBinaryOp::Sub if use_float => {
            Some(ConstValue::F32((lhs.to_f32() - rhs.to_f32()).to_bits()))
        }
        MirBinaryOp::Mul if use_float => {
            Some(ConstValue::F32((lhs.to_f32() * rhs.to_f32()).to_bits()))
        }
        MirBinaryOp::Div if use_float => {
            Some(ConstValue::F32((lhs.to_f32() / rhs.to_f32()).to_bits()))
        }
        MirBinaryOp::Eq => Some(ConstValue::I32(i32::from(lhs.to_i32() == rhs.to_i32()))),
        MirBinaryOp::Ne => Some(ConstValue::I32(i32::from(lhs.to_i32() != rhs.to_i32()))),
        MirBinaryOp::Lt => Some(ConstValue::I32(i32::from(lhs.to_i32() < rhs.to_i32()))),
        MirBinaryOp::Le => Some(ConstValue::I32(i32::from(lhs.to_i32() <= rhs.to_i32()))),
        MirBinaryOp::Gt => Some(ConstValue::I32(i32::from(lhs.to_i32() > rhs.to_i32()))),
        MirBinaryOp::Ge => Some(ConstValue::I32(i32::from(lhs.to_i32() >= rhs.to_i32()))),
        MirBinaryOp::Add => Some(ConstValue::I32(lhs.to_i32().wrapping_add(rhs.to_i32()))),
        MirBinaryOp::Sub => Some(ConstValue::I32(lhs.to_i32().wrapping_sub(rhs.to_i32()))),
        MirBinaryOp::Mul => Some(ConstValue::I32(lhs.to_i32().wrapping_mul(rhs.to_i32()))),
        MirBinaryOp::Div => lhs.to_i32().checked_div(rhs.to_i32()).map(ConstValue::I32),
        MirBinaryOp::Rem => lhs.to_i32().checked_rem(rhs.to_i32()).map(ConstValue::I32),
        MirBinaryOp::BitAnd => Some(ConstValue::I32(lhs.to_i32() & rhs.to_i32())),
        MirBinaryOp::BitOr => Some(ConstValue::I32(lhs.to_i32() | rhs.to_i32())),
        MirBinaryOp::BitXor => Some(ConstValue::I32(lhs.to_i32() ^ rhs.to_i32())),
        MirBinaryOp::Shl => fold_shift(lhs.to_i32(), rhs.to_i32(), i32::wrapping_shl),
        MirBinaryOp::Shr => fold_shift(lhs.to_i32(), rhs.to_i32(), |value, shift| value >> shift),
    }
}

fn fold_shift(value: i32, shift: i32, op: impl FnOnce(i32, u32) -> i32) -> Option<ConstValue> {
    if !(0..32).contains(&shift) {
        return None;
    }
    Some(ConstValue::I32(op(value, shift as u32)))
}

fn local_rvalue_key(rvalue: &SsaRvalue) -> Option<String> {
    match rvalue {
        SsaRvalue::Unary { op, arg, ty } => {
            Some(format!("unary:{op:?}:{ty:?}:{}", operand_key(arg)))
        }
        SsaRvalue::Binary { op, lhs, rhs, ty } => {
            let mut lhs = operand_key(lhs);
            let mut rhs = operand_key(rhs);
            if is_commutative(*op) && rhs < lhs {
                std::mem::swap(&mut lhs, &mut rhs);
            }
            Some(format!("binary:{op:?}:{ty:?}:{lhs}:{rhs}"))
        }
        SsaRvalue::Cast { arg, from, to } => {
            Some(format!("cast:{from:?}:{to:?}:{}", operand_key(arg)))
        }
        SsaRvalue::Use(_) | SsaRvalue::AddressOf(_) | SsaRvalue::Load(_) => None,
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum SsaExprKey {
    Unary {
        op: u8,
        ty: u8,
        arg: SsaOperandKey,
    },
    Binary {
        op: u8,
        ty: u8,
        lhs: SsaOperandKey,
        rhs: SsaOperandKey,
    },
    Cast {
        from: u8,
        to: u8,
        arg: SsaOperandKey,
    },
    AddressOf(SsaPlaceKey),
    Load {
        place: SsaPlaceKey,
        stamp: MemoryStamp,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum SsaOperandKey {
    Const(ConstKey),
    Value(u32),
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum SsaPlaceKey {
    Local(u32),
    Global(u32),
    Deref(Box<SsaOperandKey>),
    Index {
        base: Box<SsaPlaceKey>,
        index: Box<SsaOperandKey>,
        stride: usize,
        element: u8,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum ConstKey {
    I32(i32),
    F32(u32),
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
    Local(u32),
    Unknown,
}

impl SsaMemoryState {
    fn read_stamp(&self, place: &SsaPlace) -> MemoryStamp {
        match memory_class(place) {
            MemoryClass::Global(symbol) => MemoryStamp {
                unknown: self.unknown,
                class: 1,
                id: symbol,
                version: self.globals.get(&symbol).copied().unwrap_or(0),
            },
            MemoryClass::Local(local) => MemoryStamp {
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

    fn bump_place_write(&mut self, place: &SsaPlace) {
        match memory_class(place) {
            MemoryClass::Global(symbol) => {
                *self.globals.entry(symbol).or_default() += 1;
            }
            MemoryClass::Local(local) => {
                *self.locals.entry(local).or_default() += 1;
            }
            MemoryClass::Unknown => self.bump_unknown(),
        }
    }

    fn bump_unknown(&mut self) {
        self.unknown = self.unknown.wrapping_add(1);
    }

    fn bump_terminator_effect(&mut self, terminator: &SsaTerminator) {
        if let SsaTerminator::Call { destination, .. } = terminator {
            self.bump_unknown();
            if let Some(SsaCallDestination::Place(place)) = destination {
                self.bump_place_write(place);
            }
        }
    }
}

fn memory_class(place: &SsaPlace) -> MemoryClass {
    match place {
        SsaPlace::Global(symbol) => MemoryClass::Global(symbol.raw()),
        SsaPlace::Local(local) => MemoryClass::Local(local.raw()),
        SsaPlace::Index { base, .. } => memory_class(base),
        SsaPlace::Deref(_) => MemoryClass::Unknown,
    }
}

fn global_rvalue_key(
    rvalue: &SsaRvalue,
    memory: &SsaMemoryState,
    memory_readonly: bool,
) -> Option<SsaExprKey> {
    match rvalue {
        SsaRvalue::Unary { op, arg, ty } => Some(SsaExprKey::Unary {
            op: unary_key(*op),
            ty: scalar_key(*ty),
            arg: global_operand_key(arg)?,
        }),
        SsaRvalue::Binary { op, lhs, rhs, ty } => {
            let mut lhs = global_operand_key(lhs)?;
            let mut rhs = global_operand_key(rhs)?;
            if is_commutative(*op) && rhs < lhs {
                std::mem::swap(&mut lhs, &mut rhs);
            }
            Some(SsaExprKey::Binary {
                op: binary_key(*op),
                ty: scalar_key(*ty),
                lhs,
                rhs,
            })
        }
        SsaRvalue::Cast { arg, from, to } => Some(SsaExprKey::Cast {
            from: scalar_key(*from),
            to: scalar_key(*to),
            arg: global_operand_key(arg)?,
        }),
        SsaRvalue::AddressOf(place) => Some(SsaExprKey::AddressOf(global_place_key(place)?)),
        SsaRvalue::Load(place) if memory_readonly => Some(SsaExprKey::Load {
            place: global_place_key(place)?,
            stamp: memory.read_stamp(place),
        }),
        SsaRvalue::Load(_) => None,
        SsaRvalue::Use(_) => None,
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

fn operand_key(operand: &SsaOperand) -> String {
    format!("{operand:?}")
}

fn global_operand_key(operand: &SsaOperand) -> Option<SsaOperandKey> {
    match operand {
        SsaOperand::Const(value) => Some(SsaOperandKey::Const(const_key(*value))),
        SsaOperand::Value(value) => Some(SsaOperandKey::Value(value.raw())),
        SsaOperand::CopyPlace(_) | SsaOperand::MovePlace(_) => None,
    }
}

fn global_place_key(place: &SsaPlace) -> Option<SsaPlaceKey> {
    match place {
        SsaPlace::Local(local) => Some(SsaPlaceKey::Local(local.raw())),
        SsaPlace::Global(symbol) => Some(SsaPlaceKey::Global(symbol.raw())),
        SsaPlace::Deref(address) => {
            Some(SsaPlaceKey::Deref(Box::new(global_operand_key(address)?)))
        }
        SsaPlace::Index {
            base,
            index,
            stride,
            element,
        } => Some(SsaPlaceKey::Index {
            base: Box::new(global_place_key(base)?),
            index: Box::new(global_operand_key(index)?),
            stride: *stride,
            element: scalar_key(*element),
        }),
    }
}

fn const_key(value: ConstValue) -> ConstKey {
    match value {
        ConstValue::I32(value) => ConstKey::I32(value),
        ConstValue::F32(bits) => ConstKey::F32(bits),
    }
}

fn scalar_key(ty: ScalarType) -> u8 {
    match ty {
        ScalarType::I32 => 0,
        ScalarType::F32 => 1,
    }
}

fn unary_key(op: MirUnaryOp) -> u8 {
    match op {
        MirUnaryOp::Pos => 0,
        MirUnaryOp::Neg => 1,
        MirUnaryOp::Not => 2,
    }
}

fn binary_key(op: MirBinaryOp) -> u8 {
    match op {
        MirBinaryOp::Or => 0,
        MirBinaryOp::And => 1,
        MirBinaryOp::Eq => 2,
        MirBinaryOp::Ne => 3,
        MirBinaryOp::Lt => 4,
        MirBinaryOp::Le => 5,
        MirBinaryOp::Gt => 6,
        MirBinaryOp::Ge => 7,
        MirBinaryOp::Add => 8,
        MirBinaryOp::Sub => 9,
        MirBinaryOp::Mul => 10,
        MirBinaryOp::Div => 11,
        MirBinaryOp::Rem => 12,
        MirBinaryOp::BitAnd => 13,
        MirBinaryOp::BitOr => 14,
        MirBinaryOp::BitXor => 15,
        MirBinaryOp::Shl => 16,
        MirBinaryOp::Shr => 17,
    }
}

fn operand_const(operand: &SsaOperand) -> Option<ConstValue> {
    match operand {
        SsaOperand::Const(value) => Some(*value),
        SsaOperand::Value(_) | SsaOperand::CopyPlace(_) | SsaOperand::MovePlace(_) => None,
    }
}
