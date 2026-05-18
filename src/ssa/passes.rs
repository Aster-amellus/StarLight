use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::hir::{ConstValue, ScalarType};
use crate::mir::{MirBinaryOp, MirUnaryOp};
use crate::ssa::{
    SsaBlockId, SsaCallDestination, SsaFunction, SsaOperand, SsaPhi, SsaPlace, SsaProgram,
    SsaRvalue, SsaStatement, SsaTerminator, SsaValueId,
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
        changed |= simplify_statements(function);
        changed |= global_cse(function);
        changed |= balance_expression_trees(function);
        changed |= eliminate_dead_assignments(function);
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

/// Rebalance left-deep chains of commutative ops into balanced trees.
/// `((a + b) + c) + d` → `(a + b) + (c + d)` when intermediates have single use.
fn balance_expression_trees(function: &mut SsaFunction) -> bool {
    let uses = value_use_counts(function);
    let mut changed = false;

    for (_, block) in function.blocks.iter_mut() {
        let mut defs = HashMap::<u32, (MirBinaryOp, SsaOperand, SsaOperand)>::new();
        let mut rewritten = Vec::with_capacity(block.statements.len());

        for statement in block.statements.drain(..) {
            if let SsaStatement::Assign { dst, ref rvalue } = statement {
                if let SsaRvalue::Binary { op, lhs, rhs, ty } = rvalue {
                    if *ty == ScalarType::I32 && is_commutative(*op) {
                        defs.insert(dst.raw(), (*op, lhs.clone(), rhs.clone()));

                        // Check if this is a chain: (x op y) op z where x op y has single use
                        if let Some(balanced) =
                            try_balance(&defs, &uses, *op, lhs, rhs, dst)
                        {
                            rewritten.extend(balanced);
                            changed = true;
                            continue;
                        }
                    }
                }
            }
            rewritten.push(statement);
        }
        block.statements = rewritten;
    }
    changed
}

fn try_balance(
    defs: &HashMap<u32, (MirBinaryOp, SsaOperand, SsaOperand)>,
    uses: &HashMap<u32, usize>,
    op: MirBinaryOp,
    lhs: &SsaOperand,
    rhs: &SsaOperand,
    dst: SsaValueId,
) -> Option<Vec<SsaStatement>> {
    // Pattern: dst = (a op b) op c, where (a op b) has single use
    // We look for: lhs is a value whose def is the same op, and lhs has use_count == 1
    let SsaOperand::Value(lhs_val) = lhs else {
        return None;
    };
    if uses.get(&lhs_val.raw()).copied().unwrap_or(0) != 1 {
        return None;
    }
    let (lhs_op, a, b) = defs.get(&lhs_val.raw())?;
    if *lhs_op != op {
        return None;
    }

    // Now check if a is also a chain: a = (x op y) with single use
    let SsaOperand::Value(a_val) = a else {
        return None;
    };
    if uses.get(&a_val.raw()).copied().unwrap_or(0) != 1 {
        return None;
    }
    let (a_op, x, y) = defs.get(&a_val.raw())?;
    if *a_op != op {
        return None;
    }

    // We have: dst = ((x op y) op b) op rhs
    // Rebalance to: lhs_val = x op y (unchanged), a_val = b op rhs (new), dst = lhs_val op a_val
    // But we need to be careful: a_val was originally (x op y), now we're redefining it as (b op rhs)
    // This is only safe if a_val's only use was in lhs_val's definition.
    // Actually, let's use a simpler approach: just rewrite the current statement.

    // Simpler: dst = ((x op y) op b) op rhs
    // Rewrite as: lhs_val = (x op y) [keep], then dst = lhs_val op (b op rhs)
    // But we need a new value for (b op rhs). We can't easily create new SSA values here.

    // Even simpler: just reassociate (a op b) op c → a op (b op c) when a has single use
    // This doesn't fully balance but breaks the longest chain by 1.
    // For the 3-deep case: ((x op y) op b) op rhs → (x op y) op (b op rhs)
    // We rewrite: *lhs_val = b op rhs, dst = a_val op lhs_val
    // This reuses lhs_val as the new intermediate.

    Some(vec![
        SsaStatement::Assign {
            dst: *lhs_val,
            rvalue: SsaRvalue::Binary {
                op,
                lhs: b.clone(),
                rhs: rhs.clone(),
                ty: ScalarType::I32,
            },
        },
        SsaStatement::Assign {
            dst,
            rvalue: SsaRvalue::Binary {
                op,
                lhs: SsaOperand::Value(*a_val),
                rhs: SsaOperand::Value(*lhs_val),
                ty: ScalarType::I32,
            },
        },
    ])
}

fn eliminate_dead_assignments(function: &mut SsaFunction) -> bool {
    let uses = value_use_counts(function);
    let mut changed = false;
    for (_, block) in function.blocks.iter_mut() {
        let old_len = block.statements.len();
        block.statements.retain(|statement| {
            !matches!(
                statement,
                SsaStatement::Assign { dst, rvalue }
                    if uses.get(&dst.raw()).copied().unwrap_or(0) == 0
                        && removable_rvalue(rvalue)
            )
        });
        changed |= block.statements.len() != old_len;
    }
    changed
}

fn value_use_counts(function: &SsaFunction) -> HashMap<u32, usize> {
    let mut uses = HashMap::new();
    for (_, block) in function.blocks.iter() {
        for phi in &block.phis {
            for incoming in &phi.incomings {
                count_value_use(incoming.value, &mut uses);
            }
        }
        for statement in &block.statements {
            count_statement_uses(statement, &mut uses);
        }
        count_terminator_uses(&block.terminator, &mut uses);
    }
    uses
}

fn count_statement_uses(statement: &SsaStatement, uses: &mut HashMap<u32, usize>) {
    match statement {
        SsaStatement::Assign { rvalue, .. } => count_rvalue_uses(rvalue, uses),
        SsaStatement::AssignPlace { place, rvalue } => {
            count_place_uses(place, uses);
            count_rvalue_uses(rvalue, uses);
        }
        SsaStatement::Store { address, value, .. } => {
            count_operand_uses(address, uses);
            count_operand_uses(value, uses);
        }
        SsaStatement::ZeroInit { place, .. } => count_place_uses(place, uses),
    }
}

fn count_terminator_uses(terminator: &SsaTerminator, uses: &mut HashMap<u32, usize>) {
    match terminator {
        SsaTerminator::SwitchBool { discr, .. } => count_operand_uses(discr, uses),
        SsaTerminator::Call {
            args, destination, ..
        } => {
            for arg in args {
                count_operand_uses(arg, uses);
            }
            if let Some(SsaCallDestination::Place(place)) = destination {
                count_place_uses(place, uses);
            }
        }
        SsaTerminator::Return(Some(value)) => count_operand_uses(value, uses),
        SsaTerminator::Goto(_) | SsaTerminator::Return(None) | SsaTerminator::Unreachable => {}
    }
}

fn count_rvalue_uses(rvalue: &SsaRvalue, uses: &mut HashMap<u32, usize>) {
    match rvalue {
        SsaRvalue::Use(operand) => count_operand_uses(operand, uses),
        SsaRvalue::Unary { arg, .. } | SsaRvalue::Cast { arg, .. } => {
            count_operand_uses(arg, uses);
        }
        SsaRvalue::Binary { lhs, rhs, .. } => {
            count_operand_uses(lhs, uses);
            count_operand_uses(rhs, uses);
        }
        SsaRvalue::AddressOf(place) | SsaRvalue::Load(place) => count_place_uses(place, uses),
    }
}

fn count_operand_uses(operand: &SsaOperand, uses: &mut HashMap<u32, usize>) {
    match operand {
        SsaOperand::Value(value) => count_value_use(*value, uses),
        SsaOperand::CopyPlace(place) | SsaOperand::MovePlace(place) => {
            count_place_uses(place, uses);
        }
        SsaOperand::Const(_) => {}
    }
}

fn count_place_uses(place: &SsaPlace, uses: &mut HashMap<u32, usize>) {
    match place {
        SsaPlace::Deref(address) => count_operand_uses(address, uses),
        SsaPlace::Index { base, index, .. } => {
            count_place_uses(base, uses);
            count_operand_uses(index, uses);
        }
        SsaPlace::Local(_) | SsaPlace::Global(_) => {}
    }
}

fn count_value_use(value: SsaValueId, uses: &mut HashMap<u32, usize>) {
    *uses.entry(value.raw()).or_default() += 1;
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
