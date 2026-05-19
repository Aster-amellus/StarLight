use crate::error::CompileError;
use crate::hir::{ConstValue, ScalarType, SymbolId, SymbolKind};
use crate::mir::passes::MirPass;
use std::collections::{HashMap, HashSet};

use crate::mir::{
    BasicBlock, BasicBlockId, LocalId, LocalKind, MirBinaryOp, MirFunction, MirProgram, MirType,
    Operand, Place, Rvalue, Statement, Terminator,
};

pub struct RemEqZeroToBitAnd;

impl MirPass for RemEqZeroToBitAnd {
    fn name(&self) -> &'static str {
        "rem-eq-zero-to-bitand"
    }

    fn run(&mut self, program: &mut MirProgram) -> Result<(), CompileError> {
        let facts = analyze_program_nonnegative(program)?;
        for function in &mut program.functions {
            optimize_function(function, facts.function(function.symbol));
        }
        Ok(())
    }
}

fn optimize_function(function: &mut MirFunction, facts: Option<&FunctionNonNegativeFacts>) {
    let block_ids = function.blocks.ids().collect::<Vec<_>>();
    let use_counts = local_use_counts(function);

    for block_id in block_ids {
        let in_state = facts
            .and_then(|facts| facts.in_state(function, block_id))
            .map(<[bool]>::to_vec);
        let Some(block) = function.blocks.get_mut(block_id) else {
            continue;
        };

        rewrite_zero_divisibility_guard(block, &use_counts);
        if let Some(state) = in_state {
            rewrite_nonnegative_pow2_arithmetic(block, state);
        }
    }
}

fn rewrite_zero_divisibility_guard(block: &mut BasicBlock, use_counts: &HashMap<u32, usize>) {
    let rewrite_idx = {
        let Terminator::SwitchBool { discr, .. } = &block.terminator else {
            return;
        };

        let Some(discr_local) = operand_local(discr) else {
            return;
        };

        let Some((discr_def_idx, discr_def)) = find_defining_stmt(block, discr_local) else {
            return;
        };

        // case 1:
        //   _rem = x % 8
        //   _cond = _rem == 0
        //   switchBool(_cond)
        if let Some(rem_local) = match_eq_ne_zero(discr_def, discr_local) {
            if use_counts.get(&rem_local.raw()).copied().unwrap_or(0) != 1 {
                return;
            }
            find_rem_by_pow2_before(block, rem_local, discr_def_idx).map(|(idx, _)| idx)

        // case 2:
        //   _cond = x % 8
        //   switchBool(_cond)
        //
        // 只有你的 MIR 允许整数作为 SwitchBool 判别值时，这个分支才有意义。
        } else if match_rem_switch(discr_def, discr_local).is_some() {
            if use_counts.get(&discr_local.raw()).copied().unwrap_or(0) != 1 {
                return;
            }
            Some(discr_def_idx)
        } else {
            None
        }
    };

    if let Some(idx) = rewrite_idx {
        rewrite_rem_to_bitand(block, idx);
    }
}

fn rewrite_nonnegative_pow2_arithmetic(block: &mut BasicBlock, mut state: Vec<bool>) {
    for statement in &mut block.statements {
        rewrite_nonnegative_pow2_statement(statement, &state);
        transfer_statement_nonnegative(statement, &mut state);
    }
}

fn rewrite_nonnegative_pow2_statement(statement: &mut Statement, state: &[bool]) {
    let Statement::Assign {
        rvalue:
            Rvalue::Binary {
                op,
                lhs,
                rhs,
                ty: ScalarType::I32,
            },
        ..
    } = statement
    else {
        return;
    };
    if !operand_is_nonnegative(lhs, state) {
        return;
    }
    let Operand::Const(ConstValue::I32(divisor)) = rhs else {
        return;
    };
    if !is_positive_pow2(*divisor) {
        return;
    }
    match op {
        MirBinaryOp::Rem => {
            *op = MirBinaryOp::BitAnd;
            *rhs = Operand::Const(ConstValue::I32(*divisor - 1));
        }
        MirBinaryOp::Div => {
            *op = MirBinaryOp::Shr;
            *rhs = Operand::Const(ConstValue::I32(divisor.trailing_zeros() as i32));
        }
        _ => {}
    }
}

#[derive(Debug, Clone)]
struct ProgramNonNegativeFacts {
    functions: HashMap<SymbolId, FunctionNonNegativeFacts>,
}

impl ProgramNonNegativeFacts {
    fn function(&self, symbol: SymbolId) -> Option<&FunctionNonNegativeFacts> {
        self.functions.get(&symbol)
    }
}

#[derive(Debug, Clone)]
struct FunctionNonNegativeFacts {
    in_states: Vec<Option<Vec<bool>>>,
}

impl FunctionNonNegativeFacts {
    fn in_state<'a>(&'a self, function: &MirFunction, block: BasicBlockId) -> Option<&'a [bool]> {
        let index = block_index(function, block)?;
        self.in_states
            .get(index)
            .and_then(Option::as_ref)
            .map(Vec::as_slice)
    }
}

#[derive(Debug, Clone)]
struct FunctionAnalysis {
    in_states: Vec<Option<Vec<bool>>>,
    return_nonnegative: bool,
    call_args: Vec<CallArgFacts>,
}

#[derive(Debug, Clone)]
struct CallArgFacts {
    callee: SymbolId,
    args_nonnegative: Vec<bool>,
}

fn analyze_program_nonnegative(
    program: &MirProgram,
) -> Result<ProgramNonNegativeFacts, CompileError> {
    let user_functions = program
        .functions
        .iter()
        .map(|function| function.symbol)
        .collect::<HashSet<_>>();
    let runtime_nonnegative_returns = runtime_nonnegative_returns(program);
    let mut param_facts = initial_param_facts(program, &user_functions);
    let mut return_facts = HashMap::<SymbolId, bool>::new();

    let iteration_limit = program.functions.len().saturating_mul(4).max(8);
    for _ in 0..iteration_limit {
        let analyses = analyze_all_functions(
            program,
            &param_facts,
            &return_facts,
            &runtime_nonnegative_returns,
        )?;
        let next_returns = analyses
            .iter()
            .map(|(symbol, analysis)| (*symbol, analysis.return_nonnegative))
            .collect::<HashMap<_, _>>();
        let next_params = refine_param_facts(program, &user_functions, &analyses);
        let changed = next_params != param_facts || next_returns != return_facts;
        param_facts = next_params;
        return_facts = next_returns;
        if !changed {
            break;
        }
    }

    let analyses = analyze_all_functions(
        program,
        &param_facts,
        &return_facts,
        &runtime_nonnegative_returns,
    )?;
    let functions = analyses
        .into_iter()
        .map(|(symbol, analysis)| {
            (
                symbol,
                FunctionNonNegativeFacts {
                    in_states: analysis.in_states,
                },
            )
        })
        .collect();
    Ok(ProgramNonNegativeFacts { functions })
}

fn runtime_nonnegative_returns(program: &MirProgram) -> HashSet<SymbolId> {
    program
        .symbols
        .iter()
        .filter_map(|(symbol, decl)| {
            (decl.kind == SymbolKind::RuntimeFunction
                && matches!(decl.name.as_str(), "getarray" | "getfarray"))
            .then_some(symbol)
        })
        .collect()
}

fn initial_param_facts(
    program: &MirProgram,
    user_functions: &HashSet<SymbolId>,
) -> HashMap<SymbolId, Vec<bool>> {
    program
        .functions
        .iter()
        .map(|function| {
            let has_callsite = program.functions.iter().any(|caller| {
                caller.blocks.iter().any(|(_, block)| {
                    matches!(&block.terminator, Terminator::Call { callee, .. } if *callee == function.symbol)
                })
            });
            let params = param_locals(function)
                .into_iter()
                .map(|local| {
                    user_functions.contains(&function.symbol)
                        && has_callsite
                        && local_is_i32(function, local)
                })
                .collect::<Vec<_>>();
            (function.symbol, params)
        })
        .collect()
}

fn analyze_all_functions(
    program: &MirProgram,
    param_facts: &HashMap<SymbolId, Vec<bool>>,
    return_facts: &HashMap<SymbolId, bool>,
    runtime_nonnegative_returns: &HashSet<SymbolId>,
) -> Result<HashMap<SymbolId, FunctionAnalysis>, CompileError> {
    let mut out = HashMap::new();
    for function in &program.functions {
        let params = param_facts
            .get(&function.symbol)
            .map_or(&[][..], Vec::as_slice);
        let analysis = analyze_function_nonnegative(
            function,
            params,
            return_facts,
            runtime_nonnegative_returns,
        )?;
        out.insert(function.symbol, analysis);
    }
    Ok(out)
}

fn refine_param_facts(
    program: &MirProgram,
    user_functions: &HashSet<SymbolId>,
    analyses: &HashMap<SymbolId, FunctionAnalysis>,
) -> HashMap<SymbolId, Vec<bool>> {
    let mut facts = HashMap::new();
    for function in &program.functions {
        let params = param_locals(function);
        let mut next = params
            .iter()
            .map(|local| local_is_i32(function, *local))
            .collect::<Vec<_>>();
        let mut seen = vec![false; params.len()];

        for analysis in analyses.values() {
            for call in &analysis.call_args {
                if call.callee != function.symbol {
                    continue;
                }
                for (index, slot) in next.iter_mut().enumerate() {
                    seen[index] = true;
                    *slot &= call.args_nonnegative.get(index).copied().unwrap_or(false);
                }
            }
        }

        for (index, slot) in next.iter_mut().enumerate() {
            *slot &= user_functions.contains(&function.symbol) && seen[index];
        }
        facts.insert(function.symbol, next);
    }
    facts
}

fn analyze_function_nonnegative(
    function: &MirFunction,
    param_facts: &[bool],
    return_facts: &HashMap<SymbolId, bool>,
    runtime_nonnegative_returns: &HashSet<SymbolId>,
) -> Result<FunctionAnalysis, CompileError> {
    let mut in_states = vec![None; function.blocks.len()];
    let entry_index = block_index(function, function.entry)
        .ok_or_else(|| CompileError::new("internal error: invalid MIR entry block"))?;
    in_states[entry_index] = Some(initial_state(function, param_facts));
    let mut worklist = vec![function.entry];

    while let Some(block_id) = worklist.pop() {
        let Some(index) = block_index(function, block_id) else {
            return Err(CompileError::new("internal error: invalid MIR block"));
        };
        let Some(mut state) = in_states[index].clone() else {
            continue;
        };
        let Some(block) = function.blocks.get(block_id) else {
            return Err(CompileError::new("internal error: missing MIR block"));
        };

        for statement in &block.statements {
            transfer_statement_nonnegative(statement, &mut state);
        }

        for (successor, successor_state) in terminator_successor_states(
            &block.terminator,
            state,
            return_facts,
            runtime_nonnegative_returns,
        ) {
            let Some(successor_index) = block_index(function, successor) else {
                return Err(CompileError::new("internal error: invalid MIR successor"));
            };
            if merge_nonnegative_state(&mut in_states[successor_index], &successor_state) {
                worklist.push(successor);
            }
        }
    }

    let (return_nonnegative, call_args) = collect_exit_facts(
        function,
        &in_states,
        return_facts,
        runtime_nonnegative_returns,
    )?;
    Ok(FunctionAnalysis {
        in_states,
        return_nonnegative,
        call_args,
    })
}

fn initial_state(function: &MirFunction, param_facts: &[bool]) -> Vec<bool> {
    let mut state = vec![false; function.locals.len()];
    for (index, local) in param_locals(function).into_iter().enumerate() {
        state[local.raw() as usize] =
            param_facts.get(index).copied().unwrap_or(false) && local_is_i32(function, local);
    }
    state
}

fn param_locals(function: &MirFunction) -> Vec<LocalId> {
    function
        .locals
        .iter()
        .filter_map(|(local_id, local)| (local.kind == LocalKind::Param).then_some(local_id))
        .collect()
}

fn local_is_i32(function: &MirFunction, local: LocalId) -> bool {
    function
        .locals
        .get(local)
        .is_some_and(|decl| decl.ty == MirType::I32)
}

fn transfer_statement_nonnegative(statement: &Statement, state: &mut [bool]) {
    match statement {
        Statement::Assign { place, rvalue } => {
            let value = rvalue_is_nonnegative(rvalue, state);
            update_place_nonnegative(place, value, state);
        }
        Statement::Store { .. } => {}
        Statement::ZeroInit { place, .. } => update_place_nonnegative(place, true, state),
    }
}

fn terminator_successor_states(
    terminator: &Terminator,
    mut state: Vec<bool>,
    return_facts: &HashMap<SymbolId, bool>,
    runtime_nonnegative_returns: &HashSet<SymbolId>,
) -> Vec<(BasicBlockId, Vec<bool>)> {
    match terminator {
        Terminator::Goto(target) => vec![(*target, state)],
        Terminator::SwitchBool {
            false_target,
            true_target,
            ..
        } => vec![(*false_target, state.clone()), (*true_target, state)],
        Terminator::Call {
            callee,
            destination,
            target,
            ..
        } => {
            if let Some(destination) = destination {
                let value =
                    callee_return_nonnegative(*callee, return_facts, runtime_nonnegative_returns);
                update_place_nonnegative(destination, value, &mut state);
            }
            vec![(*target, state)]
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
        if next != *current {
            *current = next;
            changed = true;
        }
    }
    changed
}

fn collect_exit_facts(
    function: &MirFunction,
    in_states: &[Option<Vec<bool>>],
    return_facts: &HashMap<SymbolId, bool>,
    runtime_nonnegative_returns: &HashSet<SymbolId>,
) -> Result<(bool, Vec<CallArgFacts>), CompileError> {
    let mut saw_return = false;
    let mut all_returns_nonnegative = true;
    let mut call_args = Vec::new();

    for (block_id, block) in function.blocks.iter() {
        let Some(index) = block_index(function, block_id) else {
            return Err(CompileError::new("internal error: invalid MIR block"));
        };
        let Some(mut state) = in_states[index].clone() else {
            continue;
        };

        for statement in &block.statements {
            transfer_statement_nonnegative(statement, &mut state);
        }

        match &block.terminator {
            Terminator::Call {
                callee,
                args,
                destination,
                ..
            } => {
                call_args.push(CallArgFacts {
                    callee: *callee,
                    args_nonnegative: args
                        .iter()
                        .map(|arg| operand_is_nonnegative(arg, &state))
                        .collect(),
                });
                if let Some(destination) = destination {
                    let value = callee_return_nonnegative(
                        *callee,
                        return_facts,
                        runtime_nonnegative_returns,
                    );
                    update_place_nonnegative(destination, value, &mut state);
                }
            }
            Terminator::Return(value) => {
                saw_return = true;
                all_returns_nonnegative &= value
                    .as_ref()
                    .is_some_and(|value| operand_is_nonnegative(value, &state));
            }
            Terminator::Goto(_) | Terminator::SwitchBool { .. } | Terminator::Unreachable => {}
        }
    }

    Ok((saw_return && all_returns_nonnegative, call_args))
}

fn callee_return_nonnegative(
    callee: SymbolId,
    return_facts: &HashMap<SymbolId, bool>,
    runtime_nonnegative_returns: &HashSet<SymbolId>,
) -> bool {
    return_facts
        .get(&callee)
        .copied()
        .unwrap_or_else(|| runtime_nonnegative_returns.contains(&callee))
}

fn update_place_nonnegative(place: &Place, value: bool, state: &mut [bool]) {
    let Place::Local(local) = place else {
        return;
    };
    if let Some(slot) = state.get_mut(local.raw() as usize) {
        *slot = value;
    }
}

fn rvalue_is_nonnegative(rvalue: &Rvalue, state: &[bool]) -> bool {
    match rvalue {
        Rvalue::Use(operand) => operand_is_nonnegative(operand, state),
        Rvalue::Unary { op, arg, .. } => match op {
            crate::mir::MirUnaryOp::Pos => operand_is_nonnegative(arg, state),
            crate::mir::MirUnaryOp::Not => true,
            crate::mir::MirUnaryOp::Neg => false,
        },
        Rvalue::Binary { op, lhs, rhs, ty } => {
            *ty == ScalarType::I32 && binary_is_nonnegative(*op, lhs, rhs, state)
        }
        Rvalue::Cast { arg, from, to } => {
            *from == ScalarType::I32 && *to == ScalarType::I32 && operand_is_nonnegative(arg, state)
        }
        Rvalue::AddressOf(_) | Rvalue::Load(_) => false,
    }
}

fn binary_is_nonnegative(op: MirBinaryOp, lhs: &Operand, rhs: &Operand, state: &[bool]) -> bool {
    match op {
        MirBinaryOp::Or
        | MirBinaryOp::And
        | MirBinaryOp::Eq
        | MirBinaryOp::Ne
        | MirBinaryOp::Lt
        | MirBinaryOp::Le
        | MirBinaryOp::Gt
        | MirBinaryOp::Ge => true,
        MirBinaryOp::Add | MirBinaryOp::Mul => {
            operand_is_nonnegative(lhs, state) && operand_is_nonnegative(rhs, state)
        }
        MirBinaryOp::Div | MirBinaryOp::Rem => {
            operand_is_nonnegative(lhs, state) && const_i32(rhs).is_some_and(|value| value > 0)
        }
        MirBinaryOp::BitAnd => {
            const_i32(lhs).is_some_and(|value| value >= 0)
                || const_i32(rhs).is_some_and(|value| value >= 0)
                || (operand_is_nonnegative(lhs, state) && operand_is_nonnegative(rhs, state))
        }
        MirBinaryOp::BitOr | MirBinaryOp::BitXor => {
            operand_is_nonnegative(lhs, state) && operand_is_nonnegative(rhs, state)
        }
        MirBinaryOp::Shr => operand_is_nonnegative(lhs, state),
        MirBinaryOp::Sub | MirBinaryOp::Shl => false,
    }
}

fn operand_is_nonnegative(operand: &Operand, state: &[bool]) -> bool {
    match operand {
        Operand::Const(ConstValue::I32(value)) => *value >= 0,
        Operand::Const(_) => false,
        Operand::Copy(place) | Operand::Move(place) => match place.as_ref() {
            Place::Local(local) => state.get(local.raw() as usize).copied().unwrap_or(false),
            Place::Global(_) | Place::Deref(_) | Place::Index { .. } => false,
        },
    }
}

fn const_i32(operand: &Operand) -> Option<i32> {
    match operand {
        Operand::Const(ConstValue::I32(value)) => Some(*value),
        _ => None,
    }
}

fn local_use_counts(function: &MirFunction) -> HashMap<u32, usize> {
    let mut counts = HashMap::new();
    for (_, block) in function.blocks.iter() {
        for statement in &block.statements {
            count_statement_uses(statement, &mut counts);
        }
        count_terminator_uses(&block.terminator, &mut counts);
    }
    counts
}

fn count_statement_uses(statement: &Statement, counts: &mut HashMap<u32, usize>) {
    match statement {
        Statement::Assign { place, rvalue } => {
            count_place_address_uses(place, counts);
            count_rvalue_uses(rvalue, counts);
        }
        Statement::Store { address, value, .. } => {
            count_operand_uses(address, counts);
            count_operand_uses(value, counts);
        }
        Statement::ZeroInit { place, .. } => count_place_address_uses(place, counts),
    }
}

fn count_terminator_uses(terminator: &Terminator, counts: &mut HashMap<u32, usize>) {
    match terminator {
        Terminator::SwitchBool { discr, .. } => count_operand_uses(discr, counts),
        Terminator::Call {
            args, destination, ..
        } => {
            for arg in args {
                count_operand_uses(arg, counts);
            }
            if let Some(destination) = destination {
                count_place_address_uses(destination, counts);
            }
        }
        Terminator::Return(Some(value)) => count_operand_uses(value, counts),
        Terminator::Goto(_) | Terminator::Return(None) | Terminator::Unreachable => {}
    }
}

fn count_rvalue_uses(rvalue: &Rvalue, counts: &mut HashMap<u32, usize>) {
    match rvalue {
        Rvalue::Use(operand) => count_operand_uses(operand, counts),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => {
            count_operand_uses(arg, counts);
        }
        Rvalue::Binary { lhs, rhs, .. } => {
            count_operand_uses(lhs, counts);
            count_operand_uses(rhs, counts);
        }
        Rvalue::AddressOf(place) | Rvalue::Load(place) => count_place_uses(place, counts),
    }
}

fn count_operand_uses(operand: &Operand, counts: &mut HashMap<u32, usize>) {
    if let Operand::Copy(place) | Operand::Move(place) = operand {
        count_place_uses(place, counts);
    }
}

fn count_place_uses(place: &Place, counts: &mut HashMap<u32, usize>) {
    match place {
        Place::Local(local) | Place::Deref(local) => {
            *counts.entry(local.raw()).or_default() += 1;
        }
        Place::Index { base, index, .. } => {
            count_place_uses(base, counts);
            count_operand_uses(index, counts);
        }
        Place::Global(_) => {}
    }
}

fn count_place_address_uses(place: &Place, counts: &mut HashMap<u32, usize>) {
    match place {
        Place::Local(_) | Place::Global(_) => {}
        Place::Deref(local) => {
            *counts.entry(local.raw()).or_default() += 1;
        }
        Place::Index { base, index, .. } => {
            count_place_uses(base, counts);
            count_operand_uses(index, counts);
        }
    }
}

fn is_positive_pow2(v: i32) -> bool {
    v > 0 && (v & (v - 1)) == 0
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

fn find_defining_stmt(block: &BasicBlock, local: LocalId) -> Option<(usize, &Statement)> {
    block.statements.iter().enumerate().rev().find(|(_, stmt)| {
        matches!(
            stmt,
            Statement::Assign {
                place: Place::Local(l),
                ..
            } if *l == local
        )
    })
}

fn match_eq_ne_zero(stmt: &Statement, cmp_local: LocalId) -> Option<LocalId> {
    let Statement::Assign {
        place: Place::Local(dst),
        rvalue,
    } = stmt
    else {
        return None;
    };

    if *dst != cmp_local {
        return None;
    }

    let Rvalue::Binary {
        op: MirBinaryOp::Eq | MirBinaryOp::Ne,
        lhs,
        rhs,
        ty: ScalarType::I32,
    } = rvalue
    else {
        return None;
    };

    if is_i32_zero_const(rhs) {
        return operand_local(lhs);
    }

    if is_i32_zero_const(lhs) {
        return operand_local(rhs);
    }

    None
}

fn is_i32_zero_const(operand: &Operand) -> bool {
    matches!(operand, Operand::Const(ConstValue::I32(0)))
}

fn find_rem_by_pow2_before(
    block: &BasicBlock,
    rem_local: LocalId,
    before_idx: usize,
) -> Option<(usize, i32)> {
    let before_idx = before_idx.min(block.statements.len());

    block.statements[..before_idx]
        .iter()
        .enumerate()
        .rev()
        .find_map(|(idx, stmt)| {
            let Statement::Assign {
                place: Place::Local(dst),
                rvalue,
            } = stmt
            else {
                return None;
            };

            if *dst != rem_local {
                return None;
            }

            let Rvalue::Binary {
                op: MirBinaryOp::Rem,
                rhs: Operand::Const(ConstValue::I32(divisor)),
                ty: ScalarType::I32,
                ..
            } = rvalue
            else {
                return None;
            };

            is_positive_pow2(*divisor).then_some((idx, *divisor))
        })
}

fn match_rem_switch(stmt: &Statement, discr_local: LocalId) -> Option<i32> {
    let Statement::Assign {
        place: Place::Local(dst),
        rvalue,
    } = stmt
    else {
        return None;
    };

    if *dst != discr_local {
        return None;
    }

    let Rvalue::Binary {
        op: MirBinaryOp::Rem,
        rhs: Operand::Const(ConstValue::I32(divisor)),
        ty: ScalarType::I32,
        ..
    } = rvalue
    else {
        return None;
    };

    is_positive_pow2(*divisor).then_some(*divisor)
}

fn rewrite_rem_to_bitand(block: &mut BasicBlock, idx: usize) {
    let Statement::Assign { rvalue, .. } = &mut block.statements[idx] else {
        return;
    };

    rewrite_rem_rvalue_to_bitand(rvalue);
}

fn rewrite_rem_rvalue_to_bitand(rvalue: &mut Rvalue) {
    let Rvalue::Binary { op, rhs, .. } = rvalue else {
        return;
    };

    if *op != MirBinaryOp::Rem {
        return;
    }

    let divisor = match rhs {
        Operand::Const(ConstValue::I32(divisor)) => *divisor,
        _ => return,
    };

    if !is_positive_pow2(divisor) {
        return;
    }

    *op = MirBinaryOp::BitAnd;
    *rhs = Operand::Const(ConstValue::I32(divisor - 1));
}

fn block_index(function: &MirFunction, block_id: BasicBlockId) -> Option<usize> {
    let index = block_id.raw() as usize;
    (index < function.blocks.len()).then_some(index)
}
