use super::*;

pub(super) fn value_size(ty: MirType) -> i64 {
    match ty {
        MirType::Void => 0,
        MirType::I32 | MirType::F32 => 4,
        MirType::Pointer { .. } => 8,
    }
}

pub(super) fn param_mir_type(param: &ParamSig) -> MirType {
    MirType::from_hir(param.ty)
}

pub(super) fn scalar_mir_type(ty: ScalarType) -> MirType {
    match ty {
        ScalarType::I32 => MirType::I32,
        ScalarType::F32 => MirType::F32,
    }
}

pub(super) fn stack_call_arg_count(arg_tys: &[MirType]) -> usize {
    let mut int_count = 0usize;
    let mut float_count = 0usize;
    let mut stack_count = 0usize;
    for ty in arg_tys {
        match ty {
            MirType::F32 => {
                if float_count >= 8 {
                    stack_count += 1;
                }
                float_count += 1;
            }
            MirType::I32 | MirType::Pointer { .. } | MirType::Void => {
                if int_count >= 8 {
                    stack_count += 1;
                }
                int_count += 1;
            }
        }
    }
    stack_count
}

pub(super) fn runtime_name(name: &str) -> &str {
    match name {
        "starttime" => "_sysy_starttime",
        "stoptime" => "_sysy_stoptime",
        _ => name,
    }
}

pub(super) fn symbol_name(program: &LirProgram, id: SymbolId) -> Result<String, CompileError> {
    program
        .symbols
        .get(id)
        .map(|symbol| symbol.name.clone())
        .ok_or_else(|| CompileError::new("internal error: invalid symbol id"))
}

pub(super) fn const_positive_power_of_two(operand: &LirOperand) -> Option<i32> {
    let LirOperand::Const(value) = operand else {
        return None;
    };
    let value = value.to_i32();
    if value > 0 && (value & (value - 1)) == 0 {
        Some(value)
    } else {
        None
    }
}

pub(super) fn const_i32(operand: &LirOperand) -> Option<i32> {
    let LirOperand::Const(value) = operand else {
        return None;
    };
    Some(value.to_i32())
}

pub(super) fn is_imm12_i32(value: i32) -> bool {
    is_imm12_i64(i64::from(value))
}

pub(super) fn is_imm12_i64(value: i64) -> bool {
    (-2048..=2047).contains(&value)
}

pub(super) fn can_strength_reduce_i32_mul(value: i32) -> bool {
    matches!(value, -1..=1) || (value > 0 && value.count_ones() <= 2)
}

pub(super) fn emit_i32_binary_from_named_regs(
    op: MirBinaryOp,
    dst: &str,
    rhs: &str,
    cx: &mut LirFunctionContext,
) -> Result<bool, CompileError> {
    match op {
        MirBinaryOp::Eq => {
            cx.line(format!("\tsub {dst}, {dst}, {rhs}"));
            cx.line(format!("\tseqz {dst}, {dst}"));
        }
        MirBinaryOp::Ne => {
            cx.line(format!("\tsub {dst}, {dst}, {rhs}"));
            cx.line(format!("\tsnez {dst}, {dst}"));
        }
        MirBinaryOp::Lt => cx.line(format!("\tslt {dst}, {dst}, {rhs}")),
        MirBinaryOp::Le => {
            cx.line(format!("\tslt {dst}, {rhs}, {dst}"));
            cx.line(format!("\txori {dst}, {dst}, 1"));
        }
        MirBinaryOp::Gt => cx.line(format!("\tslt {dst}, {rhs}, {dst}")),
        MirBinaryOp::Ge => {
            cx.line(format!("\tslt {dst}, {dst}, {rhs}"));
            cx.line(format!("\txori {dst}, {dst}, 1"));
        }
        MirBinaryOp::Add => cx.line(format!("\taddw {dst}, {dst}, {rhs}")),
        MirBinaryOp::Sub => cx.line(format!("\tsubw {dst}, {dst}, {rhs}")),
        MirBinaryOp::Mul => cx.line(format!("\tmulw {dst}, {dst}, {rhs}")),
        MirBinaryOp::Div => cx.line(format!("\tdivw {dst}, {dst}, {rhs}")),
        MirBinaryOp::Rem => cx.line(format!("\tremw {dst}, {dst}, {rhs}")),
        MirBinaryOp::BitAnd => cx.line(format!("\tand {dst}, {dst}, {rhs}")),
        MirBinaryOp::BitOr => cx.line(format!("\tor {dst}, {dst}, {rhs}")),
        MirBinaryOp::BitXor => cx.line(format!("\txor {dst}, {dst}, {rhs}")),
        MirBinaryOp::Shl => cx.line(format!("\tsllw {dst}, {dst}, {rhs}")),
        MirBinaryOp::Shr => cx.line(format!("\tsraw {dst}, {dst}, {rhs}")),
        MirBinaryOp::And | MirBinaryOp::Or => return Ok(false),
    }
    Ok(true)
}

pub(super) fn emit_move_int(out: &mut Vec<String>, dst: &str, src: &str) {
    if dst != src {
        out.push(format!("\tmv {dst}, {src}"));
    }
}

pub(super) fn operand_mentions_vreg(operand: &LirOperand, vreg: VRegId) -> bool {
    match operand {
        LirOperand::Const(_) => false,
        LirOperand::Copy(place) | LirOperand::Move(place) => place_mentions_vreg(place, vreg),
    }
}

pub(super) fn place_mentions_vreg(place: &LirPlace, vreg: VRegId) -> bool {
    match place {
        LirPlace::VReg(candidate) => *candidate == vreg,
        LirPlace::FrameObject(_) | LirPlace::Global(_) => false,
        LirPlace::Deref(address) => operand_mentions_vreg(address, vreg),
        LirPlace::Index { base, index, .. } => {
            place_mentions_vreg(base, vreg) || operand_mentions_vreg(index, vreg)
        }
    }
}
pub(super) fn lir_vreg_use_counts(function: &LirFunction) -> Vec<usize> {
    let mut counts = vec![0; function.vregs.len()];
    for (_, block) in function.blocks.iter() {
        for statement in &block.statements {
            count_statement_vreg_uses(statement, &mut counts);
        }
        count_terminator_vreg_uses(&block.terminator, &mut counts);
    }
    counts
}

pub(super) fn count_statement_vreg_uses(statement: &LirStatement, counts: &mut [usize]) {
    match statement {
        LirStatement::Assign { place, rvalue } => {
            count_place_address_vreg_uses(place, counts);
            count_rvalue_vreg_uses(rvalue, counts);
        }
        LirStatement::Store { address, value, .. } => {
            count_operand_vreg_uses(address, counts);
            count_operand_vreg_uses(value, counts);
        }
        LirStatement::ZeroInit { place, .. } => count_place_address_vreg_uses(place, counts),
    }
}

pub(super) fn count_terminator_vreg_uses(terminator: &LirTerminator, counts: &mut [usize]) {
    match terminator {
        LirTerminator::SwitchBool { discr, .. } => count_operand_vreg_uses(discr, counts),
        LirTerminator::Call {
            args, destination, ..
        } => {
            for arg in args {
                count_operand_vreg_uses(arg, counts);
            }
            if let Some(destination) = destination {
                count_place_address_vreg_uses(destination, counts);
            }
        }
        LirTerminator::Return(Some(value)) => count_operand_vreg_uses(value, counts),
        LirTerminator::Goto(_) | LirTerminator::Return(None) | LirTerminator::Unreachable => {}
    }
}

pub(super) fn count_rvalue_vreg_uses(rvalue: &LirRvalue, counts: &mut [usize]) {
    match rvalue {
        LirRvalue::Use(operand) => count_operand_vreg_uses(operand, counts),
        LirRvalue::Unary { arg, .. } | LirRvalue::Cast { arg, .. } => {
            count_operand_vreg_uses(arg, counts);
        }
        LirRvalue::Binary { lhs, rhs, .. } => {
            count_operand_vreg_uses(lhs, counts);
            count_operand_vreg_uses(rhs, counts);
        }
        LirRvalue::AddressOf(place) | LirRvalue::Load(place) => {
            count_place_address_vreg_uses(place, counts);
        }
    }
}

pub(super) fn count_operand_vreg_uses(operand: &LirOperand, counts: &mut [usize]) {
    match operand {
        LirOperand::Copy(place) | LirOperand::Move(place) => {
            count_place_value_vreg_uses(place, counts);
        }
        LirOperand::Const(_) => {}
    }
}

pub(super) fn count_place_value_vreg_uses(place: &LirPlace, counts: &mut [usize]) {
    match place {
        LirPlace::VReg(vreg) => {
            if let Some(count) = counts.get_mut(vreg.raw() as usize) {
                *count += 1;
            }
        }
        LirPlace::Deref(address) => count_operand_vreg_uses(address, counts),
        LirPlace::Index { base, index, .. } => {
            count_place_address_vreg_uses(base, counts);
            count_operand_vreg_uses(index, counts);
        }
        LirPlace::FrameObject(_) | LirPlace::Global(_) => {}
    }
}

pub(super) fn count_place_address_vreg_uses(place: &LirPlace, counts: &mut [usize]) {
    match place {
        LirPlace::Deref(address) => count_operand_vreg_uses(address, counts),
        LirPlace::Index { base, index, .. } => {
            count_place_address_vreg_uses(base, counts);
            count_operand_vreg_uses(index, counts);
        }
        LirPlace::VReg(_) | LirPlace::FrameObject(_) | LirPlace::Global(_) => {}
    }
}

pub(super) fn emit_i32_mul_const_to(value: i32, dst: &str, cx: &mut LirFunctionContext) {
    match value {
        0 => cx.line(format!("\tli {dst}, 0")),
        1 => {}
        -1 => cx.line(format!("\tnegw {dst}, {dst}")),
        value if value > 0 && value.count_ones() == 1 => {
            cx.line(format!("\tslliw {dst}, {dst}, {}", value.trailing_zeros()));
        }
        value if value > 0 && value.count_ones() == 2 => {
            let low = value.trailing_zeros();
            let high = (value & !(1_i32 << low)).trailing_zeros();
            if low == 0 {
                cx.line(format!("\tmv t1, {dst}"));
            } else {
                cx.line(format!("\tslliw t1, {dst}, {low}"));
            }
            cx.line(format!("\tslliw {dst}, {dst}, {high}"));
            cx.line(format!("\taddw {dst}, t1, {dst}"));
        }
        _ => {}
    }
}

pub(super) fn emit_i32_mul_const(value: i32, cx: &mut LirFunctionContext) {
    match value {
        0 => cx.line("\tli t0, 0"),
        1 => {}
        -1 => cx.line("\tnegw t0, t0"),
        value if value > 0 && value.count_ones() == 1 => {
            cx.line(format!("\tslliw t0, t0, {}", value.trailing_zeros()));
        }
        value if value > 0 && value.count_ones() == 2 => {
            let low = value.trailing_zeros();
            let high = (value & !(1_i32 << low)).trailing_zeros();
            if low == 0 {
                cx.line("\tmv t1, t0");
            } else {
                cx.line(format!("\tslliw t1, t0, {low}"));
            }
            cx.line(format!("\tslliw t0, t0, {high}"));
            cx.line("\taddw t0, t1, t0");
        }
        _ => {}
    }
}

pub(super) fn emit_i64_scale_const_to(value: i64, dst: &str, cx: &mut LirFunctionContext) -> bool {
    if dst == "t0" {
        if let Some(shifts) = shift_terms(value, 3) {
            emit_shift_sum_to_t0(&shifts, cx);
            return true;
        }
        let Some(high_shift) = next_power_two_shift(value) else {
            return false;
        };
        let high_value = 1_i64 << high_shift;
        let remainder = high_value - value;
        let Some(remainder_shifts) = shift_terms(remainder, 2) else {
            return false;
        };
        cx.line(format!("\tslli t4, t0, {high_shift}"));
        emit_shift_sum_to_reg("t1", &remainder_shifts, cx);
        cx.line("\tsub t0, t4, t1");
        return true;
    }
    // For non-t0 destinations, handle simple shift-add decompositions
    if let Some(shifts) = shift_terms(value, 3) {
        let Some((first, rest)) = shifts.split_first() else {
            return false;
        };
        cx.line(format!("\tslli t4, {dst}, {first}"));
        for shift in rest {
            cx.line(format!("\tslli t1, {dst}, {shift}"));
            cx.line("\tadd t4, t4, t1");
        }
        cx.line(format!("\tmv {dst}, t4"));
        return true;
    }
    let Some(high_shift) = next_power_two_shift(value) else {
        return false;
    };
    let high_value = 1_i64 << high_shift;
    let remainder = high_value - value;
    let Some(remainder_shifts) = shift_terms(remainder, 2) else {
        return false;
    };
    cx.line(format!("\tslli t4, {dst}, {high_shift}"));
    let Some((first, rest)) = remainder_shifts.split_first() else {
        return false;
    };
    cx.line(format!("\tslli t1, {dst}, {first}"));
    for shift in rest {
        cx.line(format!("\tslli t3, {dst}, {shift}"));
        cx.line("\tadd t1, t1, t3");
    }
    cx.line(format!("\tsub {dst}, t4, t1"));
    true
}

pub(super) fn shift_terms(value: i64, max_terms: usize) -> Option<Vec<u32>> {
    if value <= 0 || value.count_ones() as usize > max_terms {
        return None;
    }
    let mut terms = Vec::new();
    for shift in 0..63 {
        if value & (1_i64 << shift) != 0 {
            terms.push(shift);
        }
    }
    Some(terms)
}

pub(super) fn next_power_two_shift(value: i64) -> Option<u32> {
    (1..63).find(|shift| (1_i64 << shift) > value)
}

pub(super) fn emit_shift_sum_to_t0(shifts: &[u32], cx: &mut LirFunctionContext) {
    emit_shift_sum_to_reg("t4", shifts, cx);
    cx.line("\tmv t0, t4");
}

pub(super) fn emit_shift_sum_to_reg(dst: &str, shifts: &[u32], cx: &mut LirFunctionContext) {
    let Some((first, rest)) = shifts.split_first() else {
        return;
    };
    let temp = if dst == "t1" { "t0" } else { "t1" };
    emit_shifted_copy(dst, "t0", *first, cx);
    for shift in rest {
        emit_shifted_copy(temp, "t0", *shift, cx);
        cx.line(format!("\tadd {dst}, {dst}, {temp}"));
    }
}

pub(super) fn emit_shifted_copy(dst: &str, src: &str, shift: u32, cx: &mut LirFunctionContext) {
    if shift == 0 {
        emit_move_int(&mut cx.asm, dst, src);
    } else {
        cx.line(format!("\tslli {dst}, {src}, {shift}"));
    }
}
