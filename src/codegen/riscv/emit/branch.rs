use super::util::*;
use super::*;

impl LirRiscvCodegen {
    pub(super) fn fused_compare_branch<'a>(
        &self,
        block: &'a LirBlock,
        vreg_uses: &[usize],
        next_block: Option<LirBlockId>,
        cx: &LirFunctionContext,
    ) -> Option<(CompareBranchArgs<'a>, usize)> {
        let LirTerminator::SwitchBool {
            discr: LirOperand::Copy(discr),
            false_target,
            true_target,
        } = &block.terminator
        else {
            return None;
        };
        let LirPlace::VReg(discr) = discr.as_ref() else {
            return None;
        };
        // Follow copy chain: discr -> copy -> ... -> compare
        let compare_vreg = resolve_copy_chain(*discr, &block.statements, vreg_uses)?;
        let (compare_idx, compare_stmt) = block.statements.iter().enumerate().rev().find(|(_, s)| {
            matches!(s, LirStatement::Assign { place: LirPlace::VReg(v), .. } if *v == compare_vreg)
        })?;
        let LirStatement::Assign {
            rvalue:
                LirRvalue::Binary {
                    op,
                    lhs,
                    rhs,
                    ty: ScalarType::I32,
                },
            ..
        } = compare_stmt
        else {
            return None;
        };
        if !branchable_i32_compare(*op) {
            return None;
        }
        Some((
            CompareBranchArgs {
                op: *op,
                lhs,
                rhs,
                false_label: cx.block_label(*false_target),
                true_label: cx.block_label(*true_target),
                next_label: next_block.map(|block| cx.block_label(block)),
            },
            compare_idx,
        ))
    }

    pub(super) fn emit_i32_compare_branch(
        &self,
        program: &LirProgram,
        function: &LirFunction,
        args: CompareBranchArgs<'_>,
        cx: &mut LirFunctionContext,
    ) -> Result<(), CompileError> {
        if const_i32(args.rhs) == Some(0) {
            self.emit_operand(program, function, args.lhs, MirType::I32, cx)?;
            emit_i32_zero_compare_branch(
                args.op,
                &args.false_label,
                &args.true_label,
                args.next_label.as_deref(),
                cx,
            );
            return Ok(());
        }
        if const_i32(args.lhs) == Some(0) {
            self.emit_operand(program, function, args.rhs, MirType::I32, cx)?;
            emit_i32_zero_compare_branch(
                reverse_compare(args.op),
                &args.false_label,
                &args.true_label,
                args.next_label.as_deref(),
                cx,
            );
            return Ok(());
        }
        self.emit_operand(program, function, args.lhs, MirType::I32, cx)?;
        if self.is_simple_int_operand(function, args.rhs) {
            cx.line("\tmv t1, t0");
            self.emit_simple_int_operand(function, args.rhs, "t0", cx)?;
        } else if self.is_reorderable_simple_int_operand(function, args.lhs) {
            self.emit_operand(program, function, args.rhs, MirType::I32, cx)?;
            self.emit_simple_int_operand(function, args.lhs, "t1", cx)?;
        } else {
            self.push_value(MirType::I32, cx);
            self.emit_operand(program, function, args.rhs, MirType::I32, cx)?;
            self.pop_lhs_value(MirType::I32, cx);
        }
        if args.next_label.as_deref() == Some(args.false_label.as_str()) {
            let true_branch = i32_compare_true_branch(args.op);
            cx.line(format!("\t{true_branch}, {}", args.true_label));
        } else {
            let false_branch = i32_compare_false_branch(args.op);
            cx.line(format!("\t{false_branch}, {}", args.false_label));
            if args.next_label.as_deref() != Some(args.true_label.as_str()) {
                cx.line(format!("\tj {}", args.true_label));
            }
        }
        Ok(())
    }
}

/// Follow copy chain from `start` through single-use copies to find the source vreg.
/// Returns the vreg that is the ultimate source (which should be a compare result).
pub(super) fn resolve_copy_chain(
    start: VRegId,
    statements: &[LirStatement],
    vreg_uses: &[usize],
) -> Option<VRegId> {
    let mut current = start;
    let mut depth = 0usize;
    loop {
        if vreg_uses.get(current.raw() as usize).copied() != Some(1) {
            return None;
        }
        // Find the single assignment to current
        let def = statements.iter().rev().find(
            |s| matches!(s, LirStatement::Assign { place: LirPlace::VReg(v), .. } if *v == current),
        )?;
        match def {
            LirStatement::Assign {
                rvalue: LirRvalue::Use(LirOperand::Copy(src)),
                ..
            } => {
                let LirPlace::VReg(src_vreg) = src.as_ref() else {
                    return Some(current);
                };
                current = *src_vreg;
                depth += 1;
                if depth > 4 {
                    return None;
                }
            }
            LirStatement::Assign {
                rvalue:
                    LirRvalue::Binary {
                        ty: ScalarType::I32,
                        ..
                    },
                ..
            } => return Some(current),
            _ => return None,
        }
    }
}

pub(super) fn branchable_i32_compare(op: MirBinaryOp) -> bool {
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

pub(super) fn i32_compare_false_branch(op: MirBinaryOp) -> &'static str {
    match op {
        MirBinaryOp::Eq => "bne t1, t0",
        MirBinaryOp::Ne => "beq t1, t0",
        MirBinaryOp::Lt => "bge t1, t0",
        MirBinaryOp::Le => "blt t0, t1",
        MirBinaryOp::Gt => "bge t0, t1",
        MirBinaryOp::Ge => "blt t1, t0",
        _ => unreachable!("branchable_i32_compare filtered non-compare op"),
    }
}

pub(super) fn i32_compare_true_branch(op: MirBinaryOp) -> &'static str {
    match op {
        MirBinaryOp::Eq => "beq t1, t0",
        MirBinaryOp::Ne => "bne t1, t0",
        MirBinaryOp::Lt => "blt t1, t0",
        MirBinaryOp::Le => "bge t0, t1",
        MirBinaryOp::Gt => "blt t0, t1",
        MirBinaryOp::Ge => "bge t1, t0",
        _ => unreachable!("branchable_i32_compare filtered non-compare op"),
    }
}

pub(super) fn emit_i32_zero_compare_branch(
    op: MirBinaryOp,
    false_label: &str,
    true_label: &str,
    next_label: Option<&str>,
    cx: &mut LirFunctionContext,
) {
    if next_label == Some(false_label) {
        let true_branch = i32_zero_compare_true_branch(op);
        cx.line(format!("\t{true_branch}, {true_label}"));
    } else {
        let false_branch = i32_zero_compare_false_branch(op);
        cx.line(format!("\t{false_branch}, {false_label}"));
        if next_label != Some(true_label) {
            cx.line(format!("\tj {true_label}"));
        }
    }
}

pub(super) fn reverse_compare(op: MirBinaryOp) -> MirBinaryOp {
    match op {
        MirBinaryOp::Eq => MirBinaryOp::Eq,
        MirBinaryOp::Ne => MirBinaryOp::Ne,
        MirBinaryOp::Lt => MirBinaryOp::Gt,
        MirBinaryOp::Le => MirBinaryOp::Ge,
        MirBinaryOp::Gt => MirBinaryOp::Lt,
        MirBinaryOp::Ge => MirBinaryOp::Le,
        _ => unreachable!("branchable_i32_compare filtered non-compare op"),
    }
}

pub(super) fn i32_zero_compare_false_branch(op: MirBinaryOp) -> &'static str {
    match op {
        MirBinaryOp::Eq => "bne t0, zero",
        MirBinaryOp::Ne => "beq t0, zero",
        MirBinaryOp::Lt => "bge t0, zero",
        MirBinaryOp::Le => "blt zero, t0",
        MirBinaryOp::Gt => "bge zero, t0",
        MirBinaryOp::Ge => "blt t0, zero",
        _ => unreachable!("branchable_i32_compare filtered non-compare op"),
    }
}

pub(super) fn i32_zero_compare_true_branch(op: MirBinaryOp) -> &'static str {
    match op {
        MirBinaryOp::Eq => "beq t0, zero",
        MirBinaryOp::Ne => "bne t0, zero",
        MirBinaryOp::Lt => "blt t0, zero",
        MirBinaryOp::Le => "bge zero, t0",
        MirBinaryOp::Gt => "blt zero, t0",
        MirBinaryOp::Ge => "bge t0, zero",
        _ => unreachable!("branchable_i32_compare filtered non-compare op"),
    }
}
