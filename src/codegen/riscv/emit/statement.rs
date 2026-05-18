use super::util::*;
use super::*;

impl LirRiscvCodegen {
    pub(super) fn emit_statement(
        &self,
        program: &LirProgram,
        function: &LirFunction,
        statement: &LirStatement,
        cx: &mut LirFunctionContext,
    ) -> Result<(), CompileError> {
        match statement {
            LirStatement::Assign { place, rvalue } => {
                let ty = self.place_type(program, function, place, cx)?;
                if self.emit_direct_assign(function, place, rvalue, ty, cx)? {
                    return Ok(());
                }
                // For int/pointer stores to non-VReg places with a simple rvalue, compute
                // address into t3 first to avoid preserve/restore of t0.
                if matches!(ty, MirType::I32 | MirType::Pointer { .. })
                    && !matches!(place, LirPlace::VReg(_))
                    && self.rvalue_is_simple_int(function, rvalue)
                {
                    if let Some((base, offset)) = self.simple_indexed_base_offset(function, place) {
                        self.emit_simple_int_operand(function, base, "t3", cx)?;
                        self.emit_simple_int_rvalue(function, rvalue, "t0", cx)?;
                        self.emit_store_value_to_base_offset(ty, "t3", offset, cx);
                        return Ok(());
                    }
                    self.emit_place_addr(program, function, place, cx)?;
                    cx.line("\tmv t3, t0");
                    self.emit_simple_int_rvalue(function, rvalue, "t0", cx)?;
                    let store_op = if matches!(ty, MirType::Pointer { .. }) {
                        "sd"
                    } else {
                        "sw"
                    };
                    cx.line(format!("\t{store_op} t0, 0(t3)"));
                    return Ok(());
                }
                self.emit_rvalue(program, function, rvalue, ty, cx)?;
                self.emit_store_place(program, function, place, ty, cx)
            }
            LirStatement::Store { address, value, ty } => {
                // When value is a simple int operand, compute address first into t3,
                // then value into t0 — no preserve/restore needed.
                let address_ty = self.operand_type(program, function, address, cx)?;
                if *ty == ScalarType::I32 && self.is_simple_int_operand(function, value) {
                    self.emit_operand(program, function, address, address_ty, cx)?;
                    cx.line("\tmv t3, t0");
                    self.emit_simple_int_operand(function, value, "t0", cx)?;
                    self.emit_store_value_to_addr(*ty, "t3", cx);
                } else if *ty == ScalarType::I32 && self.is_simple_int_operand(function, address) {
                    self.emit_simple_int_operand(function, address, "t3", cx)?;
                    self.emit_operand(program, function, value, scalar_mir_type(*ty), cx)?;
                    self.emit_store_value_to_addr(*ty, "t3", cx);
                } else {
                    self.emit_operand(program, function, value, scalar_mir_type(*ty), cx)?;
                    self.preserve_value_for_address(*ty, cx);
                    self.emit_operand(program, function, address, address_ty, cx)?;
                    cx.line("\tmv t3, t0");
                    self.restore_value_after_address(*ty, cx);
                    self.emit_store_value_to_addr(*ty, "t3", cx);
                }
                Ok(())
            }
            LirStatement::ZeroInit {
                place,
                elements,
                element,
            } => {
                self.emit_place_addr(program, function, place, cx)?;
                if *elements <= 32 {
                    for index in 0..*elements {
                        cx.line(format!("\tsw zero, {}(t0)", index * 4));
                    }
                    let _ = element;
                    return Ok(());
                }
                cx.line("\tmv t1, t0");
                cx.line(format!("\tli t2, {elements}"));
                let loop_label = format!(".L_{}_zero_{}", cx.label_base, cx.asm.len());
                let end_label = format!("{loop_label}_end");
                cx.line(format!("{loop_label}:"));
                cx.line(format!("\tbeqz t2, {end_label}"));
                cx.line("\tsw zero, 0(t1)");
                cx.line("\taddi t1, t1, 4");
                cx.line("\taddi t2, t2, -1");
                cx.line(format!("\tj {loop_label}"));
                cx.line(format!("{end_label}:"));
                let _ = element;
                Ok(())
            }
        }
    }

    pub(super) fn emit_direct_assign(
        &self,
        function: &LirFunction,
        place: &LirPlace,
        rvalue: &LirRvalue,
        ty: MirType,
        cx: &mut LirFunctionContext,
    ) -> Result<bool, CompileError> {
        let LirPlace::VReg(dst_vreg) = place else {
            return Ok(false);
        };
        if !matches!(ty, MirType::I32 | MirType::Pointer { .. }) {
            return Ok(false);
        }
        let Some(dst_reg) = cx.allocated_reg(*dst_vreg) else {
            return Ok(false);
        };
        if dst_reg.class() != RegClass::Int {
            return Ok(false);
        }
        let dst = dst_reg.name();
        match rvalue {
            LirRvalue::Use(operand) if self.is_simple_int_operand(function, operand) => {
                self.emit_simple_int_operand(function, operand, dst, cx)?;
                Ok(true)
            }
            LirRvalue::Unary {
                op,
                arg,
                ty: ScalarType::I32,
            } if self.is_simple_int_operand(function, arg) => {
                self.emit_simple_int_operand(function, arg, dst, cx)?;
                match op {
                    MirUnaryOp::Pos => {}
                    MirUnaryOp::Neg => cx.line(format!("\tnegw {dst}, {dst}")),
                    MirUnaryOp::Not => cx.line(format!("\tseqz {dst}, {dst}")),
                }
                Ok(true)
            }
            LirRvalue::Binary {
                op,
                lhs,
                rhs,
                ty: ScalarType::I32,
            } => self.emit_direct_i32_binary(
                function,
                DirectI32BinaryArgs {
                    dst_vreg: *dst_vreg,
                    dst,
                    op: *op,
                    lhs,
                    rhs,
                },
                cx,
            ),
            LirRvalue::Binary { .. } => Ok(false),
            LirRvalue::Use(_)
            | LirRvalue::Unary { .. }
            | LirRvalue::Cast { .. }
            | LirRvalue::AddressOf(_)
            | LirRvalue::Load(_) => Ok(false),
        }
    }

    pub(super) fn emit_direct_i32_binary(
        &self,
        function: &LirFunction,
        args: DirectI32BinaryArgs<'_>,
        cx: &mut LirFunctionContext,
    ) -> Result<bool, CompileError> {
        let dst_vreg = args.dst_vreg;
        let dst = args.dst;
        let op = args.op;
        let lhs = args.lhs;
        let rhs = args.rhs;
        if let Some(value) = const_i32(rhs) {
            return self.emit_direct_i32_const_rhs_binary(function, dst, op, lhs, value, cx);
        }
        if matches!(
            op,
            MirBinaryOp::Add
                | MirBinaryOp::Mul
                | MirBinaryOp::BitAnd
                | MirBinaryOp::BitOr
                | MirBinaryOp::BitXor
        ) {
            if let Some(value) = const_i32(lhs) {
                return self.emit_direct_i32_const_rhs_binary(function, dst, op, rhs, value, cx);
            }
        }
        if !self.is_simple_int_operand(function, lhs) || !self.is_simple_int_operand(function, rhs)
        {
            return Ok(false);
        }
        if !matches!(
            op,
            MirBinaryOp::Eq
                | MirBinaryOp::Ne
                | MirBinaryOp::Lt
                | MirBinaryOp::Le
                | MirBinaryOp::Gt
                | MirBinaryOp::Ge
                | MirBinaryOp::Add
                | MirBinaryOp::Sub
                | MirBinaryOp::Mul
                | MirBinaryOp::BitAnd
                | MirBinaryOp::BitOr
                | MirBinaryOp::BitXor
                | MirBinaryOp::Shl
                | MirBinaryOp::Shr
        ) {
            return Ok(false);
        }
        if operand_mentions_vreg(rhs, dst_vreg) {
            self.emit_simple_int_operand(function, rhs, "t1", cx)?;
            self.emit_simple_int_operand(function, lhs, dst, cx)?;
        } else {
            self.emit_simple_int_operand(function, lhs, dst, cx)?;
            self.emit_simple_int_operand(function, rhs, "t1", cx)?;
        }
        emit_i32_binary_from_named_regs(op, dst, "t1", cx)
    }

    pub(super) fn emit_direct_i32_const_rhs_binary(
        &self,
        function: &LirFunction,
        dst: &str,
        op: MirBinaryOp,
        lhs: &LirOperand,
        value: i32,
        cx: &mut LirFunctionContext,
    ) -> Result<bool, CompileError> {
        if !self.is_simple_int_operand(function, lhs) {
            return Ok(false);
        }
        match op {
            MirBinaryOp::Add if value == 0 => {
                self.emit_simple_int_operand(function, lhs, dst, cx)?;
                Ok(true)
            }
            MirBinaryOp::Add if is_imm12_i32(value) => {
                self.emit_simple_int_operand(function, lhs, dst, cx)?;
                cx.line(format!("\taddiw {dst}, {dst}, {value}"));
                Ok(true)
            }
            MirBinaryOp::Sub if value == 0 => {
                self.emit_simple_int_operand(function, lhs, dst, cx)?;
                Ok(true)
            }
            MirBinaryOp::Sub if is_imm12_i64(-i64::from(value)) => {
                self.emit_simple_int_operand(function, lhs, dst, cx)?;
                cx.line(format!("\taddiw {dst}, {dst}, {}", -i64::from(value)));
                Ok(true)
            }
            MirBinaryOp::Mul if can_strength_reduce_i32_mul(value) => {
                self.emit_simple_int_operand(function, lhs, dst, cx)?;
                emit_i32_mul_const_to(value, dst, cx);
                Ok(true)
            }
            MirBinaryOp::BitAnd => {
                self.emit_simple_int_operand(function, lhs, dst, cx)?;
                emit_and_imm_or_li_and(&mut cx.asm, dst, dst, i64::from(value), "t6");
                Ok(true)
            }
            MirBinaryOp::BitOr => {
                self.emit_simple_int_operand(function, lhs, dst, cx)?;
                emit_or_imm_or_li_or(&mut cx.asm, dst, dst, i64::from(value), "t6");
                Ok(true)
            }
            MirBinaryOp::BitXor => {
                self.emit_simple_int_operand(function, lhs, dst, cx)?;
                emit_xor_imm_or_li_xor(&mut cx.asm, dst, dst, i64::from(value), "t6");
                Ok(true)
            }
            MirBinaryOp::Shl if (0..32).contains(&value) => {
                self.emit_simple_int_operand(function, lhs, dst, cx)?;
                cx.line(format!("\tslliw {dst}, {dst}, {value}"));
                Ok(true)
            }
            MirBinaryOp::Shr if (0..32).contains(&value) => {
                self.emit_simple_int_operand(function, lhs, dst, cx)?;
                cx.line(format!("\tsraiw {dst}, {dst}, {value}"));
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    pub(super) fn emit_terminator(
        &self,
        program: &LirProgram,
        function: &LirFunction,
        terminator: &LirTerminator,
        next_block: Option<LirBlockId>,
        cx: &mut LirFunctionContext,
    ) -> Result<(), CompileError> {
        match terminator {
            LirTerminator::Goto(target) => {
                if Some(*target) != next_block {
                    cx.line(format!("\tj {}", cx.block_label(*target)));
                }
                Ok(())
            }
            LirTerminator::SwitchBool {
                discr,
                false_target,
                true_target,
            } => {
                self.emit_operand(program, function, discr, MirType::I32, cx)?;
                if Some(*false_target) == next_block {
                    cx.line(format!("\tbnez t0, {}", cx.block_label(*true_target)));
                } else {
                    cx.line(format!("\tbeqz t0, {}", cx.block_label(*false_target)));
                    if Some(*true_target) != next_block {
                        cx.line(format!("\tj {}", cx.block_label(*true_target)));
                    }
                }
                Ok(())
            }
            LirTerminator::Call {
                callee,
                args,
                destination,
                target,
            } => {
                self.emit_call(program, function, *callee, args, destination.as_ref(), cx)?;
                if Some(*target) != next_block {
                    cx.line(format!("\tj {}", cx.block_label(*target)));
                }
                Ok(())
            }
            LirTerminator::Return(Some(value)) => {
                let ret_ty = MirType::from_hir(function.sig.ret);
                self.emit_operand(program, function, value, ret_ty, cx)?;
                match ret_ty {
                    MirType::I32 | MirType::Pointer { .. } => {
                        emit_move_int(&mut cx.asm, "a0", "t0");
                    }
                    MirType::F32 => cx.line("\tfsgnj.s fa0, ft0, ft0"),
                    MirType::Void => {}
                }
                cx.line(format!("\tj {}", cx.epilogue_label));
                Ok(())
            }
            LirTerminator::Return(None) => {
                cx.line(format!("\tj {}", cx.epilogue_label));
                Ok(())
            }
            LirTerminator::Unreachable => Ok(()),
        }
    }
}
