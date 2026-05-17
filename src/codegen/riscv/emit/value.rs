use super::util::*;
use super::*;

impl LirRiscvCodegen {
    pub(super) fn emit_rvalue(
        &self,
        program: &LirProgram,
        function: &LirFunction,
        rvalue: &LirRvalue,
        expected: MirType,
        cx: &mut LirFunctionContext,
    ) -> Result<(), CompileError> {
        match rvalue {
            LirRvalue::Use(operand) => self.emit_operand(program, function, operand, expected, cx),
            LirRvalue::Unary { op, arg, ty } => {
                self.emit_operand(program, function, arg, scalar_mir_type(*ty), cx)?;
                match op {
                    MirUnaryOp::Pos => {}
                    MirUnaryOp::Neg => match ty {
                        ScalarType::I32 => cx.line("\tnegw t0, t0"),
                        ScalarType::F32 => cx.line("\tfneg.s ft0, ft0"),
                    },
                    MirUnaryOp::Not => {
                        if *ty == ScalarType::F32 {
                            self.emit_truth_from_reg(*ty, cx);
                        }
                        cx.line("\tseqz t0, t0");
                    }
                }
                Ok(())
            }
            LirRvalue::Binary { op, lhs, rhs, ty } => self.emit_binary(
                program,
                function,
                BinaryArgs {
                    op: *op,
                    lhs,
                    rhs,
                    ty: *ty,
                },
                cx,
            ),
            LirRvalue::Cast { arg, from, to } => {
                self.emit_operand(program, function, arg, scalar_mir_type(*from), cx)?;
                self.convert_value(*from, *to, cx);
                Ok(())
            }
            LirRvalue::AddressOf(place) => self.emit_place_addr(program, function, place, cx),
            LirRvalue::Load(place) => {
                self.emit_place_addr(program, function, place, cx)?;
                self.emit_load_from_addr(expected, cx);
                Ok(())
            }
        }
    }

    pub(super) fn emit_binary(
        &self,
        program: &LirProgram,
        function: &LirFunction,
        args: BinaryArgs<'_>,
        cx: &mut LirFunctionContext,
    ) -> Result<(), CompileError> {
        let op = args.op;
        let lhs = args.lhs;
        let rhs = args.rhs;
        let ty = args.ty;
        let mir_ty = scalar_mir_type(ty);
        if ty == ScalarType::I32 {
            if let Some(divisor) = const_positive_power_of_two(rhs) {
                match op {
                    MirBinaryOp::Div => {
                        self.emit_operand(program, function, lhs, mir_ty, cx)?;
                        emit_signed_div_pow2(&mut cx.asm, divisor);
                        return Ok(());
                    }
                    MirBinaryOp::Rem => {
                        self.emit_operand(program, function, lhs, mir_ty, cx)?;
                        emit_signed_rem_pow2(&mut cx.asm, divisor);
                        return Ok(());
                    }
                    _ => {}
                }
            }
            if self.emit_i32_const_rhs_binary(program, function, op, lhs, rhs, cx)? {
                return Ok(());
            }
            if matches!(
                op,
                MirBinaryOp::Add | MirBinaryOp::Mul | MirBinaryOp::BitOr | MirBinaryOp::BitXor
            ) && self.emit_i32_const_lhs_binary(program, function, op, lhs, rhs, cx)?
            {
                return Ok(());
            }
        }
        if ty == ScalarType::I32 {
            if self.emit_i32_simple_binary(program, function, op, lhs, rhs, cx)? {
                return Ok(());
            }
        }
        self.emit_operand(program, function, lhs, mir_ty, cx)?;
        self.push_value(mir_ty, cx);
        self.emit_operand(program, function, rhs, mir_ty, cx)?;
        self.pop_lhs_value(mir_ty, cx);
        match op {
            MirBinaryOp::Eq | MirBinaryOp::Ne => match ty {
                ScalarType::I32 => {
                    cx.line("\tsub t0, t1, t0");
                    if op == MirBinaryOp::Eq {
                        cx.line("\tseqz t0, t0");
                    } else {
                        cx.line("\tsnez t0, t0");
                    }
                }
                ScalarType::F32 => {
                    cx.line("\tfeq.s t0, ft1, ft0");
                    if op == MirBinaryOp::Ne {
                        cx.line("\txori t0, t0, 1");
                    }
                }
            },
            MirBinaryOp::Lt | MirBinaryOp::Le | MirBinaryOp::Gt | MirBinaryOp::Ge => {
                match (op, ty) {
                    (MirBinaryOp::Lt, ScalarType::I32) => cx.line("\tslt t0, t1, t0"),
                    (MirBinaryOp::Le, ScalarType::I32) => {
                        cx.line("\tslt t0, t0, t1");
                        cx.line("\txori t0, t0, 1");
                    }
                    (MirBinaryOp::Gt, ScalarType::I32) => cx.line("\tslt t0, t0, t1"),
                    (MirBinaryOp::Ge, ScalarType::I32) => {
                        cx.line("\tslt t0, t1, t0");
                        cx.line("\txori t0, t0, 1");
                    }
                    (MirBinaryOp::Lt, ScalarType::F32) => cx.line("\tflt.s t0, ft1, ft0"),
                    (MirBinaryOp::Le, ScalarType::F32) => cx.line("\tfle.s t0, ft1, ft0"),
                    (MirBinaryOp::Gt, ScalarType::F32) => cx.line("\tflt.s t0, ft0, ft1"),
                    (MirBinaryOp::Ge, ScalarType::F32) => cx.line("\tfle.s t0, ft0, ft1"),
                    _ => {}
                }
            }
            MirBinaryOp::Add | MirBinaryOp::Sub | MirBinaryOp::Mul | MirBinaryOp::Div => {
                match (op, ty) {
                    (MirBinaryOp::Add, ScalarType::I32) => cx.line("\taddw t0, t1, t0"),
                    (MirBinaryOp::Sub, ScalarType::I32) => cx.line("\tsubw t0, t1, t0"),
                    (MirBinaryOp::Mul, ScalarType::I32) => cx.line("\tmulw t0, t1, t0"),
                    (MirBinaryOp::Div, ScalarType::I32) => cx.line("\tdivw t0, t1, t0"),
                    (MirBinaryOp::Add, ScalarType::F32) => cx.line("\tfadd.s ft0, ft1, ft0"),
                    (MirBinaryOp::Sub, ScalarType::F32) => cx.line("\tfsub.s ft0, ft1, ft0"),
                    (MirBinaryOp::Mul, ScalarType::F32) => cx.line("\tfmul.s ft0, ft1, ft0"),
                    (MirBinaryOp::Div, ScalarType::F32) => cx.line("\tfdiv.s ft0, ft1, ft0"),
                    _ => {}
                }
            }
            MirBinaryOp::Rem => cx.line("\tremw t0, t1, t0"),
            MirBinaryOp::BitAnd => cx.line("\tand t0, t1, t0"),
            MirBinaryOp::BitOr => cx.line("\tor t0, t1, t0"),
            MirBinaryOp::BitXor => cx.line("\txor t0, t1, t0"),
            MirBinaryOp::Shl => cx.line("\tsllw t0, t1, t0"),
            MirBinaryOp::Shr => cx.line("\tsraw t0, t1, t0"),
            MirBinaryOp::And | MirBinaryOp::Or => {
                return Err(CompileError::new(
                    "internal error: short-circuit op should be lowered to blocks",
                ));
            }
        }
        Ok(())
    }

    fn emit_i32_simple_binary(
        &self,
        program: &LirProgram,
        function: &LirFunction,
        op: MirBinaryOp,
        lhs: &LirOperand,
        rhs: &LirOperand,
        cx: &mut LirFunctionContext,
    ) -> Result<bool, CompileError> {
        if self.is_simple_int_operand(function, lhs) && self.is_simple_int_operand(function, rhs) {
            self.emit_simple_int_operand(function, lhs, "t0", cx)?;
            self.emit_simple_int_operand(function, rhs, "t1", cx)?;
            return emit_i32_binary_from_named_regs(op, "t0", "t1", cx);
        }
        if self.is_simple_int_operand(function, rhs)
            && !self.is_reorderable_simple_int_operand(function, lhs)
        {
            self.emit_operand(program, function, lhs, MirType::I32, cx)?;
            self.emit_simple_int_operand(function, rhs, "t1", cx)?;
            return emit_i32_binary_from_named_regs(op, "t0", "t1", cx);
        }
        if self.is_reorderable_simple_int_operand(function, lhs) {
            self.emit_operand(program, function, rhs, MirType::I32, cx)?;
            self.emit_simple_int_operand(function, lhs, "t1", cx)?;
            self.emit_i32_binary_from_regs(op, cx)?;
            return Ok(true);
        }
        Ok(false)
    }

    pub(super) fn emit_i32_const_rhs_binary(
        &self,
        program: &LirProgram,
        function: &LirFunction,
        op: MirBinaryOp,
        lhs: &LirOperand,
        rhs: &LirOperand,
        cx: &mut LirFunctionContext,
    ) -> Result<bool, CompileError> {
        let Some(value) = const_i32(rhs) else {
            return Ok(false);
        };
        match op {
            MirBinaryOp::Add if value == 0 => {
                self.emit_operand(program, function, lhs, MirType::I32, cx)?;
                Ok(true)
            }
            MirBinaryOp::Add if is_imm12_i32(value) => {
                self.emit_operand(program, function, lhs, MirType::I32, cx)?;
                cx.line(format!("\taddiw t0, t0, {value}"));
                Ok(true)
            }
            MirBinaryOp::Sub if value == 0 => {
                self.emit_operand(program, function, lhs, MirType::I32, cx)?;
                Ok(true)
            }
            MirBinaryOp::Sub if is_imm12_i64(-i64::from(value)) => {
                self.emit_operand(program, function, lhs, MirType::I32, cx)?;
                cx.line(format!("\taddiw t0, t0, {}", -i64::from(value)));
                Ok(true)
            }
            MirBinaryOp::Mul => {
                if !can_strength_reduce_i32_mul(value) {
                    return Ok(false);
                }
                self.emit_operand(program, function, lhs, MirType::I32, cx)?;
                emit_i32_mul_const(value, cx);
                Ok(true)
            }
            MirBinaryOp::BitAnd => {
                self.emit_operand(program, function, lhs, MirType::I32, cx)?;
                emit_and_imm_or_li_and(&mut cx.asm, "t0", "t0", i64::from(value), "t6");
                Ok(true)
            }
            MirBinaryOp::BitOr => {
                self.emit_operand(program, function, lhs, MirType::I32, cx)?;
                emit_or_imm_or_li_or(&mut cx.asm, "t0", "t0", i64::from(value), "t6");
                Ok(true)
            }
            MirBinaryOp::BitXor => {
                self.emit_operand(program, function, lhs, MirType::I32, cx)?;
                emit_xor_imm_or_li_xor(&mut cx.asm, "t0", "t0", i64::from(value), "t6");
                Ok(true)
            }
            MirBinaryOp::Shl if (0..32).contains(&value) => {
                self.emit_operand(program, function, lhs, MirType::I32, cx)?;
                cx.line(format!("\tslliw t0, t0, {value}"));
                Ok(true)
            }
            MirBinaryOp::Shr if (0..32).contains(&value) => {
                self.emit_operand(program, function, lhs, MirType::I32, cx)?;
                cx.line(format!("\tsraiw t0, t0, {value}"));
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    pub(super) fn emit_i32_const_lhs_binary(
        &self,
        program: &LirProgram,
        function: &LirFunction,
        op: MirBinaryOp,
        lhs: &LirOperand,
        rhs: &LirOperand,
        cx: &mut LirFunctionContext,
    ) -> Result<bool, CompileError> {
        let Some(value) = const_i32(lhs) else {
            return Ok(false);
        };
        match op {
            MirBinaryOp::Add if value == 0 => {
                self.emit_operand(program, function, rhs, MirType::I32, cx)?;
                Ok(true)
            }
            MirBinaryOp::Add if is_imm12_i32(value) => {
                self.emit_operand(program, function, rhs, MirType::I32, cx)?;
                cx.line(format!("\taddiw t0, t0, {value}"));
                Ok(true)
            }
            MirBinaryOp::Mul => {
                if !can_strength_reduce_i32_mul(value) {
                    return Ok(false);
                }
                self.emit_operand(program, function, rhs, MirType::I32, cx)?;
                emit_i32_mul_const(value, cx);
                Ok(true)
            }
            MirBinaryOp::BitAnd => {
                self.emit_operand(program, function, rhs, MirType::I32, cx)?;
                emit_and_imm_or_li_and(&mut cx.asm, "t0", "t0", i64::from(value), "t6");
                Ok(true)
            }
            MirBinaryOp::BitOr => {
                self.emit_operand(program, function, rhs, MirType::I32, cx)?;
                emit_or_imm_or_li_or(&mut cx.asm, "t0", "t0", i64::from(value), "t6");
                Ok(true)
            }
            MirBinaryOp::BitXor => {
                self.emit_operand(program, function, rhs, MirType::I32, cx)?;
                emit_xor_imm_or_li_xor(&mut cx.asm, "t0", "t0", i64::from(value), "t6");
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    pub(super) fn emit_i32_binary_from_regs(
        &self,
        op: MirBinaryOp,
        cx: &mut LirFunctionContext,
    ) -> Result<(), CompileError> {
        match op {
            MirBinaryOp::Eq => {
                cx.line("\tsub t0, t1, t0");
                cx.line("\tseqz t0, t0");
            }
            MirBinaryOp::Ne => {
                cx.line("\tsub t0, t1, t0");
                cx.line("\tsnez t0, t0");
            }
            MirBinaryOp::Lt => cx.line("\tslt t0, t1, t0"),
            MirBinaryOp::Le => {
                cx.line("\tslt t0, t0, t1");
                cx.line("\txori t0, t0, 1");
            }
            MirBinaryOp::Gt => cx.line("\tslt t0, t0, t1"),
            MirBinaryOp::Ge => {
                cx.line("\tslt t0, t1, t0");
                cx.line("\txori t0, t0, 1");
            }
            MirBinaryOp::Add => cx.line("\taddw t0, t1, t0"),
            MirBinaryOp::Sub => cx.line("\tsubw t0, t1, t0"),
            MirBinaryOp::Mul => cx.line("\tmulw t0, t1, t0"),
            MirBinaryOp::Div => cx.line("\tdivw t0, t1, t0"),
            MirBinaryOp::Rem => cx.line("\tremw t0, t1, t0"),
            MirBinaryOp::BitAnd => cx.line("\tand t0, t1, t0"),
            MirBinaryOp::BitOr => cx.line("\tor t0, t1, t0"),
            MirBinaryOp::BitXor => cx.line("\txor t0, t1, t0"),
            MirBinaryOp::Shl => cx.line("\tsllw t0, t1, t0"),
            MirBinaryOp::Shr => cx.line("\tsraw t0, t1, t0"),
            MirBinaryOp::And | MirBinaryOp::Or => {
                return Err(CompileError::new(
                    "internal error: short-circuit op should be lowered to blocks",
                ));
            }
        }
        Ok(())
    }

    pub(super) fn is_simple_int_operand(
        &self,
        function: &LirFunction,
        operand: &LirOperand,
    ) -> bool {
        match operand {
            LirOperand::Const(_) => true,
            LirOperand::Copy(place) | LirOperand::Move(place) => {
                let LirPlace::VReg(vreg) = place.as_ref() else {
                    return false;
                };
                function
                    .vregs
                    .get(*vreg)
                    .is_none_or(|vreg| !matches!(vreg.ty, MirType::F32 | MirType::Void))
            }
        }
    }

    pub(super) fn is_reorderable_simple_int_operand(
        &self,
        function: &LirFunction,
        operand: &LirOperand,
    ) -> bool {
        match operand {
            LirOperand::Const(_) => true,
            LirOperand::Copy(place) => {
                let LirPlace::VReg(vreg) = place.as_ref() else {
                    return false;
                };
                function
                    .vregs
                    .get(*vreg)
                    .is_none_or(|vreg| !matches!(vreg.ty, MirType::F32 | MirType::Void))
            }
            LirOperand::Move(_) => false,
        }
    }

    pub(super) fn emit_simple_int_operand(
        &self,
        function: &LirFunction,
        operand: &LirOperand,
        dst: &str,
        cx: &mut LirFunctionContext,
    ) -> Result<(), CompileError> {
        match operand {
            LirOperand::Const(value) => {
                cx.line(format!("\tli {dst}, {}", value.to_i32()));
                Ok(())
            }
            LirOperand::Copy(place) | LirOperand::Move(place) => {
                let LirPlace::VReg(vreg) = place.as_ref() else {
                    return Err(CompileError::new(
                        "internal error: complex operand used in simple integer path",
                    ));
                };
                if function
                    .vregs
                    .get(*vreg)
                    .is_some_and(|vreg| matches!(vreg.ty, MirType::F32 | MirType::Void))
                {
                    return Err(CompileError::new(
                        "internal error: non-integer vreg used as an integer value",
                    ));
                }
                self.emit_simple_int_vreg(*vreg, dst, cx)
            }
        }
    }

    pub(super) fn emit_simple_int_vreg(
        &self,
        vreg: VRegId,
        dst: &str,
        cx: &mut LirFunctionContext,
    ) -> Result<(), CompileError> {
        if let Some(reg) = cx.allocated_reg(vreg) {
            if reg.class() != RegClass::Int {
                return Err(CompileError::new(
                    "internal error: non-integer register used as an integer value",
                ));
            }
            emit_move_int(&mut cx.asm, dst, reg.name());
            return Ok(());
        }

        let slot = cx.vreg_slot(vreg)?.clone();
        match slot.ty {
            MirType::I32 => emit_load_word(&mut cx.asm, dst, "s0", slot.offset, "t6"),
            MirType::Pointer { .. } => emit_load_reg(&mut cx.asm, dst, "s0", slot.offset, "t6"),
            MirType::F32 | MirType::Void => {
                return Err(CompileError::new(
                    "internal error: non-integer vreg used as an integer value",
                ));
            }
        }
        Ok(())
    }

    pub(super) fn rvalue_is_simple_int(&self, function: &LirFunction, rvalue: &LirRvalue) -> bool {
        match rvalue {
            LirRvalue::Use(operand) => self.is_simple_int_operand(function, operand),
            _ => false,
        }
    }

    pub(super) fn emit_simple_int_rvalue(
        &self,
        function: &LirFunction,
        rvalue: &LirRvalue,
        dst: &str,
        cx: &mut LirFunctionContext,
    ) -> Result<(), CompileError> {
        let LirRvalue::Use(operand) = rvalue else {
            return Err(CompileError::new("internal error: not a simple int rvalue"));
        };
        self.emit_simple_int_operand(function, operand, dst, cx)
    }

    pub(super) fn emit_operand(
        &self,
        program: &LirProgram,
        function: &LirFunction,
        operand: &LirOperand,
        expected: MirType,
        cx: &mut LirFunctionContext,
    ) -> Result<(), CompileError> {
        match operand {
            LirOperand::Const(value) => {
                self.emit_const(*value, expected, cx);
                Ok(())
            }
            LirOperand::Copy(place) | LirOperand::Move(place) => {
                self.emit_place_value(program, function, place, expected, cx)
            }
        }
    }

    pub(super) fn emit_const(
        &self,
        value: ConstValue,
        expected: MirType,
        cx: &mut LirFunctionContext,
    ) {
        match expected {
            MirType::I32 | MirType::Pointer { .. } => {
                cx.line(format!("\tli t0, {}", value.to_i32()));
            }
            MirType::F32 => match value {
                ConstValue::F32(bits) => {
                    cx.line(format!("\tli t0, {}", bits as i32));
                    cx.line("\tfmv.w.x ft0, t0");
                }
                ConstValue::I32(value) => {
                    cx.line(format!("\tli t0, {value}"));
                    cx.line("\tfcvt.s.w ft0, t0");
                }
            },
            MirType::Void => {}
        }
    }
}
