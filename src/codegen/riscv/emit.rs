use crate::CompileOptions;
use crate::error::CompileError;
use crate::hir::symbol::{ParamSig, SymbolId};
use crate::hir::tree::GlobalInit;
use crate::hir::types::{ConstValue, ScalarType};
use crate::mir::{
    LocalDecl, LocalId, LocalKind, MirBinaryOp, MirFunction, MirProgram, MirType, MirUnaryOp,
    Operand, Place, Rvalue, Statement, Terminator,
};

use super::asm::{
    align_to, cleanup_asm_lines, emit_addi_or_li_add, emit_adjust_sp, emit_and_imm_or_li_and,
    emit_const_words, emit_load_double, emit_load_float, emit_load_reg, emit_load_word,
    emit_move_float_reg, emit_or_imm_or_li_or, emit_signed_div_pow2, emit_signed_rem_pow2,
    emit_store_double, emit_store_float, emit_store_reg, emit_store_word, emit_xor_imm_or_li_xor,
};
use super::frame::{FunctionContext, LocalSlot};
use super::machine::{PhysReg, RegClass};
use super::regalloc::allocate_function_registers;

struct BinaryArgs<'a> {
    op: MirBinaryOp,
    lhs: &'a Operand,
    rhs: &'a Operand,
    ty: ScalarType,
}

pub struct MirRiscvCodegen {
    options: CompileOptions,
}

impl MirRiscvCodegen {
    pub fn new(options: CompileOptions) -> Self {
        Self { options }
    }

    pub fn emit_program(self, program: &MirProgram) -> Result<String, CompileError> {
        let mut out = Vec::new();
        out.push("\t.option norelax".to_string());
        out.push("\t.text".to_string());
        for function in &program.functions {
            self.emit_function(program, function, &mut out)?;
        }

        if program
            .globals
            .iter()
            .any(|global| matches!(global.init, GlobalInit::ConstWords(_)))
        {
            out.push("\t.data".to_string());
            for global in &program.globals {
                let GlobalInit::ConstWords(words) = &global.init else {
                    continue;
                };
                let name = symbol_name(program, global.symbol)?;
                let bytes = global
                    .object
                    .as_ref()
                    .map(|object| object.element_count() as i64 * 4)
                    .unwrap_or(4);
                out.push(format!("\t.globl {name}"));
                out.push(format!("\t.p2align {}", if bytes >= 8 { 3 } else { 2 }));
                out.push(format!("{name}:"));
                emit_const_words(&mut out, words);
            }
        }

        if program
            .globals
            .iter()
            .any(|global| matches!(global.init, GlobalInit::Zero))
        {
            out.push("\t.bss".to_string());
            for global in &program.globals {
                if !matches!(global.init, GlobalInit::Zero) {
                    continue;
                }
                let name = symbol_name(program, global.symbol)?;
                let bytes = global
                    .object
                    .as_ref()
                    .map(|object| object.element_count() as i64 * 4)
                    .unwrap_or(4);
                out.push(format!("\t.globl {name}"));
                out.push(format!("\t.p2align {}", if bytes >= 8 { 3 } else { 2 }));
                out.push(format!("{name}:"));
                out.push(format!("\t.zero {bytes}"));
            }
        }

        let _ = self.options.optimize;
        Ok(cleanup_asm_lines(out).join("\n") + "\n")
    }

    fn emit_function(
        &self,
        program: &MirProgram,
        function: &MirFunction,
        out: &mut Vec<String>,
    ) -> Result<(), CompileError> {
        let name = symbol_name(program, function.symbol)?;
        let reg_assignments = allocate_function_registers(function);
        let mut cx = FunctionContext::new(&name, reg_assignments);
        self.bind_locals(function, &mut cx);
        let frame_size = align_to(cx.stack_used, 16);

        out.push(format!("\t.globl {name}"));
        out.push(format!("\t.type {name}, @function"));
        out.push(format!("{name}:"));
        emit_adjust_sp(out, -frame_size);
        emit_store_reg(out, "ra", "sp", frame_size - 8, "t6");
        emit_store_reg(out, "s0", "sp", frame_size - 16, "t6");
        emit_addi_or_li_add(out, "s0", "sp", frame_size, "t6");
        for (reg, offset) in &cx.saved_int_offsets {
            emit_store_reg(out, reg.name(), "s0", *offset, "t6");
        }
        for (reg, offset) in &cx.saved_float_offsets {
            emit_store_double(out, reg.name(), "s0", *offset, "t6");
        }
        self.store_params(function, &cx, out)?;
        for (block_id, block) in function.blocks.iter() {
            cx.line(format!("{}:", cx.block_label(block_id)));
            for statement in &block.statements {
                self.emit_statement(program, function, statement, &mut cx)?;
            }
            self.emit_terminator(program, function, &block.terminator, &mut cx)?;
        }
        cx.line(format!("{}:", cx.epilogue_label));

        out.extend(cx.asm.iter().cloned());
        for (reg, offset) in &cx.saved_float_offsets {
            emit_load_double(out, reg.name(), "s0", *offset, "t6");
        }
        for (reg, offset) in &cx.saved_int_offsets {
            emit_load_reg(out, reg.name(), "s0", *offset, "t6");
        }
        emit_load_reg(out, "ra", "s0", -8, "t6");
        emit_load_reg(out, "s0", "s0", -16, "t6");
        emit_adjust_sp(out, frame_size);
        out.push("\tret".to_string());
        out.push(format!("\t.size {name}, .-{name}"));
        Ok(())
    }

    fn bind_locals(&self, function: &MirFunction, cx: &mut FunctionContext) {
        for (id, local) in function.locals.iter() {
            if cx.allocated_reg(id).is_some() {
                continue;
            }
            let bytes = local_size(local);
            let offset = cx.alloc(bytes, 8);
            cx.local_slots.insert(
                id.raw(),
                LocalSlot {
                    offset,
                    ty: local.ty,
                    bytes,
                },
            );
        }
    }

    fn store_params(
        &self,
        function: &MirFunction,
        cx: &FunctionContext,
        out: &mut Vec<String>,
    ) -> Result<(), CompileError> {
        let params = function
            .locals
            .iter()
            .filter(|(_, local)| local.kind == LocalKind::Param)
            .collect::<Vec<_>>();
        let mut int_index = 0usize;
        let mut float_index = 0usize;
        let mut stack_index = 0usize;
        for (index, (local_id, local)) in params.iter().enumerate() {
            let sig =
                function.sig.params.get(index).ok_or_else(|| {
                    CompileError::new("internal error: missing MIR parameter sig")
                })?;
            let ty = param_mir_type(sig);
            match ty {
                MirType::F32 => {
                    let allocated = cx.allocated_reg(*local_id);
                    if float_index < 8 {
                        let src = format!("fa{float_index}");
                        if let Some(reg) = allocated {
                            emit_move_float_reg(out, reg.name(), &src);
                        } else {
                            let slot = cx.slot(*local_id)?;
                            emit_store_float(out, &src, "s0", slot.offset, "t6");
                        }
                    } else {
                        emit_load_float(out, "ft0", "s0", (stack_index * 8) as i64, "t6");
                        if let Some(reg) = allocated {
                            emit_move_float_reg(out, reg.name(), "ft0");
                        } else {
                            let slot = cx.slot(*local_id)?;
                            emit_store_float(out, "ft0", "s0", slot.offset, "t6");
                        }
                        stack_index += 1;
                    }
                    float_index += 1;
                }
                MirType::I32 | MirType::Pointer { .. } => {
                    let allocated = cx.allocated_reg(*local_id);
                    if int_index < 8 {
                        let src = format!("a{int_index}");
                        if let Some(reg) = allocated {
                            out.push(format!("\tmv {}, {src}", reg.name()));
                        } else {
                            let slot = cx.slot(*local_id)?;
                            self.store_int_reg_to_slot(out, &src, slot, local.ty);
                        }
                    } else {
                        emit_load_reg(out, "t0", "s0", (stack_index * 8) as i64, "t6");
                        if let Some(reg) = allocated {
                            out.push(format!("\tmv {}, t0", reg.name()));
                        } else {
                            let slot = cx.slot(*local_id)?;
                            self.store_int_reg_to_slot(out, "t0", slot, local.ty);
                        }
                        stack_index += 1;
                    }
                    int_index += 1;
                }
                MirType::Void => {}
            }
        }
        Ok(())
    }

    fn emit_statement(
        &self,
        program: &MirProgram,
        function: &MirFunction,
        statement: &Statement,
        cx: &mut FunctionContext,
    ) -> Result<(), CompileError> {
        match statement {
            Statement::Assign { place, rvalue } => {
                let ty = self.place_type(program, function, place, cx)?;
                self.emit_rvalue(program, function, rvalue, ty, cx)?;
                self.emit_store_place(program, function, place, ty, cx)
            }
            Statement::Store { address, value, ty } => {
                self.emit_operand(program, function, value, scalar_mir_type(*ty), cx)?;
                self.preserve_value_for_address(*ty, cx);
                self.emit_operand(
                    program,
                    function,
                    address,
                    MirType::Pointer { pointee: *ty },
                    cx,
                )?;
                cx.line("\tmv t3, t0");
                self.restore_value_after_address(*ty, cx);
                self.emit_store_value_to_addr(*ty, "t3", cx);
                Ok(())
            }
            Statement::ZeroInit {
                place,
                elements,
                element,
            } => {
                self.emit_place_addr(program, function, place, cx)?;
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

    fn emit_terminator(
        &self,
        program: &MirProgram,
        function: &MirFunction,
        terminator: &Terminator,
        cx: &mut FunctionContext,
    ) -> Result<(), CompileError> {
        match terminator {
            Terminator::Goto(target) => {
                cx.line(format!("\tj {}", cx.block_label(*target)));
                Ok(())
            }
            Terminator::SwitchBool {
                discr,
                false_target,
                true_target,
            } => {
                self.emit_operand(program, function, discr, MirType::I32, cx)?;
                cx.line(format!("\tbeqz t0, {}", cx.block_label(*false_target)));
                cx.line(format!("\tj {}", cx.block_label(*true_target)));
                Ok(())
            }
            Terminator::Call {
                callee,
                args,
                destination,
                target,
            } => {
                self.emit_call(program, function, *callee, args, destination.as_ref(), cx)?;
                cx.line(format!("\tj {}", cx.block_label(*target)));
                Ok(())
            }
            Terminator::Return(Some(value)) => {
                let ret_ty = MirType::from_hir(function.sig.ret);
                self.emit_operand(program, function, value, ret_ty, cx)?;
                match ret_ty {
                    MirType::I32 | MirType::Pointer { .. } => cx.line("\tmv a0, t0"),
                    MirType::F32 => cx.line("\tfsgnj.s fa0, ft0, ft0"),
                    MirType::Void => {}
                }
                cx.line(format!("\tj {}", cx.epilogue_label));
                Ok(())
            }
            Terminator::Return(None) => {
                cx.line(format!("\tj {}", cx.epilogue_label));
                Ok(())
            }
            Terminator::Unreachable => Ok(()),
        }
    }

    fn emit_call(
        &self,
        program: &MirProgram,
        function: &MirFunction,
        callee: SymbolId,
        args: &[Operand],
        destination: Option<&Place>,
        cx: &mut FunctionContext,
    ) -> Result<(), CompileError> {
        let symbol = program
            .symbols
            .get(callee)
            .ok_or_else(|| CompileError::new("internal error: invalid call symbol"))?;
        let sig = symbol
            .signature
            .as_ref()
            .ok_or_else(|| CompileError::new("internal error: missing call signature"))?;
        let mut arg_tys = Vec::new();
        for (index, arg) in args.iter().enumerate() {
            let ty = sig
                .params
                .get(index)
                .map(param_mir_type)
                .unwrap_or(MirType::I32);
            self.emit_operand(program, function, arg, ty, cx)?;
            self.push_value(ty, cx);
            arg_tys.push(ty);
        }

        let temp_bytes = (args.len() * 8) as i64;
        let call_area = align_to((stack_call_arg_count(&arg_tys) * 8) as i64, 16);
        let pad = (16 - ((temp_bytes + call_area) % 16)) % 16;
        if pad > 0 {
            emit_adjust_sp(&mut cx.asm, -pad);
        }
        if call_area > 0 {
            emit_adjust_sp(&mut cx.asm, -call_area);
        }

        let mut int_index = 0usize;
        let mut float_index = 0usize;
        let mut stack_index = 0usize;
        for (index, ty) in arg_tys.iter().copied().enumerate() {
            let offset = call_area + pad + ((args.len() - 1 - index) * 8) as i64;
            match ty {
                MirType::F32 => {
                    if float_index < 8 {
                        emit_load_float(
                            &mut cx.asm,
                            &format!("fa{float_index}"),
                            "sp",
                            offset,
                            "t6",
                        );
                    } else {
                        emit_load_float(&mut cx.asm, "ft0", "sp", offset, "t6");
                        emit_store_float(&mut cx.asm, "ft0", "sp", (stack_index * 8) as i64, "t6");
                        stack_index += 1;
                    }
                    float_index += 1;
                }
                MirType::I32 | MirType::Pointer { .. } => {
                    if int_index < 8 {
                        emit_load_reg(&mut cx.asm, &format!("a{int_index}"), "sp", offset, "t6");
                    } else {
                        emit_load_reg(&mut cx.asm, "t0", "sp", offset, "t6");
                        emit_store_reg(&mut cx.asm, "t0", "sp", (stack_index * 8) as i64, "t6");
                        stack_index += 1;
                    }
                    int_index += 1;
                }
                MirType::Void => {}
            }
        }

        cx.line(format!("\tcall {}", runtime_name(&symbol.name)));
        let cleanup = temp_bytes + call_area + pad;
        if cleanup > 0 {
            emit_adjust_sp(&mut cx.asm, cleanup);
        }

        if let Some(destination) = destination {
            let ret_ty = MirType::from_hir(sig.ret);
            match ret_ty {
                MirType::I32 | MirType::Pointer { .. } => cx.line("\tmv t0, a0"),
                MirType::F32 => cx.line("\tfsgnj.s ft0, fa0, fa0"),
                MirType::Void => return Ok(()),
            }
            self.emit_store_place(program, function, destination, ret_ty, cx)?;
        }
        Ok(())
    }

    fn emit_rvalue(
        &self,
        program: &MirProgram,
        function: &MirFunction,
        rvalue: &Rvalue,
        expected: MirType,
        cx: &mut FunctionContext,
    ) -> Result<(), CompileError> {
        match rvalue {
            Rvalue::Use(operand) => self.emit_operand(program, function, operand, expected, cx),
            Rvalue::Unary { op, arg, ty } => {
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
            Rvalue::Binary { op, lhs, rhs, ty } => self.emit_binary(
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
            Rvalue::Cast { arg, from, to } => {
                self.emit_operand(program, function, arg, scalar_mir_type(*from), cx)?;
                self.convert_value(*from, *to, cx);
                Ok(())
            }
            Rvalue::AddressOf(place) => self.emit_place_addr(program, function, place, cx),
            Rvalue::Load(place) => {
                self.emit_place_addr(program, function, place, cx)?;
                self.emit_load_from_addr(expected, cx);
                Ok(())
            }
        }
    }

    fn emit_binary(
        &self,
        program: &MirProgram,
        function: &MirFunction,
        args: BinaryArgs<'_>,
        cx: &mut FunctionContext,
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
        self.emit_operand(program, function, lhs, mir_ty, cx)?;
        if ty == ScalarType::I32 && self.is_simple_int_operand(function, rhs) {
            cx.line("\tmv t1, t0");
            self.emit_simple_int_operand(function, rhs, "t0", cx)?;
            self.emit_i32_binary_from_regs(op, cx)?;
            return Ok(());
        }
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

    fn emit_i32_const_rhs_binary(
        &self,
        program: &MirProgram,
        function: &MirFunction,
        op: MirBinaryOp,
        lhs: &Operand,
        rhs: &Operand,
        cx: &mut FunctionContext,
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

    fn emit_i32_const_lhs_binary(
        &self,
        program: &MirProgram,
        function: &MirFunction,
        op: MirBinaryOp,
        lhs: &Operand,
        rhs: &Operand,
        cx: &mut FunctionContext,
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

    fn emit_i32_binary_from_regs(
        &self,
        op: MirBinaryOp,
        cx: &mut FunctionContext,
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

    fn is_simple_int_operand(&self, function: &MirFunction, operand: &Operand) -> bool {
        match operand {
            Operand::Const(_) => true,
            Operand::Copy(place) | Operand::Move(place) => {
                let Place::Local(local) = place.as_ref() else {
                    return false;
                };
                function
                    .locals
                    .get(*local)
                    .is_none_or(|local| local.object.is_none())
            }
        }
    }

    fn emit_simple_int_operand(
        &self,
        function: &MirFunction,
        operand: &Operand,
        dst: &str,
        cx: &mut FunctionContext,
    ) -> Result<(), CompileError> {
        match operand {
            Operand::Const(value) => {
                cx.line(format!("\tli {dst}, {}", value.to_i32()));
                Ok(())
            }
            Operand::Copy(place) | Operand::Move(place) => {
                let Place::Local(local) = place.as_ref() else {
                    return Err(CompileError::new(
                        "internal error: complex operand used in simple integer path",
                    ));
                };
                if function
                    .locals
                    .get(*local)
                    .is_some_and(|local| local.object.is_some())
                {
                    return Err(CompileError::new(
                        "internal error: object local used in simple integer path",
                    ));
                }
                self.emit_simple_int_local(*local, dst, cx)
            }
        }
    }

    fn emit_simple_int_local(
        &self,
        local: LocalId,
        dst: &str,
        cx: &mut FunctionContext,
    ) -> Result<(), CompileError> {
        if let Some(reg) = cx.allocated_reg(local) {
            if reg.class() != RegClass::Int {
                return Err(CompileError::new(
                    "internal error: non-integer register used as an integer value",
                ));
            }
            cx.line(format!("\tmv {dst}, {}", reg.name()));
            return Ok(());
        }

        let slot = cx.slot(local)?;
        let ty = slot.ty;
        let offset = slot.offset;
        match ty {
            MirType::I32 => emit_load_word(&mut cx.asm, dst, "s0", offset, "t6"),
            MirType::Pointer { .. } => emit_load_reg(&mut cx.asm, dst, "s0", offset, "t6"),
            MirType::F32 | MirType::Void => {
                return Err(CompileError::new(
                    "internal error: non-integer local used as an integer value",
                ));
            }
        }
        Ok(())
    }

    fn emit_operand(
        &self,
        program: &MirProgram,
        function: &MirFunction,
        operand: &Operand,
        expected: MirType,
        cx: &mut FunctionContext,
    ) -> Result<(), CompileError> {
        match operand {
            Operand::Const(value) => {
                self.emit_const(*value, expected, cx);
                Ok(())
            }
            Operand::Copy(place) | Operand::Move(place) => {
                self.emit_place_value(program, function, place, expected, cx)
            }
        }
    }

    fn emit_const(&self, value: ConstValue, expected: MirType, cx: &mut FunctionContext) {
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

    fn emit_place_value(
        &self,
        program: &MirProgram,
        function: &MirFunction,
        place: &Place,
        expected: MirType,
        cx: &mut FunctionContext,
    ) -> Result<(), CompileError> {
        if let Place::Local(local) = place {
            if let Some(reg) = cx.allocated_reg(*local) {
                self.emit_reg_to_value(expected, reg, cx);
                return Ok(());
            }
        }
        if matches!(expected, MirType::Pointer { .. })
            && self.place_is_object(function, place, cx)?
        {
            return self.emit_place_addr(program, function, place, cx);
        }
        if let Place::Local(local) = place {
            let slot = cx.slot(*local)?.clone();
            self.emit_load_slot_to_value(&slot, expected, cx);
            return Ok(());
        }
        self.emit_place_addr(program, function, place, cx)?;
        self.emit_load_from_addr(expected, cx);
        Ok(())
    }

    fn emit_store_place(
        &self,
        program: &MirProgram,
        function: &MirFunction,
        place: &Place,
        ty: MirType,
        cx: &mut FunctionContext,
    ) -> Result<(), CompileError> {
        if let Place::Local(local) = place {
            if let Some(reg) = cx.allocated_reg(*local) {
                self.emit_value_to_reg(ty, reg, cx);
                return Ok(());
            }
            if function
                .locals
                .get(*local)
                .is_none_or(|local| local.object.is_none())
            {
                let slot = cx.slot(*local)?.clone();
                self.emit_store_value_to_slot(&slot, ty, cx);
                return Ok(());
            }
        }
        self.preserve_value_for_address_type(ty, cx);
        self.emit_place_addr(program, function, place, cx)?;
        cx.line("\tmv t3, t0");
        self.restore_value_after_address_type(ty, cx);
        match ty {
            MirType::I32 => cx.line("\tsw t0, 0(t3)"),
            MirType::Pointer { .. } => cx.line("\tsd t0, 0(t3)"),
            MirType::F32 => cx.line("\tfsw ft0, 0(t3)"),
            MirType::Void => {}
        }
        Ok(())
    }

    fn preserve_value_for_address(&self, ty: ScalarType, cx: &mut FunctionContext) {
        if ty == ScalarType::I32 {
            cx.line("\tmv t2, t0");
        }
    }

    fn restore_value_after_address(&self, ty: ScalarType, cx: &mut FunctionContext) {
        if ty == ScalarType::I32 {
            cx.line("\tmv t0, t2");
        }
    }

    fn preserve_value_for_address_type(&self, ty: MirType, cx: &mut FunctionContext) {
        if matches!(ty, MirType::I32 | MirType::Pointer { .. }) {
            cx.line("\tmv t2, t0");
        }
    }

    fn restore_value_after_address_type(&self, ty: MirType, cx: &mut FunctionContext) {
        if matches!(ty, MirType::I32 | MirType::Pointer { .. }) {
            cx.line("\tmv t0, t2");
        }
    }

    fn emit_place_addr(
        &self,
        program: &MirProgram,
        function: &MirFunction,
        place: &Place,
        cx: &mut FunctionContext,
    ) -> Result<(), CompileError> {
        match place {
            Place::Local(local) => {
                if cx.allocated_reg(*local).is_some() {
                    return Err(CompileError::new(
                        "internal error: register local unexpectedly needs an address",
                    ));
                }
                let offset = cx.slot(*local)?.offset;
                emit_addi_or_li_add(&mut cx.asm, "t0", "s0", offset, "t6");
                Ok(())
            }
            Place::Global(symbol) => {
                cx.line(format!("\tla t0, {}", symbol_name(program, *symbol)?));
                Ok(())
            }
            Place::Deref(local) => {
                self.emit_local_int_value(*local, "t0", cx)?;
                Ok(())
            }
            Place::Index {
                base,
                index,
                stride,
                ..
            } => {
                if self.is_simple_int_operand(function, index) {
                    self.emit_place_addr(program, function, base, cx)?;
                    cx.line("\tmv t5, t0");
                    self.emit_simple_int_operand(function, index, "t0", cx)?;
                    self.emit_scale_index(*stride, cx);
                    cx.line("\tadd t0, t5, t0");
                } else {
                    self.emit_place_addr(program, function, base, cx)?;
                    cx.line("\taddi sp, sp, -8");
                    cx.line("\tsd t0, 0(sp)");
                    self.emit_operand(program, function, index, MirType::I32, cx)?;
                    cx.line("\tld t3, 0(sp)");
                    cx.line("\taddi sp, sp, 8");
                    self.emit_scale_index(*stride, cx);
                    cx.line("\tadd t0, t3, t0");
                }
                Ok(())
            }
        }
    }

    fn emit_scale_index(&self, stride: usize, cx: &mut FunctionContext) {
        let byte_stride = (stride as i64) * 4;
        if byte_stride > 0 && (byte_stride & (byte_stride - 1)) == 0 {
            cx.line(format!("\tslli t0, t0, {}", byte_stride.trailing_zeros()));
        } else {
            cx.line(format!("\tli t4, {byte_stride}"));
            cx.line("\tmul t0, t0, t4");
        }
    }

    fn emit_load_from_addr(&self, ty: MirType, cx: &mut FunctionContext) {
        match ty {
            MirType::I32 => cx.line("\tlw t0, 0(t0)"),
            MirType::Pointer { .. } => cx.line("\tld t0, 0(t0)"),
            MirType::F32 => cx.line("\tflw ft0, 0(t0)"),
            MirType::Void => {}
        }
    }

    fn emit_load_slot_to_value(&self, slot: &LocalSlot, ty: MirType, cx: &mut FunctionContext) {
        match ty {
            MirType::I32 => emit_load_word(&mut cx.asm, "t0", "s0", slot.offset, "t6"),
            MirType::Pointer { .. } => emit_load_reg(&mut cx.asm, "t0", "s0", slot.offset, "t6"),
            MirType::F32 => emit_load_float(&mut cx.asm, "ft0", "s0", slot.offset, "t6"),
            MirType::Void => {}
        }
    }

    fn emit_store_value_to_slot(&self, slot: &LocalSlot, ty: MirType, cx: &mut FunctionContext) {
        match ty {
            MirType::I32 => emit_store_word(&mut cx.asm, "t0", "s0", slot.offset, "t6"),
            MirType::Pointer { .. } => emit_store_reg(&mut cx.asm, "t0", "s0", slot.offset, "t6"),
            MirType::F32 => emit_store_float(&mut cx.asm, "ft0", "s0", slot.offset, "t6"),
            MirType::Void => {}
        }
    }

    fn emit_store_value_to_addr(&self, ty: ScalarType, addr: &str, cx: &mut FunctionContext) {
        match ty {
            ScalarType::I32 => cx.line(format!("\tsw t0, 0({addr})")),
            ScalarType::F32 => cx.line(format!("\tfsw ft0, 0({addr})")),
        }
    }

    fn emit_truth_from_reg(&self, ty: ScalarType, cx: &mut FunctionContext) {
        match ty {
            ScalarType::I32 => cx.line("\tsnez t0, t0"),
            ScalarType::F32 => {
                cx.line("\tfcvt.s.w ft1, zero");
                cx.line("\tfeq.s t0, ft0, ft1");
                cx.line("\tseqz t0, t0");
            }
        }
    }

    fn convert_value(&self, source: ScalarType, target: ScalarType, cx: &mut FunctionContext) {
        match (source, target) {
            (ScalarType::I32, ScalarType::F32) => cx.line("\tfcvt.s.w ft0, t0"),
            (ScalarType::F32, ScalarType::I32) => cx.line("\tfcvt.w.s t0, ft0, rtz"),
            _ => {}
        }
    }

    fn push_value(&self, ty: MirType, cx: &mut FunctionContext) {
        cx.line("\taddi sp, sp, -8");
        match ty {
            MirType::F32 => cx.line("\tfsw ft0, 0(sp)"),
            MirType::I32 | MirType::Pointer { .. } => cx.line("\tsd t0, 0(sp)"),
            MirType::Void => {}
        }
    }

    fn pop_lhs_value(&self, ty: MirType, cx: &mut FunctionContext) {
        match ty {
            MirType::F32 => cx.line("\tflw ft1, 0(sp)"),
            MirType::I32 | MirType::Pointer { .. } => cx.line("\tld t1, 0(sp)"),
            MirType::Void => {}
        }
        cx.line("\taddi sp, sp, 8");
    }

    fn emit_reg_to_value(&self, ty: MirType, reg: PhysReg, cx: &mut FunctionContext) {
        match ty {
            MirType::F32 => emit_move_float_reg(&mut cx.asm, "ft0", reg.name()),
            MirType::I32 | MirType::Pointer { .. } => {
                cx.line(format!("\tmv t0, {}", reg.name()));
            }
            MirType::Void => {}
        }
    }

    fn emit_value_to_reg(&self, ty: MirType, reg: PhysReg, cx: &mut FunctionContext) {
        match ty {
            MirType::F32 => emit_move_float_reg(&mut cx.asm, reg.name(), "ft0"),
            MirType::I32 | MirType::Pointer { .. } => {
                cx.line(format!("\tmv {}, t0", reg.name()));
            }
            MirType::Void => {}
        }
    }

    fn emit_local_int_value(
        &self,
        local: LocalId,
        dst: &str,
        cx: &mut FunctionContext,
    ) -> Result<(), CompileError> {
        if let Some(reg) = cx.allocated_reg(local) {
            if reg.class() != RegClass::Int {
                return Err(CompileError::new(
                    "internal error: non-integer register used as an address",
                ));
            }
            cx.line(format!("\tmv {dst}, {}", reg.name()));
        } else {
            let offset = cx.slot(local)?.offset;
            emit_load_reg(&mut cx.asm, dst, "s0", offset, "t6");
        }
        Ok(())
    }

    fn store_int_reg_to_slot(
        &self,
        out: &mut Vec<String>,
        reg: &str,
        slot: &LocalSlot,
        ty: MirType,
    ) {
        if matches!(ty, MirType::Pointer { .. }) || slot.bytes >= 8 {
            emit_store_reg(out, reg, "s0", slot.offset, "t6");
        } else {
            emit_store_word(out, reg, "s0", slot.offset, "t6");
        }
    }

    fn place_type(
        &self,
        program: &MirProgram,
        function: &MirFunction,
        place: &Place,
        cx: &FunctionContext,
    ) -> Result<MirType, CompileError> {
        match place {
            Place::Local(local) => {
                if let Some(local) = function.locals.get(*local) {
                    Ok(local.ty)
                } else {
                    Ok(cx.slot(*local)?.ty)
                }
            }
            Place::Global(symbol) => {
                let symbol = program
                    .symbols
                    .get(*symbol)
                    .ok_or_else(|| CompileError::new("internal error: invalid global symbol"))?;
                Ok(MirType::from_hir(symbol.ty))
            }
            Place::Deref(local) => match cx.slot(*local)?.ty {
                MirType::Pointer { pointee } => Ok(scalar_mir_type(pointee)),
                other => Ok(other),
            },
            Place::Index { element, .. } => Ok(scalar_mir_type(*element)),
        }
    }

    fn place_is_object(
        &self,
        function: &MirFunction,
        place: &Place,
        cx: &FunctionContext,
    ) -> Result<bool, CompileError> {
        match place {
            Place::Local(local) => Ok(function.locals.get(*local).is_some_and(|local| {
                local.object.is_some() && !matches!(local.ty, MirType::Pointer { .. })
            })),
            Place::Global(symbol) => Ok(function.symbol != *symbol),
            Place::Deref(_) | Place::Index { .. } => {
                let _ = cx;
                Ok(false)
            }
        }
    }
}

fn local_size(local: &LocalDecl) -> i64 {
    if matches!(local.ty, MirType::Pointer { .. }) {
        return 8;
    }
    if let Some(object) = &local.object {
        return (object.element_count() as i64 * 4).max(4);
    }
    match local.ty {
        MirType::Void => 0,
        MirType::I32 | MirType::F32 => 4,
        MirType::Pointer { .. } => 8,
    }
}

fn param_mir_type(param: &ParamSig) -> MirType {
    MirType::from_hir(param.ty)
}

fn scalar_mir_type(ty: ScalarType) -> MirType {
    match ty {
        ScalarType::I32 => MirType::I32,
        ScalarType::F32 => MirType::F32,
    }
}

fn stack_call_arg_count(arg_tys: &[MirType]) -> usize {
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

fn runtime_name(name: &str) -> &str {
    match name {
        "starttime" => "_sysy_starttime",
        "stoptime" => "_sysy_stoptime",
        _ => name,
    }
}

fn symbol_name(program: &MirProgram, id: SymbolId) -> Result<String, CompileError> {
    program
        .symbols
        .get(id)
        .map(|symbol| symbol.name.clone())
        .ok_or_else(|| CompileError::new("internal error: invalid symbol id"))
}

fn const_positive_power_of_two(operand: &Operand) -> Option<i32> {
    let Operand::Const(value) = operand else {
        return None;
    };
    let value = value.to_i32();
    if value > 0 && (value & (value - 1)) == 0 {
        Some(value)
    } else {
        None
    }
}

fn const_i32(operand: &Operand) -> Option<i32> {
    let Operand::Const(value) = operand else {
        return None;
    };
    Some(value.to_i32())
}

fn is_imm12_i32(value: i32) -> bool {
    is_imm12_i64(i64::from(value))
}

fn is_imm12_i64(value: i64) -> bool {
    (-2048..=2047).contains(&value)
}

fn can_strength_reduce_i32_mul(value: i32) -> bool {
    matches!(value, -1..=1) || (value > 0 && value.count_ones() <= 2)
}

fn emit_i32_mul_const(value: i32, cx: &mut FunctionContext) {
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
