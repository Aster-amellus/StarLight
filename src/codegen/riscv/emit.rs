use std::collections::HashMap;

use crate::CompileOptions;
use crate::error::CompileError;
use crate::hir::symbol::{ParamSig, SymbolId};
use crate::hir::tree::GlobalInit;
use crate::hir::types::{ConstValue, ScalarType};
use crate::mir::{
    BasicBlockId, LocalDecl, LocalId, LocalKind, MirBinaryOp, MirFunction, MirProgram, MirType,
    MirUnaryOp, Operand, Place, Rvalue, Statement, Terminator,
};

use super::machine::{PhysReg, RegClass, RegisterAssignments};
use super::regalloc::allocate_function_registers;

#[derive(Debug, Clone)]
struct LocalSlot {
    offset: i64,
    ty: MirType,
    bytes: i64,
}

#[derive(Debug)]
struct FunctionContext {
    asm: Vec<String>,
    local_slots: HashMap<u32, LocalSlot>,
    stack_used: i64,
    label_base: String,
    epilogue_label: String,
    reg_assignments: RegisterAssignments,
    saved_int_offsets: Vec<(PhysReg, i64)>,
    saved_float_offsets: Vec<(PhysReg, i64)>,
}

struct BinaryArgs<'a> {
    op: MirBinaryOp,
    lhs: &'a Operand,
    rhs: &'a Operand,
    ty: ScalarType,
}

impl FunctionContext {
    fn new(function_name: &str, reg_assignments: RegisterAssignments) -> Self {
        let mut stack_used = 16;
        let mut saved_int_offsets = Vec::new();
        for reg in reg_assignments.used_int_regs() {
            stack_used += 8;
            saved_int_offsets.push((*reg, -stack_used));
        }
        let mut saved_float_offsets = Vec::new();
        for reg in reg_assignments.used_float_regs() {
            stack_used += 8;
            saved_float_offsets.push((*reg, -stack_used));
        }
        Self {
            asm: Vec::new(),
            local_slots: HashMap::new(),
            stack_used,
            label_base: function_name.to_string(),
            epilogue_label: format!(".L_{function_name}_epilogue"),
            reg_assignments,
            saved_int_offsets,
            saved_float_offsets,
        }
    }

    fn line(&mut self, text: impl Into<String>) {
        self.asm.push(text.into());
    }

    fn block_label(&self, block: BasicBlockId) -> String {
        format!(".L_{}_bb{}", self.label_base, block.raw())
    }

    fn alloc(&mut self, bytes: i64, align: i64) -> i64 {
        self.stack_used = align_to(self.stack_used, align);
        self.stack_used += align_to(bytes, align);
        -self.stack_used
    }

    fn slot(&self, local: LocalId) -> Result<&LocalSlot, CompileError> {
        self.local_slots
            .get(&local.raw())
            .ok_or_else(|| CompileError::new("internal error: missing MIR local slot"))
    }

    fn allocated_reg(&self, local: LocalId) -> Option<PhysReg> {
        self.reg_assignments.get(local)
    }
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

        if !program.globals.is_empty() {
            out.push("\t.data".to_string());
            for global in &program.globals {
                let name = symbol_name(program, global.symbol)?;
                let bytes = global
                    .object
                    .as_ref()
                    .map(|object| object.element_count() as i64 * 4)
                    .unwrap_or(4);
                out.push(format!("\t.globl {name}"));
                out.push(format!("\t.p2align {}", if bytes >= 8 { 3 } else { 2 }));
                out.push(format!("{name}:"));
                match &global.init {
                    GlobalInit::Zero => out.push(format!("\t.zero {bytes}")),
                    GlobalInit::ConstWords(words) => {
                        for value in words {
                            out.push(format!("\t.word 0x{value:08x}"));
                        }
                    }
                }
            }
        }

        let _ = self.options.optimize;
        Ok(out.join("\n") + "\n")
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
                self.push_value(scalar_mir_type(*ty), cx);
                self.emit_operand(
                    program,
                    function,
                    address,
                    MirType::Pointer { pointee: *ty },
                    cx,
                )?;
                cx.line("\tmv t3, t0");
                self.pop_value(scalar_mir_type(*ty), cx);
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
                        self.emit_truth_from_reg(*ty, cx);
                        cx.line("\tseqz t0, t0");
                        cx.line("\tandi t0, t0, 1");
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
            MirBinaryOp::And | MirBinaryOp::Or => {
                return Err(CompileError::new(
                    "internal error: short-circuit op should be lowered to blocks",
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
        }
        self.push_value(ty, cx);
        self.emit_place_addr(program, function, place, cx)?;
        cx.line("\tmv t3, t0");
        self.pop_value(ty, cx);
        match ty {
            MirType::I32 => cx.line("\tsw t0, 0(t3)"),
            MirType::Pointer { .. } => cx.line("\tsd t0, 0(t3)"),
            MirType::F32 => cx.line("\tfsw ft0, 0(t3)"),
            MirType::Void => {}
        }
        Ok(())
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
                self.emit_place_addr(program, function, base, cx)?;
                cx.line("\taddi sp, sp, -8");
                cx.line("\tsd t0, 0(sp)");
                self.emit_operand(program, function, index, MirType::I32, cx)?;
                cx.line("\tld t3, 0(sp)");
                cx.line("\taddi sp, sp, 8");
                cx.line(format!("\tli t4, {}", (*stride as i64) * 4));
                cx.line("\tmul t0, t0, t4");
                cx.line("\tadd t0, t3, t0");
                Ok(())
            }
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

    fn pop_value(&self, ty: MirType, cx: &mut FunctionContext) {
        match ty {
            MirType::F32 => cx.line("\tflw ft0, 0(sp)"),
            MirType::I32 | MirType::Pointer { .. } => cx.line("\tld t0, 0(sp)"),
            MirType::Void => {}
        }
        cx.line("\taddi sp, sp, 8");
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

fn align_to(value: i64, align: i64) -> i64 {
    ((value + align - 1) / align) * align
}

fn is_imm12(value: i64) -> bool {
    (-2048..=2047).contains(&value)
}

fn emit_addi_or_li_add(out: &mut Vec<String>, dst: &str, base: &str, imm: i64, tmp: &str) {
    if imm == 0 {
        out.push(format!("\tmv {dst}, {base}"));
    } else if is_imm12(imm) {
        out.push(format!("\taddi {dst}, {base}, {imm}"));
    } else {
        out.push(format!("\tli {tmp}, {imm}"));
        out.push(format!("\tadd {dst}, {base}, {tmp}"));
    }
}

fn emit_store_reg(out: &mut Vec<String>, src: &str, base: &str, offset: i64, tmp: &str) {
    if is_imm12(offset) {
        out.push(format!("\tsd {src}, {offset}({base})"));
    } else {
        out.push(format!("\tli {tmp}, {offset}"));
        out.push(format!("\tadd {tmp}, {base}, {tmp}"));
        out.push(format!("\tsd {src}, 0({tmp})"));
    }
}

fn emit_store_word(out: &mut Vec<String>, src: &str, base: &str, offset: i64, tmp: &str) {
    if is_imm12(offset) {
        out.push(format!("\tsw {src}, {offset}({base})"));
    } else {
        out.push(format!("\tli {tmp}, {offset}"));
        out.push(format!("\tadd {tmp}, {base}, {tmp}"));
        out.push(format!("\tsw {src}, 0({tmp})"));
    }
}

fn emit_load_reg(out: &mut Vec<String>, dst: &str, base: &str, offset: i64, tmp: &str) {
    if is_imm12(offset) {
        out.push(format!("\tld {dst}, {offset}({base})"));
    } else {
        out.push(format!("\tli {tmp}, {offset}"));
        out.push(format!("\tadd {tmp}, {base}, {tmp}"));
        out.push(format!("\tld {dst}, 0({tmp})"));
    }
}

fn emit_store_float(out: &mut Vec<String>, src: &str, base: &str, offset: i64, tmp: &str) {
    if is_imm12(offset) {
        out.push(format!("\tfsw {src}, {offset}({base})"));
    } else {
        out.push(format!("\tli {tmp}, {offset}"));
        out.push(format!("\tadd {tmp}, {base}, {tmp}"));
        out.push(format!("\tfsw {src}, 0({tmp})"));
    }
}

fn emit_load_float(out: &mut Vec<String>, dst: &str, base: &str, offset: i64, tmp: &str) {
    if is_imm12(offset) {
        out.push(format!("\tflw {dst}, {offset}({base})"));
    } else {
        out.push(format!("\tli {tmp}, {offset}"));
        out.push(format!("\tadd {tmp}, {base}, {tmp}"));
        out.push(format!("\tflw {dst}, 0({tmp})"));
    }
}

fn emit_store_double(out: &mut Vec<String>, src: &str, base: &str, offset: i64, tmp: &str) {
    if is_imm12(offset) {
        out.push(format!("\tfsd {src}, {offset}({base})"));
    } else {
        out.push(format!("\tli {tmp}, {offset}"));
        out.push(format!("\tadd {tmp}, {base}, {tmp}"));
        out.push(format!("\tfsd {src}, 0({tmp})"));
    }
}

fn emit_load_double(out: &mut Vec<String>, dst: &str, base: &str, offset: i64, tmp: &str) {
    if is_imm12(offset) {
        out.push(format!("\tfld {dst}, {offset}({base})"));
    } else {
        out.push(format!("\tli {tmp}, {offset}"));
        out.push(format!("\tadd {tmp}, {base}, {tmp}"));
        out.push(format!("\tfld {dst}, 0({tmp})"));
    }
}

fn emit_move_float_reg(out: &mut Vec<String>, dst: &str, src: &str) {
    out.push(format!("\tfsgnj.s {dst}, {src}, {src}"));
}

fn emit_adjust_sp(out: &mut Vec<String>, amount: i64) {
    if amount == 0 {
        return;
    }
    if is_imm12(amount) {
        out.push(format!("\taddi sp, sp, {amount}"));
    } else if amount < 0 {
        out.push(format!("\tli t6, {}", -amount));
        out.push("\tsub sp, sp, t6".to_string());
    } else {
        out.push(format!("\tli t6, {amount}"));
        out.push("\tadd sp, sp, t6".to_string());
    }
}
