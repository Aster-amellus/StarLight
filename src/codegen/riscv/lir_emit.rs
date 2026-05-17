use std::collections::BTreeMap;

use crate::CompileOptions;
use crate::error::CompileError;
use crate::hir::symbol::{ParamSig, SymbolId};
use crate::hir::tree::GlobalInit;
use crate::hir::types::{ConstValue, ScalarType};
use crate::lir::{
    FrameObjectId, LirBlock, LirBlockId, LirFunction, LirOperand, LirPlace, LirProgram, LirRvalue,
    LirStatement, LirTerminator, VRegId,
};
use crate::mir::{LocalKind, MirBinaryOp, MirType, MirUnaryOp};

use super::asm::{
    align_to, cleanup_asm_lines, emit_addi_or_li_add, emit_adjust_sp, emit_and_imm_or_li_and,
    emit_const_words, emit_load_double, emit_load_float, emit_load_reg, emit_load_word,
    emit_move_float_reg, emit_or_imm_or_li_or, emit_signed_div_pow2, emit_signed_rem_pow2,
    emit_store_double, emit_store_float, emit_store_reg, emit_store_word, emit_xor_imm_or_li_xor,
};
use super::lir_frame::{LirFunctionContext, LirSlot};
use super::lir_regalloc::allocate_lir_function_registers;
use super::machine::{PhysReg, RegClass};

struct BinaryArgs<'a> {
    op: MirBinaryOp,
    lhs: &'a LirOperand,
    rhs: &'a LirOperand,
    ty: ScalarType,
}

struct DirectI32BinaryArgs<'a> {
    dst_vreg: VRegId,
    dst: &'a str,
    op: MirBinaryOp,
    lhs: &'a LirOperand,
    rhs: &'a LirOperand,
}

struct CompareBranchArgs<'a> {
    op: MirBinaryOp,
    lhs: &'a LirOperand,
    rhs: &'a LirOperand,
    false_label: String,
    true_label: String,
    next_label: Option<String>,
}

struct StagedCallArgs<'a> {
    program: &'a LirProgram,
    function: &'a LirFunction,
    callee_name: &'a str,
    args: &'a [LirOperand],
    destination: Option<&'a LirPlace>,
    arg_tys: &'a [MirType],
    stage_flags: &'a [bool],
    ret_ty: MirType,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParamTarget {
    VReg(VRegId),
    Frame(FrameObjectId),
}

#[derive(Debug, Clone, Copy)]
struct AbiArgReg {
    name: &'static str,
    class: RegClass,
}

const INT_ARG_REGS: [&str; 8] = ["a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7"];
const FLOAT_ARG_REGS: [&str; 8] = ["fa0", "fa1", "fa2", "fa3", "fa4", "fa5", "fa6", "fa7"];

pub struct LirRiscvCodegen {
    options: CompileOptions,
}

impl LirRiscvCodegen {
    pub fn new(options: CompileOptions) -> Self {
        Self { options }
    }

    pub fn emit_program(self, program: &LirProgram) -> Result<String, CompileError> {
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
        program: &LirProgram,
        function: &LirFunction,
        out: &mut Vec<String>,
    ) -> Result<(), CompileError> {
        let name = symbol_name(program, function.symbol)?;
        let reg_assignments = allocate_lir_function_registers(function);
        let mut cx = LirFunctionContext::new(&name, reg_assignments);
        self.bind_storage(function, &mut cx);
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
        let vreg_uses = lir_vreg_use_counts(function);
        let block_ids = function.blocks.ids().collect::<Vec<_>>();
        for (position, block_id) in block_ids.iter().copied().enumerate() {
            let Some(block) = function.blocks.get(block_id) else {
                return Err(CompileError::new("internal error: missing LIR block"));
            };
            let next_block = block_ids.get(position + 1).copied();
            cx.line(format!("{}:", cx.block_label(block_id)));
            let fused_branch = self.fused_compare_branch(block, &vreg_uses, next_block, &cx);
            let skip_idx = fused_branch.as_ref().map(|(_, idx)| *idx);
            for (i, statement) in block.statements.iter().enumerate() {
                if skip_idx == Some(i) {
                    continue;
                }
                self.emit_statement(program, function, statement, &mut cx)?;
            }
            if let Some((branch, _)) = fused_branch {
                self.emit_i32_compare_branch(program, function, branch, &mut cx)?;
            } else {
                self.emit_terminator(program, function, &block.terminator, next_block, &mut cx)?;
            }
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

    fn bind_storage(&self, function: &LirFunction, cx: &mut LirFunctionContext) {
        for (id, vreg) in function.vregs.iter() {
            if cx.allocated_reg(id).is_some() {
                continue;
            }
            let bytes = value_size(vreg.ty);
            let offset = cx.alloc(bytes, 8);
            cx.vreg_slots.insert(
                id.raw(),
                LirSlot {
                    offset,
                    ty: vreg.ty,
                    bytes,
                },
            );
        }
        for (id, object) in function.frame_objects.iter() {
            let offset = cx.alloc(object.bytes, object.align);
            cx.frame_slots.insert(
                id.raw(),
                LirSlot {
                    offset,
                    ty: object.ty,
                    bytes: object.bytes,
                },
            );
        }
    }

    fn store_params(
        &self,
        function: &LirFunction,
        cx: &LirFunctionContext,
        out: &mut Vec<String>,
    ) -> Result<(), CompileError> {
        let params = param_targets(function);
        if self.param_staging_needed(function, cx, &params) {
            return self.store_params_staged(function, cx, out, &params);
        }
        let mut int_index = 0usize;
        let mut float_index = 0usize;
        let mut stack_index = 0usize;
        for (index, sig) in function.sig.params.iter().enumerate() {
            let target = params.get(index).copied().flatten();
            let ty = param_mir_type(sig);
            match ty {
                MirType::F32 => {
                    if float_index < 8 {
                        let src = format!("fa{float_index}");
                        if let Some(target) = target {
                            self.store_param_float(cx, out, target, &src)?;
                        }
                    } else {
                        if let Some(target) = target {
                            emit_load_float(out, "ft0", "s0", (stack_index * 8) as i64, "t6");
                            self.store_param_float(cx, out, target, "ft0")?;
                        }
                        stack_index += 1;
                    }
                    float_index += 1;
                }
                MirType::I32 | MirType::Pointer { .. } => {
                    if int_index < 8 {
                        let src = format!("a{int_index}");
                        if let Some(target) = target {
                            self.store_param_int(cx, out, target, &src, ty)?;
                        }
                    } else {
                        if let Some(target) = target {
                            emit_load_reg(out, "t0", "s0", (stack_index * 8) as i64, "t6");
                            self.store_param_int(cx, out, target, "t0", ty)?;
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

    fn param_staging_needed(
        &self,
        function: &LirFunction,
        cx: &LirFunctionContext,
        params: &[Option<ParamTarget>],
    ) -> bool {
        let sources = param_source_registers(function);
        for (index, target) in params.iter().enumerate() {
            let Some(target) = target else {
                continue;
            };
            let Some(target_reg) = param_target_reg(cx, *target) else {
                continue;
            };
            if sources.iter().skip(index + 1).flatten().any(|source| {
                source.class == target_reg.class() && source.name == target_reg.name()
            }) {
                return true;
            }
        }
        false
    }

    fn store_params_staged(
        &self,
        function: &LirFunction,
        cx: &LirFunctionContext,
        out: &mut Vec<String>,
        params: &[Option<ParamTarget>],
    ) -> Result<(), CompileError> {
        let sources = param_source_registers(function);
        let mut stage_offsets = Vec::with_capacity(sources.len());
        let mut next_offset = 0i64;
        for source in &sources {
            if source.is_some() {
                stage_offsets.push(Some(next_offset));
                next_offset += 8;
            } else {
                stage_offsets.push(None);
            }
        }

        let stage_bytes = align_to(next_offset, 16);
        if stage_bytes > 0 {
            emit_adjust_sp(out, -stage_bytes);
        }
        for (source, offset) in sources.iter().zip(stage_offsets.iter()) {
            let (Some(source), Some(offset)) = (source, offset) else {
                continue;
            };
            match source.class {
                RegClass::Int => emit_store_reg(out, source.name, "sp", *offset, "t6"),
                RegClass::Float => emit_store_float(out, source.name, "sp", *offset, "t6"),
            }
        }

        let mut stack_index = 0usize;
        for (index, sig) in function.sig.params.iter().enumerate() {
            let target = params.get(index).copied().flatten();
            let ty = param_mir_type(sig);
            match ty {
                MirType::F32 => {
                    if let Some(offset) = stage_offsets[index] {
                        if let Some(target) = target {
                            emit_load_float(out, "ft0", "sp", offset, "t6");
                            self.store_param_float(cx, out, target, "ft0")?;
                        }
                    } else {
                        if let Some(target) = target {
                            emit_load_float(out, "ft0", "s0", (stack_index * 8) as i64, "t6");
                            self.store_param_float(cx, out, target, "ft0")?;
                        }
                        stack_index += 1;
                    }
                }
                MirType::I32 | MirType::Pointer { .. } => {
                    if let Some(offset) = stage_offsets[index] {
                        if let Some(target) = target {
                            emit_load_reg(out, "t0", "sp", offset, "t6");
                            self.store_param_int(cx, out, target, "t0", ty)?;
                        }
                    } else {
                        if let Some(target) = target {
                            emit_load_reg(out, "t0", "s0", (stack_index * 8) as i64, "t6");
                            self.store_param_int(cx, out, target, "t0", ty)?;
                        }
                        stack_index += 1;
                    }
                }
                MirType::Void => {}
            }
        }

        if stage_bytes > 0 {
            emit_adjust_sp(out, stage_bytes);
        }
        Ok(())
    }

    fn store_param_float(
        &self,
        cx: &LirFunctionContext,
        out: &mut Vec<String>,
        target: ParamTarget,
        src: &str,
    ) -> Result<(), CompileError> {
        match target {
            ParamTarget::VReg(vreg) => {
                if let Some(reg) = cx.allocated_reg(vreg) {
                    emit_move_float_reg(out, reg.name(), src);
                } else {
                    let slot = cx.vreg_slot(vreg)?;
                    emit_store_float(out, src, "s0", slot.offset, "t6");
                }
            }
            ParamTarget::Frame(object) => {
                let slot = cx.frame_slot(object)?;
                emit_store_float(out, src, "s0", slot.offset, "t6");
            }
        }
        Ok(())
    }

    fn store_param_int(
        &self,
        cx: &LirFunctionContext,
        out: &mut Vec<String>,
        target: ParamTarget,
        src: &str,
        ty: MirType,
    ) -> Result<(), CompileError> {
        match target {
            ParamTarget::VReg(vreg) => {
                if let Some(reg) = cx.allocated_reg(vreg) {
                    emit_move_int(out, reg.name(), src);
                } else {
                    let slot = cx.vreg_slot(vreg)?;
                    self.store_int_reg_to_slot(out, src, slot, ty);
                }
            }
            ParamTarget::Frame(object) => {
                let slot = cx.frame_slot(object)?;
                self.store_int_reg_to_slot(out, src, slot, ty);
            }
        }
        Ok(())
    }

    fn emit_statement(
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

    fn fused_compare_branch<'a>(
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

    fn emit_i32_compare_branch(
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

    fn emit_direct_assign(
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

    fn emit_direct_i32_binary(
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

    fn emit_direct_i32_const_rhs_binary(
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

    fn emit_terminator(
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

    fn emit_call(
        &self,
        program: &LirProgram,
        function: &LirFunction,
        callee: SymbolId,
        args: &[LirOperand],
        destination: Option<&LirPlace>,
        cx: &mut LirFunctionContext,
    ) -> Result<(), CompileError> {
        let symbol = program
            .symbols
            .get(callee)
            .ok_or_else(|| CompileError::new("internal error: invalid call symbol"))?;
        let sig = symbol
            .signature
            .as_ref()
            .ok_or_else(|| CompileError::new("internal error: missing call signature"))?;
        let arg_tys = args
            .iter()
            .enumerate()
            .map(|(index, _)| {
                sig.params
                    .get(index)
                    .map(param_mir_type)
                    .unwrap_or(MirType::I32)
            })
            .collect::<Vec<_>>();

        let stage_flags = self.call_arg_stage_flags(args, &arg_tys, cx);
        if stage_flags.iter().any(|stage| *stage) {
            return self.emit_call_with_staged_args(
                StagedCallArgs {
                    program,
                    function,
                    callee_name: &symbol.name,
                    args,
                    destination,
                    arg_tys: &arg_tys,
                    stage_flags: &stage_flags,
                    ret_ty: MirType::from_hir(sig.ret),
                },
                cx,
            );
        }

        let call_area = align_to((stack_call_arg_count(&arg_tys) * 8) as i64, 16);
        if call_area > 0 {
            emit_adjust_sp(&mut cx.asm, -call_area);
        }

        let mut int_index = 0usize;
        let mut float_index = 0usize;
        let mut stack_index = 0usize;
        for (arg, ty) in args.iter().zip(arg_tys.iter().copied()) {
            match ty {
                MirType::F32 => {
                    if float_index < 8 {
                        self.emit_float_arg_to_reg(
                            program,
                            function,
                            arg,
                            &format!("fa{float_index}"),
                            cx,
                        )?;
                    } else {
                        self.emit_operand(program, function, arg, ty, cx)?;
                        emit_store_float(&mut cx.asm, "ft0", "sp", (stack_index * 8) as i64, "t6");
                        stack_index += 1;
                    }
                    float_index += 1;
                }
                MirType::I32 | MirType::Pointer { .. } => {
                    if int_index < 8 {
                        self.emit_int_arg_to_reg(
                            program,
                            function,
                            arg,
                            ty,
                            &format!("a{int_index}"),
                            cx,
                        )?;
                    } else {
                        self.emit_operand(program, function, arg, ty, cx)?;
                        emit_store_reg(&mut cx.asm, "t0", "sp", (stack_index * 8) as i64, "t6");
                        stack_index += 1;
                    }
                    int_index += 1;
                }
                MirType::Void => {}
            }
        }

        cx.line(format!("\tcall {}", runtime_name(&symbol.name)));
        if call_area > 0 {
            emit_adjust_sp(&mut cx.asm, call_area);
        }

        if let Some(destination) = destination {
            let ret_ty = MirType::from_hir(sig.ret);
            self.emit_call_result(program, function, destination, ret_ty, cx)?;
        }
        Ok(())
    }

    fn emit_call_with_staged_args(
        &self,
        call: StagedCallArgs<'_>,
        cx: &mut LirFunctionContext,
    ) -> Result<(), CompileError> {
        let staged_indices = call
            .stage_flags
            .iter()
            .enumerate()
            .filter_map(|(index, stage)| stage.then_some(index))
            .collect::<Vec<_>>();
        for index in &staged_indices {
            let arg = &call.args[*index];
            let ty = call.arg_tys[*index];
            self.emit_operand(call.program, call.function, arg, ty, cx)?;
            self.push_value(ty, cx);
        }

        let temp_bytes = (staged_indices.len() * 8) as i64;
        let call_area = align_to((stack_call_arg_count(call.arg_tys) * 8) as i64, 16);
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
        let staged_offsets = staged_indices
            .iter()
            .enumerate()
            .map(|(position, index)| {
                (
                    *index,
                    call_area + pad + ((staged_indices.len() - 1 - position) * 8) as i64,
                )
            })
            .collect::<BTreeMap<_, _>>();
        for (index, ty) in call.arg_tys.iter().copied().enumerate() {
            match ty {
                MirType::F32 => {
                    if float_index < 8 {
                        if let Some(offset) = staged_offsets.get(&index) {
                            emit_load_float(
                                &mut cx.asm,
                                FLOAT_ARG_REGS[float_index],
                                "sp",
                                *offset,
                                "t6",
                            );
                        } else {
                            self.emit_float_arg_to_reg(
                                call.program,
                                call.function,
                                &call.args[index],
                                FLOAT_ARG_REGS[float_index],
                                cx,
                            )?;
                        }
                    } else {
                        if let Some(offset) = staged_offsets.get(&index) {
                            emit_load_float(&mut cx.asm, "ft0", "sp", *offset, "t6");
                        } else {
                            self.emit_operand(
                                call.program,
                                call.function,
                                &call.args[index],
                                ty,
                                cx,
                            )?;
                        }
                        emit_store_float(&mut cx.asm, "ft0", "sp", (stack_index * 8) as i64, "t6");
                        stack_index += 1;
                    }
                    float_index += 1;
                }
                MirType::I32 | MirType::Pointer { .. } => {
                    if int_index < 8 {
                        if let Some(offset) = staged_offsets.get(&index) {
                            emit_load_reg(
                                &mut cx.asm,
                                INT_ARG_REGS[int_index],
                                "sp",
                                *offset,
                                "t6",
                            );
                        } else {
                            self.emit_int_arg_to_reg(
                                call.program,
                                call.function,
                                &call.args[index],
                                ty,
                                INT_ARG_REGS[int_index],
                                cx,
                            )?;
                        }
                    } else {
                        if let Some(offset) = staged_offsets.get(&index) {
                            emit_load_reg(&mut cx.asm, "t0", "sp", *offset, "t6");
                        } else {
                            self.emit_operand(
                                call.program,
                                call.function,
                                &call.args[index],
                                ty,
                                cx,
                            )?;
                        }
                        emit_store_reg(&mut cx.asm, "t0", "sp", (stack_index * 8) as i64, "t6");
                        stack_index += 1;
                    }
                    int_index += 1;
                }
                MirType::Void => {}
            }
        }

        cx.line(format!("\tcall {}", runtime_name(call.callee_name)));
        let cleanup = temp_bytes + call_area + pad;
        if cleanup > 0 {
            emit_adjust_sp(&mut cx.asm, cleanup);
        }

        if let Some(destination) = call.destination {
            self.emit_call_result(call.program, call.function, destination, call.ret_ty, cx)?;
        }
        Ok(())
    }

    fn call_arg_stage_flags(
        &self,
        args: &[LirOperand],
        arg_tys: &[MirType],
        cx: &LirFunctionContext,
    ) -> Vec<bool> {
        let targets = call_arg_register_targets(arg_tys);
        let mut flags = vec![false; args.len()];
        for (index, arg) in args.iter().enumerate() {
            let regs = operand_allocated_regs(arg, cx);
            flags[index] = targets.iter().take(index).flatten().any(|target| {
                regs.iter()
                    .any(|reg| reg.class() == target.class && reg.name() == target.name)
            });
        }
        flags
    }

    fn emit_int_arg_to_reg(
        &self,
        program: &LirProgram,
        function: &LirFunction,
        arg: &LirOperand,
        ty: MirType,
        dst: &str,
        cx: &mut LirFunctionContext,
    ) -> Result<(), CompileError> {
        if self.is_simple_int_operand(function, arg) {
            self.emit_simple_int_operand(function, arg, dst, cx)
        } else {
            self.emit_operand(program, function, arg, ty, cx)?;
            emit_move_int(&mut cx.asm, dst, "t0");
            Ok(())
        }
    }

    fn emit_float_arg_to_reg(
        &self,
        program: &LirProgram,
        function: &LirFunction,
        arg: &LirOperand,
        dst: &str,
        cx: &mut LirFunctionContext,
    ) -> Result<(), CompileError> {
        self.emit_operand(program, function, arg, MirType::F32, cx)?;
        emit_move_float_reg(&mut cx.asm, dst, "ft0");
        Ok(())
    }

    fn emit_call_result(
        &self,
        program: &LirProgram,
        function: &LirFunction,
        destination: &LirPlace,
        ret_ty: MirType,
        cx: &mut LirFunctionContext,
    ) -> Result<(), CompileError> {
        match ret_ty {
            MirType::I32 | MirType::Pointer { .. } => match destination {
                LirPlace::VReg(vreg) => {
                    if let Some(reg) = cx.allocated_reg(*vreg) {
                        emit_move_int(&mut cx.asm, reg.name(), "a0");
                    } else {
                        let slot = cx.vreg_slot(*vreg)?.clone();
                        self.store_int_reg_to_slot(&mut cx.asm, "a0", &slot, ret_ty);
                    }
                    Ok(())
                }
                LirPlace::FrameObject(object) => {
                    let frame = function.frame_objects.get(*object).ok_or_else(|| {
                        CompileError::new("internal error: invalid LIR frame object")
                    })?;
                    if frame.object.is_none() {
                        let slot = cx.frame_slot(*object)?.clone();
                        self.store_int_reg_to_slot(&mut cx.asm, "a0", &slot, ret_ty);
                        Ok(())
                    } else {
                        emit_move_int(&mut cx.asm, "t0", "a0");
                        self.emit_store_place(program, function, destination, ret_ty, cx)
                    }
                }
                LirPlace::Global(_) | LirPlace::Deref(_) | LirPlace::Index { .. } => {
                    emit_move_int(&mut cx.asm, "t0", "a0");
                    self.emit_store_place(program, function, destination, ret_ty, cx)
                }
            },
            MirType::F32 => match destination {
                LirPlace::VReg(vreg) => {
                    if let Some(reg) = cx.allocated_reg(*vreg) {
                        emit_move_float_reg(&mut cx.asm, reg.name(), "fa0");
                    } else {
                        let slot = cx.vreg_slot(*vreg)?.clone();
                        emit_store_float(&mut cx.asm, "fa0", "s0", slot.offset, "t6");
                    }
                    Ok(())
                }
                LirPlace::FrameObject(object) => {
                    let frame = function.frame_objects.get(*object).ok_or_else(|| {
                        CompileError::new("internal error: invalid LIR frame object")
                    })?;
                    if frame.object.is_none() {
                        let slot = cx.frame_slot(*object)?.clone();
                        emit_store_float(&mut cx.asm, "fa0", "s0", slot.offset, "t6");
                        Ok(())
                    } else {
                        emit_move_float_reg(&mut cx.asm, "ft0", "fa0");
                        self.emit_store_place(program, function, destination, ret_ty, cx)
                    }
                }
                LirPlace::Global(_) | LirPlace::Deref(_) | LirPlace::Index { .. } => {
                    emit_move_float_reg(&mut cx.asm, "ft0", "fa0");
                    self.emit_store_place(program, function, destination, ret_ty, cx)
                }
            },
            MirType::Void => Ok(()),
        }
    }

    fn emit_rvalue(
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

    fn emit_binary(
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
        self.emit_operand(program, function, lhs, mir_ty, cx)?;
        if ty == ScalarType::I32 && self.is_simple_int_operand(function, rhs) {
            cx.line("\tmv t1, t0");
            self.emit_simple_int_operand(function, rhs, "t0", cx)?;
            self.emit_i32_binary_from_regs(op, cx)?;
            return Ok(());
        }
        if ty == ScalarType::I32 && self.is_reorderable_simple_int_operand(function, lhs) {
            self.emit_operand(program, function, rhs, mir_ty, cx)?;
            self.emit_simple_int_operand(function, lhs, "t1", cx)?;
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

    fn emit_i32_const_lhs_binary(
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

    fn emit_i32_binary_from_regs(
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

    fn is_simple_int_operand(&self, function: &LirFunction, operand: &LirOperand) -> bool {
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

    fn is_reorderable_simple_int_operand(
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

    fn emit_simple_int_operand(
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

    fn emit_simple_int_vreg(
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

    fn rvalue_is_simple_int(&self, function: &LirFunction, rvalue: &LirRvalue) -> bool {
        match rvalue {
            LirRvalue::Use(operand) => self.is_simple_int_operand(function, operand),
            _ => false,
        }
    }

    fn emit_simple_int_rvalue(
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

    fn emit_operand(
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

    fn emit_const(&self, value: ConstValue, expected: MirType, cx: &mut LirFunctionContext) {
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
        program: &LirProgram,
        function: &LirFunction,
        place: &LirPlace,
        expected: MirType,
        cx: &mut LirFunctionContext,
    ) -> Result<(), CompileError> {
        if let LirPlace::VReg(vreg) = place {
            if let Some(reg) = cx.allocated_reg(*vreg) {
                self.emit_reg_to_value(expected, reg, cx);
                return Ok(());
            }
        }
        if matches!(expected, MirType::Pointer { .. })
            && self.place_is_object(program, function, place)?
        {
            return self.emit_place_addr(program, function, place, cx);
        }
        match place {
            LirPlace::VReg(vreg) => {
                let slot = cx.vreg_slot(*vreg)?.clone();
                self.emit_load_slot_to_value(&slot, expected, cx);
                Ok(())
            }
            LirPlace::FrameObject(object) => {
                let slot = cx.frame_slot(*object)?.clone();
                self.emit_load_slot_to_value(&slot, expected, cx);
                Ok(())
            }
            LirPlace::Global(_) | LirPlace::Deref(_) | LirPlace::Index { .. } => {
                self.emit_place_addr(program, function, place, cx)?;
                self.emit_load_from_addr(expected, cx);
                Ok(())
            }
        }
    }

    fn emit_store_place(
        &self,
        program: &LirProgram,
        function: &LirFunction,
        place: &LirPlace,
        ty: MirType,
        cx: &mut LirFunctionContext,
    ) -> Result<(), CompileError> {
        match place {
            LirPlace::VReg(vreg) => {
                if let Some(reg) = cx.allocated_reg(*vreg) {
                    self.emit_value_to_reg(ty, reg, cx);
                } else {
                    let slot = cx.vreg_slot(*vreg)?.clone();
                    self.emit_store_value_to_slot(&slot, ty, cx);
                }
                Ok(())
            }
            LirPlace::FrameObject(object) => {
                let frame = function
                    .frame_objects
                    .get(*object)
                    .ok_or_else(|| CompileError::new("internal error: invalid LIR frame object"))?;
                if frame.object.is_none() {
                    let slot = cx.frame_slot(*object)?.clone();
                    self.emit_store_value_to_slot(&slot, ty, cx);
                    return Ok(());
                }
                self.store_value_through_address(program, function, place, ty, cx)
            }
            LirPlace::Global(_) | LirPlace::Deref(_) | LirPlace::Index { .. } => {
                self.store_value_through_address(program, function, place, ty, cx)
            }
        }
    }

    fn store_value_through_address(
        &self,
        program: &LirProgram,
        function: &LirFunction,
        place: &LirPlace,
        ty: MirType,
        cx: &mut LirFunctionContext,
    ) -> Result<(), CompileError> {
        // For leaf places, compute address directly into t3 to avoid mv t3, t0.
        if matches!(place, LirPlace::Global(_) | LirPlace::FrameObject(_)) {
            self.preserve_value_for_address_type(ty, cx);
            self.emit_place_addr_to(program, function, place, "t3", cx)?;
            self.restore_value_after_address_type(ty, cx);
        } else {
            self.preserve_value_for_address_type(ty, cx);
            self.emit_place_addr(program, function, place, cx)?;
            cx.line("\tmv t3, t0");
            self.restore_value_after_address_type(ty, cx);
        }
        match ty {
            MirType::I32 => cx.line("\tsw t0, 0(t3)"),
            MirType::Pointer { .. } => cx.line("\tsd t0, 0(t3)"),
            MirType::F32 => cx.line("\tfsw ft0, 0(t3)"),
            MirType::Void => {}
        }
        Ok(())
    }

    fn preserve_value_for_address(&self, ty: ScalarType, cx: &mut LirFunctionContext) {
        if ty == ScalarType::I32 {
            cx.line("\tmv t2, t0");
        }
    }

    fn restore_value_after_address(&self, ty: ScalarType, cx: &mut LirFunctionContext) {
        if ty == ScalarType::I32 {
            cx.line("\tmv t0, t2");
        }
    }

    fn preserve_value_for_address_type(&self, ty: MirType, cx: &mut LirFunctionContext) {
        if matches!(ty, MirType::I32 | MirType::Pointer { .. }) {
            cx.line("\tmv t2, t0");
        }
    }

    fn restore_value_after_address_type(&self, ty: MirType, cx: &mut LirFunctionContext) {
        if matches!(ty, MirType::I32 | MirType::Pointer { .. }) {
            cx.line("\tmv t0, t2");
        }
    }

    fn emit_place_addr(
        &self,
        program: &LirProgram,
        function: &LirFunction,
        place: &LirPlace,
        cx: &mut LirFunctionContext,
    ) -> Result<(), CompileError> {
        self.emit_place_addr_to(program, function, place, "t0", cx)
    }

    fn emit_place_addr_to(
        &self,
        program: &LirProgram,
        function: &LirFunction,
        place: &LirPlace,
        dst: &str,
        cx: &mut LirFunctionContext,
    ) -> Result<(), CompileError> {
        match place {
            LirPlace::VReg(_) => Err(CompileError::new(
                "internal error: vreg unexpectedly needs an address",
            )),
            LirPlace::FrameObject(object) => {
                let offset = cx.frame_slot(*object)?.offset;
                emit_addi_or_li_add(&mut cx.asm, dst, "s0", offset, "t6");
                Ok(())
            }
            LirPlace::Global(symbol) => {
                cx.line(format!("\tla {dst}, {}", symbol_name(program, *symbol)?));
                Ok(())
            }
            LirPlace::Deref(address) => {
                if dst != "t0" && self.is_simple_int_operand(function, address) {
                    self.emit_simple_int_operand(function, address, dst, cx)
                } else {
                    let ty = self.operand_type(program, function, address, cx)?;
                    self.emit_operand(program, function, address, ty, cx)?;
                    if dst != "t0" {
                        emit_move_int(&mut cx.asm, dst, "t0");
                    }
                    Ok(())
                }
            }
            LirPlace::Index {
                base,
                index,
                stride,
                ..
            } => {
                // When index is simple and base is a leaf or simple Deref, compute
                // index first to avoid the mv t5,t0 save/restore pattern.
                let base_is_leaf = matches!(
                    base.as_ref(),
                    LirPlace::Global(_) | LirPlace::FrameObject(_)
                ) || matches!(base.as_ref(), LirPlace::Deref(addr) if self.is_simple_int_operand(function, addr));
                if self.is_simple_int_operand(function, index) && base_is_leaf {
                    self.emit_simple_int_operand(function, index, dst, cx)?;
                    self.emit_scale_index_to(*stride, dst, cx);
                    cx.line(format!("\tmv t5, {dst}"));
                    self.emit_place_addr_to(program, function, base, dst, cx)?;
                    cx.line(format!("\tadd {dst}, {dst}, t5"));
                } else if self.is_simple_int_operand(function, index) {
                    self.emit_place_addr_to(program, function, base, dst, cx)?;
                    cx.line(format!("\tmv t5, {dst}"));
                    self.emit_simple_int_operand(function, index, dst, cx)?;
                    self.emit_scale_index_to(*stride, dst, cx);
                    cx.line(format!("\tadd {dst}, t5, {dst}"));
                } else {
                    self.emit_operand(program, function, index, MirType::I32, cx)?;
                    self.emit_scale_index(*stride, cx);
                    cx.line("\taddi sp, sp, -8");
                    cx.line("\tsd t0, 0(sp)");
                    self.emit_place_addr_to(program, function, base, dst, cx)?;
                    cx.line("\tld t3, 0(sp)");
                    cx.line("\taddi sp, sp, 8");
                    cx.line(format!("\tadd {dst}, {dst}, t3"));
                }
                Ok(())
            }
        }
    }

    fn emit_scale_index(&self, stride: usize, cx: &mut LirFunctionContext) {
        self.emit_scale_index_to(stride, "t0", cx);
    }

    fn emit_scale_index_to(&self, stride: usize, dst: &str, cx: &mut LirFunctionContext) {
        let byte_stride = (stride as i64) * 4;
        if byte_stride > 0 && (byte_stride & (byte_stride - 1)) == 0 {
            cx.line(format!(
                "\tslli {dst}, {dst}, {}",
                byte_stride.trailing_zeros()
            ));
        } else if byte_stride <= 0 || !emit_i64_scale_const_to(byte_stride, dst, cx) {
            cx.line(format!("\tli t4, {byte_stride}"));
            cx.line(format!("\tmul {dst}, {dst}, t4"));
        }
    }

    fn emit_load_from_addr(&self, ty: MirType, cx: &mut LirFunctionContext) {
        match ty {
            MirType::I32 => cx.line("\tlw t0, 0(t0)"),
            MirType::Pointer { .. } => cx.line("\tld t0, 0(t0)"),
            MirType::F32 => cx.line("\tflw ft0, 0(t0)"),
            MirType::Void => {}
        }
    }

    fn emit_load_slot_to_value(&self, slot: &LirSlot, ty: MirType, cx: &mut LirFunctionContext) {
        match ty {
            MirType::I32 => emit_load_word(&mut cx.asm, "t0", "s0", slot.offset, "t6"),
            MirType::Pointer { .. } => emit_load_reg(&mut cx.asm, "t0", "s0", slot.offset, "t6"),
            MirType::F32 => emit_load_float(&mut cx.asm, "ft0", "s0", slot.offset, "t6"),
            MirType::Void => {}
        }
    }

    fn emit_store_value_to_slot(&self, slot: &LirSlot, ty: MirType, cx: &mut LirFunctionContext) {
        match ty {
            MirType::I32 => emit_store_word(&mut cx.asm, "t0", "s0", slot.offset, "t6"),
            MirType::Pointer { .. } => emit_store_reg(&mut cx.asm, "t0", "s0", slot.offset, "t6"),
            MirType::F32 => emit_store_float(&mut cx.asm, "ft0", "s0", slot.offset, "t6"),
            MirType::Void => {}
        }
    }

    fn emit_store_value_to_addr(&self, ty: ScalarType, addr: &str, cx: &mut LirFunctionContext) {
        match ty {
            ScalarType::I32 => cx.line(format!("\tsw t0, 0({addr})")),
            ScalarType::F32 => cx.line(format!("\tfsw ft0, 0({addr})")),
        }
    }

    fn emit_truth_from_reg(&self, ty: ScalarType, cx: &mut LirFunctionContext) {
        match ty {
            ScalarType::I32 => cx.line("\tsnez t0, t0"),
            ScalarType::F32 => {
                cx.line("\tfcvt.s.w ft1, zero");
                cx.line("\tfeq.s t0, ft0, ft1");
                cx.line("\tseqz t0, t0");
            }
        }
    }

    fn convert_value(&self, source: ScalarType, target: ScalarType, cx: &mut LirFunctionContext) {
        match (source, target) {
            (ScalarType::I32, ScalarType::F32) => cx.line("\tfcvt.s.w ft0, t0"),
            (ScalarType::F32, ScalarType::I32) => cx.line("\tfcvt.w.s t0, ft0, rtz"),
            _ => {}
        }
    }

    fn push_value(&self, ty: MirType, cx: &mut LirFunctionContext) {
        cx.line("\taddi sp, sp, -8");
        match ty {
            MirType::F32 => cx.line("\tfsw ft0, 0(sp)"),
            MirType::I32 | MirType::Pointer { .. } => cx.line("\tsd t0, 0(sp)"),
            MirType::Void => {}
        }
    }

    fn pop_lhs_value(&self, ty: MirType, cx: &mut LirFunctionContext) {
        match ty {
            MirType::F32 => cx.line("\tflw ft1, 0(sp)"),
            MirType::I32 | MirType::Pointer { .. } => cx.line("\tld t1, 0(sp)"),
            MirType::Void => {}
        }
        cx.line("\taddi sp, sp, 8");
    }

    fn emit_reg_to_value(&self, ty: MirType, reg: PhysReg, cx: &mut LirFunctionContext) {
        match ty {
            MirType::F32 => emit_move_float_reg(&mut cx.asm, "ft0", reg.name()),
            MirType::I32 | MirType::Pointer { .. } => {
                emit_move_int(&mut cx.asm, "t0", reg.name());
            }
            MirType::Void => {}
        }
    }

    fn emit_value_to_reg(&self, ty: MirType, reg: PhysReg, cx: &mut LirFunctionContext) {
        match ty {
            MirType::F32 => emit_move_float_reg(&mut cx.asm, reg.name(), "ft0"),
            MirType::I32 | MirType::Pointer { .. } => {
                emit_move_int(&mut cx.asm, reg.name(), "t0");
            }
            MirType::Void => {}
        }
    }

    fn store_int_reg_to_slot(&self, out: &mut Vec<String>, reg: &str, slot: &LirSlot, ty: MirType) {
        if matches!(ty, MirType::Pointer { .. }) || slot.bytes >= 8 {
            emit_store_reg(out, reg, "s0", slot.offset, "t6");
        } else {
            emit_store_word(out, reg, "s0", slot.offset, "t6");
        }
    }

    fn place_type(
        &self,
        program: &LirProgram,
        function: &LirFunction,
        place: &LirPlace,
        cx: &LirFunctionContext,
    ) -> Result<MirType, CompileError> {
        match place {
            LirPlace::VReg(vreg) => function
                .vregs
                .get(*vreg)
                .map(|vreg| vreg.ty)
                .ok_or_else(|| CompileError::new("internal error: invalid LIR vreg")),
            LirPlace::FrameObject(object) => function
                .frame_objects
                .get(*object)
                .map(|object| object.ty)
                .ok_or_else(|| CompileError::new("internal error: invalid LIR frame object")),
            LirPlace::Global(symbol) => {
                let symbol = program
                    .symbols
                    .get(*symbol)
                    .ok_or_else(|| CompileError::new("internal error: invalid global symbol"))?;
                Ok(MirType::from_hir(symbol.ty))
            }
            LirPlace::Deref(address) => match self.operand_type(program, function, address, cx)? {
                MirType::Pointer { pointee } => Ok(scalar_mir_type(pointee)),
                other => Ok(other),
            },
            LirPlace::Index { element, .. } => Ok(scalar_mir_type(*element)),
        }
    }

    fn operand_type(
        &self,
        program: &LirProgram,
        function: &LirFunction,
        operand: &LirOperand,
        cx: &LirFunctionContext,
    ) -> Result<MirType, CompileError> {
        match operand {
            LirOperand::Const(_) => Ok(MirType::I32),
            LirOperand::Copy(place) | LirOperand::Move(place) => {
                if self.place_is_object(program, function, place)? {
                    return Ok(MirType::Pointer {
                        pointee: place_element_type(program, function, place)?,
                    });
                }
                self.place_type(program, function, place, cx)
            }
        }
    }

    fn place_is_object(
        &self,
        program: &LirProgram,
        function: &LirFunction,
        place: &LirPlace,
    ) -> Result<bool, CompileError> {
        match place {
            LirPlace::FrameObject(object) => {
                Ok(function.frame_objects.get(*object).is_some_and(|object| {
                    object.object.is_some() && !matches!(object.ty, MirType::Pointer { .. })
                }))
            }
            LirPlace::Global(symbol) => Ok(program
                .globals
                .iter()
                .find(|global| global.symbol == *symbol)
                .is_some_and(|global| global.object.is_some())),
            LirPlace::VReg(_) | LirPlace::Deref(_) | LirPlace::Index { .. } => Ok(false),
        }
    }
}

fn param_targets(function: &LirFunction) -> Vec<Option<ParamTarget>> {
    let mut params = vec![None; function.sig.params.len()];
    for (id, vreg) in function.vregs.iter() {
        if vreg.kind == LocalKind::Param {
            if let Some(source) = vreg.source {
                if let Some(slot) = params.get_mut(source.raw() as usize) {
                    *slot = Some(ParamTarget::VReg(id));
                }
            }
        }
    }
    for (id, object) in function.frame_objects.iter() {
        if object.kind == LocalKind::Param {
            if let Some(source) = object.source {
                if let Some(slot) = params.get_mut(source.raw() as usize) {
                    *slot = Some(ParamTarget::Frame(id));
                }
            }
        }
    }
    params
}

fn param_source_registers(function: &LirFunction) -> Vec<Option<AbiArgReg>> {
    let mut sources = Vec::new();
    let mut int_index = 0usize;
    let mut float_index = 0usize;
    for param in &function.sig.params {
        match param_mir_type(param) {
            MirType::F32 => {
                sources.push((float_index < FLOAT_ARG_REGS.len()).then(|| AbiArgReg {
                    name: FLOAT_ARG_REGS[float_index],
                    class: RegClass::Float,
                }));
                float_index += 1;
            }
            MirType::I32 | MirType::Pointer { .. } => {
                sources.push((int_index < INT_ARG_REGS.len()).then(|| AbiArgReg {
                    name: INT_ARG_REGS[int_index],
                    class: RegClass::Int,
                }));
                int_index += 1;
            }
            MirType::Void => sources.push(None),
        }
    }
    sources
}

fn param_target_reg(cx: &LirFunctionContext, target: ParamTarget) -> Option<PhysReg> {
    match target {
        ParamTarget::VReg(vreg) => cx.allocated_reg(vreg),
        ParamTarget::Frame(_) => None,
    }
}

fn call_arg_register_targets(arg_tys: &[MirType]) -> Vec<Option<AbiArgReg>> {
    let mut targets = Vec::with_capacity(arg_tys.len());
    let mut int_index = 0usize;
    let mut float_index = 0usize;
    for ty in arg_tys {
        match ty {
            MirType::F32 => {
                targets.push((float_index < FLOAT_ARG_REGS.len()).then(|| AbiArgReg {
                    name: FLOAT_ARG_REGS[float_index],
                    class: RegClass::Float,
                }));
                float_index += 1;
            }
            MirType::I32 | MirType::Pointer { .. } => {
                targets.push((int_index < INT_ARG_REGS.len()).then(|| AbiArgReg {
                    name: INT_ARG_REGS[int_index],
                    class: RegClass::Int,
                }));
                int_index += 1;
            }
            MirType::Void => targets.push(None),
        }
    }
    targets
}

fn operand_allocated_regs(operand: &LirOperand, cx: &LirFunctionContext) -> Vec<PhysReg> {
    let mut regs = Vec::new();
    match operand {
        LirOperand::Copy(place) | LirOperand::Move(place) => {
            place_allocated_regs(place, cx, &mut regs);
        }
        LirOperand::Const(_) => {}
    }
    regs
}

fn place_allocated_regs(place: &LirPlace, cx: &LirFunctionContext, out: &mut Vec<PhysReg>) {
    match place {
        LirPlace::VReg(vreg) => {
            if let Some(reg) = cx.allocated_reg(*vreg) {
                push_unique_reg(out, reg);
            }
        }
        LirPlace::Deref(address) => {
            for reg in operand_allocated_regs(address, cx) {
                push_unique_reg(out, reg);
            }
        }
        LirPlace::Index { base, index, .. } => {
            place_allocated_regs(base, cx, out);
            for reg in operand_allocated_regs(index, cx) {
                push_unique_reg(out, reg);
            }
        }
        LirPlace::FrameObject(_) | LirPlace::Global(_) => {}
    }
}

fn push_unique_reg(regs: &mut Vec<PhysReg>, reg: PhysReg) {
    if !regs.contains(&reg) {
        regs.push(reg);
    }
}

fn place_element_type(
    program: &LirProgram,
    function: &LirFunction,
    place: &LirPlace,
) -> Result<ScalarType, CompileError> {
    match place {
        LirPlace::FrameObject(object) => function
            .frame_objects
            .get(*object)
            .and_then(|object| object.object.as_ref().map(|object| object.element))
            .or_else(|| {
                function
                    .frame_objects
                    .get(*object)
                    .and_then(|object| object.ty.scalar())
            })
            .ok_or_else(|| CompileError::new("internal error: invalid LIR frame object")),
        LirPlace::Global(symbol) => {
            if let Some(global) = program
                .globals
                .iter()
                .find(|global| global.symbol == *symbol)
            {
                if let Some(object) = &global.object {
                    return Ok(object.element);
                }
            }
            let symbol = program
                .symbols
                .get(*symbol)
                .ok_or_else(|| CompileError::new("internal error: invalid global symbol"))?;
            MirType::from_hir(symbol.ty).scalar().ok_or_else(|| {
                CompileError::new("internal error: global object has no scalar element type")
            })
        }
        LirPlace::Index { element, .. } => Ok(*element),
        LirPlace::VReg(_) | LirPlace::Deref(_) => Err(CompileError::new(
            "internal error: non-object LIR place has no element type",
        )),
    }
}

fn value_size(ty: MirType) -> i64 {
    match ty {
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

fn symbol_name(program: &LirProgram, id: SymbolId) -> Result<String, CompileError> {
    program
        .symbols
        .get(id)
        .map(|symbol| symbol.name.clone())
        .ok_or_else(|| CompileError::new("internal error: invalid symbol id"))
}

fn const_positive_power_of_two(operand: &LirOperand) -> Option<i32> {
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

fn const_i32(operand: &LirOperand) -> Option<i32> {
    let LirOperand::Const(value) = operand else {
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

fn emit_i32_binary_from_named_regs(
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
        MirBinaryOp::BitAnd => cx.line(format!("\tand {dst}, {dst}, {rhs}")),
        MirBinaryOp::BitOr => cx.line(format!("\tor {dst}, {dst}, {rhs}")),
        MirBinaryOp::BitXor => cx.line(format!("\txor {dst}, {dst}, {rhs}")),
        MirBinaryOp::Shl => cx.line(format!("\tsllw {dst}, {dst}, {rhs}")),
        MirBinaryOp::Shr => cx.line(format!("\tsraw {dst}, {dst}, {rhs}")),
        MirBinaryOp::Div | MirBinaryOp::Rem | MirBinaryOp::And | MirBinaryOp::Or => {
            return Ok(false);
        }
    }
    Ok(true)
}

fn emit_move_int(out: &mut Vec<String>, dst: &str, src: &str) {
    if dst != src {
        out.push(format!("\tmv {dst}, {src}"));
    }
}

fn operand_mentions_vreg(operand: &LirOperand, vreg: VRegId) -> bool {
    match operand {
        LirOperand::Const(_) => false,
        LirOperand::Copy(place) | LirOperand::Move(place) => place_mentions_vreg(place, vreg),
    }
}

fn place_mentions_vreg(place: &LirPlace, vreg: VRegId) -> bool {
    match place {
        LirPlace::VReg(candidate) => *candidate == vreg,
        LirPlace::FrameObject(_) | LirPlace::Global(_) => false,
        LirPlace::Deref(address) => operand_mentions_vreg(address, vreg),
        LirPlace::Index { base, index, .. } => {
            place_mentions_vreg(base, vreg) || operand_mentions_vreg(index, vreg)
        }
    }
}

/// Follow copy chain from `start` through single-use copies to find the source vreg.
/// Returns the vreg that is the ultimate source (which should be a compare result).
fn resolve_copy_chain(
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

fn branchable_i32_compare(op: MirBinaryOp) -> bool {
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

fn i32_compare_false_branch(op: MirBinaryOp) -> &'static str {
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

fn i32_compare_true_branch(op: MirBinaryOp) -> &'static str {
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

fn emit_i32_zero_compare_branch(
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

fn reverse_compare(op: MirBinaryOp) -> MirBinaryOp {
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

fn i32_zero_compare_false_branch(op: MirBinaryOp) -> &'static str {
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

fn i32_zero_compare_true_branch(op: MirBinaryOp) -> &'static str {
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

fn lir_vreg_use_counts(function: &LirFunction) -> Vec<usize> {
    let mut counts = vec![0; function.vregs.len()];
    for (_, block) in function.blocks.iter() {
        for statement in &block.statements {
            count_statement_vreg_uses(statement, &mut counts);
        }
        count_terminator_vreg_uses(&block.terminator, &mut counts);
    }
    counts
}

fn count_statement_vreg_uses(statement: &LirStatement, counts: &mut [usize]) {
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

fn count_terminator_vreg_uses(terminator: &LirTerminator, counts: &mut [usize]) {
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

fn count_rvalue_vreg_uses(rvalue: &LirRvalue, counts: &mut [usize]) {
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

fn count_operand_vreg_uses(operand: &LirOperand, counts: &mut [usize]) {
    match operand {
        LirOperand::Copy(place) | LirOperand::Move(place) => {
            count_place_value_vreg_uses(place, counts);
        }
        LirOperand::Const(_) => {}
    }
}

fn count_place_value_vreg_uses(place: &LirPlace, counts: &mut [usize]) {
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

fn count_place_address_vreg_uses(place: &LirPlace, counts: &mut [usize]) {
    match place {
        LirPlace::Deref(address) => count_operand_vreg_uses(address, counts),
        LirPlace::Index { base, index, .. } => {
            count_place_address_vreg_uses(base, counts);
            count_operand_vreg_uses(index, counts);
        }
        LirPlace::VReg(_) | LirPlace::FrameObject(_) | LirPlace::Global(_) => {}
    }
}

fn emit_i32_mul_const_to(value: i32, dst: &str, cx: &mut LirFunctionContext) {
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

fn emit_i32_mul_const(value: i32, cx: &mut LirFunctionContext) {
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

fn emit_i64_scale_const(value: i64, cx: &mut LirFunctionContext) -> bool {
    emit_i64_scale_const_to(value, "t0", cx)
}

fn emit_i64_scale_const_to(value: i64, dst: &str, cx: &mut LirFunctionContext) -> bool {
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

fn shift_terms(value: i64, max_terms: usize) -> Option<Vec<u32>> {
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

fn next_power_two_shift(value: i64) -> Option<u32> {
    (1..63).find(|shift| (1_i64 << shift) > value)
}

fn emit_shift_sum_to_t0(shifts: &[u32], cx: &mut LirFunctionContext) {
    emit_shift_sum_to_reg("t4", shifts, cx);
    cx.line("\tmv t0, t4");
}

fn emit_shift_sum_to_reg(dst: &str, shifts: &[u32], cx: &mut LirFunctionContext) {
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

fn emit_shifted_copy(dst: &str, src: &str, shift: u32, cx: &mut LirFunctionContext) {
    if shift == 0 {
        emit_move_int(&mut cx.asm, dst, src);
    } else {
        cx.line(format!("\tslli {dst}, {src}, {shift}"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::collection::Arena;
    use crate::hir::symbol::{FunctionSig, ParamSig, SymbolId};
    use crate::hir::types::HirType;
    use crate::lir::{LirBlock, LirFunction, VRegDecl};
    use crate::mir::{BasicBlockId, LocalId, LocalKind, MirType};

    #[test]
    fn param_targets_preserve_unused_parameter_slots() {
        let mut vregs = Arena::new();
        let first = vregs.push(VRegDecl {
            name: Some("first".to_string()),
            ty: MirType::I32,
            kind: LocalKind::Param,
            source: Some(LocalId::from_raw(0)),
        });
        let third = vregs.push(VRegDecl {
            name: Some("third".to_string()),
            ty: MirType::I32,
            kind: LocalKind::Param,
            source: Some(LocalId::from_raw(2)),
        });
        let mut blocks = Arena::new();
        let entry = blocks.next_id();
        blocks.push(LirBlock {
            source: BasicBlockId::from_raw(0),
            statements: Vec::new(),
            terminator: LirTerminator::Return(None),
        });
        let function = LirFunction {
            symbol: SymbolId::from_raw(0),
            sig: FunctionSig {
                ret: HirType::Void,
                params: vec![
                    ParamSig::scalar(HirType::I32),
                    ParamSig::scalar(HirType::I32),
                    ParamSig::scalar(HirType::I32),
                ],
            },
            vregs,
            frame_objects: Arena::new(),
            blocks,
            entry,
        };

        let targets = param_targets(&function);

        assert_eq!(
            targets,
            vec![
                Some(ParamTarget::VReg(first)),
                None,
                Some(ParamTarget::VReg(third)),
            ]
        );
    }
}
