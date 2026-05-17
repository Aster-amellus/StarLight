use super::util::*;
use super::*;

impl LirRiscvCodegen {
    pub(super) fn store_params(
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

    pub(super) fn param_staging_needed(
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

    pub(super) fn store_params_staged(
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

    pub(super) fn store_param_float(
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

    pub(super) fn store_param_int(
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

    pub(super) fn emit_call(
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

    pub(super) fn emit_call_with_staged_args(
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

    pub(super) fn call_arg_stage_flags(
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

    pub(super) fn emit_int_arg_to_reg(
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

    pub(super) fn emit_float_arg_to_reg(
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

    pub(super) fn emit_call_result(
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
}

pub(super) fn param_targets(function: &LirFunction) -> Vec<Option<ParamTarget>> {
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

pub(super) fn param_source_registers(function: &LirFunction) -> Vec<Option<AbiArgReg>> {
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

pub(super) fn param_target_reg(cx: &LirFunctionContext, target: ParamTarget) -> Option<PhysReg> {
    match target {
        ParamTarget::VReg(vreg) => cx.allocated_reg(vreg),
        ParamTarget::Frame(_) => None,
    }
}

pub(super) fn call_arg_register_targets(arg_tys: &[MirType]) -> Vec<Option<AbiArgReg>> {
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

pub(super) fn operand_allocated_regs(
    operand: &LirOperand,
    cx: &LirFunctionContext,
) -> Vec<PhysReg> {
    let mut regs = Vec::new();
    match operand {
        LirOperand::Copy(place) | LirOperand::Move(place) => {
            place_allocated_regs(place, cx, &mut regs);
        }
        LirOperand::Const(_) => {}
    }
    regs
}

pub(super) fn place_allocated_regs(
    place: &LirPlace,
    cx: &LirFunctionContext,
    out: &mut Vec<PhysReg>,
) {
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

pub(super) fn push_unique_reg(regs: &mut Vec<PhysReg>, reg: PhysReg) {
    if !regs.contains(&reg) {
        regs.push(reg);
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
