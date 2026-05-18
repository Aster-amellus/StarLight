use super::util::*;
use super::*;

impl LirRiscvCodegen {
    pub(super) fn emit_place_value(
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
        if let Some((base, offset)) = self.simple_indexed_base_offset(function, place) {
            self.emit_simple_int_operand(function, base, "t3", cx)?;
            self.emit_load_value_from_base_offset(expected, "t3", offset, cx);
            return Ok(());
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

    pub(super) fn emit_store_place(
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

    pub(super) fn store_value_through_address(
        &self,
        program: &LirProgram,
        function: &LirFunction,
        place: &LirPlace,
        ty: MirType,
        cx: &mut LirFunctionContext,
    ) -> Result<(), CompileError> {
        if let Some((base, offset)) = self.simple_indexed_base_offset(function, place) {
            self.preserve_value_for_address_type(ty, cx);
            self.emit_simple_int_operand(function, base, "t3", cx)?;
            self.restore_value_after_address_type(ty, cx);
            self.emit_store_value_to_base_offset(ty, "t3", offset, cx);
            return Ok(());
        }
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

    pub(super) fn simple_indexed_base_offset<'a>(
        &self,
        function: &LirFunction,
        place: &'a LirPlace,
    ) -> Option<(&'a LirOperand, i64)> {
        let LirPlace::Index {
            base,
            index,
            stride,
            ..
        } = place
        else {
            return None;
        };
        let LirPlace::Deref(address) = base.as_ref() else {
            return None;
        };
        let offset = i64::from(const_i32(index)?) * *stride as i64 * 4;
        if is_imm12_i64(offset) && self.is_simple_int_operand(function, address) {
            Some((address, offset))
        } else {
            None
        }
    }

    pub(super) fn preserve_value_for_address(&self, ty: ScalarType, cx: &mut LirFunctionContext) {
        if ty == ScalarType::I32 {
            cx.line("\tmv t2, t0");
        }
    }

    pub(super) fn restore_value_after_address(&self, ty: ScalarType, cx: &mut LirFunctionContext) {
        if ty == ScalarType::I32 {
            cx.line("\tmv t0, t2");
        }
    }

    pub(super) fn preserve_value_for_address_type(&self, ty: MirType, cx: &mut LirFunctionContext) {
        if matches!(ty, MirType::I32 | MirType::Pointer { .. }) {
            cx.line("\tmv t2, t0");
        }
    }

    pub(super) fn restore_value_after_address_type(
        &self,
        ty: MirType,
        cx: &mut LirFunctionContext,
    ) {
        if matches!(ty, MirType::I32 | MirType::Pointer { .. }) {
            cx.line("\tmv t0, t2");
        }
    }

    pub(super) fn emit_place_addr(
        &self,
        program: &LirProgram,
        function: &LirFunction,
        place: &LirPlace,
        cx: &mut LirFunctionContext,
    ) -> Result<(), CompileError> {
        self.emit_place_addr_to(program, function, place, "t0", cx)
    }

    pub(super) fn emit_place_addr_to(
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
                // Fast path: Index(Deref(vreg), Const(n), stride) → addi dst, vreg, n*stride*4
                if let (LirPlace::Deref(addr), LirOperand::Const(ConstValue::I32(idx_val))) =
                    (base.as_ref(), index)
                {
                    let byte_offset = *idx_val as i64 * *stride as i64 * 4;
                    if (-2048..=2047).contains(&byte_offset)
                        && self.is_simple_int_operand(function, addr)
                    {
                        self.emit_simple_int_operand(function, addr, dst, cx)?;
                        if byte_offset != 0 {
                            cx.line(format!("\taddi {dst}, {dst}, {byte_offset}"));
                        }
                        return Ok(());
                    }
                }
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

    pub(super) fn emit_scale_index(&self, stride: usize, cx: &mut LirFunctionContext) {
        self.emit_scale_index_to(stride, "t0", cx);
    }

    pub(super) fn emit_scale_index_to(
        &self,
        stride: usize,
        dst: &str,
        cx: &mut LirFunctionContext,
    ) {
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

    pub(super) fn emit_load_from_addr(&self, ty: MirType, cx: &mut LirFunctionContext) {
        match ty {
            MirType::I32 => cx.line("\tlw t0, 0(t0)"),
            MirType::Pointer { .. } => cx.line("\tld t0, 0(t0)"),
            MirType::F32 => cx.line("\tflw ft0, 0(t0)"),
            MirType::Void => {}
        }
    }

    pub(super) fn emit_load_value_from_base_offset(
        &self,
        ty: MirType,
        base: &str,
        offset: i64,
        cx: &mut LirFunctionContext,
    ) {
        match ty {
            MirType::I32 => emit_load_word(&mut cx.asm, "t0", base, offset, "t6"),
            MirType::Pointer { .. } => emit_load_reg(&mut cx.asm, "t0", base, offset, "t6"),
            MirType::F32 => emit_load_float(&mut cx.asm, "ft0", base, offset, "t6"),
            MirType::Void => {}
        }
    }

    pub(super) fn emit_load_slot_to_value(
        &self,
        slot: &LirSlot,
        ty: MirType,
        cx: &mut LirFunctionContext,
    ) {
        match ty {
            MirType::I32 => emit_load_word(&mut cx.asm, "t0", "s0", slot.offset, "t6"),
            MirType::Pointer { .. } => emit_load_reg(&mut cx.asm, "t0", "s0", slot.offset, "t6"),
            MirType::F32 => emit_load_float(&mut cx.asm, "ft0", "s0", slot.offset, "t6"),
            MirType::Void => {}
        }
    }

    pub(super) fn emit_store_value_to_slot(
        &self,
        slot: &LirSlot,
        ty: MirType,
        cx: &mut LirFunctionContext,
    ) {
        match ty {
            MirType::I32 => emit_store_word(&mut cx.asm, "t0", "s0", slot.offset, "t6"),
            MirType::Pointer { .. } => emit_store_reg(&mut cx.asm, "t0", "s0", slot.offset, "t6"),
            MirType::F32 => emit_store_float(&mut cx.asm, "ft0", "s0", slot.offset, "t6"),
            MirType::Void => {}
        }
    }

    pub(super) fn emit_store_value_to_addr(
        &self,
        ty: ScalarType,
        addr: &str,
        cx: &mut LirFunctionContext,
    ) {
        match ty {
            ScalarType::I32 => cx.line(format!("\tsw t0, 0({addr})")),
            ScalarType::F32 => cx.line(format!("\tfsw ft0, 0({addr})")),
        }
    }

    pub(super) fn emit_store_value_to_base_offset(
        &self,
        ty: MirType,
        base: &str,
        offset: i64,
        cx: &mut LirFunctionContext,
    ) {
        match ty {
            MirType::I32 => emit_store_word(&mut cx.asm, "t0", base, offset, "t6"),
            MirType::Pointer { .. } => emit_store_reg(&mut cx.asm, "t0", base, offset, "t6"),
            MirType::F32 => emit_store_float(&mut cx.asm, "ft0", base, offset, "t6"),
            MirType::Void => {}
        }
    }

    pub(super) fn emit_truth_from_reg(&self, ty: ScalarType, cx: &mut LirFunctionContext) {
        match ty {
            ScalarType::I32 => cx.line("\tsnez t0, t0"),
            ScalarType::F32 => {
                cx.line("\tfcvt.s.w ft1, zero");
                cx.line("\tfeq.s t0, ft0, ft1");
                cx.line("\tseqz t0, t0");
            }
        }
    }

    pub(super) fn convert_value(
        &self,
        source: ScalarType,
        target: ScalarType,
        cx: &mut LirFunctionContext,
    ) {
        match (source, target) {
            (ScalarType::I32, ScalarType::F32) => cx.line("\tfcvt.s.w ft0, t0"),
            (ScalarType::F32, ScalarType::I32) => cx.line("\tfcvt.w.s t0, ft0, rtz"),
            _ => {}
        }
    }

    pub(super) fn push_value(&self, ty: MirType, cx: &mut LirFunctionContext) {
        cx.line("\taddi sp, sp, -8");
        match ty {
            MirType::F32 => cx.line("\tfsw ft0, 0(sp)"),
            MirType::I32 | MirType::Pointer { .. } => cx.line("\tsd t0, 0(sp)"),
            MirType::Void => {}
        }
    }

    pub(super) fn pop_lhs_value(&self, ty: MirType, cx: &mut LirFunctionContext) {
        match ty {
            MirType::F32 => cx.line("\tflw ft1, 0(sp)"),
            MirType::I32 | MirType::Pointer { .. } => cx.line("\tld t1, 0(sp)"),
            MirType::Void => {}
        }
        cx.line("\taddi sp, sp, 8");
    }

    pub(super) fn emit_reg_to_value(&self, ty: MirType, reg: PhysReg, cx: &mut LirFunctionContext) {
        match ty {
            MirType::F32 => emit_move_float_reg(&mut cx.asm, "ft0", reg.name()),
            MirType::I32 | MirType::Pointer { .. } => {
                emit_move_int(&mut cx.asm, "t0", reg.name());
            }
            MirType::Void => {}
        }
    }

    pub(super) fn emit_value_to_reg(&self, ty: MirType, reg: PhysReg, cx: &mut LirFunctionContext) {
        match ty {
            MirType::F32 => emit_move_float_reg(&mut cx.asm, reg.name(), "ft0"),
            MirType::I32 | MirType::Pointer { .. } => {
                emit_move_int(&mut cx.asm, reg.name(), "t0");
            }
            MirType::Void => {}
        }
    }

    pub(super) fn store_int_reg_to_slot(
        &self,
        out: &mut Vec<String>,
        reg: &str,
        slot: &LirSlot,
        ty: MirType,
    ) {
        if matches!(ty, MirType::Pointer { .. }) || slot.bytes >= 8 {
            emit_store_reg(out, reg, "s0", slot.offset, "t6");
        } else {
            emit_store_word(out, reg, "s0", slot.offset, "t6");
        }
    }

    pub(super) fn place_type(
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

    pub(super) fn operand_type(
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

    pub(super) fn place_is_object(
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

pub(super) fn place_element_type(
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
