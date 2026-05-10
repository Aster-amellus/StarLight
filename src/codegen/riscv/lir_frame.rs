use std::collections::HashMap;

use crate::error::CompileError;
use crate::lir::{FrameObjectId, LirBlockId, RematKind, VRegId};
use crate::mir::MirType;

use super::asm::{align_to};
use super::lir_regalloc::{LirRegisterAssignments, vreg_remat_kind};
use super::machine::PhysReg;

#[derive(Debug, Clone)]
pub(crate) struct LirSlot {
    pub(crate) offset: i64,
    pub(crate) ty: MirType,
    pub(crate) bytes: i64,
}

#[derive(Debug)]
pub(crate) struct LirFunctionContext {
    pub(crate) asm: Vec<String>,
    pub(crate) vreg_slots: HashMap<u32, LirSlot>,
    pub(crate) frame_slots: HashMap<u32, LirSlot>,
    pub(crate) stack_used: i64,
    pub(crate) label_base: String,
    pub(crate) epilogue_label: String,
    pub(crate) saved_int_offsets: Vec<(PhysReg, i64)>,
    pub(crate) saved_float_offsets: Vec<(PhysReg, i64)>,
    pub(crate) is_leaf: bool,
    pub(crate) uses_fp: bool,
    reg_assignments: LirRegisterAssignments,
}

impl LirFunctionContext {
    pub(crate) fn new(
        function_name: &str,
        reg_assignments: LirRegisterAssignments,
        _is_leaf: bool,
    ) -> Self {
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
            vreg_slots: HashMap::new(),
            frame_slots: HashMap::new(),
            stack_used,
            label_base: function_name.to_string(),
            epilogue_label: format!(".L_{function_name}_epilogue"),
            saved_int_offsets,
            saved_float_offsets,
            reg_assignments,
            is_leaf: false,
            uses_fp: true,
        }
    }

    pub(crate) fn line(&mut self, text: impl Into<String>) {
        self.asm.push(text.into());
    }

    pub(crate) fn block_label(&self, block: LirBlockId) -> String {
        format!(".L_{}_bb{}", self.label_base, block.raw())
    }

    pub(crate) fn alloc(&mut self, bytes: i64, align: i64) -> i64 {
        self.stack_used = align_to(self.stack_used, align);
        self.stack_used += align_to(bytes, align);
        -self.stack_used
    }

    pub(crate) fn alloc_compressed(&mut self, bytes: i64, align: i64, want_compressed: bool) -> i64 {
        if !want_compressed || !self.uses_fp {
            return self.alloc(bytes, align);
        }
        let offset = self.alloc(bytes, align);
        offset
    }

    pub(crate) fn vreg_slot(&self, vreg: VRegId) -> Result<&LirSlot, CompileError> {
        self.vreg_slots
            .get(&vreg.raw())
            .ok_or_else(|| CompileError::new("internal error: missing LIR vreg slot"))
    }

    pub(crate) fn frame_slot(&self, object: FrameObjectId) -> Result<&LirSlot, CompileError> {
        self.frame_slots
            .get(&object.raw())
            .ok_or_else(|| CompileError::new("internal error: missing LIR frame object slot"))
    }

    pub(crate) fn allocated_reg(&self, vreg: VRegId) -> Option<PhysReg> {
        self.reg_assignments.get(vreg)
    }

    pub(crate) fn has_remat(&self, function: &crate::lir::LirFunction, vreg: VRegId) -> Option<RematKind> {
        vreg_remat_kind(function, vreg)
    }

    pub(crate) fn frame_register(&self) -> &str {
        if self.uses_fp { "s0" } else { "sp" }
    }
}
