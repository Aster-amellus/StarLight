use std::collections::HashMap;

use crate::error::CompileError;
use crate::mir::{BasicBlockId, LocalId, MirType};

use super::asm::align_to;
use super::machine::{PhysReg, RegisterAssignments};

#[derive(Debug, Clone)]
pub(crate) struct LocalSlot {
    pub(crate) offset: i64,
    pub(crate) ty: MirType,
    pub(crate) bytes: i64,
}

#[derive(Debug)]
pub(crate) struct FunctionContext {
    pub(crate) asm: Vec<String>,
    pub(crate) local_slots: HashMap<u32, LocalSlot>,
    pub(crate) stack_used: i64,
    pub(crate) label_base: String,
    pub(crate) epilogue_label: String,
    pub(crate) saved_int_offsets: Vec<(PhysReg, i64)>,
    pub(crate) saved_float_offsets: Vec<(PhysReg, i64)>,
    reg_assignments: RegisterAssignments,
}

impl FunctionContext {
    pub(crate) fn new(function_name: &str, reg_assignments: RegisterAssignments) -> Self {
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
            saved_int_offsets,
            saved_float_offsets,
            reg_assignments,
        }
    }

    pub(crate) fn line(&mut self, text: impl Into<String>) {
        self.asm.push(text.into());
    }

    pub(crate) fn block_label(&self, block: BasicBlockId) -> String {
        format!(".L_{}_bb{}", self.label_base, block.raw())
    }

    pub(crate) fn alloc(&mut self, bytes: i64, align: i64) -> i64 {
        self.stack_used = align_to(self.stack_used, align);
        self.stack_used += align_to(bytes, align);
        -self.stack_used
    }

    pub(crate) fn slot(&self, local: LocalId) -> Result<&LocalSlot, CompileError> {
        self.local_slots
            .get(&local.raw())
            .ok_or_else(|| CompileError::new("internal error: missing MIR local slot"))
    }

    pub(crate) fn allocated_reg(&self, local: LocalId) -> Option<PhysReg> {
        self.reg_assignments.get(local)
    }
}
