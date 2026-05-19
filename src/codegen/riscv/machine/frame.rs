use std::collections::BTreeMap;

use super::{MachineFrameObjectId, MachineFunction, PhysReg, RegClass};
use crate::codegen::riscv::asm::align_to;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MachineFrameLayout {
    pub frame_size: i64,
    pub frame_offsets: BTreeMap<u32, i64>,
    pub saved_int_offsets: Vec<(PhysReg, i64)>,
    pub saved_float_offsets: Vec<(PhysReg, i64)>,
}

impl MachineFrameLayout {
    pub fn frame_offset(&self, frame: MachineFrameObjectId) -> Option<i64> {
        self.frame_offsets.get(&frame.raw()).copied()
    }
}

pub fn layout_machine_frame(
    function: &MachineFunction,
    saved_regs: &[PhysReg],
) -> MachineFrameLayout {
    let mut used = 16i64;
    let mut saved_int_offsets = Vec::new();
    let mut saved_float_offsets = Vec::new();
    for reg in saved_regs {
        used += 8;
        match reg.class() {
            RegClass::Int => saved_int_offsets.push((*reg, -used)),
            RegClass::Float => saved_float_offsets.push((*reg, -used)),
        }
    }

    let mut frame_offsets = BTreeMap::new();
    for (id, object) in function.frame_objects.iter() {
        used = align_to(used, object.align.max(1));
        used += align_to(object.bytes.max(1), object.align.max(1));
        frame_offsets.insert(id.raw(), -used);
    }

    let outgoing = align_to(function.max_outgoing_arg_bytes.max(0), 16);
    MachineFrameLayout {
        frame_size: align_to(used + outgoing, 16),
        frame_offsets,
        saved_int_offsets,
        saved_float_offsets,
    }
}
