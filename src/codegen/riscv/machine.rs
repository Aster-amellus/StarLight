#[path = "machine/coalesce.rs"]
pub mod coalesce;
#[path = "machine/combine.rs"]
pub mod combine;
#[path = "machine/dump.rs"]
pub mod dump;
#[path = "machine/emit.rs"]
pub mod emit;
#[path = "machine/frame.rs"]
pub mod frame;
#[path = "machine/global_anchor.rs"]
pub mod global_anchor;
#[path = "machine/ir.rs"]
pub mod ir;
#[path = "machine/liveness.rs"]
pub mod liveness;
#[path = "machine/loop_cursor.rs"]
pub mod loop_cursor;
#[path = "machine/loop_invariant.rs"]
pub mod loop_invariant;
#[path = "machine/lower.rs"]
pub mod lower;
#[path = "machine/matrix.rs"]
pub mod matrix;
#[path = "machine/opcode.rs"]
pub mod opcode;
#[path = "machine/regalloc.rs"]
pub mod regalloc;
#[path = "machine/schedule.rs"]
pub mod schedule;
#[path = "machine/slot.rs"]
pub mod slot;
#[path = "machine/spill.rs"]
pub mod spill;
#[path = "machine/target.rs"]
pub mod target;
#[path = "machine/verify.rs"]
pub mod verify;

pub use coalesce::{MachineCopyCoalesceStats, coalesce_machine_copies};
pub use combine::{
    MachineCombineStats, MachineLoopBranchStats, combine_machine_producer_copies,
    fold_physical_producer_copies, fuse_machine_compare_branches, rotate_machine_loop_branches,
};
pub use dump::dump_machine_function;
pub use emit::emit_machine_function;
pub use frame::{
    MachineFrameGuardSplitStats, MachineFrameLayout, MachineFramePlan, layout_machine_frame,
    plan_machine_frame, split_machine_frame_guard_live_ranges,
};
pub use global_anchor::{
    GlobalAddress, GlobalAddressLayout, GlobalAnchorStats, GlobalSection, global_align,
    global_bytes, localize_owned_global_addresses, share_bounded_global_anchor,
};
pub use ir::{
    MachineBlock, MachineBlockId, MachineFrameObject, MachineFrameObjectId, MachineFunction,
    MachineInst, MachineOperand, MachineReg, MachineVRegDecl, MachineVRegId,
};
pub use liveness::{
    MachineBlockLiveness, MachineLiveInterval, MachineLiveIntervals, MachineLiveSegment,
    MachineRegAccess, analyze_machine_liveness,
};
pub use loop_cursor::{MachineLoopCursorStats, eliminate_machine_loop_control_iv};
pub use loop_invariant::{MachineLoopInvariantStats, hoist_machine_loop_constants};
pub use lower::lower_lir_function_to_machine;
pub use matrix::{MachineAllocationError, MachineAllocationInterference, MachineAllocationMatrix};
pub use opcode::{MachineOpcode, OperandProfile, PseudoOpcode, RvExtension, RvOpcode};
pub use regalloc::{
    GreedyMachineAllocation, GreedyMachineAllocationStats, GreedyMachineAllocator,
    GreedyMachineAllocatorConfig, MachineSplitPlan, MachineSplitReason,
};
pub use schedule::{
    MachineScheduleStats, schedule_machine_function, schedule_machine_function_post_ra,
    schedule_machine_function_pre_ra,
};
pub use slot::{SlotIndex, SlotPhase};
pub use spill::{
    MachineLiveRangeSplitResult, MachineSpillForwardStats, MachineSpillRewriteResult,
    forward_redundant_spill_reloads, rewrite_machine_spills,
    split_machine_live_ranges_around_calls,
};
pub use target::Rv64GcTarget;
pub use verify::verify_machine_function;

pub fn apply_machine_register_assignments(
    function: &mut MachineFunction,
    assignments: &std::collections::BTreeMap<u32, PhysReg>,
) {
    for (_, block) in function.blocks.iter_mut() {
        for inst in &mut block.insts {
            for operand in &mut inst.operands {
                let MachineOperand::Reg(MachineReg::Virt(vreg)) = operand else {
                    continue;
                };
                if let Some(reg) = assignments.get(&vreg.raw()).copied() {
                    *operand = MachineOperand::reg(MachineReg::phys(reg));
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RegClass {
    Int,
    Float,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PhysReg {
    name: &'static str,
    class: RegClass,
}

impl PhysReg {
    pub const fn new(name: &'static str, class: RegClass) -> Self {
        Self { name, class }
    }

    pub fn name(self) -> &'static str {
        self.name
    }

    pub fn class(self) -> RegClass {
        self.class
    }
}

pub const INT_CALLEE_SAVED: [PhysReg; 11] = [
    PhysReg::new("s1", RegClass::Int),
    PhysReg::new("s2", RegClass::Int),
    PhysReg::new("s3", RegClass::Int),
    PhysReg::new("s4", RegClass::Int),
    PhysReg::new("s5", RegClass::Int),
    PhysReg::new("s6", RegClass::Int),
    PhysReg::new("s7", RegClass::Int),
    PhysReg::new("s8", RegClass::Int),
    PhysReg::new("s9", RegClass::Int),
    PhysReg::new("s10", RegClass::Int),
    PhysReg::new("s11", RegClass::Int),
];

pub const INT_CALLER_SAVED_ALLOCATABLE: [PhysReg; 8] = [
    PhysReg::new("a0", RegClass::Int),
    PhysReg::new("a1", RegClass::Int),
    PhysReg::new("a2", RegClass::Int),
    PhysReg::new("a3", RegClass::Int),
    PhysReg::new("a4", RegClass::Int),
    PhysReg::new("a5", RegClass::Int),
    PhysReg::new("a6", RegClass::Int),
    PhysReg::new("a7", RegClass::Int),
];

pub const FLOAT_CALLEE_SAVED: [PhysReg; 12] = [
    PhysReg::new("fs0", RegClass::Float),
    PhysReg::new("fs1", RegClass::Float),
    PhysReg::new("fs2", RegClass::Float),
    PhysReg::new("fs3", RegClass::Float),
    PhysReg::new("fs4", RegClass::Float),
    PhysReg::new("fs5", RegClass::Float),
    PhysReg::new("fs6", RegClass::Float),
    PhysReg::new("fs7", RegClass::Float),
    PhysReg::new("fs8", RegClass::Float),
    PhysReg::new("fs9", RegClass::Float),
    PhysReg::new("fs10", RegClass::Float),
    PhysReg::new("fs11", RegClass::Float),
];

pub const FLOAT_CALLER_SAVED_ALLOCATABLE: [PhysReg; 8] = [
    PhysReg::new("fa0", RegClass::Float),
    PhysReg::new("fa1", RegClass::Float),
    PhysReg::new("fa2", RegClass::Float),
    PhysReg::new("fa3", RegClass::Float),
    PhysReg::new("fa4", RegClass::Float),
    PhysReg::new("fa5", RegClass::Float),
    PhysReg::new("fa6", RegClass::Float),
    PhysReg::new("fa7", RegClass::Float),
];

pub fn is_callee_saved(reg: PhysReg) -> bool {
    match reg.class() {
        RegClass::Int => INT_CALLEE_SAVED.contains(&reg),
        RegClass::Float => FLOAT_CALLEE_SAVED.contains(&reg),
    }
}
