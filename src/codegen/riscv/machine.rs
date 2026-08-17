#[path = "machine/cfg.rs"]
mod cfg;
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
#[path = "machine/loop_info.rs"]
mod loop_info;
#[path = "machine/loop_invariant.rs"]
pub mod loop_invariant;
#[path = "machine/lower.rs"]
pub mod lower;
#[path = "machine/matrix.rs"]
pub mod matrix;
#[path = "machine/modulo_schedule.rs"]
mod modulo_schedule;
#[path = "machine/opcode.rs"]
pub mod opcode;
#[path = "machine/regalloc.rs"]
pub mod regalloc;
#[path = "machine/sched_model.rs"]
mod sched_model;
#[path = "machine/schedule.rs"]
pub mod schedule;
#[path = "machine/schedule_dag.rs"]
mod schedule_dag;
#[path = "machine/slot.rs"]
pub mod slot;
#[path = "machine/spill.rs"]
pub mod spill;
#[path = "machine/swing_modulo.rs"]
pub(crate) mod swing_modulo;
#[path = "machine/target.rs"]
pub mod target;
#[path = "machine/verify.rs"]
pub mod verify;

pub use coalesce::{MachineCopyCoalesceStats, coalesce_machine_copies};
pub use combine::{
    MachineCombineStats, MachineLoopBranchStats, combine_machine_producer_copies,
    fold_physical_producer_copies, fold_post_schedule_physical_identities,
    rotate_machine_loop_branches,
};
pub use dump::dump_machine_function;
pub use emit::emit_machine_function;
pub use frame::{
    MachineFrameLayout, MachineFramePlan, finalize_machine_frame_operands, layout_machine_frame,
    plan_machine_frame,
};
pub use global_anchor::{
    GlobalAddress, GlobalAddressLayout, GlobalAnchorStats, GlobalSection, global_align,
    global_bytes, localize_owned_global_addresses, share_dominating_global_anchor,
};
pub(crate) use global_anchor::{
    share_block_local_global_addresses, share_bounded_natural_loop_global_addresses,
    share_natural_loop_global_addresses,
};
pub use ir::{
    MachineBlock, MachineBlockId, MachineFrameObject, MachineFrameObjectId, MachineFunction,
    MachineInst, MachineOperand, MachineReg, MachineVRegDecl, MachineVRegId, MachineVectorAbi,
    VectorLmul,
};
pub use liveness::{
    MachineBlockLiveness, MachineLiveInterval, MachineLiveIntervals, MachineLiveSegment,
    MachineRegAccess, analyze_machine_liveness,
};
pub(crate) use loop_cursor::eliminate_machine_loop_control_iv_preserving_entry_guards;
pub use loop_cursor::{MachineLoopCursorStats, eliminate_machine_loop_control_iv};
pub use loop_invariant::{
    MachineInvariantDivisorStats, MachineLoopInvariantStats, hoist_machine_loop_constants,
    strength_reduce_machine_loop_divisors,
};
pub(crate) use loop_invariant::{
    hoist_machine_natural_loop_constants, hoist_machine_simple_loop_constants,
};
pub use lower::lower_lir_function_to_machine;
pub(crate) use lower::{MachineLoweringOutput, lower_lir_function_to_machine_with_maps};
pub use matrix::{MachineAllocationError, MachineAllocationInterference, MachineAllocationMatrix};
pub(crate) use modulo_schedule::{
    ModuloPipelineStats, ModuloSearchBudget, pipeline_modulo_loop_candidates,
};
pub use opcode::{MachineOpcode, OperandProfile, PseudoOpcode, RvExtension, RvOpcode};
pub use regalloc::{
    GreedyMachineAllocation, GreedyMachineAllocationStats, GreedyMachineAllocator,
    GreedyMachineAllocatorConfig, MachineSplitPlan, MachineSplitReason,
};
pub(crate) use sched_model::MachineSchedModel;
pub use sched_model::{
    RiscvInstructionTiming, RiscvModuloSchedulerConfig, RiscvResourceUsage, RiscvSchedResource,
};
pub use schedule::{MachineScheduleStats, schedule_machine_function};
pub use slot::{SlotIndex, SlotPhase};
pub use spill::{MachineSpillRewriteResult, rewrite_machine_spills};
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

/// Architectural register bank, kept orthogonal to scalar value classes.
///
/// Vector integer values still have `RegClass::Int`; the bank prevents them
/// from being allocated to GPRs without making every scalar-only pass handle
/// vector-specific classes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MachineRegBank {
    Scalar,
    Vector,
    Mask,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PhysReg {
    name: &'static str,
    class: RegClass,
    bank: MachineRegBank,
}

impl PhysReg {
    pub const fn new(name: &'static str, class: RegClass) -> Self {
        Self {
            name,
            class,
            bank: MachineRegBank::Scalar,
        }
    }

    pub const fn new_banked(name: &'static str, class: RegClass, bank: MachineRegBank) -> Self {
        Self { name, class, bank }
    }

    pub fn name(self) -> &'static str {
        self.name
    }

    pub fn class(self) -> RegClass {
        self.class
    }

    pub fn bank(self) -> MachineRegBank {
        self.bank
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
    if reg.bank() != MachineRegBank::Scalar {
        return false;
    }
    match reg.class() {
        RegClass::Int => INT_CALLEE_SAVED.contains(&reg),
        RegClass::Float => FLOAT_CALLEE_SAVED.contains(&reg),
    }
}
