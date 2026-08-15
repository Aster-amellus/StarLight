#[path = "analysis/lib.rs"]
pub mod analysis;
pub mod builder;
pub mod core;
pub mod dump;
pub mod pass_manager;
#[path = "passes/lib.rs"]
pub mod passes;
#[path = "ssa/lib.rs"]
pub mod ssa;
pub mod tree;
pub mod verify;

pub use builder::{MirBuilder, build_mir};
pub use dump::{MirDump, dump_mir};
pub use pass_manager::{MirPassContext, MirPassDebugOptions, run_mir_pipeline};
pub use passes::{
    MirPass, run_o1_passes, run_o1_passes_with_debug, run_o1_vector_passes_with_debug,
    run_required_pre_ssa_lowering, run_required_pre_vector_lowering,
};
pub use tree::{
    BasicBlock, BasicBlockId, LocalDecl, LocalId, LocalKind, MirBinaryOp, MirFunction, MirGlobal,
    MirObjectType, MirProgram, MirType, MirUnaryOp, Operand, Place, Rvalue, Statement,
    SwitchIntCase, Terminator,
};
pub use verify::verify_mir_program;
