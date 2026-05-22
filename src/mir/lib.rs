pub mod affine;
#[path = "analysis/lib.rs"]
pub mod analysis;
pub mod builder;
pub mod dump;
pub mod pass_manager;
#[path = "passes/lib.rs"]
pub mod passes;
pub mod scop;
pub mod tree;
pub mod verify;

pub use builder::{MirBuilder, build_mir};
pub use dump::{MirDump, dump_mir};
pub use pass_manager::{MirPassContext, MirPassDebugOptions, run_mir_pipeline};
pub use passes::{MirPass, lower_large_zero_inits, run_o1_passes, run_o1_passes_with_debug};
pub use tree::{
    BasicBlock, BasicBlockId, LocalDecl, LocalId, LocalKind, MirBinaryOp, MirFunction, MirGlobal,
    MirObjectType, MirProgram, MirType, MirUnaryOp, Operand, Place, Rvalue, Statement, Terminator,
};
pub use verify::verify_mir_program;
