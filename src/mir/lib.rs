#[path = "analysis/lib.rs"]
pub mod analysis;
pub mod builder;
pub mod dump;
#[path = "passes/lib.rs"]
pub mod passes;
pub mod tree;

pub use builder::{MirBuilder, build_mir};
pub use dump::{MirDump, dump_mir};
pub use passes::{MirPass, run_o1_passes};
pub use tree::{
    BasicBlock, BasicBlockId, LocalDecl, LocalId, LocalKind, MirBinaryOp, MirFunction, MirGlobal,
    MirObjectType, MirProgram, MirType, MirUnaryOp, Operand, Place, Rvalue, Statement, Terminator,
};
