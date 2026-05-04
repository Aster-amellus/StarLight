pub mod builder;
pub mod dump;
pub mod tree;

pub use builder::{MirBuilder, build_mir};
pub use dump::{MirDump, dump_mir};
pub use tree::{
    BasicBlock, BasicBlockId, LocalDecl, LocalId, LocalKind, MirBinaryOp, MirFunction, MirGlobal,
    MirObjectType, MirProgram, MirType, MirUnaryOp, Operand, Place, Rvalue, Statement, Terminator,
};
