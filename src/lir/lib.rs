pub mod dump;
pub mod lower;
pub mod tree;

pub use dump::{LirDump, dump_lir};
pub use lower::{function_has_calls, function_is_leaf, lower_mir_to_lir};
pub use tree::{
    FrameObject, FrameObjectId, LirBlock, LirBlockId, LirFunction, LirGlobal, LirOperand, LirPlace,
    LirProgram, LirRvalue, LirStatement, LirTerminator, RematKind, VRegDecl, VRegId,
};
