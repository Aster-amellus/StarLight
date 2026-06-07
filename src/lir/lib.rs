pub mod dump;
pub mod lower_ssa;
#[path = "passes/lib.rs"]
pub mod passes;
pub mod tree;
pub mod verify;

pub use dump::{LirDump, dump_lir};
pub use lower_ssa::lower_mir_ssa_to_lir;
pub use passes::run_lir_cleanup;
pub use tree::{
    FrameObject, FrameObjectId, LirBlock, LirBlockId, LirFunction, LirGlobal, LirOperand, LirPlace,
    LirProgram, LirRvalue, LirStatement, LirSwitchIntCase, LirTerminator, VRegDecl, VRegId,
};
pub use verify::verify_lir_program;
