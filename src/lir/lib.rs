pub mod dump;
pub mod lower;
pub mod lower_ssa;
#[path = "passes/lib.rs"]
pub mod passes;
pub mod tree;

pub use dump::{LirDump, dump_lir};
pub use lower::lower_mir_to_lir;
pub use lower_ssa::{
    SsaLirProfitability, SsaLirSelection, SsaLirSelectionKind, estimate_ssa_lir_profitability,
    lower_ssa_to_lir,
};
pub use passes::run_lir_cleanup;
pub use tree::{
    FrameObject, FrameObjectId, LirBlock, LirBlockId, LirFunction, LirGlobal, LirOperand, LirPlace,
    LirProgram, LirRvalue, LirStatement, LirTerminator, VRegDecl, VRegId,
};
