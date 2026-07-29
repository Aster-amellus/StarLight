pub mod analysis;
pub mod builder;
pub mod dump;
pub mod pass_manager;
pub mod passes;
pub mod promotion;
pub mod tree;
pub mod verify;

pub use builder::build_ssa;
pub use dump::dump_ssa;
pub use pass_manager::{MirSsaPassDebugOptions, SsaPassStats};
pub(crate) use passes::deconstruct_lcssa;
pub use passes::{MAX_SSA_OPT_ROUNDS, optimize_ssa, optimize_ssa_with_debug};
pub use promotion::SsaLitePlan;
pub use tree::{
    MemoryObjectDecl, MemoryObjectId, MirSsaBlock, MirSsaBlockId, MirSsaCallDestination,
    MirSsaFunction, MirSsaIncoming, MirSsaOperand, MirSsaPhi, MirSsaPhiKind, MirSsaPlace,
    MirSsaProgram, MirSsaRvalue, MirSsaStatement, MirSsaTerminator, MirSsaValueDecl, MirSsaValueId,
    MirSsaValueOrigin,
};
pub use verify::{verify_mir_ssa_lcssa, verify_mir_ssa_program};
