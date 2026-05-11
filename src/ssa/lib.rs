pub mod builder;
pub mod dump;
pub mod passes;
pub mod tree;

pub use builder::build_ssa;
pub use dump::{SsaDump, dump_ssa};
pub use passes::optimize_ssa;
pub use tree::{
    SsaBlock, SsaBlockId, SsaCallDestination, SsaFunction, SsaIncoming, SsaOperand, SsaPhi,
    SsaPlace, SsaProgram, SsaRvalue, SsaStatement, SsaTerminator, SsaValueDecl, SsaValueId,
    SsaValueOrigin,
};
