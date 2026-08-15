pub mod builder;
pub mod dump;
pub mod symbol;
pub mod tree;
pub mod types;

pub use builder::{HirBuilder, build_typed_hir};
pub use dump::{HirDump, dump_hir};
pub use symbol::{FunctionSig, ParamSig, Symbol, SymbolId, SymbolKind, SymbolLookup, SymbolTable};
pub use tree::{
    GlobalInit, HirBinaryOp, HirBlock, HirBlockItem, HirDecl, HirExpr, HirExprKind, HirForInit,
    HirFunction, HirGlobal, HirInit, HirParam, HirPlace, HirProgram, HirStmt, HirSwitchArm,
    HirSwitchLabel, HirUnaryOp, HirUpdateOp, NormalizedInit, PlaceType,
};
pub use types::{ArrayType, ConstValue, HirType, ScalarType, TypeOf, ValueType};
