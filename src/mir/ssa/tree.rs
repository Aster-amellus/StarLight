use crate::collection::{Arena, Id};
use crate::hir::symbol::{FunctionSig, SymbolId, SymbolTable};
use crate::hir::types::{ConstValue, ScalarType};
use crate::mir::{
    BasicBlockId, LocalId, LocalKind, MirBinaryOp, MirGlobal, MirObjectType, MirType, MirUnaryOp,
};

pub type MirSsaValueId = Id<MirSsaValueDecl>;
pub type MirSsaBlockId = Id<MirSsaBlock>;
pub type MemoryObjectId = Id<MemoryObjectDecl>;

#[derive(Debug, Clone)]
pub struct MirSsaProgram {
    pub symbols: SymbolTable,
    pub globals: Vec<MirGlobal>,
    pub functions: Vec<MirSsaFunction>,
}

#[derive(Debug, Clone)]
pub struct MirSsaFunction {
    pub symbol: SymbolId,
    pub sig: FunctionSig,
    pub memory_objects: Arena<MemoryObjectDecl>,
    pub values: Arena<MirSsaValueDecl>,
    pub blocks: Arena<MirSsaBlock>,
    pub entry: MirSsaBlockId,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MemoryObjectDecl {
    /// Frame-capable storage that remains addressable after scalar promotion.
    pub name: Option<String>,
    pub ty: MirType,
    pub object: Option<MirObjectType>,
    pub kind: LocalKind,
    pub source: Option<LocalId>,
    pub bytes: i64,
    pub align: i64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MirSsaValueDecl {
    pub name: Option<String>,
    pub source: Option<LocalId>,
    pub ty: MirType,
    pub kind: LocalKind,
    pub origin: MirSsaValueOrigin,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MirSsaValueOrigin {
    Param(usize),
    InitialZero,
    Phi { block: MirSsaBlockId },
    Statement,
    Call,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MirSsaBlock {
    pub source: BasicBlockId,
    pub phis: Vec<MirSsaPhi>,
    pub statements: Vec<MirSsaStatement>,
    pub terminator: MirSsaTerminator,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MirSsaPhi {
    pub dst: MirSsaValueId,
    pub source: LocalId,
    pub kind: MirSsaPhiKind,
    pub incomings: Vec<MirSsaIncoming>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MirSsaPhiKind {
    Merge,
    LoopExit,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MirSsaIncoming {
    pub block: MirSsaBlockId,
    pub value: MirSsaValueId,
}

#[derive(Debug, Clone, PartialEq)]
pub enum MirSsaStatement {
    Assign {
        dst: MirSsaValueId,
        rvalue: MirSsaRvalue,
    },
    AssignPlace {
        place: MirSsaPlace,
        rvalue: MirSsaRvalue,
    },
    Store {
        address: MirSsaOperand,
        value: MirSsaOperand,
        ty: ScalarType,
    },
    ZeroInit {
        place: MirSsaPlace,
        elements: usize,
        element: ScalarType,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub enum MirSsaTerminator {
    Goto(MirSsaBlockId),
    SwitchBool {
        discr: MirSsaOperand,
        false_target: MirSsaBlockId,
        true_target: MirSsaBlockId,
    },
    SwitchInt {
        discr: MirSsaOperand,
        cases: Vec<MirSsaSwitchIntCase>,
        default_target: MirSsaBlockId,
    },
    Call {
        callee: SymbolId,
        args: Vec<MirSsaOperand>,
        destination: Option<MirSsaCallDestination>,
        target: MirSsaBlockId,
    },
    Return(Option<MirSsaOperand>),
    Unreachable,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MirSsaSwitchIntCase {
    pub value: i32,
    pub target: MirSsaBlockId,
}

#[derive(Debug, Clone, PartialEq)]
pub enum MirSsaCallDestination {
    Value(MirSsaValueId),
    Place(MirSsaPlace),
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum MirSsaPlace {
    Memory(MemoryObjectId),
    Global(SymbolId),
    Deref(Box<MirSsaOperand>),
    Index {
        base: Box<MirSsaPlace>,
        index: MirSsaOperand,
        stride: usize,
        element: ScalarType,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum MirSsaOperand {
    Const(ConstValue),
    Value(MirSsaValueId),
    CopyPlace(Box<MirSsaPlace>),
    MovePlace(Box<MirSsaPlace>),
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum MirSsaRvalue {
    Use(MirSsaOperand),
    Unary {
        op: MirUnaryOp,
        arg: MirSsaOperand,
        ty: ScalarType,
    },
    Binary {
        op: MirBinaryOp,
        lhs: MirSsaOperand,
        rhs: MirSsaOperand,
        ty: ScalarType,
    },
    Cast {
        arg: MirSsaOperand,
        from: ScalarType,
        to: ScalarType,
    },
    AddressOf(MirSsaPlace),
    Load(MirSsaPlace),
}
