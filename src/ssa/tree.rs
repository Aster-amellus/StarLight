use crate::collection::{Arena, Id};
use crate::hir::symbol::{FunctionSig, SymbolId, SymbolTable};
use crate::hir::types::{ConstValue, ScalarType};
use crate::mir::{BasicBlockId, LocalId, LocalKind, MirBinaryOp, MirGlobal, MirType, MirUnaryOp};

pub type SsaValueId = Id<SsaValueDecl>;
pub type SsaBlockId = Id<SsaBlock>;

#[derive(Debug, Clone)]
pub struct SsaProgram {
    pub symbols: SymbolTable,
    pub globals: Vec<MirGlobal>,
    pub functions: Vec<SsaFunction>,
}

#[derive(Debug, Clone)]
pub struct SsaFunction {
    pub symbol: SymbolId,
    pub sig: FunctionSig,
    pub values: Arena<SsaValueDecl>,
    pub blocks: Arena<SsaBlock>,
    pub entry: SsaBlockId,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SsaValueDecl {
    pub source: Option<LocalId>,
    pub ty: MirType,
    pub kind: LocalKind,
    pub origin: SsaValueOrigin,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SsaValueOrigin {
    Param(usize),
    InitialZero,
    Phi { block: SsaBlockId },
    Statement,
    Call,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SsaBlock {
    pub source: BasicBlockId,
    pub phis: Vec<SsaPhi>,
    pub statements: Vec<SsaStatement>,
    pub terminator: SsaTerminator,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SsaPhi {
    pub dst: SsaValueId,
    pub source: LocalId,
    pub incomings: Vec<SsaIncoming>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SsaIncoming {
    pub block: SsaBlockId,
    pub value: SsaValueId,
}

#[derive(Debug, Clone, PartialEq)]
pub enum SsaStatement {
    Assign {
        dst: SsaValueId,
        rvalue: SsaRvalue,
    },
    AssignPlace {
        place: SsaPlace,
        rvalue: SsaRvalue,
    },
    Store {
        address: SsaOperand,
        value: SsaOperand,
        ty: ScalarType,
    },
    ZeroInit {
        place: SsaPlace,
        elements: usize,
        element: ScalarType,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub enum SsaTerminator {
    Goto(SsaBlockId),
    SwitchBool {
        discr: SsaOperand,
        false_target: SsaBlockId,
        true_target: SsaBlockId,
    },
    Call {
        callee: SymbolId,
        args: Vec<SsaOperand>,
        destination: Option<SsaCallDestination>,
        target: SsaBlockId,
    },
    Return(Option<SsaOperand>),
    Unreachable,
}

#[derive(Debug, Clone, PartialEq)]
pub enum SsaCallDestination {
    Value(SsaValueId),
    Place(SsaPlace),
}

#[derive(Debug, Clone, PartialEq)]
pub enum SsaPlace {
    Local(LocalId),
    Global(SymbolId),
    Deref(Box<SsaOperand>),
    Index {
        base: Box<SsaPlace>,
        index: SsaOperand,
        stride: usize,
        element: ScalarType,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub enum SsaOperand {
    Const(ConstValue),
    Value(SsaValueId),
    CopyPlace(Box<SsaPlace>),
    MovePlace(Box<SsaPlace>),
}

#[derive(Debug, Clone, PartialEq)]
pub enum SsaRvalue {
    Use(SsaOperand),
    Unary {
        op: MirUnaryOp,
        arg: SsaOperand,
        ty: ScalarType,
    },
    Binary {
        op: MirBinaryOp,
        lhs: SsaOperand,
        rhs: SsaOperand,
        ty: ScalarType,
    },
    Cast {
        arg: SsaOperand,
        from: ScalarType,
        to: ScalarType,
    },
    AddressOf(SsaPlace),
    Load(SsaPlace),
}
