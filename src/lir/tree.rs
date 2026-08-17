use crate::collection::{Arena, Id};
use crate::hir::symbol::{FunctionSig, SymbolId, SymbolTable};
use crate::hir::tree::GlobalInit;
use crate::hir::type_context::ObjectLayout;
use crate::hir::types::ScalarType;
use crate::mir::{
    BasicBlockId, LocalId, LocalKind, MirBinaryOp, MirObjectType, MirType, MirUnaryOp,
};

pub type VRegId = Id<VRegDecl>;
pub type FrameObjectId = Id<FrameObject>;
pub type LirBlockId = Id<LirBlock>;

#[derive(Debug, Clone)]
pub struct LirProgram {
    pub symbols: SymbolTable,
    pub globals: Vec<LirGlobal>,
    pub functions: Vec<LirFunction>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LirGlobal {
    pub symbol: SymbolId,
    pub ty: MirType,
    pub object: Option<MirObjectType>,
    pub layout: Option<ObjectLayout>,
    pub init: GlobalInit,
    pub compiler_internal: bool,
}

#[derive(Debug, Clone)]
pub struct LirFunction {
    pub symbol: SymbolId,
    pub sig: FunctionSig,
    pub vregs: Arena<VRegDecl>,
    pub frame_objects: Arena<FrameObject>,
    pub blocks: Arena<LirBlock>,
    pub entry: LirBlockId,
}

#[derive(Debug, Clone, PartialEq)]
pub struct VRegDecl {
    pub name: Option<String>,
    pub ty: MirType,
    pub kind: LocalKind,
    pub source: Option<LocalId>,
    pub memory_object: Option<LirMemoryObject>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LirMemoryObject {
    FrameObject(FrameObjectId),
    Global(SymbolId),
}

/// Object that will be allocated to stack frame
#[derive(Debug, Clone, PartialEq)]
pub struct FrameObject {
    pub name: Option<String>,
    pub ty: MirType,
    pub object: Option<MirObjectType>,
    pub kind: LocalKind,
    pub source: Option<LocalId>,
    pub bytes: i64,
    pub align: i64,
}

/// BB satisfied to CFG constraint
#[derive(Debug, Clone, PartialEq)]
pub struct LirBlock {
    pub source: BasicBlockId,
    pub statements: Vec<LirStatement>,
    pub terminator: LirTerminator,
}

/// A storage place that can read/write
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum LirPlace {
    VReg(VRegId),
    FrameObject(FrameObjectId),
    Global(SymbolId),
    Deref(Box<LirOperand>),
    Index {
        base: Box<LirPlace>,
        index: LirOperand,
        stride: usize,
        element: ScalarType,
    },
    PointerIndex {
        base: Box<LirPlace>,
        index: LirOperand,
        stride: usize,
        pointee: ScalarType,
    },
}

/// values that can be comsume
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum LirOperand {
    Const(crate::hir::types::ConstValue),
    Copy(Box<LirPlace>),
    Move(Box<LirPlace>),
}

#[derive(Debug, Clone, PartialEq)]
pub enum LirRvalue {
    Use(LirOperand),
    Unary {
        op: MirUnaryOp,
        arg: LirOperand,
        ty: ScalarType,
    },
    Binary {
        op: MirBinaryOp,
        lhs: LirOperand,
        rhs: LirOperand,
        ty: ScalarType,
    },
    Cast {
        arg: LirOperand,
        from: ScalarType,
        to: ScalarType,
    },
    AddressOf(LirPlace),
    Load(LirPlace),
    LoadPointer {
        place: LirPlace,
        pointee: ScalarType,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub enum LirStatement {
    Assign {
        place: LirPlace,
        rvalue: LirRvalue,
    },
    Store {
        address: LirOperand,
        value: LirOperand,
        ty: ScalarType,
    },
    StorePointer {
        place: LirPlace,
        value: LirOperand,
        pointee: ScalarType,
    },
    ZeroInit {
        place: LirPlace,
        elements: usize,
        element: ScalarType,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub enum LirTerminator {
    Goto(LirBlockId),
    SwitchBool {
        discr: LirOperand,
        false_target: LirBlockId,
        true_target: LirBlockId,
    },
    SwitchInt {
        discr: LirOperand,
        cases: Vec<LirSwitchIntCase>,
        default_target: LirBlockId,
    },
    Call {
        callee: SymbolId,
        args: Vec<LirOperand>,
        destination: Option<LirPlace>,
        target: LirBlockId,
    },
    Return(Option<LirOperand>),
    Unreachable,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LirSwitchIntCase {
    pub value: i32,
    pub target: LirBlockId,
}
