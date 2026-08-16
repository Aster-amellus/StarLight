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
    StorePointer {
        place: MirSsaPlace,
        value: MirSsaOperand,
        pointee: ScalarType,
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
    PointerIndex {
        base: Box<MirSsaPlace>,
        index: MirSsaOperand,
        stride: usize,
        pointee: ScalarType,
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
    LoadPointer {
        place: MirSsaPlace,
        pointee: ScalarType,
    },
}

impl MirSsaStatement {
    /// Visits SSA uses only; statement destinations remain definitions.
    pub(crate) fn visit_values(&self, visit: &mut impl FnMut(MirSsaValueId)) {
        match self {
            Self::Assign { rvalue, .. } => rvalue.visit_values(visit),
            Self::AssignPlace { place, rvalue } => {
                place.visit_values(visit);
                rvalue.visit_values(visit);
            }
            Self::Store { address, value, .. } => {
                address.visit_values(visit);
                value.visit_values(visit);
            }
            Self::StorePointer { place, value, .. } => {
                place.visit_values(visit);
                value.visit_values(visit);
            }
            Self::ZeroInit { place, .. } => place.visit_values(visit),
        }
    }

    /// Visits each operand before recursively visiting a remaining place operand.
    pub(crate) fn visit_operands_mut(&mut self, visit: &mut impl FnMut(&mut MirSsaOperand)) {
        match self {
            Self::Assign { rvalue, .. } => rvalue.visit_operands_mut(visit),
            Self::AssignPlace { place, rvalue } => {
                place.visit_operands_mut(visit);
                rvalue.visit_operands_mut(visit);
            }
            Self::Store { address, value, .. } => {
                address.visit_operands_mut(visit);
                value.visit_operands_mut(visit);
            }
            Self::StorePointer { place, value, .. } => {
                place.visit_operands_mut(visit);
                value.visit_operands_mut(visit);
            }
            Self::ZeroInit { place, .. } => place.visit_operands_mut(visit),
        }
    }
}

impl MirSsaTerminator {
    /// Visits SSA uses, excluding a call's value destination definition.
    pub(crate) fn visit_values(&self, visit: &mut impl FnMut(MirSsaValueId)) {
        match self {
            Self::SwitchBool { discr, .. } | Self::SwitchInt { discr, .. } => {
                discr.visit_values(visit);
            }
            Self::Call {
                args, destination, ..
            } => {
                for argument in args {
                    argument.visit_values(visit);
                }
                if let Some(MirSsaCallDestination::Place(place)) = destination {
                    place.visit_values(visit);
                }
            }
            Self::Return(Some(value)) => value.visit_values(visit),
            Self::Goto(_) | Self::Return(None) | Self::Unreachable => {}
        }
    }

    pub(crate) fn visit_operands_mut(&mut self, visit: &mut impl FnMut(&mut MirSsaOperand)) {
        match self {
            Self::SwitchBool { discr, .. } | Self::SwitchInt { discr, .. } => {
                discr.visit_operands_mut(visit);
            }
            Self::Call {
                args, destination, ..
            } => {
                for argument in args {
                    argument.visit_operands_mut(visit);
                }
                if let Some(MirSsaCallDestination::Place(place)) = destination {
                    place.visit_operands_mut(visit);
                }
            }
            Self::Return(Some(value)) => value.visit_operands_mut(visit),
            Self::Goto(_) | Self::Return(None) | Self::Unreachable => {}
        }
    }
}

impl MirSsaRvalue {
    pub(crate) fn visit_values(&self, visit: &mut impl FnMut(MirSsaValueId)) {
        match self {
            Self::Use(operand)
            | Self::Unary { arg: operand, .. }
            | Self::Cast { arg: operand, .. } => operand.visit_values(visit),
            Self::Binary { lhs, rhs, .. } => {
                lhs.visit_values(visit);
                rhs.visit_values(visit);
            }
            Self::AddressOf(place) | Self::Load(place) | Self::LoadPointer { place, .. } => {
                place.visit_values(visit);
            }
        }
    }

    pub(crate) fn visit_operands_mut(&mut self, visit: &mut impl FnMut(&mut MirSsaOperand)) {
        match self {
            Self::Use(operand)
            | Self::Unary { arg: operand, .. }
            | Self::Cast { arg: operand, .. } => operand.visit_operands_mut(visit),
            Self::Binary { lhs, rhs, .. } => {
                lhs.visit_operands_mut(visit);
                rhs.visit_operands_mut(visit);
            }
            Self::AddressOf(place) | Self::Load(place) | Self::LoadPointer { place, .. } => {
                place.visit_operands_mut(visit);
            }
        }
    }
}

impl MirSsaOperand {
    fn visit_values(&self, visit: &mut impl FnMut(MirSsaValueId)) {
        match self {
            Self::Value(value) => visit(*value),
            Self::CopyPlace(place) | Self::MovePlace(place) => place.visit_values(visit),
            Self::Const(_) => {}
        }
    }

    fn visit_operands_mut(&mut self, visit: &mut impl FnMut(&mut MirSsaOperand)) {
        visit(self);
        if let Self::CopyPlace(place) | Self::MovePlace(place) = self {
            place.visit_operands_mut(visit);
        }
    }
}

impl MirSsaPlace {
    fn visit_values(&self, visit: &mut impl FnMut(MirSsaValueId)) {
        match self {
            Self::Deref(address) => address.visit_values(visit),
            Self::Index { base, index, .. } => {
                base.visit_values(visit);
                index.visit_values(visit);
            }
            Self::PointerIndex { base, index, .. } => {
                base.visit_values(visit);
                index.visit_values(visit);
            }
            Self::Memory(_) | Self::Global(_) => {}
        }
    }

    fn visit_operands_mut(&mut self, visit: &mut impl FnMut(&mut MirSsaOperand)) {
        match self {
            Self::Deref(address) => address.visit_operands_mut(visit),
            Self::Index { base, index, .. } => {
                base.visit_operands_mut(visit);
                index.visit_operands_mut(visit);
            }
            Self::PointerIndex { base, index, .. } => {
                base.visit_operands_mut(visit);
                index.visit_operands_mut(visit);
            }
            Self::Memory(_) | Self::Global(_) => {}
        }
    }
}
