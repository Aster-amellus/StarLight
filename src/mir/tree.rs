use crate::collection::{Arena, Id};
use crate::hir::symbol::{FunctionSig, SymbolId, SymbolTable};
use crate::hir::tree::GlobalInit;
use crate::hir::type_context::ObjectLayout;
use crate::hir::types::{
    CIntegerKind, ConstValue, HirType, MaskType, ScalarType, ValueType, VectorType, product_or_one,
};

pub type LocalId = Id<LocalDecl>;
pub type BasicBlockId = Id<BasicBlock>;

#[derive(Debug, Clone)]
pub struct MirProgram {
    pub symbols: SymbolTable,
    pub globals: Vec<MirGlobal>,
    pub functions: Vec<MirFunction>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MirGlobal {
    pub symbol: SymbolId,
    pub ty: MirType,
    pub object: Option<MirObjectType>,
    pub layout: Option<ObjectLayout>,
    pub init: GlobalInit,
    /// Compiler-owned storage has no source-level linkage and may be emitted
    /// under a local, read-only assembly label.
    pub compiler_internal: bool,
}

#[derive(Debug, Clone)]
pub struct MirFunction {
    pub symbol: SymbolId,
    pub sig: FunctionSig,
    pub locals: Arena<LocalDecl>,
    pub blocks: Arena<BasicBlock>,
    pub entry: BasicBlockId,
}

impl MirFunction {
    pub(crate) fn push_temp(&mut self, ty: MirType) -> LocalId {
        self.locals.push(LocalDecl::temp(ty))
    }

    pub(crate) fn push_named_temp(&mut self, name: impl Into<String>, ty: MirType) -> LocalId {
        self.locals.push(LocalDecl::named_temp(name, ty))
    }

    /// Returns the IDs that the next `N` block insertions must allocate.
    pub(crate) fn next_block_ids<const N: usize>(&self) -> Option<[BasicBlockId; N]> {
        let base = self.blocks.next_id().raw();
        let count = u32::try_from(N).ok()?;
        base.checked_add(count)?;
        Some(std::array::from_fn(|offset| {
            BasicBlockId::from_raw(base + offset as u32)
        }))
    }

    /// Returns the IDs that the next `count` block insertions must allocate.
    pub(crate) fn next_block_ids_vec(&self, count: usize) -> Option<Vec<BasicBlockId>> {
        let base = self.blocks.next_id().raw();
        let count = u32::try_from(count).ok()?;
        base.checked_add(count)?;
        Some(
            (0..count)
                .map(|offset| BasicBlockId::from_raw(base + offset))
                .collect(),
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MirType {
    Void,
    I32,
    F32,
    F64,
    CInteger(CIntegerKind),
    Pointer { pointee: ScalarType },
    Vector(VectorType),
    Mask(MaskType),
}

impl MirType {
    pub fn from_hir(ty: HirType) -> Self {
        match ty {
            HirType::Void => Self::Void,
            HirType::I32 => Self::I32,
            HirType::F32 => Self::F32,
            HirType::F64 => Self::F64,
            HirType::CInteger(kind) => Self::CInteger(kind),
            HirType::Pointer { pointee } => Self::Pointer { pointee },
            HirType::Vector(vector) => Self::Vector(vector),
            HirType::Mask(mask) => Self::Mask(mask),
        }
    }

    pub fn from_value(ty: ValueType) -> Self {
        match ty {
            ValueType::Void => Self::Void,
            ValueType::Scalar(ScalarType::I32) => Self::I32,
            ValueType::Scalar(ScalarType::F32) => Self::F32,
            ValueType::Scalar(ScalarType::F64) => Self::F64,
            ValueType::Scalar(ScalarType::CInteger(kind)) => Self::CInteger(kind),
            ValueType::Pointer { pointee } => Self::Pointer { pointee },
            ValueType::Vector(vector) => Self::Vector(vector),
            ValueType::Mask(mask) => Self::Mask(mask),
        }
    }

    pub(crate) fn from_scalar(ty: ScalarType) -> Self {
        match ty {
            ScalarType::I32 => Self::I32,
            ScalarType::F32 => Self::F32,
            ScalarType::F64 => Self::F64,
            ScalarType::CInteger(kind) => Self::CInteger(kind),
        }
    }

    pub fn scalar(self) -> Option<ScalarType> {
        match self {
            Self::I32 => Some(ScalarType::I32),
            Self::F32 => Some(ScalarType::F32),
            Self::F64 => Some(ScalarType::F64),
            Self::CInteger(kind) => Some(ScalarType::CInteger(kind)),
            Self::Void | Self::Pointer { .. } | Self::Vector(_) | Self::Mask(_) => None,
        }
    }

    pub fn name(self) -> String {
        match self {
            Self::Void => "void".to_string(),
            Self::I32 => "i32".to_string(),
            Self::F32 => "f32".to_string(),
            Self::F64 => "f64".to_string(),
            Self::CInteger(kind) => kind.name().to_string(),
            Self::Pointer { pointee } => format!("*{}", pointee.name()),
            Self::Vector(vector) => vector.name(),
            Self::Mask(mask) => mask.name(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MirObjectType {
    pub element: ScalarType,
    pub dims: Vec<usize>,
    pub layout: Option<ObjectLayout>,
}

impl MirObjectType {
    pub fn element_count(&self) -> usize {
        product_or_one(&self.dims)
    }

    pub fn display(&self) -> String {
        let dims = self
            .dims
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join("][");
        format!("[{}; {dims}]", self.element.name())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LocalKind {
    Param,
    Source,
    Temp,
    /// Compiler-owned bounded storage with pass-proven initialization.
    CompilerFrame,
    ReturnSlot,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LocalDecl {
    pub name: Option<String>,
    pub ty: MirType,
    pub object: Option<MirObjectType>,
    pub kind: LocalKind,
}

impl LocalDecl {
    pub(crate) fn temp(ty: MirType) -> Self {
        Self {
            name: None,
            ty,
            object: None,
            kind: LocalKind::Temp,
        }
    }

    pub(crate) fn named_temp(name: impl Into<String>, ty: MirType) -> Self {
        Self {
            name: Some(name.into()),
            ..Self::temp(ty)
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct BasicBlock {
    pub statements: Vec<Statement>,
    pub terminator: Terminator,
}

impl BasicBlock {
    pub fn goto(statements: Vec<Statement>, target: BasicBlockId) -> Self {
        Self {
            statements,
            terminator: Terminator::Goto(target),
        }
    }

    pub fn switch_bool(
        statements: Vec<Statement>,
        discr: Operand,
        false_target: BasicBlockId,
        true_target: BasicBlockId,
    ) -> Self {
        Self {
            statements,
            terminator: Terminator::SwitchBool {
                discr,
                false_target,
                true_target,
            },
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum Place {
    Local(LocalId),
    Global(SymbolId),
    Deref(LocalId),
    Index {
        base: Box<Place>,
        index: Operand,
        stride: usize,
        element: ScalarType,
    },
    PointerIndex {
        base: Box<Place>,
        index: Operand,
        stride: usize,
        pointee: ScalarType,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum Operand {
    Const(ConstValue),
    Copy(Box<Place>),
    Move(Box<Place>),
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum Rvalue {
    Use(Operand),
    Unary {
        op: MirUnaryOp,
        arg: Operand,
        ty: ScalarType,
    },
    Binary {
        op: MirBinaryOp,
        lhs: Operand,
        rhs: Operand,
        ty: ScalarType,
    },
    Cast {
        arg: Operand,
        from: ScalarType,
        to: ScalarType,
    },
    AddressOf(Place),
    Load(Place),
    LoadPointer {
        place: Place,
        pointee: ScalarType,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum MirUnaryOp {
    Pos,
    Neg,
    Not,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum MirBinaryOp {
    Or,
    And,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Statement {
    Assign {
        place: Place,
        rvalue: Rvalue,
    },
    Store {
        address: Operand,
        value: Operand,
        ty: ScalarType,
    },
    StorePointer {
        place: Place,
        value: Operand,
        pointee: ScalarType,
    },
    ZeroInit {
        place: Place,
        elements: usize,
        element: ScalarType,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub enum Terminator {
    Goto(BasicBlockId),
    SwitchBool {
        discr: Operand,
        false_target: BasicBlockId,
        true_target: BasicBlockId,
    },
    SwitchInt {
        discr: Operand,
        cases: Vec<SwitchIntCase>,
        default_target: BasicBlockId,
    },
    Call {
        callee: SymbolId,
        args: Vec<Operand>,
        destination: Option<Place>,
        target: BasicBlockId,
    },
    Return(Option<Operand>),
    Unreachable,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SwitchIntCase {
    pub value: i32,
    pub target: BasicBlockId,
}
