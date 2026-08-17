use std::collections::BTreeMap;

use crate::hir::TargetDataModel;
use crate::hir::symbol::SymbolId;
use crate::hir::type_context::{BitFieldLayout, TypeContext, TypeId};
use crate::hir::types::{
    ArrayType, ConstValue, MaskType, ScalarType, TypeOf, ValueType, VectorType,
};

#[derive(Debug)]
pub struct HirProgram {
    pub symbols: crate::hir::symbol::SymbolTable,
    pub globals: Vec<HirGlobal>,
    pub functions: Vec<HirFunction>,
    data_model: TargetDataModel,
    type_context: TypeContext,
    symbol_types: BTreeMap<SymbolId, TypeId>,
}

impl HirProgram {
    pub(crate) fn new(
        symbols: crate::hir::symbol::SymbolTable,
        globals: Vec<HirGlobal>,
        functions: Vec<HirFunction>,
        data_model: TargetDataModel,
        type_context: TypeContext,
        symbol_types: BTreeMap<SymbolId, TypeId>,
    ) -> Self {
        Self {
            symbols,
            globals,
            functions,
            data_model,
            type_context,
            symbol_types,
        }
    }

    pub const fn type_context(&self) -> &TypeContext {
        &self.type_context
    }

    pub const fn data_model(&self) -> &TargetDataModel {
        &self.data_model
    }

    pub fn symbol_type(&self, symbol: SymbolId) -> Option<TypeId> {
        self.symbol_types.get(&symbol).copied()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct HirGlobal {
    pub symbol: SymbolId,
    pub init: GlobalInit,
}

#[derive(Debug, Clone, PartialEq)]
pub enum GlobalInit {
    Zero,
    ConstWords(Vec<u32>),
    ConstBytes(Vec<u8>),
}

#[derive(Debug, Clone, PartialEq)]
pub struct HirFunction {
    pub symbol: SymbolId,
    pub ret: crate::hir::types::HirType,
    pub params: Vec<HirParam>,
    pub body: HirBlock,
}

#[derive(Debug, Clone, PartialEq)]
pub struct HirParam {
    pub symbol: SymbolId,
}

#[derive(Debug, Clone, PartialEq)]
pub struct HirBlock {
    pub items: Vec<HirBlockItem>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum HirBlockItem {
    Decl(HirDecl),
    Stmt(HirStmt),
}

#[derive(Debug, Clone, PartialEq)]
pub struct HirDecl {
    pub symbol: SymbolId,
    pub init: Option<HirInit>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum HirInit {
    Scalar(HirExpr),
    Aggregate(NormalizedInit),
}

#[derive(Debug, Clone, PartialEq)]
pub struct NormalizedInit {
    pub element: ScalarType,
    pub dims: Vec<usize>,
    pub elements: Vec<Option<HirExpr>>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum HirStmt {
    Block(HirBlock),
    Empty,
    Expr(HirExpr),
    Assign {
        target: HirPlace,
        value: HirExpr,
    },
    If {
        cond: HirExpr,
        then_branch: Box<HirStmt>,
        else_branch: Option<Box<HirStmt>>,
    },
    While {
        cond: HirExpr,
        body: Box<HirStmt>,
    },
    For {
        init: Option<HirForInit>,
        cond: Option<HirExpr>,
        step: Option<HirExpr>,
        body: Box<HirStmt>,
    },
    DoWhile {
        body: Box<HirStmt>,
        cond: HirExpr,
    },
    Switch {
        discr: HirExpr,
        prologue: HirBlock,
        arms: Vec<HirSwitchArm>,
    },
    Break,
    Continue,
    Return(Option<HirExpr>),
}

#[derive(Debug, Clone, PartialEq)]
pub enum HirForInit {
    Decls(Vec<HirDecl>),
    Expr(HirExpr),
}

#[derive(Debug, Clone, PartialEq)]
pub struct HirSwitchArm {
    pub label: HirSwitchLabel,
    pub body: HirBlock,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HirSwitchLabel {
    Case(i32),
    Default,
}

#[derive(Debug, Clone, PartialEq)]
pub struct HirExpr {
    pub ty: ValueType,
    pub kind: HirExprKind,
}

impl HirExpr {
    pub fn new(ty: ValueType, kind: HirExprKind) -> Self {
        Self { ty, kind }
    }
}

impl TypeOf for HirExpr {
    fn value_type(&self) -> ValueType {
        self.ty
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum HirExprKind {
    Const(ConstValue),
    Place(HirPlace),
    AddressOf(HirPlace),
    Call {
        callee: SymbolId,
        args: Vec<HirExpr>,
    },
    Unary {
        op: HirUnaryOp,
        expr: Box<HirExpr>,
    },
    Binary {
        op: HirBinaryOp,
        lhs: Box<HirExpr>,
        rhs: Box<HirExpr>,
    },
    Conditional {
        cond: Box<HirExpr>,
        then_expr: Box<HirExpr>,
        else_expr: Box<HirExpr>,
    },
    Assign {
        target: HirPlace,
        value: Box<HirExpr>,
    },
    CompoundAssign {
        target: HirPlace,
        op: HirBinaryOp,
        rhs: Box<HirExpr>,
        operation_ty: ScalarType,
    },
    Update {
        target: HirPlace,
        op: HirUpdateOp,
        prefix: bool,
    },
    Cast {
        expr: Box<HirExpr>,
        to: ScalarType,
    },
    VectorIntrinsic {
        intrinsic: VectorIntrinsic,
        args: Vec<HirExpr>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VectorIntrinsic {
    SetVl {
        ty: RvvVectorType,
    },
    Load {
        ty: RvvVectorType,
    },
    Store {
        ty: RvvVectorType,
    },
    MaskedStore {
        ty: RvvVectorType,
    },
    Splat {
        ty: RvvVectorType,
    },
    Binary {
        ty: RvvVectorType,
        op: VectorBinaryOp,
    },
    Compare {
        ty: RvvVectorType,
        op: VectorCompareOp,
    },
}

impl VectorIntrinsic {
    pub fn supported() -> Vec<Self> {
        let mut intrinsics = Vec::new();
        for ty in RvvVectorType::ALL {
            intrinsics.extend([
                Self::SetVl { ty },
                Self::Load { ty },
                Self::Store { ty },
                Self::MaskedStore { ty },
                Self::Splat { ty },
                Self::Compare {
                    ty,
                    op: VectorCompareOp::Equal,
                },
            ]);
            intrinsics.extend(
                VectorBinaryOp::ALL
                    .into_iter()
                    .map(|op| Self::Binary { ty, op }),
            );
        }
        intrinsics
    }

    pub fn from_source_name(name: &str) -> Option<Self> {
        Self::supported()
            .into_iter()
            .find(|intrinsic| intrinsic.source_name() == name)
    }

    pub fn source_name(self) -> String {
        let ty = self.rvv_type();
        match self {
            Self::SetVl { .. } => format!("__riscv_vsetvl_{}", ty.config_suffix()),
            Self::Load { .. } => format!("__riscv_vle{}_v_{}", ty.sew(), ty.value_suffix()),
            Self::Store { .. } => format!("__riscv_vse{}_v_{}", ty.sew(), ty.value_suffix()),
            Self::MaskedStore { .. } => {
                format!("__riscv_vse{}_v_{}_m", ty.sew(), ty.value_suffix())
            }
            Self::Splat { .. } => {
                format!("__riscv_vmv_v_x_{}", ty.value_suffix())
            }
            Self::Binary { op, .. } => {
                format!("__riscv_{}_vv_{}", op.source_mnemonic(), ty.value_suffix())
            }
            Self::Compare { op, .. } => format!(
                "__riscv_{}_vv_{}_{}",
                op.source_mnemonic(),
                ty.value_suffix(),
                ty.mask_suffix()
            ),
        }
    }

    pub const fn rvv_type(self) -> RvvVectorType {
        match self {
            Self::SetVl { ty }
            | Self::Load { ty }
            | Self::Store { ty }
            | Self::MaskedStore { ty }
            | Self::Splat { ty }
            | Self::Binary { ty, .. }
            | Self::Compare { ty, .. } => ty,
        }
    }

    pub const fn vector_type(self) -> VectorType {
        self.rvv_type().vector_type()
    }

    pub const fn mask_type(self) -> MaskType {
        self.rvv_type().mask_type()
    }

    pub const fn is_void(self) -> bool {
        matches!(self, Self::Store { .. } | Self::MaskedStore { .. })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum VectorBinaryOp {
    Add,
    Sub,
    Mul,
    BitAnd,
    BitOr,
    BitXor,
}

impl VectorBinaryOp {
    pub const ALL: [Self; 6] = [
        Self::Add,
        Self::Sub,
        Self::Mul,
        Self::BitAnd,
        Self::BitOr,
        Self::BitXor,
    ];

    pub const fn source_mnemonic(self) -> &'static str {
        match self {
            Self::Add => "vadd",
            Self::Sub => "vsub",
            Self::Mul => "vmul",
            Self::BitAnd => "vand",
            Self::BitOr => "vor",
            Self::BitXor => "vxor",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum VectorCompareOp {
    Equal,
}

impl VectorCompareOp {
    pub const fn source_mnemonic(self) -> &'static str {
        match self {
            Self::Equal => "vmseq",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RvvVectorType {
    I8M1,
    I16M1,
    I32M1,
    I64M1,
}

impl RvvVectorType {
    pub const ALL: [Self; 4] = [Self::I8M1, Self::I16M1, Self::I32M1, Self::I64M1];

    pub const fn vector_type(self) -> VectorType {
        match self {
            Self::I8M1 => VectorType::rvv_i8m1(),
            Self::I16M1 => VectorType::rvv_i16m1(),
            Self::I32M1 => VectorType::rvv_i32m1(),
            Self::I64M1 => VectorType::rvv_i64m1(),
        }
    }

    pub const fn mask_type(self) -> MaskType {
        match self {
            Self::I8M1 => MaskType::rvv_b8(),
            Self::I16M1 => MaskType::rvv_b16(),
            Self::I32M1 => MaskType::rvv_b32(),
            Self::I64M1 => MaskType::rvv_b64(),
        }
    }

    pub const fn sew(self) -> u16 {
        match self {
            Self::I8M1 => 8,
            Self::I16M1 => 16,
            Self::I32M1 => 32,
            Self::I64M1 => 64,
        }
    }

    pub const fn config_suffix(self) -> &'static str {
        match self {
            Self::I8M1 => "e8m1",
            Self::I16M1 => "e16m1",
            Self::I32M1 => "e32m1",
            Self::I64M1 => "e64m1",
        }
    }

    pub const fn value_suffix(self) -> &'static str {
        match self {
            Self::I8M1 => "i8m1",
            Self::I16M1 => "i16m1",
            Self::I32M1 => "i32m1",
            Self::I64M1 => "i64m1",
        }
    }

    pub const fn mask_suffix(self) -> &'static str {
        match self {
            Self::I8M1 => "b8",
            Self::I16M1 => "b16",
            Self::I32M1 => "b32",
            Self::I64M1 => "b64",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HirUnaryOp {
    Pos,
    Neg,
    Not,
    BitNot,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HirBinaryOp {
    Or,
    And,
    BitOr,
    BitXor,
    BitAnd,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    Add,
    Sub,
    Shl,
    Shr,
    Mul,
    Div,
    Rem,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HirUpdateOp {
    Increment,
    Decrement,
}

#[derive(Debug, Clone, PartialEq)]
pub struct HirPlace {
    pub base: SymbolId,
    pub projections: Vec<HirPlaceProjection>,
    pub result: PlaceType,
}

#[derive(Debug, Clone, PartialEq)]
pub enum PlaceType {
    Scalar(ScalarType),
    Array(ArrayType),
    Pointer {
        pointee: ScalarType,
        dims: Vec<usize>,
    },
    CommonCObject {
        ty: TypeId,
    },
    CommonCPointer {
        pointee: TypeId,
    },
    Vector(VectorType),
    Mask(MaskType),
}

#[derive(Debug, Clone, PartialEq)]
pub enum HirPlaceProjection {
    Index {
        index: HirExpr,
        stride: usize,
        result: PlaceType,
    },
    Field {
        name: String,
        offset: u64,
        bit_field: Option<BitFieldLayout>,
        result: PlaceType,
    },
    DerefField {
        name: String,
        offset: u64,
        bit_field: Option<BitFieldLayout>,
        result: PlaceType,
    },
}

impl PlaceType {
    pub fn value_type(&self) -> ValueType {
        match self {
            Self::Scalar(ty) => ValueType::Scalar(*ty),
            Self::Array(array) => ValueType::Pointer {
                pointee: array.element,
            },
            Self::Pointer { pointee, .. } => ValueType::Pointer { pointee: *pointee },
            Self::CommonCObject { .. } => ValueType::Void,
            Self::CommonCPointer { .. } => ValueType::Pointer {
                pointee: ScalarType::I32,
            },
            Self::Vector(ty) => ValueType::Vector(*ty),
            Self::Mask(ty) => ValueType::Mask(*ty),
        }
    }
}
