use std::collections::BTreeMap;

use crate::hir::TargetDataModel;
use crate::hir::symbol::SymbolId;
use crate::hir::type_context::{BitFieldLayout, TypeContext, TypeId};
use crate::hir::types::{ArrayType, ConstValue, ScalarType, TypeOf, ValueType};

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
        }
    }
}
