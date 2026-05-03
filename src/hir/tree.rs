use crate::hir::symbol::SymbolId;
use crate::hir::types::{ArrayType, ConstValue, ScalarType, TypeOf, ValueType};

#[derive(Debug)]
pub struct HirProgram {
    pub symbols: crate::hir::symbol::SymbolTable,
    pub globals: Vec<HirGlobal>,
    pub functions: Vec<HirFunction>,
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
    Break,
    Continue,
    Return(Option<HirExpr>),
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
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HirBinaryOp {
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
}

#[derive(Debug, Clone, PartialEq)]
pub struct HirPlace {
    pub base: SymbolId,
    pub indices: Vec<HirExpr>,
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
}

impl PlaceType {
    pub fn value_type(&self) -> ValueType {
        match self {
            Self::Scalar(ty) => ValueType::Scalar(*ty),
            Self::Array(array) => ValueType::Pointer {
                pointee: array.element,
            },
            Self::Pointer { pointee, .. } => ValueType::Pointer { pointee: *pointee },
        }
    }
}
