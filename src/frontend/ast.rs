#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LanguageProfile {
    #[default]
    SysY2022,
    CommonC,
}

impl LanguageProfile {
    pub fn supports_common_c(self) -> bool {
        matches!(self, Self::CommonC)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Program {
    pub profile: LanguageProfile,
    pub common_c_features: crate::frontend::features::CommonCFeatureSet,
    pub type_features: crate::frontend::type_spec::TypeFeatureSet,
    pub type_spec: Box<crate::frontend::type_spec::ExecutableTypeSpec>,
    pub items: Vec<Item>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Item {
    Decl(Decl),
    Function(Function),
    CommonCDecl(CommonCDecl),
    CommonCFunctionDecl(CommonCFunctionDecl),
    CommonCFunction(CommonCFunction),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Type {
    Void,
    Int,
    Float,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Decl {
    pub is_const: bool,
    pub ty: Type,
    pub defs: Vec<VarDef>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommonCStorage {
    Typedef,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CommonCDecl {
    pub storage: Option<CommonCStorage>,
    pub base: CommonCTypeSpec,
    pub declarators: Vec<CommonCInitDeclarator>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum CommonCTypeSpec {
    Builtin(Type),
    Double,
    Integer(crate::hir::types::CIntegerKind),
    TypedefName(String),
    Record(CommonCRecordSpec),
    Enum(CommonCEnumSpec),
}

#[derive(Debug, Clone, PartialEq)]
pub struct CommonCRecordSpec {
    pub kind: CommonCRecordKind,
    pub tag: Option<String>,
    pub fields: Option<Vec<CommonCRecordField>>,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum CommonCRecordKind {
    Struct,
    Union,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CommonCRecordField {
    pub base: CommonCTypeSpec,
    pub declarator: CommonCDeclarator,
    pub bit_width: Option<Expr>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CommonCEnumSpec {
    pub tag: Option<String>,
    pub variants: Option<Vec<CommonCEnumVariant>>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CommonCEnumVariant {
    pub name: String,
    pub value: Option<Expr>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CommonCInitDeclarator {
    pub declarator: CommonCDeclarator,
    pub init: Option<Init>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum CommonCDeclarator {
    Abstract {
        span: Span,
    },
    Identifier {
        name: String,
        span: Span,
    },
    Pointer {
        span: Span,
        declarator: Box<CommonCDeclarator>,
    },
    Array {
        span: Span,
        declarator: Box<CommonCDeclarator>,
        len: Option<Expr>,
    },
    Function {
        span: Span,
        declarator: Box<CommonCDeclarator>,
        params: CommonCFunctionParams,
        variadic: bool,
    },
}

impl CommonCDeclarator {
    pub fn name(&self) -> Option<&str> {
        match self {
            Self::Abstract { .. } => None,
            Self::Identifier { name, .. } => Some(name.as_str()),
            Self::Pointer { declarator, .. }
            | Self::Array { declarator, .. }
            | Self::Function { declarator, .. } => declarator.name(),
        }
    }

    pub fn name_span(&self) -> Option<Span> {
        match self {
            Self::Abstract { .. } => None,
            Self::Identifier { span, .. } => Some(*span),
            Self::Pointer { declarator, .. }
            | Self::Array { declarator, .. }
            | Self::Function { declarator, .. } => declarator.name_span(),
        }
    }

    pub fn required_name(&self) -> Option<(&str, Span)> {
        Some((self.name()?, self.name_span()?))
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum CommonCFunctionParams {
    Unspecified,
    Prototype(Vec<CommonCParam>),
}

#[derive(Debug, Clone, PartialEq)]
pub struct CommonCParam {
    pub base: CommonCTypeSpec,
    pub declarator: CommonCDeclarator,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CommonCFunction {
    pub base: CommonCTypeSpec,
    pub declarator: CommonCDeclarator,
    pub body: Block,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CommonCFunctionDecl {
    pub base: CommonCTypeSpec,
    pub declarator: CommonCDeclarator,
}

#[derive(Debug, Clone, PartialEq)]
pub struct VarDef {
    pub name: String,
    pub dims: Vec<Expr>,
    pub init: Option<Init>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Init {
    Expr(Expr),
    List(Vec<Init>),
    Designated {
        member: String,
        value: Box<Init>,
        span: Span,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct Function {
    pub ret: Type,
    pub name: String,
    pub params: Vec<Param>,
    pub body: Block,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Param {
    pub ty: Type,
    pub name: String,
    pub dims: Vec<Option<Expr>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Block {
    pub items: Vec<BlockItem>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum BlockItem {
    Decl(Decl),
    CommonCDecl(CommonCDecl),
    Stmt(Stmt),
}

#[derive(Debug, Clone, PartialEq)]
pub enum Stmt {
    Block(Block),
    Empty,
    Expr(Expr),
    Assign {
        target: LValue,
        value: Expr,
    },
    If {
        cond: Expr,
        then_branch: Box<Stmt>,
        else_branch: Option<Box<Stmt>>,
    },
    While {
        cond: Expr,
        body: Box<Stmt>,
    },
    For {
        init: Option<ForInit>,
        cond: Option<Expr>,
        step: Option<Expr>,
        body: Box<Stmt>,
    },
    DoWhile {
        body: Box<Stmt>,
        cond: Expr,
    },
    Switch {
        discr: Expr,
        prologue: Vec<BlockItem>,
        arms: Vec<SwitchArm>,
    },
    Break,
    Continue,
    Return(Option<Expr>),
}

#[derive(Debug, Clone, PartialEq)]
pub enum ForInit {
    Decl(Decl),
    CommonCDecl(CommonCDecl),
    Expr(Expr),
}

#[derive(Debug, Clone, PartialEq)]
pub struct SwitchArm {
    pub label: SwitchLabel,
    pub items: Vec<BlockItem>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum SwitchLabel {
    Case(Expr),
    Default,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LValue {
    pub name: String,
    pub indices: Vec<Expr>,
    pub projections: Vec<LValueProjection>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum LValueProjection {
    Index(Expr),
    Member { name: String, via_pointer: bool },
}

#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    Int(String),
    Float(String),
    LValue(LValue),
    Call {
        name: String,
        args: Vec<Expr>,
        line: usize,
    },
    Unary {
        op: UnaryOp,
        expr: Box<Expr>,
    },
    Cast {
        target: CommonCTypeSpec,
        expr: Box<Expr>,
    },
    Binary {
        op: BinaryOp,
        left: Box<Expr>,
        right: Box<Expr>,
    },
    Conditional {
        cond: Box<Expr>,
        then_expr: Box<Expr>,
        else_expr: Box<Expr>,
    },
    Assign {
        target: LValue,
        op: AssignOp,
        value: Box<Expr>,
    },
    Update {
        target: LValue,
        op: UpdateOp,
        prefix: bool,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOp {
    Pos,
    Neg,
    Not,
    BitNot,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryOp {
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
pub enum AssignOp {
    Assign,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpdateOp {
    Increment,
    Decrement,
}
use crate::error::Span;
