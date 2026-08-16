use crate::error::CompileError;
use crate::frontend::ast;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum IntSign {
    Signed,
    Unsigned,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CIntegerKind {
    Bool,
    PlainChar,
    Char(IntSign),
    Short(IntSign),
    Int(IntSign),
    Long(IntSign),
    LongLong(IntSign),
}

impl CIntegerKind {
    pub const fn is_signed(self) -> bool {
        matches!(
            self,
            Self::Char(IntSign::Signed)
                | Self::Short(IntSign::Signed)
                | Self::Int(IntSign::Signed)
                | Self::Long(IntSign::Signed)
                | Self::LongLong(IntSign::Signed)
        )
    }

    pub const fn bits(self) -> u8 {
        match self {
            Self::Bool | Self::PlainChar | Self::Char(_) => 8,
            Self::Short(_) => 16,
            Self::Int(_) => 32,
            Self::Long(_) | Self::LongLong(_) => 64,
        }
    }

    pub const fn rank(self) -> u8 {
        match self {
            Self::Bool => 0,
            Self::PlainChar | Self::Char(_) => 1,
            Self::Short(_) => 2,
            Self::Int(_) => 3,
            Self::Long(_) => 4,
            Self::LongLong(_) => 5,
        }
    }

    pub const fn promoted(self) -> Self {
        match self {
            Self::Bool | Self::PlainChar | Self::Char(_) | Self::Short(_) => {
                Self::Int(IntSign::Signed)
            }
            other => other,
        }
    }

    pub const fn unsigned_variant(self) -> Self {
        match self {
            Self::Bool => Self::Bool,
            Self::PlainChar | Self::Char(_) => Self::Char(IntSign::Unsigned),
            Self::Short(_) => Self::Short(IntSign::Unsigned),
            Self::Int(_) => Self::Int(IntSign::Unsigned),
            Self::Long(_) => Self::Long(IntSign::Unsigned),
            Self::LongLong(_) => Self::LongLong(IntSign::Unsigned),
        }
    }

    pub const fn signed_variant(self) -> Self {
        match self {
            Self::Bool => Self::Bool,
            Self::PlainChar | Self::Char(_) => Self::Char(IntSign::Signed),
            Self::Short(_) => Self::Short(IntSign::Signed),
            Self::Int(_) => Self::Int(IntSign::Signed),
            Self::Long(_) => Self::Long(IntSign::Signed),
            Self::LongLong(_) => Self::LongLong(IntSign::Signed),
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Bool => "_Bool",
            Self::PlainChar => "char",
            Self::Char(IntSign::Signed) => "signed char",
            Self::Char(IntSign::Unsigned) => "unsigned char",
            Self::Short(IntSign::Signed) => "short",
            Self::Short(IntSign::Unsigned) => "unsigned short",
            Self::Int(IntSign::Signed) => "int",
            Self::Int(IntSign::Unsigned) => "unsigned int",
            Self::Long(IntSign::Signed) => "long",
            Self::Long(IntSign::Unsigned) => "unsigned long",
            Self::LongLong(IntSign::Signed) => "long long",
            Self::LongLong(IntSign::Unsigned) => "unsigned long long",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ScalarType {
    I32,
    F32,
    CInteger(CIntegerKind),
}

impl ScalarType {
    pub const fn storage_bytes(self) -> u64 {
        match self {
            Self::I32 | Self::F32 => 4,
            Self::CInteger(kind) => (kind.bits() as u64 + 7) / 8,
        }
    }

    pub fn from_ast(ty: ast::Type) -> Result<Self, CompileError> {
        match ty {
            ast::Type::Int => Ok(Self::I32),
            ast::Type::Float => Ok(Self::F32),
            ast::Type::Void => Err(CompileError::new("void is not a scalar type")),
        }
    }

    pub fn as_hir_type(self) -> HirType {
        match self {
            Self::I32 => HirType::I32,
            Self::F32 => HirType::F32,
            Self::CInteger(kind) => HirType::CInteger(kind),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::I32 => "i32",
            Self::F32 => "f32",
            Self::CInteger(kind) => kind.name(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HirType {
    Void,
    I32,
    F32,
    CInteger(CIntegerKind),
    Pointer { pointee: ScalarType },
}

impl HirType {
    pub fn from_ast(ty: ast::Type) -> Self {
        match ty {
            ast::Type::Void => Self::Void,
            ast::Type::Int => Self::I32,
            ast::Type::Float => Self::F32,
        }
    }

    pub fn scalar(self) -> Option<ScalarType> {
        match self {
            Self::I32 => Some(ScalarType::I32),
            Self::F32 => Some(ScalarType::F32),
            Self::CInteger(kind) => Some(ScalarType::CInteger(kind)),
            Self::Void | Self::Pointer { .. } => None,
        }
    }

    pub fn value_type(self) -> ValueType {
        match self {
            Self::Void => ValueType::Void,
            Self::I32 => ValueType::Scalar(ScalarType::I32),
            Self::F32 => ValueType::Scalar(ScalarType::F32),
            Self::CInteger(kind) => ValueType::Scalar(ScalarType::CInteger(kind)),
            Self::Pointer { pointee } => ValueType::Pointer { pointee },
        }
    }

    pub fn name(self) -> String {
        match self {
            Self::Void => "void".to_string(),
            Self::I32 => "i32".to_string(),
            Self::F32 => "f32".to_string(),
            Self::CInteger(kind) => kind.name().to_string(),
            Self::Pointer { pointee } => format!("*{}", pointee.name()),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ValueType {
    Void,
    Scalar(ScalarType),
    Pointer { pointee: ScalarType },
}

impl ValueType {
    pub fn scalar(self) -> Option<ScalarType> {
        match self {
            Self::Scalar(ty) => Some(ty),
            Self::Void | Self::Pointer { .. } => None,
        }
    }

    pub fn name(self) -> String {
        match self {
            Self::Void => "void".to_string(),
            Self::Scalar(ty) => ty.name().to_string(),
            Self::Pointer { pointee } => format!("*{}", pointee.name()),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ArrayType {
    pub element: ScalarType,
    pub dims: Vec<usize>,
}

impl ArrayType {
    pub fn new(element: ScalarType, dims: Vec<usize>) -> Self {
        Self { element, dims }
    }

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

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ConstValue {
    I32(i32),
    F32(u32),
}

impl ConstValue {
    pub fn zero(ty: ScalarType) -> Self {
        match ty {
            ScalarType::I32 => Self::I32(0),
            ScalarType::CInteger(_) => Self::I32(0),
            ScalarType::F32 => Self::F32(0.0f32.to_bits()),
        }
    }

    pub fn ty(self) -> ScalarType {
        match self {
            Self::I32(_) => ScalarType::I32,
            Self::F32(_) => ScalarType::F32,
        }
    }

    pub fn to_i32(self) -> i32 {
        match self {
            Self::I32(value) => value,
            Self::F32(bits) => f32::from_bits(bits) as i32,
        }
    }

    pub fn to_f32(self) -> f32 {
        match self {
            Self::I32(value) => value as f32,
            Self::F32(bits) => f32::from_bits(bits),
        }
    }

    pub fn is_true(self) -> bool {
        match self {
            Self::I32(value) => value != 0,
            Self::F32(bits) => f32::from_bits(bits) != 0.0,
        }
    }

    pub fn cast_to(self, ty: ScalarType) -> Self {
        match ty {
            ScalarType::I32 => Self::I32(self.to_i32()),
            ScalarType::CInteger(_) => Self::I32(self.to_i32()),
            ScalarType::F32 => Self::F32(self.to_f32().to_bits()),
        }
    }

    pub fn to_word(self, ty: ScalarType) -> u32 {
        match self.cast_to(ty) {
            Self::I32(value) => value as u32,
            Self::F32(bits) => bits,
        }
    }

    pub fn dump(self) -> String {
        match self {
            Self::I32(value) => format!("i32:{value}"),
            Self::F32(bits) => format!("f32:0x{bits:08x}"),
        }
    }
}

pub trait TypeOf {
    fn value_type(&self) -> ValueType;
}

pub fn product_or_one(dims: &[usize]) -> usize {
    if dims.is_empty() {
        1
    } else {
        dims.iter().product()
    }
}
