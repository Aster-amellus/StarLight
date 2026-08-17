use crate::error::CompileError;
use crate::frontend::ast;

pub const RVV_I8M1_TYPE_NAME: &str = "vint8m1_t";
pub const RVV_I16M1_TYPE_NAME: &str = "vint16m1_t";
pub const RVV_I32M1_TYPE_NAME: &str = "vint32m1_t";
pub const RVV_I64M1_TYPE_NAME: &str = "vint64m1_t";
pub const RVV_B8_TYPE_NAME: &str = "vbool8_t";
pub const RVV_B16_TYPE_NAME: &str = "vbool16_t";
pub const RVV_B32_TYPE_NAME: &str = "vbool32_t";
pub const RVV_B64_TYPE_NAME: &str = "vbool64_t";
pub const RVV_BUILTIN_TYPE_NAMES: &[&str] = &[
    RVV_I8M1_TYPE_NAME,
    RVV_I16M1_TYPE_NAME,
    RVV_I32M1_TYPE_NAME,
    RVV_I64M1_TYPE_NAME,
    RVV_B8_TYPE_NAME,
    RVV_B16_TYPE_NAME,
    RVV_B32_TYPE_NAME,
    RVV_B64_TYPE_NAME,
];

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
    F64,
    CInteger(CIntegerKind),
}

/// Element kinds accepted by the target-independent vector type system.
///
/// Keeping the element in the canonical type prevents source spellings from
/// leaking into HIR and leaves later element families as additive changes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum VectorElementType {
    I8,
    I16,
    I32,
    I64,
}

impl VectorElementType {
    pub const fn bits(self) -> u16 {
        match self {
            Self::I8 => 8,
            Self::I16 => 16,
            Self::I32 => 32,
            Self::I64 => 64,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::I8 => "i8",
            Self::I16 => "i16",
            Self::I32 => "i32",
            Self::I64 => "i64",
        }
    }
}

/// Target-independent vector shape.
///
/// A scalable shape describes a positive minimum lane count, never the
/// runtime lane count.  For RVV the latter remains a function of VLEN and the
/// explicit active vector length selected by `vsetvl`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum VectorShape {
    Fixed { lanes: u16 },
    Scalable { minimum_lanes: u16 },
}

impl VectorShape {
    pub fn fixed(lanes: u16) -> Result<Self, CompileError> {
        if lanes == 0 {
            return Err(CompileError::new(
                "fixed vector type requires at least one lane",
            ));
        }
        Ok(Self::Fixed { lanes })
    }

    pub fn scalable(minimum_lanes: u16) -> Result<Self, CompileError> {
        if minimum_lanes == 0 {
            return Err(CompileError::new(
                "scalable vector type requires at least one minimum lane",
            ));
        }
        Ok(Self::Scalable { minimum_lanes })
    }

    pub const fn minimum_lanes(self) -> u16 {
        match self {
            Self::Fixed { lanes } => lanes,
            Self::Scalable { minimum_lanes } => minimum_lanes,
        }
    }

    pub const fn is_scalable(self) -> bool {
        matches!(self, Self::Scalable { .. })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VectorType {
    element: VectorElementType,
    shape: VectorShape,
}

impl VectorType {
    pub fn new(element: VectorElementType, shape: VectorShape) -> Result<Self, CompileError> {
        if shape.minimum_lanes() == 0 {
            return Err(CompileError::new("vector type requires at least one lane"));
        }
        Ok(Self { element, shape })
    }

    /// Canonical type behind the public `vint8m1_t` spelling.
    pub const fn rvv_i8m1() -> Self {
        Self {
            element: VectorElementType::I8,
            shape: VectorShape::Scalable { minimum_lanes: 16 },
        }
    }

    /// Canonical type behind the public `vint16m1_t` spelling.
    pub const fn rvv_i16m1() -> Self {
        Self {
            element: VectorElementType::I16,
            shape: VectorShape::Scalable { minimum_lanes: 8 },
        }
    }

    /// Canonical type behind the public `vint32m1_t` spelling.
    pub const fn rvv_i32m1() -> Self {
        Self {
            element: VectorElementType::I32,
            shape: VectorShape::Scalable { minimum_lanes: 4 },
        }
    }

    /// Canonical type behind the public `vint64m1_t` spelling.
    pub const fn rvv_i64m1() -> Self {
        Self {
            element: VectorElementType::I64,
            shape: VectorShape::Scalable { minimum_lanes: 2 },
        }
    }

    pub const fn element(self) -> VectorElementType {
        self.element
    }

    pub const fn shape(self) -> VectorShape {
        self.shape
    }

    pub fn name(self) -> String {
        match self.shape {
            VectorShape::Fixed { lanes } => {
                format!("<{} x {}>", lanes, self.element.name())
            }
            VectorShape::Scalable { minimum_lanes } => {
                format!("<vscale x {} x {}>", minimum_lanes, self.element.name())
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MaskType {
    shape: VectorShape,
}

impl MaskType {
    pub fn new(shape: VectorShape) -> Result<Self, CompileError> {
        if shape.minimum_lanes() == 0 {
            return Err(CompileError::new("mask type requires at least one lane"));
        }
        Ok(Self { shape })
    }

    pub const fn shape(self) -> VectorShape {
        self.shape
    }

    pub const fn rvv_b8() -> Self {
        Self {
            shape: VectorShape::Scalable { minimum_lanes: 16 },
        }
    }

    pub const fn rvv_b16() -> Self {
        Self {
            shape: VectorShape::Scalable { minimum_lanes: 8 },
        }
    }

    pub const fn rvv_b32() -> Self {
        Self {
            shape: VectorShape::Scalable { minimum_lanes: 4 },
        }
    }

    pub const fn rvv_b64() -> Self {
        Self {
            shape: VectorShape::Scalable { minimum_lanes: 2 },
        }
    }

    pub fn name(self) -> String {
        match self.shape {
            VectorShape::Fixed { lanes } => format!("<{} x mask>", lanes),
            VectorShape::Scalable { minimum_lanes } => {
                format!("<vscale x {} x mask>", minimum_lanes)
            }
        }
    }
}

impl ScalarType {
    pub const fn storage_bytes(self) -> u64 {
        match self {
            Self::I32 | Self::F32 => 4,
            Self::F64 => 8,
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
            Self::F64 => HirType::F64,
            Self::CInteger(kind) => HirType::CInteger(kind),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::I32 => "i32",
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::CInteger(kind) => kind.name(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HirType {
    Void,
    I32,
    F32,
    F64,
    CInteger(CIntegerKind),
    Pointer { pointee: ScalarType },
    Vector(VectorType),
    Mask(MaskType),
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
            Self::F64 => Some(ScalarType::F64),
            Self::CInteger(kind) => Some(ScalarType::CInteger(kind)),
            Self::Void | Self::Pointer { .. } | Self::Vector(_) | Self::Mask(_) => None,
        }
    }

    pub fn value_type(self) -> ValueType {
        match self {
            Self::Void => ValueType::Void,
            Self::I32 => ValueType::Scalar(ScalarType::I32),
            Self::F32 => ValueType::Scalar(ScalarType::F32),
            Self::F64 => ValueType::Scalar(ScalarType::F64),
            Self::CInteger(kind) => ValueType::Scalar(ScalarType::CInteger(kind)),
            Self::Pointer { pointee } => ValueType::Pointer { pointee },
            Self::Vector(ty) => ValueType::Vector(ty),
            Self::Mask(ty) => ValueType::Mask(ty),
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
            Self::Vector(ty) => ty.name(),
            Self::Mask(ty) => ty.name(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ValueType {
    Void,
    Scalar(ScalarType),
    Pointer { pointee: ScalarType },
    Vector(VectorType),
    Mask(MaskType),
}

impl ValueType {
    pub fn scalar(self) -> Option<ScalarType> {
        match self {
            Self::Scalar(ty) => Some(ty),
            Self::Void | Self::Pointer { .. } | Self::Vector(_) | Self::Mask(_) => None,
        }
    }

    pub fn name(self) -> String {
        match self {
            Self::Void => "void".to_string(),
            Self::Scalar(ty) => ty.name().to_string(),
            Self::Pointer { pointee } => format!("*{}", pointee.name()),
            Self::Vector(ty) => ty.name(),
            Self::Mask(ty) => ty.name(),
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
    Integer { bits: u64, ty: ScalarType },
    F32(u32),
    F64(u64),
}

impl ConstValue {
    pub fn zero(ty: ScalarType) -> Self {
        match ty {
            ScalarType::I32 => Self::I32(0),
            ScalarType::CInteger(_) => Self::Integer { bits: 0, ty },
            ScalarType::F32 => Self::F32(0.0f32.to_bits()),
            ScalarType::F64 => Self::F64(0.0f64.to_bits()),
        }
    }

    pub fn ty(self) -> ScalarType {
        match self {
            Self::I32(_) => ScalarType::I32,
            Self::Integer { ty, .. } => ty,
            Self::F32(_) => ScalarType::F32,
            Self::F64(_) => ScalarType::F64,
        }
    }

    pub fn to_u64_bits(self) -> u64 {
        match self {
            Self::I32(value) => value as u32 as u64,
            Self::Integer { bits, .. } => bits,
            Self::F32(bits) => u64::from(bits),
            Self::F64(bits) => bits,
        }
    }

    pub fn to_i128(self) -> i128 {
        match self {
            Self::I32(value) => i128::from(value),
            Self::Integer { bits, ty } => integer_bits_to_i128(bits, ty),
            Self::F32(bits) => f32::from_bits(bits) as i128,
            Self::F64(bits) => f64::from_bits(bits) as i128,
        }
    }

    pub fn to_u128(self) -> u128 {
        match self {
            Self::I32(value) => value as u32 as u128,
            Self::Integer { bits, .. } => u128::from(bits),
            Self::F32(bits) => f32::from_bits(bits) as u128,
            Self::F64(bits) => f64::from_bits(bits) as u128,
        }
    }

    pub fn to_i32(self) -> i32 {
        match self {
            Self::I32(value) => value,
            Self::Integer { .. } => self.to_i128() as i32,
            Self::F32(bits) => f32::from_bits(bits) as i32,
            Self::F64(bits) => f64::from_bits(bits) as i32,
        }
    }

    pub fn to_f32(self) -> f32 {
        match self {
            Self::I32(value) => value as f32,
            Self::Integer { .. } => self.to_i128() as f32,
            Self::F32(bits) => f32::from_bits(bits),
            Self::F64(bits) => f64::from_bits(bits) as f32,
        }
    }

    pub fn to_f64(self) -> f64 {
        match self {
            Self::I32(value) => f64::from(value),
            Self::Integer { .. } => self.to_i128() as f64,
            Self::F32(bits) => f64::from(f32::from_bits(bits)),
            Self::F64(bits) => f64::from_bits(bits),
        }
    }

    pub fn is_true(self) -> bool {
        match self {
            Self::I32(value) => value != 0,
            Self::Integer { bits, .. } => bits != 0,
            Self::F32(bits) => f32::from_bits(bits) != 0.0,
            Self::F64(bits) => f64::from_bits(bits) != 0.0,
        }
    }

    pub fn cast_to(self, ty: ScalarType) -> Self {
        match ty {
            ScalarType::I32 => Self::I32(self.to_i32()),
            ScalarType::CInteger(_) => Self::Integer {
                bits: cast_integer_bits(self, ty),
                ty,
            },
            ScalarType::F32 => Self::F32(self.to_f32().to_bits()),
            ScalarType::F64 => Self::F64(self.to_f64().to_bits()),
        }
    }

    pub fn to_word(self, ty: ScalarType) -> u32 {
        match self.cast_to(ty) {
            Self::I32(value) => value as u32,
            Self::Integer { bits, .. } => bits as u32,
            Self::F32(bits) => bits,
            Self::F64(bits) => bits as u32,
        }
    }

    pub fn to_words(self, ty: ScalarType) -> Vec<u32> {
        let value = self.cast_to(ty);
        let bytes = ty.storage_bytes();
        let bits = match value {
            Self::I32(value) => value as u32 as u64,
            Self::Integer { bits, .. } => bits,
            Self::F32(bits) => u64::from(bits),
            Self::F64(bits) => bits,
        };
        if bytes <= 4 {
            vec![bits as u32]
        } else {
            vec![bits as u32, (bits >> 32) as u32]
        }
    }

    pub fn dump(self) -> String {
        match self {
            Self::I32(value) => format!("i32:{value}"),
            Self::Integer { bits, ty } => format!("{}:0x{bits:x}", ty.name()),
            Self::F32(bits) => format!("f32:0x{bits:08x}"),
            Self::F64(bits) => format!("f64:0x{bits:016x}"),
        }
    }
}

fn cast_integer_bits(value: ConstValue, target: ScalarType) -> u64 {
    if target == ScalarType::CInteger(CIntegerKind::Bool) {
        return u64::from(value.is_true());
    }
    match value {
        ConstValue::I32(value) => truncate_signed_integer(value.into(), target),
        ConstValue::Integer { ty, .. } if const_value_is_signed_integer(ty) => {
            truncate_signed_integer(value.to_i128(), target)
        }
        ConstValue::Integer { .. } => truncate_integer_bits(value.to_u128(), target),
        ConstValue::F32(bits) => truncate_signed_integer(f32::from_bits(bits) as i128, target),
        ConstValue::F64(bits) => truncate_signed_integer(f64::from_bits(bits) as i128, target),
    }
}

fn const_value_is_signed_integer(ty: ScalarType) -> bool {
    match ty {
        ScalarType::I32 => true,
        ScalarType::CInteger(kind) => kind.is_signed(),
        ScalarType::F32 | ScalarType::F64 => false,
    }
}

fn truncate_signed_integer(value: i128, ty: ScalarType) -> u64 {
    truncate_integer_bits(value as u128, ty)
}

fn truncate_integer_bits(value: u128, ty: ScalarType) -> u64 {
    let bits = match ty {
        ScalarType::I32 | ScalarType::F32 => 32,
        ScalarType::F64 => 64,
        ScalarType::CInteger(kind) => kind.bits(),
    };
    if bits >= 64 {
        value as u64
    } else {
        (value & ((1u128 << bits) - 1)) as u64
    }
}

fn integer_bits_to_i128(bits: u64, ty: ScalarType) -> i128 {
    let Some(kind) = (match ty {
        ScalarType::I32 => Some(CIntegerKind::Int(IntSign::Signed)),
        ScalarType::CInteger(kind) => Some(kind),
        ScalarType::F32 | ScalarType::F64 => None,
    }) else {
        return i128::from(bits);
    };
    let width = kind.bits();
    let masked = if width >= 64 {
        bits
    } else {
        bits & ((1u64 << width) - 1)
    };
    if !kind.is_signed() {
        return i128::from(masked);
    }
    if width == 64 {
        i128::from(masked as i64)
    } else {
        let sign_bit = 1u64 << (width - 1);
        if masked & sign_bit == 0 {
            i128::from(masked)
        } else {
            i128::from(masked) - (1i128 << width)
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
