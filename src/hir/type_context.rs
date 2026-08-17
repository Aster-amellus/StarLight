use std::collections::BTreeMap;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::hir::types::{
    CIntegerKind, IntSign, MaskType, VectorElementType, VectorShape, VectorType,
};

static NEXT_CONTEXT_ID: AtomicU64 = AtomicU64::new(1);

/// Interned HIR type identifier.
///
/// `TypeId` values are opaque and are only valid in the `TypeContext` that
/// created them. They must not be persisted or compared across HIR programs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TypeId {
    context: u64,
    index: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TypeDef {
    Void,
    I32,
    F32,
    F64,
    CInteger(CIntegerKind),
    Pointer(TypeId),
    Array { element: TypeId, len: ArrayLen },
    Function { ret: TypeId, params: FunctionParams },
    Record(RecordType),
    Enum(EnumType),
    Vector(VectorType),
    Mask(MaskType),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RecordKind {
    Struct,
    Union,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RecordType {
    pub kind: RecordKind,
    pub tag: Option<String>,
    pub fields: Option<Vec<RecordField>>,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RecordField {
    pub name: String,
    pub ty: TypeId,
    pub bit_width: Option<u8>,
    pub anonymous: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EnumType {
    pub tag: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ArrayLen {
    Constant(u64),
    Incomplete,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FunctionParams {
    Unspecified,
    Prototype { params: Vec<TypeId>, variadic: bool },
}

#[derive(Debug)]
pub struct TypeContext {
    context: u64,
    defs: Vec<TypeDef>,
    interned: BTreeMap<TypeDef, TypeId>,
    record_completions: BTreeMap<TypeId, TypeId>,
    void: TypeId,
    i32: TypeId,
    f32: TypeId,
    f64: TypeId,
    c_bool: TypeId,
    c_plain_char: TypeId,
    c_signed_char: TypeId,
    c_unsigned_char: TypeId,
    c_signed_short: TypeId,
    c_unsigned_short: TypeId,
    c_unsigned_int: TypeId,
    c_signed_long: TypeId,
    c_unsigned_long: TypeId,
    c_signed_long_long: TypeId,
    c_unsigned_long_long: TypeId,
}

impl TypeContext {
    pub fn new() -> Self {
        // Relaxed is sufficient: the value is only a uniqueness token, not a
        // publication or synchronization edge for TypeContext contents.
        let context = NEXT_CONTEXT_ID.fetch_add(1, Ordering::Relaxed);
        let invalid = TypeId {
            context,
            index: usize::MAX,
        };
        let mut context = Self {
            context,
            defs: Vec::new(),
            interned: BTreeMap::new(),
            record_completions: BTreeMap::new(),
            void: invalid,
            i32: invalid,
            f32: invalid,
            f64: invalid,
            c_bool: invalid,
            c_plain_char: invalid,
            c_signed_char: invalid,
            c_unsigned_char: invalid,
            c_signed_short: invalid,
            c_unsigned_short: invalid,
            c_unsigned_int: invalid,
            c_signed_long: invalid,
            c_unsigned_long: invalid,
            c_signed_long_long: invalid,
            c_unsigned_long_long: invalid,
        };
        context.void = context.intern_unchecked(TypeDef::Void);
        context.i32 = context.intern_unchecked(TypeDef::I32);
        context.f32 = context.intern_unchecked(TypeDef::F32);
        context.f64 = context.intern_unchecked(TypeDef::F64);
        context.c_bool = context.intern_unchecked(TypeDef::CInteger(CIntegerKind::Bool));
        context.c_plain_char = context.intern_unchecked(TypeDef::CInteger(CIntegerKind::PlainChar));
        context.c_signed_char =
            context.intern_unchecked(TypeDef::CInteger(CIntegerKind::Char(IntSign::Signed)));
        context.c_unsigned_char =
            context.intern_unchecked(TypeDef::CInteger(CIntegerKind::Char(IntSign::Unsigned)));
        context.c_signed_short =
            context.intern_unchecked(TypeDef::CInteger(CIntegerKind::Short(IntSign::Signed)));
        context.c_unsigned_short =
            context.intern_unchecked(TypeDef::CInteger(CIntegerKind::Short(IntSign::Unsigned)));
        context.c_unsigned_int =
            context.intern_unchecked(TypeDef::CInteger(CIntegerKind::Int(IntSign::Unsigned)));
        context.c_signed_long =
            context.intern_unchecked(TypeDef::CInteger(CIntegerKind::Long(IntSign::Signed)));
        context.c_unsigned_long =
            context.intern_unchecked(TypeDef::CInteger(CIntegerKind::Long(IntSign::Unsigned)));
        context.c_signed_long_long =
            context.intern_unchecked(TypeDef::CInteger(CIntegerKind::LongLong(IntSign::Signed)));
        context.c_unsigned_long_long =
            context.intern_unchecked(TypeDef::CInteger(CIntegerKind::LongLong(IntSign::Unsigned)));
        context
    }

    pub const fn void(&self) -> TypeId {
        self.void
    }

    pub const fn i32(&self) -> TypeId {
        self.i32
    }

    pub const fn f32(&self) -> TypeId {
        self.f32
    }

    pub const fn f64(&self) -> TypeId {
        self.f64
    }

    pub const fn c_integer(&self, kind: CIntegerKind) -> TypeId {
        match kind {
            CIntegerKind::Bool => self.c_bool,
            CIntegerKind::PlainChar => self.c_plain_char,
            CIntegerKind::Char(IntSign::Signed) => self.c_signed_char,
            CIntegerKind::Char(IntSign::Unsigned) => self.c_unsigned_char,
            CIntegerKind::Short(IntSign::Signed) => self.c_signed_short,
            CIntegerKind::Short(IntSign::Unsigned) => self.c_unsigned_short,
            CIntegerKind::Int(IntSign::Signed) => self.i32,
            CIntegerKind::Int(IntSign::Unsigned) => self.c_unsigned_int,
            CIntegerKind::Long(IntSign::Signed) => self.c_signed_long,
            CIntegerKind::Long(IntSign::Unsigned) => self.c_unsigned_long,
            CIntegerKind::LongLong(IntSign::Signed) => self.c_signed_long_long,
            CIntegerKind::LongLong(IntSign::Unsigned) => self.c_unsigned_long_long,
        }
    }

    pub fn intern(&mut self, def: TypeDef) -> Result<TypeId, TypeContextError> {
        let def = canonical_type_def(def);
        self.validate_def(&def)?;
        Ok(self.intern_unchecked(def))
    }

    fn intern_unchecked(&mut self, def: TypeDef) -> TypeId {
        if let Some(id) = self.interned.get(&def).copied() {
            return id;
        }
        let id = TypeId {
            context: self.context,
            index: self.defs.len(),
        };
        self.defs.push(def.clone());
        self.interned.insert(def, id);
        id
    }

    pub fn pointer_to(&mut self, pointee: TypeId) -> Result<TypeId, TypeContextError> {
        self.intern(TypeDef::Pointer(pointee))
    }

    pub fn array_of(&mut self, element: TypeId, len: u64) -> Result<TypeId, TypeContextError> {
        self.intern(TypeDef::Array {
            element,
            len: ArrayLen::Constant(len),
        })
    }

    pub fn incomplete_array_of(&mut self, element: TypeId) -> Result<TypeId, TypeContextError> {
        self.intern(TypeDef::Array {
            element,
            len: ArrayLen::Incomplete,
        })
    }

    pub fn function<I>(&mut self, ret: TypeId, params: I) -> Result<TypeId, TypeContextError>
    where
        I: IntoIterator<Item = TypeId>,
    {
        self.intern(TypeDef::Function {
            ret,
            params: FunctionParams::Prototype {
                params: params.into_iter().collect(),
                variadic: false,
            },
        })
    }

    pub fn function_variadic<I>(
        &mut self,
        ret: TypeId,
        params: I,
    ) -> Result<TypeId, TypeContextError>
    where
        I: IntoIterator<Item = TypeId>,
    {
        self.intern(TypeDef::Function {
            ret,
            params: FunctionParams::Prototype {
                params: params.into_iter().collect(),
                variadic: true,
            },
        })
    }

    pub fn function_unspecified(&mut self, ret: TypeId) -> Result<TypeId, TypeContextError> {
        self.intern(TypeDef::Function {
            ret,
            params: FunctionParams::Unspecified,
        })
    }

    pub fn record(
        &mut self,
        kind: RecordKind,
        tag: Option<String>,
        fields: Option<Vec<RecordField>>,
    ) -> Result<TypeId, TypeContextError> {
        self.intern(TypeDef::Record(RecordType { kind, tag, fields }))
    }

    pub fn enum_type(&mut self, tag: Option<String>) -> Result<TypeId, TypeContextError> {
        self.intern(TypeDef::Enum(EnumType { tag }))
    }

    pub fn vector(&mut self, ty: VectorType) -> Result<TypeId, TypeContextError> {
        self.intern(TypeDef::Vector(ty))
    }

    pub fn mask(&mut self, ty: MaskType) -> Result<TypeId, TypeContextError> {
        self.intern(TypeDef::Mask(ty))
    }

    pub fn complete_record(
        &mut self,
        incomplete: TypeId,
        complete: TypeId,
    ) -> Result<(), TypeContextError> {
        self.validate_type_id(incomplete)?;
        self.validate_type_id(complete)?;
        self.record_completions.insert(incomplete, complete);
        Ok(())
    }

    pub fn completed_record(&self, ty: TypeId) -> Result<TypeId, TypeContextError> {
        self.validate_type_id(ty)?;
        Ok(self.record_completions.get(&ty).copied().unwrap_or(ty))
    }

    pub fn typedef_alias(&self, aliased: TypeId) -> Result<TypeId, TypeContextError> {
        self.validate_type_id(aliased)?;
        Ok(aliased)
    }

    pub fn def(&self, id: TypeId) -> Result<&TypeDef, TypeContextError> {
        self.validate_type_id(id)?;
        self.defs.get(id.index).ok_or(TypeContextError::InvalidType)
    }

    pub fn display(&self, id: TypeId) -> TypeDisplay<'_> {
        TypeDisplay { context: self, id }
    }

    fn fmt_type(&self, id: TypeId, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.def(id) {
            Ok(TypeDef::Void) => f.write_str("void"),
            Ok(TypeDef::I32) => f.write_str("i32"),
            Ok(TypeDef::F32) => f.write_str("f32"),
            Ok(TypeDef::F64) => f.write_str("f64"),
            Ok(TypeDef::CInteger(kind)) => f.write_str(kind.name()),
            Ok(TypeDef::Pointer(pointee)) => {
                f.write_str("*")?;
                self.fmt_type(*pointee, f)
            }
            Ok(TypeDef::Array { element, len }) => {
                f.write_str("[")?;
                self.fmt_type(*element, f)?;
                match len {
                    ArrayLen::Constant(len) => write!(f, "; {len}]"),
                    ArrayLen::Incomplete => f.write_str("; ?]"),
                }
            }
            Ok(TypeDef::Function { ret, params }) => {
                match params {
                    FunctionParams::Unspecified => f.write_str("fn(?)")?,
                    FunctionParams::Prototype { params, variadic } => {
                        f.write_str("fn(")?;
                        for (index, param) in params.iter().enumerate() {
                            if index > 0 {
                                f.write_str(", ")?;
                            }
                            self.fmt_type(*param, f)?;
                        }
                        if *variadic {
                            if !params.is_empty() {
                                f.write_str(", ")?;
                            }
                            f.write_str("...")?;
                        }
                        f.write_str(")")?;
                    }
                }
                f.write_str(" -> ")?;
                self.fmt_type(*ret, f)
            }
            Ok(TypeDef::Record(record)) => {
                let keyword = match record.kind {
                    RecordKind::Struct => "struct",
                    RecordKind::Union => "union",
                };
                match &record.tag {
                    Some(tag) => write!(f, "{keyword} {tag}"),
                    None => write!(f, "{keyword} <anonymous>"),
                }
            }
            Ok(TypeDef::Enum(enumeration)) => match &enumeration.tag {
                Some(tag) => write!(f, "enum {tag}"),
                None => f.write_str("enum <anonymous>"),
            },
            Ok(TypeDef::Vector(ty)) => f.write_str(&ty.name()),
            Ok(TypeDef::Mask(ty)) => f.write_str(&ty.name()),
            Err(_) => f.write_str("<invalid-type>"),
        }
    }

    fn validate_def(&self, def: &TypeDef) -> Result<(), TypeContextError> {
        match def {
            TypeDef::Void
            | TypeDef::I32
            | TypeDef::F32
            | TypeDef::F64
            | TypeDef::CInteger(_)
            | TypeDef::Vector(_)
            | TypeDef::Mask(_) => Ok(()),
            TypeDef::Pointer(pointee) => self.validate_type_id(*pointee),
            TypeDef::Array { element, .. } => self.validate_type_id(*element),
            TypeDef::Function { ret, params } => {
                self.validate_type_id(*ret)?;
                match params {
                    FunctionParams::Unspecified => Ok(()),
                    FunctionParams::Prototype { params, .. } => {
                        for param in params {
                            self.validate_type_id(*param)?;
                        }
                        Ok(())
                    }
                }
            }
            TypeDef::Record(record) => {
                if let Some(fields) = &record.fields {
                    for field in fields {
                        self.validate_type_id(field.ty)?;
                    }
                }
                Ok(())
            }
            TypeDef::Enum(_) => Ok(()),
        }
    }
    fn validate_type_id(&self, id: TypeId) -> Result<(), TypeContextError> {
        if id.context != self.context {
            return Err(TypeContextError::InvalidType);
        }
        if id.index >= self.defs.len() {
            return Err(TypeContextError::InvalidType);
        }
        Ok(())
    }
}

impl Default for TypeContext {
    fn default() -> Self {
        Self::new()
    }
}

fn canonical_type_def(def: TypeDef) -> TypeDef {
    match def {
        TypeDef::CInteger(CIntegerKind::Int(IntSign::Signed)) => TypeDef::I32,
        other => other,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TypeContextError {
    InvalidType,
}

impl fmt::Display for TypeContextError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidType => f.write_str("invalid type id for this type context"),
        }
    }
}

impl std::error::Error for TypeContextError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ObjectLayout {
    pub size: u64,
    pub align: u64,
}

impl ObjectLayout {
    pub const fn new(size: u64, align: u64) -> Self {
        Self { size, align }
    }
}

impl DataLayout {
    pub const fn pointer_layout(self) -> ObjectLayout {
        ObjectLayout::new(self.pointer_size, self.pointer_align)
    }

    pub const fn scalar_layout(self) -> ObjectLayout {
        ObjectLayout::new(self.scalar_size, self.scalar_align)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FieldLayout {
    pub name: String,
    pub ty: TypeId,
    pub offset: u64,
    pub layout: ObjectLayout,
    pub bit_field: Option<BitFieldLayout>,
    pub flexible_array_member: bool,
    pub anonymous: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BitFieldLayout {
    pub bit_offset: u8,
    pub bit_width: u8,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordLayout {
    pub object: ObjectLayout,
    pub fields: Vec<FieldLayout>,
}

impl From<(u64, u64)> for ObjectLayout {
    fn from((size, align): (u64, u64)) -> Self {
        Self { size, align }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TypeLayoutError {
    InvalidType,
    IncompleteObject { ty: String },
    NotObject { ty: String },
    SizeOverflow,
    Sizeless { ty: String },
}

impl fmt::Display for TypeLayoutError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidType => f.write_str("invalid type id"),
            Self::IncompleteObject { ty } => {
                write!(f, "type '{ty}' has incomplete object layout")
            }
            Self::NotObject { ty } => write!(f, "type '{ty}' has no object layout"),
            Self::SizeOverflow => f.write_str("type object size overflows u64"),
            Self::Sizeless { ty } => write!(f, "type '{ty}' is sizeless"),
        }
    }
}

impl std::error::Error for TypeLayoutError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DataLayout {
    pointer_size: u64,
    pointer_align: u64,
    scalar_size: u64,
    scalar_align: u64,
}

impl DataLayout {
    pub const fn rv64_lp64d() -> Self {
        Self {
            pointer_size: 8,
            pointer_align: 8,
            scalar_size: 4,
            scalar_align: 4,
        }
    }

    pub fn object_layout(
        self,
        context: &TypeContext,
        id: TypeId,
    ) -> Result<ObjectLayout, TypeLayoutError> {
        match context.def(id) {
            Ok(TypeDef::I32 | TypeDef::F32) => Ok(ObjectLayout {
                size: self.scalar_size,
                align: self.scalar_align,
            }),
            Ok(TypeDef::F64) => Ok(ObjectLayout::new(8, 8)),
            Ok(TypeDef::CInteger(kind)) => Ok(self.c_integer_layout(*kind)),
            Ok(TypeDef::Pointer(_)) => Ok(ObjectLayout {
                size: self.pointer_size,
                align: self.pointer_align,
            }),
            Ok(TypeDef::Array { element, len }) => {
                let ArrayLen::Constant(len) = len else {
                    return Err(TypeLayoutError::IncompleteObject {
                        ty: context.display(id).to_string(),
                    });
                };
                let element = self.object_layout(context, *element)?;
                let size = element
                    .size
                    .checked_mul(*len)
                    .ok_or(TypeLayoutError::SizeOverflow)?;
                Ok(ObjectLayout {
                    size,
                    align: element.align,
                })
            }
            Ok(TypeDef::Enum(_)) => Ok(ObjectLayout {
                size: self.scalar_size,
                align: self.scalar_align,
            }),
            Ok(TypeDef::Record(_)) => Ok(self.record_layout(context, id)?.object),
            Ok(TypeDef::Vector(vector)) => match vector.shape() {
                VectorShape::Fixed { lanes } => {
                    let element = match vector.element() {
                        VectorElementType::I8 => ObjectLayout::new(1, 1),
                        VectorElementType::I16 => ObjectLayout::new(2, 2),
                        VectorElementType::I32 => ObjectLayout::new(4, 4),
                        VectorElementType::I64 => ObjectLayout::new(8, 8),
                    };
                    let size = element
                        .size
                        .checked_mul(u64::from(lanes))
                        .ok_or(TypeLayoutError::SizeOverflow)?;
                    Ok(ObjectLayout::new(size, element.align))
                }
                VectorShape::Scalable { .. } => Err(TypeLayoutError::Sizeless {
                    ty: context.display(id).to_string(),
                }),
            },
            Ok(TypeDef::Mask(_)) => Err(TypeLayoutError::Sizeless {
                ty: context.display(id).to_string(),
            }),
            Ok(TypeDef::Void | TypeDef::Function { .. }) => Err(TypeLayoutError::NotObject {
                ty: context.display(id).to_string(),
            }),
            Err(_) => Err(TypeLayoutError::InvalidType),
        }
    }

    pub fn record_layout(
        self,
        context: &TypeContext,
        id: TypeId,
    ) -> Result<RecordLayout, TypeLayoutError> {
        let record = match context.def(id) {
            Ok(TypeDef::Record(record)) => record,
            Ok(_) => {
                return Err(TypeLayoutError::NotObject {
                    ty: context.display(id).to_string(),
                });
            }
            Err(_) => return Err(TypeLayoutError::InvalidType),
        };
        let Some(fields) = &record.fields else {
            return Err(TypeLayoutError::IncompleteObject {
                ty: context.display(id).to_string(),
            });
        };
        let mut out = Vec::new();
        let mut size = 0u64;
        let mut align = 1u64;
        match record.kind {
            RecordKind::Struct => {
                let mut bit_unit_start = None::<u64>;
                let mut bit_unit_used = 0u8;
                for (index, field) in fields.iter().enumerate() {
                    if let Some(bit_width) = field.bit_width {
                        if !matches!(context.def(field.ty), Ok(TypeDef::I32 | TypeDef::Enum(_))) {
                            return Err(TypeLayoutError::NotObject {
                                ty: context.display(field.ty).to_string(),
                            });
                        }
                        let layout = ObjectLayout { size: 4, align: 4 };
                        align = align.max(layout.align);
                        let fits_current = bit_unit_start.is_some()
                            && u16::from(bit_unit_used) + u16::from(bit_width) <= 32;
                        if !fits_current {
                            size = align_to(size, layout.align)?;
                            bit_unit_start = Some(size);
                            bit_unit_used = 0;
                            size = size
                                .checked_add(layout.size)
                                .ok_or(TypeLayoutError::SizeOverflow)?;
                        }
                        let offset = bit_unit_start.ok_or(TypeLayoutError::InvalidType)?;
                        let bit_offset = bit_unit_used;
                        bit_unit_used = bit_unit_used
                            .checked_add(bit_width)
                            .ok_or(TypeLayoutError::SizeOverflow)?;
                        out.push(FieldLayout {
                            name: field.name.clone(),
                            ty: field.ty,
                            offset,
                            layout,
                            bit_field: Some(BitFieldLayout {
                                bit_offset,
                                bit_width,
                            }),
                            flexible_array_member: false,
                            anonymous: field.anonymous,
                        });
                        continue;
                    }
                    bit_unit_start = None;
                    bit_unit_used = 0;
                    let flexible_array_member = is_flexible_array_member(context, field.ty);
                    let layout = if flexible_array_member {
                        let TypeDef::Array { element, .. } = context
                            .def(field.ty)
                            .map_err(|_| TypeLayoutError::InvalidType)?
                        else {
                            return Err(TypeLayoutError::InvalidType);
                        };
                        let element = self.object_layout(context, *element)?;
                        ObjectLayout {
                            size: 0,
                            align: element.align,
                        }
                    } else {
                        self.object_layout(context, field.ty)?
                    };
                    let offset = align_to(size, layout.align)?;
                    if flexible_array_member && index + 1 != fields.len() {
                        return Err(TypeLayoutError::IncompleteObject {
                            ty: context.display(field.ty).to_string(),
                        });
                    }
                    size = offset
                        .checked_add(layout.size)
                        .ok_or(TypeLayoutError::SizeOverflow)?;
                    align = align.max(layout.align);
                    out.push(FieldLayout {
                        name: field.name.clone(),
                        ty: field.ty,
                        offset,
                        layout,
                        bit_field: None,
                        flexible_array_member,
                        anonymous: field.anonymous,
                    });
                }
                size = align_to(size, align)?;
            }
            RecordKind::Union => {
                for field in fields {
                    if let Some(bit_width) = field.bit_width {
                        if !matches!(context.def(field.ty), Ok(TypeDef::I32 | TypeDef::Enum(_))) {
                            return Err(TypeLayoutError::NotObject {
                                ty: context.display(field.ty).to_string(),
                            });
                        }
                        let layout = ObjectLayout { size: 4, align: 4 };
                        size = size.max(layout.size);
                        align = align.max(layout.align);
                        out.push(FieldLayout {
                            name: field.name.clone(),
                            ty: field.ty,
                            offset: 0,
                            layout,
                            bit_field: Some(BitFieldLayout {
                                bit_offset: 0,
                                bit_width,
                            }),
                            flexible_array_member: false,
                            anonymous: field.anonymous,
                        });
                        continue;
                    }
                    if is_flexible_array_member(context, field.ty) {
                        return Err(TypeLayoutError::IncompleteObject {
                            ty: context.display(field.ty).to_string(),
                        });
                    }
                    let layout = self.object_layout(context, field.ty)?;
                    size = size.max(layout.size);
                    align = align.max(layout.align);
                    out.push(FieldLayout {
                        name: field.name.clone(),
                        ty: field.ty,
                        offset: 0,
                        layout,
                        bit_field: None,
                        flexible_array_member: false,
                        anonymous: field.anonymous,
                    });
                }
                size = align_to(size, align)?;
            }
        }
        Ok(RecordLayout {
            object: ObjectLayout { size, align },
            fields: out,
        })
    }
}

impl DataLayout {
    pub const fn c_integer_layout(self, kind: CIntegerKind) -> ObjectLayout {
        match kind {
            CIntegerKind::Bool | CIntegerKind::PlainChar | CIntegerKind::Char(_) => {
                ObjectLayout { size: 1, align: 1 }
            }
            CIntegerKind::Short(_) => ObjectLayout { size: 2, align: 2 },
            CIntegerKind::Int(_) => ObjectLayout { size: 4, align: 4 },
            CIntegerKind::Long(_) | CIntegerKind::LongLong(_) => ObjectLayout { size: 8, align: 8 },
        }
    }
}

fn is_flexible_array_member(context: &TypeContext, ty: TypeId) -> bool {
    matches!(
        context.def(ty),
        Ok(TypeDef::Array {
            len: ArrayLen::Incomplete,
            ..
        })
    )
}

fn align_to(value: u64, align: u64) -> Result<u64, TypeLayoutError> {
    if align <= 1 {
        return Ok(value);
    }
    let add = align.checked_sub(1).ok_or(TypeLayoutError::SizeOverflow)?;
    let rounded = value
        .checked_add(add)
        .ok_or(TypeLayoutError::SizeOverflow)?;
    Ok(rounded / align * align)
}

impl Default for DataLayout {
    fn default() -> Self {
        Self::rv64_lp64d()
    }
}

pub struct TypeDisplay<'a> {
    context: &'a TypeContext,
    id: TypeId,
}

impl fmt::Display for TypeDisplay<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.context.fmt_type(self.id, f)
    }
}
