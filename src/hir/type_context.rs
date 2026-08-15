use std::collections::BTreeMap;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};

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
    Pointer(TypeId),
    Array { element: TypeId, len: ArrayLen },
    Function { ret: TypeId, params: FunctionParams },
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
    void: TypeId,
    i32: TypeId,
    f32: TypeId,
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
            void: invalid,
            i32: invalid,
            f32: invalid,
        };
        context.void = context.intern_unchecked(TypeDef::Void);
        context.i32 = context.intern_unchecked(TypeDef::I32);
        context.f32 = context.intern_unchecked(TypeDef::F32);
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

    pub fn intern(&mut self, def: TypeDef) -> Result<TypeId, TypeContextError> {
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
            Err(_) => f.write_str("<invalid-type>"),
        }
    }

    fn validate_def(&self, def: &TypeDef) -> Result<(), TypeContextError> {
        match def {
            TypeDef::Void | TypeDef::I32 | TypeDef::F32 => Ok(()),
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
            Ok(TypeDef::Void | TypeDef::Function { .. }) => Err(TypeLayoutError::NotObject {
                ty: context.display(id).to_string(),
            }),
            Err(_) => Err(TypeLayoutError::InvalidType),
        }
    }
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
