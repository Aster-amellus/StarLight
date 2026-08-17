use crate::error::CompileError;
use crate::hir::data_model::{AbiHash, ScalarCallingConvention, TargetDataModel};
use crate::hir::symbol::{FunctionSig, SymbolId};
use crate::hir::type_context::{FunctionParams, ObjectLayout, TypeContext, TypeDef, TypeId};
use crate::hir::types::{CIntegerKind, HirType, IntSign, ScalarType};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FunctionAbiPlan {
    pub symbol: SymbolId,
    pub model: TargetAbiModel,
    pub ret: ReturnAbi,
    pub params: Vec<ScalarAbi>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TargetAbiModel {
    pub schema_version: u32,
    pub scalar_calling_convention: ScalarCallingConvention,
    pub abi_hash: AbiHash,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReturnAbi {
    Void,
    Direct(ScalarAbi),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScalarAbi {
    pub class: ScalarAbiClass,
    /// ABI-level scalar identity, not a canonical source type. Pointer pointees
    /// are intentionally erased because RV64 LP64D classifies every data pointer
    /// identically; source-level compatibility remains a HIR responsibility.
    pub source: HirType,
    pub source_bits: u16,
    pub size: u64,
    pub align: u64,
    pub signed: Option<bool>,
    pub extension: AbiExtension,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScalarAbiClass {
    Integer,
    Float,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AbiExtension {
    None,
    SignExtend32To64,
    SignExtendTo32ThenSignExtend64,
    ZeroExtendTo32ThenSignExtend64,
}

impl TargetAbiModel {
    pub fn from_data_model(data_model: &TargetDataModel) -> Self {
        Self {
            schema_version: data_model.schema_version(),
            scalar_calling_convention: data_model.scalar_abi(),
            abi_hash: data_model.abi_hash(),
        }
    }
}

impl FunctionAbiPlan {
    pub fn classify(
        symbol: SymbolId,
        sig: &FunctionSig,
        data_model: &TargetDataModel,
    ) -> Result<Self, CompileError> {
        let model = TargetAbiModel::from_data_model(data_model);
        let ret = match sig.ret {
            HirType::Void => ReturnAbi::Void,
            ty => ReturnAbi::Direct(classify_scalar(ty, data_model)?),
        };
        let mut params = Vec::with_capacity(sig.params.len());
        for param in &sig.params {
            params.push(classify_scalar(param.ty, data_model)?);
        }
        Ok(Self {
            symbol,
            model,
            ret,
            params,
        })
    }

    pub fn classify_type_id(
        symbol: SymbolId,
        function_ty: TypeId,
        type_context: &TypeContext,
        data_model: &TargetDataModel,
    ) -> Result<Self, CompileError> {
        let model = TargetAbiModel::from_data_model(data_model);
        let TypeDef::Function { ret, params } = type_context
            .def(function_ty)
            .map_err(|error| CompileError::new(error.to_string()))?
            .clone()
        else {
            return Err(CompileError::new("ABI plan requires a function type"));
        };
        let ret = match classify_type_id_scalar(ret, type_context, data_model)? {
            Some(ret) => ReturnAbi::Direct(ret),
            None => ReturnAbi::Void,
        };
        let param_ids = match params {
            FunctionParams::Unspecified => {
                return Err(CompileError::new(
                    "unspecified function parameter ABI classification is not supported",
                ));
            }
            FunctionParams::Prototype { params, variadic } => {
                if variadic {
                    return Err(CompileError::new(
                        "variadic function ABI classification is not supported",
                    ));
                }
                params
            }
        };
        let mut params = Vec::with_capacity(param_ids.len());
        for param in param_ids {
            let Some(param) = classify_type_id_scalar(param, type_context, data_model)? else {
                return Err(CompileError::new(
                    "void function parameter is not supported",
                ));
            };
            params.push(param);
        }
        Ok(Self {
            symbol,
            model,
            ret,
            params,
        })
    }
}

pub fn legacy_compat_function_abi_plan(
    symbol: SymbolId,
    sig: &FunctionSig,
) -> Result<FunctionAbiPlan, CompileError> {
    FunctionAbiPlan::classify(symbol, sig, &TargetDataModel::rv64_lp64d())
}

fn classify_scalar(ty: HirType, data_model: &TargetDataModel) -> Result<ScalarAbi, CompileError> {
    let layout = scalar_layout(ty, data_model)?;
    let source_bits = layout
        .size
        .checked_mul(8)
        .and_then(|bits| u16::try_from(bits).ok())
        .ok_or_else(|| CompileError::new("scalar ABI source width overflows u16"))?;
    match ty {
        HirType::I32 => Ok(integer_abi(
            ty,
            layout,
            source_bits,
            Some(true),
            AbiExtension::SignExtend32To64,
        )),
        HirType::F32 => Ok(ScalarAbi {
            class: ScalarAbiClass::Float,
            source: ty,
            source_bits,
            size: layout.size,
            align: layout.align,
            signed: None,
            extension: AbiExtension::None,
        }),
        HirType::F64 => Ok(ScalarAbi {
            class: ScalarAbiClass::Float,
            source: ty,
            source_bits,
            size: layout.size,
            align: layout.align,
            signed: None,
            extension: AbiExtension::None,
        }),
        HirType::CInteger(kind) => {
            let signed = c_integer_signed(kind);
            Ok(integer_abi(
                ty,
                layout,
                source_bits,
                Some(signed),
                integer_extension(source_bits, signed),
            ))
        }
        HirType::Pointer { .. } => Ok(integer_abi(
            ty,
            layout,
            source_bits,
            None,
            AbiExtension::None,
        )),
        HirType::Void => Err(CompileError::new(
            "void is not a scalar ABI argument or direct return",
        )),
        HirType::Vector(_) | HirType::Mask(_) => Err(CompileError::new(
            "vector and predicate values are not supported in the function ABI",
        )),
    }
}

fn classify_type_id_scalar(
    ty: TypeId,
    type_context: &TypeContext,
    data_model: &TargetDataModel,
) -> Result<Option<ScalarAbi>, CompileError> {
    match type_context
        .def(ty)
        .map_err(|error| CompileError::new(error.to_string()))?
    {
        TypeDef::Void => Ok(None),
        TypeDef::I32 | TypeDef::Enum(_) => Ok(Some(classify_scalar(HirType::I32, data_model)?)),
        TypeDef::F32 => Ok(Some(classify_scalar(HirType::F32, data_model)?)),
        TypeDef::F64 => Ok(Some(classify_scalar(HirType::F64, data_model)?)),
        TypeDef::CInteger(kind) => Ok(Some(classify_scalar(HirType::CInteger(*kind), data_model)?)),
        TypeDef::Pointer(_) => Ok(Some(classify_scalar(
            HirType::Pointer {
                pointee: ScalarType::I32,
            },
            data_model,
        )?)),
        TypeDef::Array { .. } | TypeDef::Record(_) => Err(CompileError::new(
            "aggregate by-value ABI classification is not supported",
        )),
        TypeDef::Function { .. } => Err(CompileError::new(
            "function by-value ABI classification is not supported",
        )),
        TypeDef::Vector(_) | TypeDef::Mask(_) => Err(CompileError::new(
            "vector and predicate values are not supported in the function ABI",
        )),
    }
}

fn scalar_layout(ty: HirType, data_model: &TargetDataModel) -> Result<ObjectLayout, CompileError> {
    match ty {
        HirType::I32 | HirType::F32 => Ok(data_model.data_layout().scalar_layout()),
        HirType::F64 => Ok(ObjectLayout::new(8, 8)),
        HirType::CInteger(kind) => Ok(data_model.data_layout().c_integer_layout(kind)),
        HirType::Pointer { .. } => Ok(data_model.data_layout().pointer_layout()),
        HirType::Void => Err(CompileError::new("void has no ABI object layout")),
        HirType::Vector(_) | HirType::Mask(_) => Err(CompileError::new(
            "vector and predicate values have no supported ABI object layout",
        )),
    }
}

fn integer_abi(
    source: HirType,
    layout: ObjectLayout,
    source_bits: u16,
    signed: Option<bool>,
    extension: AbiExtension,
) -> ScalarAbi {
    ScalarAbi {
        class: ScalarAbiClass::Integer,
        source,
        source_bits,
        size: layout.size,
        align: layout.align,
        signed,
        extension,
    }
}

fn integer_extension(source_bits: u16, signed: bool) -> AbiExtension {
    if source_bits == 64 {
        AbiExtension::None
    } else if source_bits == 32 {
        AbiExtension::SignExtend32To64
    } else if signed {
        AbiExtension::SignExtendTo32ThenSignExtend64
    } else {
        AbiExtension::ZeroExtendTo32ThenSignExtend64
    }
}

fn c_integer_signed(kind: CIntegerKind) -> bool {
    match kind {
        CIntegerKind::Bool => false,
        CIntegerKind::PlainChar => false,
        CIntegerKind::Char(sign)
        | CIntegerKind::Short(sign)
        | CIntegerKind::Int(sign)
        | CIntegerKind::Long(sign)
        | CIntegerKind::LongLong(sign) => sign == IntSign::Signed,
    }
}
