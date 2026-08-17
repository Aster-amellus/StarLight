use std::collections::BTreeMap;
use std::collections::BTreeSet;

use crate::error::{CompileError, Span};
use crate::frontend::ast;
use crate::frontend::features::{CommonCFeature, CommonCFeatureSet};
use crate::frontend::type_spec::{
    TypeAliasBinding, TypeFeature, TypeFeatureSet, TypeSpecBuiltin, validate_type_configuration,
};
use crate::hir::TargetDataModel;
use crate::hir::abi::FunctionAbiPlan;
use crate::hir::symbol::{
    FunctionContract, FunctionSig, ParamSig, ScopeStack, Symbol, SymbolId, SymbolKind,
    SymbolLookup, SymbolTable, empty_symbol,
};
use crate::hir::tree::{
    GlobalInit, HirBinaryOp, HirBlock, HirBlockItem, HirDecl, HirExpr, HirExprKind, HirForInit,
    HirFunction, HirGlobal, HirInit, HirParam, HirPlace, HirPlaceProjection, HirProgram, HirStmt,
    HirSwitchArm, HirSwitchLabel, HirUnaryOp, HirUpdateOp, NormalizedInit, PlaceType,
    VectorIntrinsic,
};
use crate::hir::type_context::{
    BitFieldLayout, FunctionParams, RecordField, RecordKind, TypeContext, TypeContextError,
    TypeDef, TypeId,
};
use crate::hir::types::{
    ArrayType, CIntegerKind, ConstValue, HirType, IntSign, MaskType, RVV_B8_TYPE_NAME,
    RVV_B16_TYPE_NAME, RVV_B32_TYPE_NAME, RVV_B64_TYPE_NAME, RVV_I8M1_TYPE_NAME,
    RVV_I16M1_TYPE_NAME, RVV_I32M1_TYPE_NAME, RVV_I64M1_TYPE_NAME, ScalarType, ValueType,
    VectorElementType, VectorType, product_or_one,
};

pub fn build_typed_hir(ast: &ast::Program) -> Result<HirProgram, CompileError> {
    build_typed_hir_with_data_model(ast, TargetDataModel::rv64_lp64d())
}

pub fn build_typed_hir_with_data_model(
    ast: &ast::Program,
    data_model: TargetDataModel,
) -> Result<HirProgram, CompileError> {
    HirBuilder::with_data_model(data_model).build(ast)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AssignmentTargetType {
    Scalar(ScalarType),
    CommonCPointer { pointee: TypeId },
    Vector(VectorType),
    Mask(MaskType),
}

impl AssignmentTargetType {
    fn value_type(self) -> ValueType {
        match self {
            Self::Scalar(ty) => ValueType::Scalar(ty),
            Self::CommonCPointer { .. } => ValueType::Pointer {
                pointee: ScalarType::I32,
            },
            Self::Vector(ty) => ValueType::Vector(ty),
            Self::Mask(ty) => ValueType::Mask(ty),
        }
    }
}

pub struct HirBuilder {
    symbols: SymbolTable,
    data_model: TargetDataModel,
    type_context: TypeContext,
    symbol_types: BTreeMap<SymbolId, TypeId>,
    typedef_scopes: Vec<BTreeMap<String, TypeId>>,
    tag_scopes: Vec<BTreeMap<(ast::CommonCRecordKind, String), TypeId>>,
    enum_tag_scopes: Vec<BTreeMap<String, TypeId>>,
    function_definitions: BTreeSet<String>,
    scopes: ScopeStack,
    globals: Vec<HirGlobal>,
    functions: Vec<HirFunction>,
    loop_depth: usize,
    break_depth: usize,
    return_ty: HirType,
    profile: ast::LanguageProfile,
    common_c_features: CommonCFeatureSet,
    type_features: TypeFeatureSet,
    reserved_type_aliases: BTreeSet<String>,
}

impl HirBuilder {
    pub fn new() -> Self {
        Self::with_data_model(TargetDataModel::rv64_lp64d())
    }

    pub fn with_data_model(data_model: TargetDataModel) -> Self {
        Self {
            symbols: SymbolTable::new_for_abi(&data_model),
            data_model,
            type_context: TypeContext::new(),
            symbol_types: BTreeMap::new(),
            typedef_scopes: vec![BTreeMap::new()],
            tag_scopes: vec![BTreeMap::new()],
            enum_tag_scopes: vec![BTreeMap::new()],
            function_definitions: BTreeSet::new(),
            scopes: ScopeStack::new(),
            globals: Vec::new(),
            functions: Vec::new(),
            loop_depth: 0,
            break_depth: 0,
            return_ty: HirType::Void,
            profile: ast::LanguageProfile::default(),
            common_c_features: CommonCFeatureSet::empty(),
            type_features: TypeFeatureSet::empty(),
            reserved_type_aliases: BTreeSet::new(),
        }
    }

    pub fn build(mut self, program: &ast::Program) -> Result<HirProgram, CompileError> {
        self.profile = program.profile;
        self.common_c_features = program.common_c_features;
        self.type_features = program.type_features;
        validate_type_configuration(program.profile, program.type_features, &program.type_spec)
            .map_err(|error| CompileError::new(error.to_string()))?;
        self.install_configured_type_aliases(program)?;
        self.install_runtime_functions()?;
        self.collect_global_decls(program)?;
        self.collect_function_signatures(program)?;
        self.install_function_abi_plans()?;
        self.build_function_bodies(program)?;
        Ok(HirProgram::new(
            self.symbols,
            self.globals,
            self.functions,
            self.data_model,
            self.type_context,
            self.symbol_types,
        ))
    }

    fn install_configured_type_aliases(
        &mut self,
        program: &ast::Program,
    ) -> Result<(), CompileError> {
        for alias in program.type_spec.aliases() {
            let ty = match alias.target() {
                TypeSpecBuiltin::Void => self.type_context.void(),
                TypeSpecBuiltin::Int => self.type_context.i32(),
                TypeSpecBuiltin::Float => self.type_context.f32(),
                TypeSpecBuiltin::Double => self.type_context.f64(),
            };
            if alias.binding() == TypeAliasBinding::Reserved {
                self.reserved_type_aliases.insert(alias.name().to_string());
            }
            let Some(scope) = self.typedef_scopes.first_mut() else {
                return Err(CompileError::new(
                    "internal error: missing root typedef scope",
                ));
            };
            scope.insert(alias.name().to_string(), ty);
        }
        if self
            .type_features
            .contains(TypeFeature::RvvVectorIntrinsics)
        {
            let aliases = [
                (
                    RVV_I8M1_TYPE_NAME,
                    self.type_context
                        .vector(VectorType::rvv_i8m1())
                        .map_err(type_context_error)?,
                ),
                (
                    RVV_I16M1_TYPE_NAME,
                    self.type_context
                        .vector(VectorType::rvv_i16m1())
                        .map_err(type_context_error)?,
                ),
                (
                    RVV_I32M1_TYPE_NAME,
                    self.type_context
                        .vector(VectorType::rvv_i32m1())
                        .map_err(type_context_error)?,
                ),
                (
                    RVV_I64M1_TYPE_NAME,
                    self.type_context
                        .vector(VectorType::rvv_i64m1())
                        .map_err(type_context_error)?,
                ),
                (
                    RVV_B8_TYPE_NAME,
                    self.type_context
                        .mask(MaskType::rvv_b8())
                        .map_err(type_context_error)?,
                ),
                (
                    RVV_B16_TYPE_NAME,
                    self.type_context
                        .mask(MaskType::rvv_b16())
                        .map_err(type_context_error)?,
                ),
                (
                    RVV_B32_TYPE_NAME,
                    self.type_context
                        .mask(MaskType::rvv_b32())
                        .map_err(type_context_error)?,
                ),
                (
                    RVV_B64_TYPE_NAME,
                    self.type_context
                        .mask(MaskType::rvv_b64())
                        .map_err(type_context_error)?,
                ),
            ];
            let Some(scope) = self.typedef_scopes.first_mut() else {
                return Err(CompileError::new(
                    "internal error: missing root typedef scope",
                ));
            };
            for (name, ty) in aliases {
                self.reserved_type_aliases.insert(name.to_string());
                scope.insert(name.to_string(), ty);
            }
        }
        Ok(())
    }

    fn install_runtime_functions(&mut self) -> Result<(), CompileError> {
        let insert = |builder: &mut Self,
                      name: &str,
                      ret: HirType,
                      params: Vec<ParamSig>|
         -> Result<SymbolId, CompileError> {
            builder.declare_symbol(SymbolSpec {
                name: name.to_string(),
                kind: SymbolKind::RuntimeFunction,
                ty: HirType::Pointer {
                    pointee: ScalarType::I32,
                },
                array: None,
                is_const: false,
                const_value: None,
                signature: Some(FunctionSig { ret, params }),
                common_c_signature: None,
            })
        };

        for builtin in builtin_catalog(self.profile) {
            let (name, ret, params, returns_nonnegative) = builtin.signature();
            let function = insert(self, name, ret, params)?;
            if returns_nonnegative {
                self.symbols.set_function_contract(
                    function,
                    FunctionContract {
                        returns_nonnegative: true,
                    },
                );
            }
        }
        if self
            .type_features
            .contains(TypeFeature::RvvVectorIntrinsics)
        {
            let vl = HirType::CInteger(CIntegerKind::Long(IntSign::Unsigned));
            let vl_param = ParamSig::scalar(vl);
            for intrinsic in VectorIntrinsic::supported() {
                let vector = intrinsic.vector_type();
                let mask = intrinsic.mask_type();
                let vector_param = ParamSig::scalar(HirType::Vector(vector));
                let mask_param = ParamSig::scalar(HirType::Mask(mask));
                let pointer = ParamSig {
                    ty: HirType::Pointer {
                        pointee: rvv_element_scalar(vector.element()),
                    },
                    array: None,
                };
                let (ret, params) = match intrinsic {
                    VectorIntrinsic::SetVl { .. } => (vl, vec![vl_param.clone()]),
                    VectorIntrinsic::Load { .. } => {
                        (HirType::Vector(vector), vec![pointer, vl_param.clone()])
                    }
                    VectorIntrinsic::Store { .. } => {
                        (HirType::Void, vec![pointer, vector_param, vl_param.clone()])
                    }
                    VectorIntrinsic::MaskedStore { .. } => (
                        HirType::Void,
                        vec![mask_param, pointer, vector_param, vl_param.clone()],
                    ),
                    VectorIntrinsic::Splat { .. } => (
                        HirType::Vector(vector),
                        vec![
                            ParamSig::scalar(rvv_element_scalar(vector.element()).as_hir_type()),
                            vl_param.clone(),
                        ],
                    ),
                    VectorIntrinsic::Binary { .. } => (
                        HirType::Vector(vector),
                        vec![vector_param.clone(), vector_param, vl_param.clone()],
                    ),
                    VectorIntrinsic::Compare { .. } => (
                        HirType::Mask(mask),
                        vec![vector_param.clone(), vector_param, vl_param.clone()],
                    ),
                };
                insert(self, &intrinsic.source_name(), ret, params)?;
            }
        }
        Ok(())
    }

    fn collect_function_signatures(&mut self, program: &ast::Program) -> Result<(), CompileError> {
        for item in &program.items {
            match item {
                ast::Item::Function(function) => {
                    let sig = FunctionSig {
                        ret: HirType::from_ast(function.ret),
                        params: function
                            .params
                            .iter()
                            .map(|param| self.param_sig(param))
                            .collect::<Result<Vec<_>, _>>()?,
                    };
                    self.declare_symbol(SymbolSpec {
                        name: function.name.clone(),
                        kind: SymbolKind::Function,
                        ty: HirType::Pointer {
                            pointee: ScalarType::I32,
                        },
                        array: None,
                        is_const: false,
                        const_value: None,
                        signature: Some(sig),
                        common_c_signature: None,
                    })?;
                }
                ast::Item::CommonCFunctionDecl(function) => {
                    let info = self.common_c_function_decl_info(function)?;
                    self.declare_common_c_function_signature(
                        &info.name,
                        info.signature,
                        info.function_ty,
                        false,
                    )?;
                }
                ast::Item::CommonCFunction(function) => {
                    let info = self.common_c_function_info(function)?;
                    self.declare_common_c_function_signature(
                        &info.name,
                        info.signature,
                        info.function_ty,
                        true,
                    )?;
                    if !self.function_definitions.insert(info.name.clone()) {
                        return Err(CompileError::new(format!(
                            "duplicate definition of '{}'",
                            info.name
                        )));
                    }
                }
                ast::Item::Decl(_) | ast::Item::CommonCDecl(_) => {}
            }
        }
        Ok(())
    }

    fn install_function_abi_plans(&mut self) -> Result<(), CompileError> {
        let function_symbols = self
            .symbols
            .iter()
            .filter_map(|(id, symbol)| {
                matches!(
                    symbol.kind,
                    SymbolKind::Function | SymbolKind::RuntimeFunction
                )
                .then_some(id)
            })
            .collect::<Vec<_>>();
        for id in function_symbols {
            let name = self
                .symbols
                .get(id)
                .map(|symbol| symbol.name.clone())
                .ok_or_else(|| CompileError::new("internal error: missing function symbol"))?;
            if name.starts_with("__riscv_") {
                continue;
            }
            let function_ty = self
                .symbols
                .get(id)
                .and_then(|symbol| symbol.common_c_signature)
                .or_else(|| self.symbol_types.get(&id).copied())
                .ok_or_else(|| {
                    CompileError::new(format!("function '{name}' has no canonical ABI type"))
                })?;
            let plan = FunctionAbiPlan::classify_type_id(
                id,
                function_ty,
                &self.type_context,
                &self.data_model,
            )
            .map_err(|error| CompileError::new(format!("ABI plan for '{name}': {error}")))?;
            self.symbols.install_function_abi_plan(id, plan)?;
        }
        Ok(())
    }

    fn declare_common_c_function_signature(
        &mut self,
        name: &str,
        signature: FunctionSig,
        function_ty: TypeId,
        is_definition: bool,
    ) -> Result<SymbolId, CompileError> {
        if self
            .typedef_scopes
            .last()
            .is_some_and(|scope| scope.contains_key(name))
        {
            return Err(CompileError::new(format!(
                "duplicate definition of '{name}'"
            )));
        }
        if self.scopes.contains_current(name) {
            let Some(symbol) = self.scopes.resolve(name) else {
                return Err(CompileError::new("internal error: missing function symbol"));
            };
            let existing = self.symbol(symbol)?;
            if existing.kind != SymbolKind::Function
                || !self.common_c_function_signature_compatible(
                    existing.common_c_signature,
                    function_ty,
                )?
            {
                return Err(CompileError::new(format!(
                    "incompatible function declaration for '{name}'"
                )));
            }
            let canonicalize_empty = is_definition
                && existing
                    .common_c_signature
                    .is_some_and(|ty| self.common_c_function_has_unspecified_params(ty))
                && self.common_c_function_has_empty_prototype(function_ty);
            if canonicalize_empty {
                if let Some(existing) = self.symbols.get_mut(symbol) {
                    existing.signature = Some(signature);
                    existing.common_c_signature = Some(function_ty);
                }
                self.symbol_types.insert(symbol, function_ty);
            }
            return Ok(symbol);
        }
        self.declare_symbol(SymbolSpec {
            name: name.to_string(),
            kind: SymbolKind::Function,
            ty: HirType::Pointer {
                pointee: ScalarType::I32,
            },
            array: None,
            is_const: false,
            const_value: None,
            signature: Some(signature),
            common_c_signature: Some(function_ty),
        })
    }

    fn common_c_function_info(
        &mut self,
        function: &ast::CommonCFunction,
    ) -> Result<CommonCFunctionInfo, CompileError> {
        self.common_c_function_info_from_parts(&function.base, &function.declarator, true)
    }

    fn common_c_function_signature_compatible(
        &self,
        existing: Option<TypeId>,
        incoming: TypeId,
    ) -> Result<bool, CompileError> {
        let Some(existing) = existing else {
            return Ok(false);
        };
        self.common_c_types_compatible(existing, incoming, &mut BTreeSet::new())
    }

    fn common_c_types_compatible(
        &self,
        lhs: TypeId,
        rhs: TypeId,
        seen: &mut BTreeSet<(TypeId, TypeId)>,
    ) -> Result<bool, CompileError> {
        let lhs = self
            .type_context
            .completed_record(lhs)
            .map_err(type_context_error)?;
        let rhs = self
            .type_context
            .completed_record(rhs)
            .map_err(type_context_error)?;
        if lhs == rhs {
            return Ok(true);
        }
        if !seen.insert((lhs, rhs)) {
            return Ok(true);
        }
        match (
            self.type_context.def(lhs).map_err(type_context_error)?,
            self.type_context.def(rhs).map_err(type_context_error)?,
        ) {
            (TypeDef::Pointer(lhs), TypeDef::Pointer(rhs)) => {
                self.common_c_types_compatible(*lhs, *rhs, seen)
            }
            (
                TypeDef::Array {
                    element: lhs_element,
                    len: lhs_len,
                },
                TypeDef::Array {
                    element: rhs_element,
                    len: rhs_len,
                },
            ) if lhs_len == rhs_len => {
                self.common_c_types_compatible(*lhs_element, *rhs_element, seen)
            }
            (
                TypeDef::Function {
                    ret: lhs_ret,
                    params: lhs_params,
                },
                TypeDef::Function {
                    ret: rhs_ret,
                    params: rhs_params,
                },
            ) => {
                if !self.common_c_types_compatible(*lhs_ret, *rhs_ret, seen)? {
                    return Ok(false);
                }
                self.common_c_function_params_compatible(lhs_params, rhs_params, seen)
            }
            (TypeDef::Record(_), TypeDef::Record(_)) => Ok(false),
            _ => Ok(false),
        }
    }

    fn common_c_function_params_compatible(
        &self,
        lhs: &FunctionParams,
        rhs: &FunctionParams,
        seen: &mut BTreeSet<(TypeId, TypeId)>,
    ) -> Result<bool, CompileError> {
        match (lhs, rhs) {
            (FunctionParams::Unspecified, FunctionParams::Unspecified) => Ok(true),
            (
                FunctionParams::Unspecified,
                FunctionParams::Prototype {
                    params,
                    variadic: false,
                },
            )
            | (
                FunctionParams::Prototype {
                    params,
                    variadic: false,
                },
                FunctionParams::Unspecified,
            ) if params.is_empty() => Ok(true),
            (
                FunctionParams::Prototype {
                    params: lhs,
                    variadic: lhs_variadic,
                },
                FunctionParams::Prototype {
                    params: rhs,
                    variadic: rhs_variadic,
                },
            ) if lhs.len() == rhs.len() && lhs_variadic == rhs_variadic => {
                for (lhs, rhs) in lhs.iter().zip(rhs) {
                    if !self.common_c_types_compatible(*lhs, *rhs, seen)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    fn common_c_function_has_unspecified_params(&self, ty: TypeId) -> bool {
        matches!(
            self.type_context.def(ty),
            Ok(TypeDef::Function {
                params: FunctionParams::Unspecified,
                ..
            })
        )
    }

    fn common_c_function_has_empty_prototype(&self, ty: TypeId) -> bool {
        matches!(
            self.type_context.def(ty),
            Ok(TypeDef::Function {
                params:
                    FunctionParams::Prototype {
                        params,
                        variadic: false
                    },
                ..
            }) if params.is_empty()
        )
    }

    fn common_c_function_decl_info(
        &mut self,
        function: &ast::CommonCFunctionDecl,
    ) -> Result<CommonCFunctionInfo, CompileError> {
        self.common_c_function_info_from_parts(&function.base, &function.declarator, false)
    }

    fn common_c_function_info_from_parts(
        &mut self,
        base: &ast::CommonCTypeSpec,
        declarator: &ast::CommonCDeclarator,
        require_parameter_names: bool,
    ) -> Result<CommonCFunctionInfo, CompileError> {
        let Some((name, span)) = declarator.required_name() else {
            return Err(CompileError::new("function declaration requires a name"));
        };
        self.reject_reserved_type_alias_name(name, Some(span))?;
        let mut function_ty = self.common_c_type_from_parts(base, declarator)?;
        let TypeDef::Function { ret, params } = self
            .type_context
            .def(function_ty)
            .map_err(type_context_error)?
            .clone()
        else {
            return Err(CompileError::new(
                "function definition requires function type",
            ));
        };
        let ret_ty = ret;
        let ret = self.legacy_return_type(ret)?;
        let param_ids = match params {
            FunctionParams::Unspecified if require_parameter_names => {
                function_ty = self
                    .type_context
                    .function(ret_ty, Vec::<TypeId>::new())
                    .map_err(type_context_error)?;
                Vec::new()
            }
            FunctionParams::Unspecified => Vec::new(),
            FunctionParams::Prototype { params, variadic } => {
                if variadic {
                    return Err(CompileError::new(
                        "variadic function definition is not supported",
                    ));
                }
                params
            }
        };
        let params = self.common_c_function_params(declarator)?;
        if params.len() != param_ids.len() {
            return Err(CompileError::new(
                "function definition parameter type/name count mismatch",
            ));
        }
        let mut param_infos = Vec::new();
        let mut signature_params = Vec::new();
        for (param, ty) in params.into_iter().zip(param_ids) {
            let sig = self.legacy_param_sig(ty)?;
            signature_params.push(sig.clone());
            if let Some((name, span)) = param.declarator.required_name() {
                self.reject_reserved_type_alias_name(name, Some(span))?;
                param_infos.push(CommonCParamInfo {
                    name: name.to_string(),
                    sig,
                    ty,
                });
            } else if require_parameter_names {
                return Err(CompileError::new(
                    "function definition parameter requires a name",
                ));
            }
        }
        let signature = FunctionSig {
            ret,
            params: signature_params,
        };
        Ok(CommonCFunctionInfo {
            name: name.to_string(),
            function_ty,
            signature,
            params: param_infos,
        })
    }

    fn common_c_function_params(
        &self,
        declarator: &ast::CommonCDeclarator,
    ) -> Result<Vec<ast::CommonCParam>, CompileError> {
        match declarator {
            ast::CommonCDeclarator::Function {
                declarator: inner,
                params,
                ..
            } if !self.common_c_name_path_has_object_derived(inner) => match params {
                ast::CommonCFunctionParams::Unspecified => Ok(Vec::new()),
                ast::CommonCFunctionParams::Prototype(params) => Ok(params.clone()),
            },
            ast::CommonCDeclarator::Pointer {
                declarator: inner, ..
            }
            | ast::CommonCDeclarator::Array {
                declarator: inner, ..
            } => self.common_c_function_params(inner),
            ast::CommonCDeclarator::Function {
                declarator: inner, ..
            } => self.common_c_function_params(inner),
            ast::CommonCDeclarator::Abstract { .. } | ast::CommonCDeclarator::Identifier { .. } => {
                Err(CompileError::new(
                    "function declaration requires function declarator",
                ))
            }
        }
    }

    fn common_c_name_path_has_object_derived(&self, declarator: &ast::CommonCDeclarator) -> bool {
        match declarator {
            ast::CommonCDeclarator::Pointer { .. } | ast::CommonCDeclarator::Array { .. } => true,
            ast::CommonCDeclarator::Function {
                declarator: inner, ..
            } => self.common_c_name_path_has_object_derived(inner),
            ast::CommonCDeclarator::Abstract { .. } | ast::CommonCDeclarator::Identifier { .. } => {
                false
            }
        }
    }

    fn collect_global_decls(&mut self, program: &ast::Program) -> Result<(), CompileError> {
        for item in &program.items {
            let ast::Item::Decl(decl) = item else {
                if let ast::Item::CommonCDecl(decl) = item {
                    self.build_global_common_c_decl(decl)?;
                }
                continue;
            };
            self.build_global_decl(decl)?;
        }
        Ok(())
    }

    fn build_function_bodies(&mut self, program: &ast::Program) -> Result<(), CompileError> {
        for item in &program.items {
            match item {
                ast::Item::Function(function) => {
                    let symbol = self.scopes.resolve(&function.name).ok_or_else(|| {
                        CompileError::new("internal error: missing function symbol")
                    })?;
                    self.return_ty = HirType::from_ast(function.ret);
                    self.scopes.push();
                    self.typedef_scopes.push(BTreeMap::new());
                    self.tag_scopes.push(BTreeMap::new());
                    self.enum_tag_scopes.push(BTreeMap::new());
                    let params = self.build_params(&function.params)?;
                    let body = self.build_block_in_current_scope(&function.body)?;
                    self.enum_tag_scopes.pop();
                    self.tag_scopes.pop();
                    self.typedef_scopes.pop();
                    self.scopes.pop();
                    self.functions.push(HirFunction {
                        symbol,
                        ret: HirType::from_ast(function.ret),
                        params,
                        body,
                    });
                }
                ast::Item::CommonCFunction(function) => {
                    let info = self.common_c_function_info(function)?;
                    let symbol = self.scopes.resolve(&info.name).ok_or_else(|| {
                        CompileError::new("internal error: missing function symbol")
                    })?;
                    self.return_ty = info.signature.ret;
                    self.scopes.push();
                    self.typedef_scopes.push(BTreeMap::new());
                    self.tag_scopes.push(BTreeMap::new());
                    self.enum_tag_scopes.push(BTreeMap::new());
                    let params = self.build_common_c_params(&info.params)?;
                    let body = self.build_block_in_current_scope(&function.body)?;
                    self.enum_tag_scopes.pop();
                    self.tag_scopes.pop();
                    self.typedef_scopes.pop();
                    self.scopes.pop();
                    self.functions.push(HirFunction {
                        symbol,
                        ret: info.signature.ret,
                        params,
                        body,
                    });
                }
                ast::Item::Decl(_)
                | ast::Item::CommonCDecl(_)
                | ast::Item::CommonCFunctionDecl(_) => {}
            }
        }
        Ok(())
    }

    fn param_sig(&self, param: &ast::Param) -> Result<ParamSig, CompileError> {
        let scalar = ScalarType::from_ast(param.ty)?;
        if param.dims.is_empty() {
            Ok(ParamSig::scalar(scalar.as_hir_type()))
        } else {
            let dims = param
                .dims
                .iter()
                .skip(1)
                .map(|dim| match dim {
                    Some(expr) => self.eval_const_dim(expr),
                    None => Ok(0),
                })
                .filter_map(|result| match result {
                    Ok(0) => None,
                    other => Some(other),
                })
                .collect::<Result<Vec<_>, _>>()?;
            Ok(ParamSig::array(scalar, dims))
        }
    }

    fn build_params(&mut self, params: &[ast::Param]) -> Result<Vec<HirParam>, CompileError> {
        let mut out = Vec::new();
        for param in params {
            let sig = self.param_sig(param)?;
            let symbol = self.declare_symbol(SymbolSpec {
                name: param.name.clone(),
                kind: SymbolKind::Param,
                ty: sig.ty,
                array: sig.array.clone(),
                is_const: false,
                const_value: None,
                signature: None,
                common_c_signature: None,
            })?;
            out.push(HirParam { symbol });
        }
        Ok(out)
    }

    fn build_common_c_params(
        &mut self,
        params: &[CommonCParamInfo],
    ) -> Result<Vec<HirParam>, CompileError> {
        let mut out = Vec::new();
        for param in params {
            let symbol = self.declare_symbol(SymbolSpec {
                name: param.name.clone(),
                kind: SymbolKind::Param,
                ty: param.sig.ty,
                array: param.sig.array.clone(),
                is_const: false,
                const_value: None,
                signature: None,
                common_c_signature: None,
            })?;
            self.symbol_types.insert(symbol, param.ty);
            out.push(HirParam { symbol });
        }
        Ok(out)
    }

    fn legacy_return_type(&self, ty: TypeId) -> Result<HirType, CompileError> {
        match self.type_context.def(ty).map_err(type_context_error)? {
            TypeDef::Void => Ok(HirType::Void),
            TypeDef::I32 => Ok(HirType::I32),
            TypeDef::F32 => Ok(HirType::F32),
            TypeDef::F64 => Ok(HirType::F64),
            TypeDef::CInteger(kind) => Ok(HirType::CInteger(*kind)),
            TypeDef::Enum(_) => Ok(HirType::I32),
            TypeDef::Record(_) => Err(CompileError::new(format!(
                "CommonC aggregate return type '{}' requires psABI lowering and is not supported",
                self.type_context.display(ty)
            ))),
            TypeDef::Vector(_) | TypeDef::Mask(_) => Err(CompileError::new(
                "vector and predicate values are not supported in the function ABI",
            )),
            _ => Err(CompileError::new(format!(
                "CommonC function return type '{}' cannot be lowered to the legacy HIR",
                self.type_context.display(ty)
            ))),
        }
    }

    fn legacy_param_sig(&self, ty: TypeId) -> Result<ParamSig, CompileError> {
        match self.type_context.def(ty).map_err(type_context_error)? {
            TypeDef::I32 => Ok(ParamSig::scalar(HirType::I32)),
            TypeDef::F32 => Ok(ParamSig::scalar(HirType::F32)),
            TypeDef::F64 => Ok(ParamSig::scalar(HirType::F64)),
            TypeDef::CInteger(kind) => Ok(ParamSig::scalar(HirType::CInteger(*kind))),
            TypeDef::Enum(_) => Ok(ParamSig::scalar(HirType::I32)),
            TypeDef::Record(_) => Err(CompileError::new(format!(
                "CommonC aggregate parameter type '{}' requires psABI lowering and is not supported",
                self.type_context.display(ty)
            ))),
            TypeDef::Vector(_) | TypeDef::Mask(_) => Err(CompileError::new(
                "vector and predicate values are not supported in the function ABI",
            )),
            TypeDef::Pointer(pointee) => match self
                .type_context
                .def(*pointee)
                .map_err(type_context_error)?
            {
                TypeDef::I32 => Ok(ParamSig {
                    ty: HirType::Pointer {
                        pointee: ScalarType::I32,
                    },
                    array: None,
                }),
                TypeDef::F32 => Ok(ParamSig {
                    ty: HirType::Pointer {
                        pointee: ScalarType::F32,
                    },
                    array: None,
                }),
                TypeDef::F64 => Ok(ParamSig {
                    ty: HirType::Pointer {
                        pointee: ScalarType::F64,
                    },
                    array: None,
                }),
                TypeDef::CInteger(kind) => Ok(ParamSig {
                    ty: HirType::Pointer {
                        pointee: ScalarType::CInteger(*kind),
                    },
                    array: None,
                }),
                TypeDef::Array { .. } => {
                    let (scalar, dims) = self.array_scalar_dims(*pointee)?;
                    Ok(ParamSig::array(scalar, dims))
                }
                TypeDef::Record(_) | TypeDef::Void => Ok(ParamSig {
                    ty: HirType::Pointer {
                        pointee: ScalarType::I32,
                    },
                    array: None,
                }),
                TypeDef::Vector(_) | TypeDef::Mask(_) => Err(CompileError::new(
                    "pointers to vector and predicate values are not supported by the enabled RVV intrinsic subset",
                )),
                _ => Err(CompileError::new(format!(
                    "CommonC parameter type '{}' cannot be lowered to the legacy HIR",
                    self.type_context.display(ty)
                ))),
            },
            _ => Err(CompileError::new(format!(
                "CommonC parameter type '{}' cannot be lowered to the legacy HIR",
                self.type_context.display(ty)
            ))),
        }
    }

    fn legacy_function_signature_from_type(&self, ty: TypeId) -> Result<FunctionSig, CompileError> {
        let TypeDef::Function { ret, params } = self
            .type_context
            .def(ty)
            .map_err(type_context_error)?
            .clone()
        else {
            return Err(CompileError::new(format!(
                "CommonC type '{}' is not a function type",
                self.type_context.display(ty)
            )));
        };
        let ret = self.legacy_return_type(ret)?;
        let params = match params {
            FunctionParams::Unspecified => Vec::new(),
            FunctionParams::Prototype { params, variadic } => {
                if variadic {
                    return Err(CompileError::new(
                        "variadic function declaration is not supported by the legacy HIR",
                    ));
                }
                params
                    .into_iter()
                    .map(|param| self.legacy_param_sig(param))
                    .collect::<Result<Vec<_>, _>>()?
            }
        };
        Ok(FunctionSig { ret, params })
    }

    fn build_global_decl(&mut self, decl: &ast::Decl) -> Result<(), CompileError> {
        let scalar = ScalarType::from_ast(decl.ty)?;
        for def in &decl.defs {
            let dims = self.eval_dims(&def.dims)?;
            if dims.is_empty() && decl.is_const {
                let value = self.const_init_scalar(def.init.as_ref(), scalar)?;
                self.declare_symbol(SymbolSpec {
                    name: def.name.clone(),
                    kind: SymbolKind::ConstScalar,
                    ty: scalar.as_hir_type(),
                    array: None,
                    is_const: true,
                    const_value: Some(value),
                    signature: None,
                    common_c_signature: None,
                })?;
                continue;
            }

            let array = (!dims.is_empty()).then(|| ArrayType::new(scalar, dims.clone()));
            let symbol = self.declare_symbol(SymbolSpec {
                name: def.name.clone(),
                kind: SymbolKind::GlobalObject,
                ty: scalar.as_hir_type(),
                array: array.clone(),
                is_const: decl.is_const,
                const_value: None,
                signature: None,
                common_c_signature: None,
            })?;
            let init = if dims.is_empty() {
                match &def.init {
                    Some(init) => {
                        self.scalar_global_init(self.eval_const_init_scalar(init, scalar)?, scalar)
                    }
                    None => GlobalInit::Zero,
                }
            } else {
                match &def.init {
                    Some(init) => self.array_global_init(init, &dims, scalar)?,
                    None => GlobalInit::Zero,
                }
            };
            self.globals.push(HirGlobal { symbol, init });
        }
        Ok(())
    }

    fn build_block(&mut self, block: &ast::Block) -> Result<HirBlock, CompileError> {
        self.build_block_with_scope(block, true)
    }

    fn build_block_in_current_scope(
        &mut self,
        block: &ast::Block,
    ) -> Result<HirBlock, CompileError> {
        self.build_block_with_scope(block, false)
    }

    fn build_block_with_scope(
        &mut self,
        block: &ast::Block,
        scoped: bool,
    ) -> Result<HirBlock, CompileError> {
        if scoped {
            self.scopes.push();
            self.typedef_scopes.push(BTreeMap::new());
            self.tag_scopes.push(BTreeMap::new());
            self.enum_tag_scopes.push(BTreeMap::new());
        }
        let block = self.build_block_items(&block.items)?;
        if scoped {
            self.enum_tag_scopes.pop();
            self.tag_scopes.pop();
            self.typedef_scopes.pop();
            self.scopes.pop();
        }
        Ok(block)
    }

    fn build_block_items(
        &mut self,
        block_items: &[ast::BlockItem],
    ) -> Result<HirBlock, CompileError> {
        let mut items = Vec::new();
        for item in block_items {
            match item {
                ast::BlockItem::Decl(decl) => {
                    for decl in self.build_local_decl(decl)? {
                        items.push(HirBlockItem::Decl(decl));
                    }
                }
                ast::BlockItem::CommonCDecl(decl) => {
                    for decl in self.build_local_common_c_decl(decl)? {
                        items.push(HirBlockItem::Decl(decl));
                    }
                }
                ast::BlockItem::Stmt(stmt) => {
                    items.push(HirBlockItem::Stmt(self.build_stmt(stmt)?));
                }
            }
        }
        Ok(HirBlock { items })
    }

    fn build_local_decl(&mut self, decl: &ast::Decl) -> Result<Vec<HirDecl>, CompileError> {
        let scalar = ScalarType::from_ast(decl.ty)?;
        let mut out = Vec::new();
        for def in &decl.defs {
            let dims = self.eval_dims(&def.dims)?;
            if dims.is_empty() && decl.is_const {
                let value = self.const_init_scalar(def.init.as_ref(), scalar)?;
                let symbol = self.declare_symbol(SymbolSpec {
                    name: def.name.clone(),
                    kind: SymbolKind::ConstScalar,
                    ty: scalar.as_hir_type(),
                    array: None,
                    is_const: true,
                    const_value: Some(value),
                    signature: None,
                    common_c_signature: None,
                })?;
                out.push(HirDecl {
                    symbol,
                    init: Some(HirInit::Scalar(HirExpr::new(
                        ValueType::Scalar(scalar),
                        HirExprKind::Const(value),
                    ))),
                });
                continue;
            }

            let array = (!dims.is_empty()).then(|| ArrayType::new(scalar, dims.clone()));
            let symbol = self.declare_symbol(SymbolSpec {
                name: def.name.clone(),
                kind: SymbolKind::LocalObject,
                ty: scalar.as_hir_type(),
                array,
                is_const: decl.is_const,
                const_value: None,
                signature: None,
                common_c_signature: None,
            })?;
            let init = match (&def.init, dims.is_empty()) {
                (Some(init), true) => Some(HirInit::Scalar(self.build_init_scalar(init, scalar)?)),
                (Some(init), false) => Some(HirInit::Aggregate(
                    self.normalize_runtime_init(init, &dims, scalar)?,
                )),
                (None, _) => None,
            };
            out.push(HirDecl { symbol, init });
        }
        Ok(out)
    }

    fn build_global_common_c_decl(&mut self, decl: &ast::CommonCDecl) -> Result<(), CompileError> {
        if decl.declarators.is_empty() {
            self.common_c_base_type_id_mut(&decl.base)?;
            return Ok(());
        }
        for init_decl in &decl.declarators {
            let ty = self.common_c_decl_type(decl, &init_decl.declarator)?;
            if decl.storage == Some(ast::CommonCStorage::Typedef) {
                let Some((name, span)) = init_decl.declarator.required_name() else {
                    return Err(CompileError::new(
                        "typedef declaration requires a declarator name",
                    ));
                };
                self.declare_typedef(name.to_string(), ty, span)?;
                continue;
            }
            let Some((name, _)) = init_decl.declarator.required_name() else {
                return Err(CompileError::new(
                    "CommonC object declaration requires a declarator name",
                ));
            };
            if matches!(
                self.type_context.def(ty).map_err(type_context_error)?,
                TypeDef::Function { .. }
            ) {
                if init_decl.init.is_some() {
                    return Err(CompileError::new(
                        "function declaration cannot have initializer",
                    ));
                }
                let signature = self.legacy_function_signature_from_type(ty)?;
                self.declare_common_c_function_signature(name, signature, ty, false)?;
                continue;
            }
            if self.type_contains_sizeless_value(ty)? {
                return Err(CompileError::new(
                    "scalable vector and predicate types cannot have static storage duration",
                ));
            }
            let (hir_ty, array) = self.legacy_object_from_type(ty)?;
            let scalar = self.scalar_from_object(hir_ty, array.as_ref())?;
            let dims = array
                .as_ref()
                .map(|array| array.dims.clone())
                .unwrap_or_default();
            let symbol = self.declare_symbol(SymbolSpec {
                name: name.to_string(),
                kind: SymbolKind::GlobalObject,
                ty: hir_ty,
                array: array.clone(),
                is_const: false,
                const_value: None,
                signature: None,
                common_c_signature: None,
            })?;
            self.symbol_types.insert(symbol, ty);
            let init = if dims.is_empty() {
                match &init_decl.init {
                    Some(init) => {
                        self.scalar_global_init(self.eval_const_init_scalar(init, scalar)?, scalar)
                    }
                    None => GlobalInit::Zero,
                }
            } else {
                match &init_decl.init {
                    Some(init)
                        if matches!(
                            self.type_context.def(ty).map_err(type_context_error)?,
                            TypeDef::Record(_)
                        ) =>
                    {
                        GlobalInit::ConstWords(self.flatten_const_record_init(init, ty, &dims)?)
                    }
                    Some(init) => self.array_global_init(init, &dims, scalar)?,
                    None => GlobalInit::Zero,
                }
            };
            self.globals.push(HirGlobal { symbol, init });
        }
        Ok(())
    }

    fn build_local_common_c_decl(
        &mut self,
        decl: &ast::CommonCDecl,
    ) -> Result<Vec<HirDecl>, CompileError> {
        let mut out = Vec::new();
        if decl.declarators.is_empty() {
            self.common_c_base_type_id_mut(&decl.base)?;
            return Ok(out);
        }
        for init_decl in &decl.declarators {
            let ty = self.common_c_decl_type(decl, &init_decl.declarator)?;
            if decl.storage == Some(ast::CommonCStorage::Typedef) {
                let Some((name, span)) = init_decl.declarator.required_name() else {
                    return Err(CompileError::new(
                        "typedef declaration requires a declarator name",
                    ));
                };
                self.declare_typedef(name.to_string(), ty, span)?;
                continue;
            }
            let Some((name, _)) = init_decl.declarator.required_name() else {
                return Err(CompileError::new(
                    "CommonC object declaration requires a declarator name",
                ));
            };
            if self.type_contains_sizeless_value(ty)?
                && !matches!(
                    self.type_context.def(ty).map_err(type_context_error)?,
                    TypeDef::Vector(_) | TypeDef::Mask(_)
                )
            {
                return Err(CompileError::new(
                    "arrays and aggregate objects cannot contain scalable vector or predicate values",
                ));
            }
            let (hir_ty, array) = self.legacy_object_from_type(ty)?;
            let sizeless_value = match hir_ty {
                HirType::Vector(vector) => Some(ValueType::Vector(vector)),
                HirType::Mask(mask) => Some(ValueType::Mask(mask)),
                _ => None,
            };
            let scalar = if sizeless_value.is_none() {
                Some(self.scalar_from_object(hir_ty, array.as_ref())?)
            } else {
                None
            };
            let dims = array
                .as_ref()
                .map(|array| array.dims.clone())
                .unwrap_or_default();
            let symbol = self.declare_symbol(SymbolSpec {
                name: name.to_string(),
                kind: SymbolKind::LocalObject,
                ty: hir_ty,
                array: array.clone(),
                is_const: false,
                const_value: None,
                signature: None,
                common_c_signature: None,
            })?;
            self.symbol_types.insert(symbol, ty);
            let init = match (&init_decl.init, dims.is_empty(), sizeless_value) {
                (Some(ast::Init::Expr(expr)), true, Some(expected)) => {
                    let value = self.build_expr(expr)?;
                    if value.ty != expected {
                        return Err(CompileError::new(format!(
                            "initializer for '{}' must have type {}",
                            name,
                            expected.name()
                        )));
                    }
                    Some(HirInit::Scalar(value))
                }
                (Some(_), true, Some(_)) => {
                    return Err(CompileError::new(
                        "vector or predicate initializer must be a single intrinsic expression",
                    ));
                }
                (None, true, Some(_)) => {
                    return Err(CompileError::new(
                        "vector or predicate local must be initialized by an RVV intrinsic",
                    ));
                }
                (Some(init), true, None) => Some(HirInit::Scalar(self.build_init_scalar(
                    init,
                    scalar.ok_or_else(|| {
                        CompileError::new("internal error: missing scalar initializer type")
                    })?,
                )?)),
                (Some(init), false, None)
                    if matches!(
                        self.type_context.def(ty).map_err(type_context_error)?,
                        TypeDef::Record(_)
                    ) =>
                {
                    Some(HirInit::Aggregate(
                        self.normalize_runtime_record_init(init, ty, &dims)?,
                    ))
                }
                (Some(init), false, None) => {
                    Some(HirInit::Aggregate(self.normalize_runtime_init(
                        init,
                        &dims,
                        scalar.ok_or_else(|| {
                            CompileError::new("internal error: missing aggregate element type")
                        })?,
                    )?))
                }
                (Some(_), false, Some(_)) => {
                    return Err(CompileError::new(
                        "arrays of scalable vector or predicate types are not supported",
                    ));
                }
                (None, _, _) => None,
            };
            out.push(HirDecl { symbol, init });
        }
        Ok(out)
    }

    fn common_c_decl_type(
        &mut self,
        decl: &ast::CommonCDecl,
        declarator: &ast::CommonCDeclarator,
    ) -> Result<TypeId, CompileError> {
        self.common_c_type_from_parts(&decl.base, declarator)
    }

    fn common_c_type_from_parts(
        &mut self,
        base_spec: &ast::CommonCTypeSpec,
        declarator: &ast::CommonCDeclarator,
    ) -> Result<TypeId, CompileError> {
        let base = self.common_c_base_type_id_mut(base_spec)?;
        let ty = self.fold_common_c_declarator_type(declarator, base)?;
        if self.type_contains_function_pointer(ty)?
            && !self
                .common_c_features
                .contains(CommonCFeature::FunctionPointers)
        {
            return Err(CompileError::new(
                "function pointer declarator requires CommonC feature 'function-pointers'",
            ));
        }
        Ok(ty)
    }

    fn common_c_base_type_id(&self, base: &ast::CommonCTypeSpec) -> Result<TypeId, CompileError> {
        match base {
            ast::CommonCTypeSpec::Builtin(ast::Type::Void) => Ok(self.type_context.void()),
            ast::CommonCTypeSpec::Builtin(ast::Type::Int) => Ok(self.type_context.i32()),
            ast::CommonCTypeSpec::Builtin(ast::Type::Float) => Ok(self.type_context.f32()),
            ast::CommonCTypeSpec::Double => Ok(self.type_context.f64()),
            ast::CommonCTypeSpec::Integer(kind) => Ok(self.type_context.c_integer(*kind)),
            ast::CommonCTypeSpec::TypedefName(name) => self
                .lookup_typedef(name)
                .ok_or_else(|| CompileError::new(format!("unknown typedef name '{name}'"))),
            ast::CommonCTypeSpec::Record(_) | ast::CommonCTypeSpec::Enum(_) => Err(
                CompileError::new("internal error: mutable type spec lowering required"),
            ),
        }
    }

    fn common_c_base_type_id_mut(
        &mut self,
        base: &ast::CommonCTypeSpec,
    ) -> Result<TypeId, CompileError> {
        match base {
            ast::CommonCTypeSpec::Record(record) => self.common_c_record_type_id(record),
            ast::CommonCTypeSpec::Enum(enumeration) => self.common_c_enum_type_id(enumeration),
            _ => self.common_c_base_type_id(base),
        }
    }

    fn common_c_record_type_id(
        &mut self,
        spec: &ast::CommonCRecordSpec,
    ) -> Result<TypeId, CompileError> {
        let kind = match spec.kind {
            ast::CommonCRecordKind::Struct => RecordKind::Struct,
            ast::CommonCRecordKind::Union => RecordKind::Union,
        };
        let tag_key = spec.tag.as_ref().map(|tag| (spec.kind, tag.clone()));
        if spec.fields.is_none() {
            if let Some((tag_kind, tag)) = &tag_key {
                if let Some(existing) = self.lookup_record_tag(*tag_kind, tag) {
                    return Ok(existing);
                }
                let ty = self
                    .type_context
                    .record(kind, Some(tag.clone()), None)
                    .map_err(type_context_error)?;
                self.declare_record_tag(*tag_kind, tag.clone(), ty, spec.span)?;
                return Ok(ty);
            }
            return Err(CompileError::at(
                spec.span,
                "anonymous record declaration requires a definition",
            ));
        }

        if let Some((tag_kind, tag)) = &tag_key {
            let key = (*tag_kind, tag.clone());
            if let Some(existing) = self
                .tag_scopes
                .last()
                .and_then(|scope| scope.get(&key).copied())
            {
                if self.record_is_complete(existing)? {
                    return Err(CompileError::at(
                        spec.span,
                        format!("redefinition of record tag '{tag}'"),
                    ));
                }
            }
        }

        let mut fields = Vec::new();
        let mut names = BTreeSet::new();
        let ast_fields = spec
            .fields
            .as_ref()
            .into_iter()
            .flatten()
            .collect::<Vec<_>>();
        for (index, field) in ast_fields.iter().enumerate() {
            let name = field.declarator.required_name();
            let (field_name, span, anonymous) = match name {
                Some((name, span)) => (name.to_string(), span, false),
                None => {
                    let span = spec.span;
                    (format!("$anon{index}"), span, true)
                }
            };
            if !anonymous {
                self.reject_reserved_type_alias_name(&field_name, Some(span))?;
            }
            if !anonymous && !names.insert(field_name.clone()) {
                return Err(CompileError::at(
                    span,
                    format!("duplicate record member '{field_name}'"),
                ));
            }
            let base = self.common_c_base_type_id_mut(&field.base)?;
            let ty = self.fold_common_c_declarator_type(&field.declarator, base)?;
            if self.type_contains_sizeless_value(ty)? {
                return Err(CompileError::at(
                    span,
                    format!(
                        "record member '{field_name}' cannot contain a scalable vector or predicate value"
                    ),
                ));
            }
            let bit_width = field
                .bit_width
                .as_ref()
                .map(|expr| self.common_c_bit_width(expr, ty))
                .transpose()?;
            if anonymous {
                if bit_width.is_some() {
                    return Err(CompileError::at(
                        span,
                        "anonymous bit-field is not supported",
                    ));
                }
                if !matches!(
                    self.type_context.def(ty).map_err(type_context_error)?,
                    TypeDef::Record(_)
                ) {
                    return Err(CompileError::at(
                        span,
                        "anonymous record member must have struct or union type",
                    ));
                }
            }
            if matches!(
                self.type_context.def(ty).map_err(type_context_error)?,
                TypeDef::Void | TypeDef::Function { .. }
            ) {
                return Err(CompileError::at(
                    span,
                    format!(
                        "record member '{field_name}' has invalid type '{}'",
                        self.type_context.display(ty)
                    ),
                ));
            }
            if matches!(
                self.type_context.def(ty).map_err(type_context_error)?,
                TypeDef::Array {
                    len: crate::hir::type_context::ArrayLen::Incomplete,
                    ..
                }
            ) {
                if kind != RecordKind::Struct {
                    return Err(CompileError::at(
                        span,
                        "flexible array member requires struct type",
                    ));
                }
                if index + 1 != ast_fields.len() || index == 0 {
                    return Err(CompileError::at(
                        span,
                        "flexible array member must be the last member of a non-empty struct",
                    ));
                }
                if bit_width.is_some() {
                    return Err(CompileError::at(
                        span,
                        "flexible array member cannot be a bit-field",
                    ));
                }
            }
            fields.push(RecordField {
                name: field_name,
                ty,
                bit_width,
                anonymous,
            });
        }
        let ty = self
            .type_context
            .record(kind, spec.tag.clone(), Some(fields))
            .map_err(type_context_error)?;
        if let Some((tag_kind, tag)) = tag_key {
            self.declare_record_tag(tag_kind, tag, ty, spec.span)?;
        }
        Ok(ty)
    }

    fn common_c_enum_type_id(
        &mut self,
        spec: &ast::CommonCEnumSpec,
    ) -> Result<TypeId, CompileError> {
        if spec.variants.is_none() {
            if let Some(tag) = &spec.tag {
                if let Some(existing) = self.lookup_enum_tag(tag) {
                    return Ok(existing);
                }
                let ty = self
                    .type_context
                    .enum_type(Some(tag.clone()))
                    .map_err(type_context_error)?;
                self.declare_enum_tag(tag.clone(), ty, spec.span)?;
                return Ok(ty);
            }
            return Err(CompileError::at(
                spec.span,
                "anonymous enum declaration requires a definition",
            ));
        }
        if let Some(tag) = &spec.tag {
            if self
                .enum_tag_scopes
                .last()
                .is_some_and(|scope| scope.contains_key(tag))
            {
                return Err(CompileError::at(
                    spec.span,
                    format!("redefinition of enum tag '{tag}'"),
                ));
            }
        }
        let variants = spec
            .variants
            .as_ref()
            .map(Vec::as_slice)
            .unwrap_or_default();
        let mut next = 0i32;
        for (index, variant) in variants.iter().enumerate() {
            self.reject_reserved_type_alias_name(&variant.name, Some(variant.span))?;
            let value = if let Some(expr) = &variant.value {
                self.eval_enum_const_i32(expr, variant.span)?
            } else {
                next
            };
            if index + 1 < variants.len() {
                next = value.checked_add(1).ok_or_else(|| {
                    CompileError::at(
                        variant.span,
                        "enum value exceeds the current signed int ABI range",
                    )
                })?;
            }
            self.declare_symbol(SymbolSpec {
                name: variant.name.clone(),
                kind: SymbolKind::ConstScalar,
                ty: HirType::I32,
                array: None,
                is_const: true,
                const_value: Some(ConstValue::I32(value)),
                signature: None,
                common_c_signature: None,
            })?;
        }
        let ty = self
            .type_context
            .enum_type(spec.tag.clone())
            .map_err(type_context_error)?;
        if let Some(tag) = &spec.tag {
            self.declare_enum_tag(tag.clone(), ty, spec.span)?;
        }
        Ok(ty)
    }

    fn common_c_bit_width(&self, expr: &ast::Expr, ty: TypeId) -> Result<u8, CompileError> {
        if !matches!(
            self.type_context.def(ty).map_err(type_context_error)?,
            TypeDef::I32 | TypeDef::Enum(_)
        ) {
            return Err(CompileError::new(
                "bit-field member must have integer type in the current CommonC ABI",
            ));
        }
        let width = self.eval_const_value(expr)?.to_i32();
        if !(1..=32).contains(&width) {
            return Err(CompileError::new(
                "bit-field width must be in the current ABI range 1..32",
            ));
        }
        u8::try_from(width).map_err(|_| CompileError::new("bit-field width overflows u8"))
    }

    fn lookup_record_tag(&self, kind: ast::CommonCRecordKind, tag: &str) -> Option<TypeId> {
        let key = (kind, tag.to_string());
        self.tag_scopes
            .iter()
            .rev()
            .find_map(|scope| scope.get(&key).copied())
    }

    fn declare_record_tag(
        &mut self,
        kind: ast::CommonCRecordKind,
        tag: String,
        ty: TypeId,
        span: Span,
    ) -> Result<(), CompileError> {
        self.reject_reserved_type_alias_name(&tag, Some(span))?;
        let key = (kind, tag.clone());
        let existing = self
            .tag_scopes
            .last()
            .and_then(|scope| scope.get(&key).copied());
        if let Some(existing) = existing {
            if self.record_is_complete(existing)? && self.record_is_complete(ty)? {
                return Err(CompileError::at(
                    span,
                    format!("redefinition of record tag '{tag}'"),
                ));
            }
            if !self.record_is_complete(existing)? && self.record_is_complete(ty)? {
                self.type_context
                    .complete_record(existing, ty)
                    .map_err(type_context_error)?;
            }
        }
        let Some(scope) = self.tag_scopes.last_mut() else {
            return Err(CompileError::new(
                "internal error: missing record tag scope",
            ));
        };
        scope.insert(key, ty);
        Ok(())
    }

    fn record_is_complete(&self, ty: TypeId) -> Result<bool, CompileError> {
        match self.type_context.def(ty).map_err(type_context_error)? {
            TypeDef::Record(record) => Ok(record.fields.is_some()),
            _ => Ok(false),
        }
    }

    fn lookup_enum_tag(&self, tag: &str) -> Option<TypeId> {
        self.enum_tag_scopes
            .iter()
            .rev()
            .find_map(|scope| scope.get(tag).copied())
    }

    fn declare_enum_tag(
        &mut self,
        tag: String,
        ty: TypeId,
        span: Span,
    ) -> Result<(), CompileError> {
        self.reject_reserved_type_alias_name(&tag, Some(span))?;
        let Some(scope) = self.enum_tag_scopes.last_mut() else {
            return Err(CompileError::new("internal error: missing enum tag scope"));
        };
        if scope.contains_key(&tag) {
            return Err(CompileError::at(
                span,
                format!("redefinition of enum tag '{tag}'"),
            ));
        }
        scope.insert(tag, ty);
        Ok(())
    }

    fn fold_common_c_declarator_type(
        &mut self,
        declarator: &ast::CommonCDeclarator,
        base: TypeId,
    ) -> Result<TypeId, CompileError> {
        match declarator {
            ast::CommonCDeclarator::Abstract { .. } => Ok(base),
            ast::CommonCDeclarator::Identifier { .. } => Ok(base),
            ast::CommonCDeclarator::Pointer { declarator, .. } => {
                let pointee = self
                    .type_context
                    .pointer_to(base)
                    .map_err(type_context_error)?;
                self.fold_common_c_declarator_type(declarator, pointee)
            }
            ast::CommonCDeclarator::Array {
                declarator, len, ..
            } => {
                match self.type_context.def(base).map_err(type_context_error)? {
                    TypeDef::Void => {
                        return Err(CompileError::new(
                            "array cannot have element type void in CommonC",
                        ));
                    }
                    TypeDef::Function { .. } => {
                        return Err(CompileError::new(
                            "array cannot have function element type in CommonC",
                        ));
                    }
                    _ => {}
                }
                let element = if let Some(len) = len {
                    let len = self.eval_const_dim(len)?;
                    self.type_context
                        .array_of(base, len as u64)
                        .map_err(type_context_error)?
                } else {
                    self.type_context
                        .incomplete_array_of(base)
                        .map_err(type_context_error)?
                };
                self.fold_common_c_declarator_type(declarator, element)
            }
            ast::CommonCDeclarator::Function {
                declarator,
                params,
                variadic,
                ..
            } => {
                match self.type_context.def(base).map_err(type_context_error)? {
                    TypeDef::Array { .. } => {
                        return Err(CompileError::new(
                            "function cannot return array type in CommonC",
                        ));
                    }
                    TypeDef::Function { .. } => {
                        return Err(CompileError::new(
                            "function cannot return function type in CommonC",
                        ));
                    }
                    _ => {}
                }
                let function = match params {
                    ast::CommonCFunctionParams::Unspecified => self
                        .type_context
                        .function_unspecified(base)
                        .map_err(type_context_error)?,
                    ast::CommonCFunctionParams::Prototype(params) => {
                        let mut param_types = Vec::new();
                        for (index, param) in params.iter().enumerate() {
                            let base = self.common_c_base_type_id_mut(&param.base)?;
                            let is_abstract =
                                matches!(param.declarator, ast::CommonCDeclarator::Abstract { .. });
                            let ty = self.fold_common_c_declarator_type(&param.declarator, base)?;
                            let ty = self.adjust_common_c_parameter_type(ty)?;
                            if matches!(
                                self.type_context.def(ty).map_err(type_context_error)?,
                                TypeDef::Void
                            ) {
                                if is_abstract && params.len() == 1 && index == 0 && !*variadic {
                                    continue;
                                }
                                if !is_abstract {
                                    return Err(CompileError::new(
                                        "void parameter must not declare an object",
                                    ));
                                }
                                return Err(CompileError::new(
                                    "void parameter list must contain only void",
                                ));
                            }
                            param_types.push(ty);
                        }
                        self.type_context
                            .intern(TypeDef::Function {
                                ret: base,
                                params: FunctionParams::Prototype {
                                    params: param_types,
                                    variadic: *variadic,
                                },
                            })
                            .map_err(type_context_error)?
                    }
                };
                self.fold_common_c_declarator_type(declarator, function)
            }
        }
    }

    fn legacy_object_from_type(
        &self,
        ty: TypeId,
    ) -> Result<(HirType, Option<ArrayType>), CompileError> {
        match self.type_context.def(ty).map_err(type_context_error)? {
            TypeDef::I32 => Ok((HirType::I32, None)),
            TypeDef::F32 => Ok((HirType::F32, None)),
            TypeDef::F64 => Ok((HirType::F64, None)),
            TypeDef::CInteger(kind) => Ok((HirType::CInteger(*kind), None)),
            TypeDef::Enum(_) => Ok((HirType::I32, None)),
            TypeDef::Vector(vector) => Ok((HirType::Vector(*vector), None)),
            TypeDef::Mask(mask) => Ok((HirType::Mask(*mask), None)),
            TypeDef::Record(_) => {
                let layout = self
                    .data_model
                    .data_layout()
                    .object_layout(&self.type_context, ty)
                    .map_err(|error| CompileError::new(error.to_string()))?;
                let words = layout.size.div_ceil(4);
                let len = usize::try_from(words)
                    .map_err(|_| CompileError::new("record object size overflows usize"))?;
                Ok((
                    HirType::I32,
                    Some(ArrayType::new(ScalarType::I32, vec![len.max(1)])),
                ))
            }
            TypeDef::Pointer(pointee) if self.type_is_record_or_void_pointer(*pointee)? => Ok((
                HirType::Pointer {
                    pointee: ScalarType::I32,
                },
                None,
            )),
            TypeDef::Array { .. } => {
                let (scalar, dims) = self.array_scalar_dims(ty)?;
                Ok((scalar.as_hir_type(), Some(ArrayType::new(scalar, dims))))
            }
            TypeDef::Void => Err(CompileError::new("object cannot have type void in CommonC")),
            TypeDef::Pointer(_) | TypeDef::Function { .. } => Err(CompileError::new(format!(
                "CommonC type '{}' cannot be lowered to the legacy scalar/array HIR",
                self.type_context.display(ty)
            ))),
        }
    }

    fn adjust_common_c_parameter_type(&mut self, ty: TypeId) -> Result<TypeId, CompileError> {
        match self.type_context.def(ty).map_err(type_context_error)? {
            TypeDef::Array { element, .. } => self
                .type_context
                .pointer_to(*element)
                .map_err(type_context_error),
            TypeDef::Function { .. } => {
                self.type_context.pointer_to(ty).map_err(type_context_error)
            }
            _ => Ok(ty),
        }
    }

    fn type_is_record_or_void_pointer(&self, ty: TypeId) -> Result<bool, CompileError> {
        Ok(matches!(
            self.type_context.def(ty).map_err(type_context_error)?,
            TypeDef::Record(_) | TypeDef::Void
        ))
    }

    fn type_contains_function_pointer(&self, ty: TypeId) -> Result<bool, CompileError> {
        match self.type_context.def(ty).map_err(type_context_error)? {
            TypeDef::Pointer(pointee) => {
                if matches!(
                    self.type_context
                        .def(*pointee)
                        .map_err(type_context_error)?,
                    TypeDef::Function { .. }
                ) {
                    return Ok(true);
                }
                self.type_contains_function_pointer(*pointee)
            }
            TypeDef::Array { element, .. } => self.type_contains_function_pointer(*element),
            TypeDef::Function { ret, params } => {
                if self.type_contains_function_pointer(*ret)? {
                    return Ok(true);
                }
                match params {
                    FunctionParams::Unspecified => Ok(false),
                    FunctionParams::Prototype { params, .. } => {
                        for param in params {
                            if self.type_contains_function_pointer(*param)? {
                                return Ok(true);
                            }
                        }
                        Ok(false)
                    }
                }
            }
            TypeDef::Record(record) => {
                if let Some(fields) = &record.fields {
                    for field in fields {
                        if self.type_contains_function_pointer(field.ty)? {
                            return Ok(true);
                        }
                    }
                }
                Ok(false)
            }
            TypeDef::Void
            | TypeDef::I32
            | TypeDef::F32
            | TypeDef::F64
            | TypeDef::CInteger(_)
            | TypeDef::Enum(_)
            | TypeDef::Vector(_)
            | TypeDef::Mask(_) => Ok(false),
        }
    }

    fn type_contains_sizeless_value(&self, ty: TypeId) -> Result<bool, CompileError> {
        match self.type_context.def(ty).map_err(type_context_error)? {
            TypeDef::Vector(vector) => Ok(vector.shape().is_scalable()),
            TypeDef::Mask(_) => Ok(true),
            TypeDef::Array { element, .. } => self.type_contains_sizeless_value(*element),
            TypeDef::Record(record) => {
                let Some(fields) = &record.fields else {
                    return Ok(false);
                };
                for field in fields {
                    if self.type_contains_sizeless_value(field.ty)? {
                        return Ok(true);
                    }
                }
                Ok(false)
            }
            TypeDef::Void
            | TypeDef::I32
            | TypeDef::F32
            | TypeDef::F64
            | TypeDef::CInteger(_)
            | TypeDef::Pointer(_)
            | TypeDef::Function { .. }
            | TypeDef::Enum(_) => Ok(false),
        }
    }

    fn array_scalar_dims(&self, ty: TypeId) -> Result<(ScalarType, Vec<usize>), CompileError> {
        let mut dims = Vec::new();
        let mut current = ty;
        loop {
            match self.type_context.def(current).map_err(type_context_error)? {
                TypeDef::Array { element, len } => {
                    let crate::hir::type_context::ArrayLen::Constant(len) = len else {
                        return Err(CompileError::new(format!(
                            "CommonC incomplete array type '{}' cannot be lowered to HIR object",
                            self.type_context.display(ty)
                        )));
                    };
                    let len = usize::try_from(*len)
                        .map_err(|_| CompileError::new("array dimension overflows usize"))?;
                    dims.push(len);
                    current = *element;
                }
                TypeDef::I32 => return Ok((ScalarType::I32, dims)),
                TypeDef::F32 => return Ok((ScalarType::F32, dims)),
                TypeDef::F64 => return Ok((ScalarType::F64, dims)),
                TypeDef::CInteger(kind) => return Ok((ScalarType::CInteger(*kind), dims)),
                TypeDef::Enum(_) => return Ok((ScalarType::I32, dims)),
                _ => {
                    return Err(CompileError::new(format!(
                        "CommonC type '{}' cannot be lowered to the legacy scalar/array HIR",
                        self.type_context.display(ty)
                    )));
                }
            }
        }
    }

    fn scalar_from_object(
        &self,
        ty: HirType,
        array: Option<&ArrayType>,
    ) -> Result<ScalarType, CompileError> {
        if let Some(array) = array {
            return Ok(array.element);
        }
        ty.scalar()
            .ok_or_else(|| CompileError::new("CommonC object is not a scalar or scalar array"))
    }

    fn reject_reserved_type_alias_name(
        &self,
        name: &str,
        span: Option<Span>,
    ) -> Result<(), CompileError> {
        if !self.reserved_type_aliases.contains(name) {
            return Ok(());
        }
        let message = format!("reserved type alias '{name}'");
        match span {
            Some(span) => Err(CompileError::at(span, message)),
            None => Err(CompileError::new(message)),
        }
    }

    fn declare_typedef(
        &mut self,
        name: String,
        ty: TypeId,
        span: Span,
    ) -> Result<(), CompileError> {
        self.reject_reserved_type_alias_name(&name, Some(span))?;
        let Some(scope) = self.typedef_scopes.last_mut() else {
            return Err(CompileError::new("internal error: missing typedef scope"));
        };
        if self.scopes.contains_current(&name) {
            return Err(CompileError::at(
                span,
                format!("duplicate definition of '{name}'"),
            ));
        }
        if let Some(existing) = scope.get(&name).copied() {
            if existing == ty {
                return Ok(());
            }
            return Err(CompileError::at(
                span,
                format!(
                    "incompatible typedef redefinition of '{name}': '{}' vs '{}'",
                    self.type_context.display(existing),
                    self.type_context.display(ty)
                ),
            ));
        }
        scope.insert(name, ty);
        Ok(())
    }

    fn lookup_typedef(&self, name: &str) -> Option<TypeId> {
        self.typedef_scopes
            .iter()
            .rev()
            .find_map(|scope| scope.get(name).copied())
    }

    fn build_stmt(&mut self, stmt: &ast::Stmt) -> Result<HirStmt, CompileError> {
        match stmt {
            ast::Stmt::Block(block) => Ok(HirStmt::Block(self.build_block(block)?)),
            ast::Stmt::Empty => Ok(HirStmt::Empty),
            ast::Stmt::Expr(expr) => Ok(HirStmt::Expr(self.build_expr(expr)?)),
            ast::Stmt::Assign { target, value } => {
                let (target, target_ty) = self.build_assignment_target(target)?;
                let value = self.build_assignment_value(value, target_ty)?;
                Ok(HirStmt::Assign { target, value })
            }
            ast::Stmt::If {
                cond,
                then_branch,
                else_branch,
            } => Ok(HirStmt::If {
                cond: self.build_condition(cond)?,
                then_branch: Box::new(self.build_stmt(then_branch)?),
                else_branch: else_branch
                    .as_deref()
                    .map(|stmt| self.build_stmt(stmt).map(Box::new))
                    .transpose()?,
            }),
            ast::Stmt::While { cond, body } => {
                self.loop_depth += 1;
                self.break_depth += 1;
                let body = self.build_stmt(body)?;
                self.loop_depth -= 1;
                self.break_depth -= 1;
                Ok(HirStmt::While {
                    cond: self.build_condition(cond)?,
                    body: Box::new(body),
                })
            }
            ast::Stmt::For {
                init,
                cond,
                step,
                body,
            } => self.build_for_stmt(init.as_ref(), cond.as_ref(), step.as_ref(), body),
            ast::Stmt::DoWhile { body, cond } => {
                self.loop_depth += 1;
                self.break_depth += 1;
                let body = self.build_stmt(body)?;
                self.loop_depth -= 1;
                self.break_depth -= 1;
                Ok(HirStmt::DoWhile {
                    body: Box::new(body),
                    cond: self.build_condition(cond)?,
                })
            }
            ast::Stmt::Switch {
                discr,
                prologue,
                arms,
            } => self.build_switch_stmt(discr, prologue, arms),
            ast::Stmt::Break => {
                if self.break_depth == 0 {
                    return Err(CompileError::new("break used outside loop or switch"));
                }
                Ok(HirStmt::Break)
            }
            ast::Stmt::Continue => {
                if self.loop_depth == 0 {
                    return Err(CompileError::new("continue used outside loop"));
                }
                Ok(HirStmt::Continue)
            }
            ast::Stmt::Return(expr) => self.build_return(expr.as_ref()),
        }
    }

    fn build_for_stmt(
        &mut self,
        init: Option<&ast::ForInit>,
        cond: Option<&ast::Expr>,
        step: Option<&ast::Expr>,
        body: &ast::Stmt,
    ) -> Result<HirStmt, CompileError> {
        self.scopes.push();
        self.typedef_scopes.push(BTreeMap::new());
        self.tag_scopes.push(BTreeMap::new());
        self.enum_tag_scopes.push(BTreeMap::new());
        let init = match init {
            Some(ast::ForInit::Decl(decl)) => Some(HirForInit::Decls(self.build_local_decl(decl)?)),
            Some(ast::ForInit::CommonCDecl(decl)) => {
                Some(HirForInit::Decls(self.build_local_common_c_decl(decl)?))
            }
            Some(ast::ForInit::Expr(expr)) => Some(HirForInit::Expr(self.build_expr(expr)?)),
            None => None,
        };
        let cond = cond.map(|expr| self.build_condition(expr)).transpose()?;
        let step = step.map(|expr| self.build_expr(expr)).transpose()?;
        self.loop_depth += 1;
        self.break_depth += 1;
        let body = self.build_stmt(body)?;
        self.loop_depth -= 1;
        self.break_depth -= 1;
        self.enum_tag_scopes.pop();
        self.tag_scopes.pop();
        self.typedef_scopes.pop();
        self.scopes.pop();
        Ok(HirStmt::For {
            init,
            cond,
            step,
            body: Box::new(body),
        })
    }

    fn build_switch_stmt(
        &mut self,
        discr: &ast::Expr,
        prologue: &[ast::BlockItem],
        arms: &[ast::SwitchArm],
    ) -> Result<HirStmt, CompileError> {
        let discr = self.build_expr(discr)?;
        if discr.ty != ValueType::Scalar(ScalarType::I32) {
            return Err(CompileError::new(
                "switch discriminant must have integer type",
            ));
        }

        self.scopes.push();
        self.typedef_scopes.push(BTreeMap::new());
        self.tag_scopes.push(BTreeMap::new());
        self.enum_tag_scopes.push(BTreeMap::new());
        self.break_depth += 1;
        let prologue = self.build_block_items(prologue)?;
        let mut seen_cases = BTreeSet::new();
        let mut seen_default = false;
        let mut hir_arms = Vec::with_capacity(arms.len());
        for arm in arms {
            let label = match &arm.label {
                ast::SwitchLabel::Case(expr) => {
                    let value = self.eval_const_value(expr).map_err(|error| {
                        CompileError::new(format!(
                            "case label must be an integer constant expression: {error}"
                        ))
                    })?;
                    let ConstValue::I32(value) = value else {
                        return Err(CompileError::new(
                            "case label must be an integer constant expression",
                        ));
                    };
                    if !seen_cases.insert(value) {
                        return Err(CompileError::new(format!("duplicate case value {value}")));
                    }
                    HirSwitchLabel::Case(value)
                }
                ast::SwitchLabel::Default => {
                    if seen_default {
                        return Err(CompileError::new("duplicate default label"));
                    }
                    seen_default = true;
                    HirSwitchLabel::Default
                }
            };
            hir_arms.push(HirSwitchArm {
                label,
                body: self.build_block_items(&arm.items)?,
            });
        }
        self.break_depth -= 1;
        self.enum_tag_scopes.pop();
        self.tag_scopes.pop();
        self.typedef_scopes.pop();
        self.scopes.pop();
        Ok(HirStmt::Switch {
            discr,
            prologue,
            arms: hir_arms,
        })
    }

    fn build_return(&mut self, expr: Option<&ast::Expr>) -> Result<HirStmt, CompileError> {
        match (self.return_ty, expr) {
            (HirType::Void, Some(_)) => Err(CompileError::new("void function cannot return value")),
            (HirType::I32, Some(expr)) => Ok(HirStmt::Return(Some(
                self.build_expr_as(expr, ScalarType::I32)?,
            ))),
            (HirType::F32, Some(expr)) => Ok(HirStmt::Return(Some(
                self.build_expr_as(expr, ScalarType::F32)?,
            ))),
            (HirType::F64, Some(expr)) => Ok(HirStmt::Return(Some(
                self.build_expr_as(expr, ScalarType::F64)?,
            ))),
            (HirType::CInteger(kind), Some(expr)) => Ok(HirStmt::Return(Some(
                self.build_expr_as(expr, ScalarType::CInteger(kind))?,
            ))),
            (HirType::Pointer { .. }, Some(_)) => Err(CompileError::new(
                "function cannot return pointer value in SysY",
            )),
            (HirType::Vector(_) | HirType::Mask(_), Some(_)) => Err(CompileError::new(
                "vector and predicate function returns are not supported",
            )),
            (_, None) => Ok(HirStmt::Return(None)),
        }
    }

    fn build_condition(&mut self, expr: &ast::Expr) -> Result<HirExpr, CompileError> {
        let expr = self.build_expr(expr)?;
        match expr.ty {
            ValueType::Scalar(_) => Ok(expr),
            ValueType::Void => Err(CompileError::new("void expression used as condition")),
            ValueType::Pointer { .. } => Err(CompileError::new(
                "array or pointer expression used as condition",
            )),
            ValueType::Vector(_) | ValueType::Mask(_) => Err(CompileError::new(
                "vector or predicate expression used as scalar condition",
            )),
        }
    }

    fn build_expr_as(
        &mut self,
        expr: &ast::Expr,
        target: ScalarType,
    ) -> Result<HirExpr, CompileError> {
        let expr = self.build_expr(expr)?;
        self.cast_expr(expr, target)
    }

    fn build_expr(&mut self, expr: &ast::Expr) -> Result<HirExpr, CompileError> {
        match expr {
            ast::Expr::Int(value) => {
                let (ty, value) = self.parse_integer_literal(value)?;
                Ok(HirExpr::new(
                    ValueType::Scalar(ty),
                    HirExprKind::Const(value),
                ))
            }
            ast::Expr::Float(value) => {
                let (ty, value) = self.parse_float_literal(value)?;
                Ok(HirExpr::new(
                    ValueType::Scalar(ty),
                    HirExprKind::Const(value),
                ))
            }
            ast::Expr::LValue(lvalue) => {
                if let Some(value) = self.const_scalar_value(lvalue)? {
                    return Ok(HirExpr::new(
                        ValueType::Scalar(value.ty()),
                        HirExprKind::Const(value),
                    ));
                }
                let place = self.build_place(lvalue)?;
                Ok(HirExpr::new(
                    place.result.value_type(),
                    HirExprKind::Place(place),
                ))
            }
            ast::Expr::Call { name, args, line } => self.build_call(name, args, *line),
            ast::Expr::Unary { op, expr } => self.build_unary(*op, expr),
            ast::Expr::Cast { target, expr } => {
                let target = self.explicit_cast_target(target)?;
                let expr = self.build_expr(expr)?;
                self.cast_expr(expr, target)
            }
            ast::Expr::Binary { op, left, right } => self.build_binary(*op, left, right),
            ast::Expr::Conditional {
                cond,
                then_expr,
                else_expr,
            } => self.build_conditional(cond, then_expr, else_expr),
            ast::Expr::Assign { target, op, value } => {
                self.build_assignment_expr(target, *op, value)
            }
            ast::Expr::Update { target, op, prefix } => {
                self.build_update_expr(target, *op, *prefix)
            }
        }
    }

    fn build_unary(&mut self, op: ast::UnaryOp, expr: &ast::Expr) -> Result<HirExpr, CompileError> {
        let expr = self.build_expr(expr)?;
        match op {
            ast::UnaryOp::Pos | ast::UnaryOp::Neg => {
                let Some(ty) = expr.ty.scalar() else {
                    return Err(CompileError::new("unary operator requires scalar operand"));
                };
                let target = self.integer_promotion(ty);
                let expr = self.cast_expr(expr, target)?;
                let op = if op == ast::UnaryOp::Pos {
                    HirUnaryOp::Pos
                } else {
                    HirUnaryOp::Neg
                };
                Ok(HirExpr::new(
                    ValueType::Scalar(target),
                    HirExprKind::Unary {
                        op,
                        expr: Box::new(expr),
                    },
                ))
            }
            ast::UnaryOp::Not => {
                if expr.ty.scalar().is_none() {
                    return Err(CompileError::new("logical not requires scalar operand"));
                }
                Ok(HirExpr::new(
                    ValueType::Scalar(ScalarType::I32),
                    HirExprKind::Unary {
                        op: HirUnaryOp::Not,
                        expr: Box::new(expr),
                    },
                ))
            }
            ast::UnaryOp::BitNot => {
                let Some(ty) = expr.ty.scalar() else {
                    return Err(CompileError::new("bitwise not requires an integer operand"));
                };
                if self.integer_kind(ty).is_none() {
                    return Err(CompileError::new("bitwise not requires an integer operand"));
                }
                let target = self.integer_promotion(ty);
                let expr = self.cast_expr(expr, target)?;
                Ok(HirExpr::new(
                    ValueType::Scalar(target),
                    HirExprKind::Unary {
                        op: HirUnaryOp::BitNot,
                        expr: Box::new(expr),
                    },
                ))
            }
        }
    }

    fn build_binary(
        &mut self,
        op: ast::BinaryOp,
        left: &ast::Expr,
        right: &ast::Expr,
    ) -> Result<HirExpr, CompileError> {
        if matches!(op, ast::BinaryOp::And | ast::BinaryOp::Or) {
            let lhs = self.build_condition(left)?;
            let rhs = self.build_condition(right)?;
            let op = if op == ast::BinaryOp::And {
                HirBinaryOp::And
            } else {
                HirBinaryOp::Or
            };
            return Ok(HirExpr::new(
                ValueType::Scalar(ScalarType::I32),
                HirExprKind::Binary {
                    op,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
            ));
        }

        let lhs = self.build_expr(left)?;
        let rhs = self.build_expr(right)?;
        let lhs_ty = lhs
            .ty
            .scalar()
            .ok_or_else(|| CompileError::new("binary operator requires scalar operands"))?;
        let rhs_ty = rhs
            .ty
            .scalar()
            .ok_or_else(|| CompileError::new("binary operator requires scalar operands"))?;
        let integer_only = matches!(
            op,
            ast::BinaryOp::BitAnd
                | ast::BinaryOp::BitOr
                | ast::BinaryOp::BitXor
                | ast::BinaryOp::Shl
                | ast::BinaryOp::Shr
        );
        if integer_only
            && (self.integer_kind(lhs_ty).is_none() || self.integer_kind(rhs_ty).is_none())
        {
            return Err(CompileError::new(
                "bitwise and shift operators require integer operands",
            ));
        }
        let operand_ty = if matches!(op, ast::BinaryOp::Shl | ast::BinaryOp::Shr) {
            self.integer_promotion(lhs_ty)
        } else {
            self.usual_arithmetic_type(lhs_ty, rhs_ty)?
        };
        let rhs_operand_ty = if matches!(op, ast::BinaryOp::Shl | ast::BinaryOp::Shr) {
            self.integer_promotion(rhs_ty)
        } else {
            operand_ty
        };
        if op == ast::BinaryOp::Rem && matches!(operand_ty, ScalarType::F32 | ScalarType::F64) {
            return Err(CompileError::new("float remainder is not supported"));
        }
        let lhs = self.cast_expr(lhs, operand_ty)?;
        let rhs = self.cast_expr(rhs, rhs_operand_ty)?;
        let result_ty = match op {
            ast::BinaryOp::Eq
            | ast::BinaryOp::Ne
            | ast::BinaryOp::Lt
            | ast::BinaryOp::Le
            | ast::BinaryOp::Gt
            | ast::BinaryOp::Ge => ScalarType::I32,
            ast::BinaryOp::Add
            | ast::BinaryOp::Sub
            | ast::BinaryOp::Mul
            | ast::BinaryOp::Div
            | ast::BinaryOp::Rem
            | ast::BinaryOp::BitAnd
            | ast::BinaryOp::BitOr
            | ast::BinaryOp::BitXor
            | ast::BinaryOp::Shl
            | ast::BinaryOp::Shr => operand_ty,
            ast::BinaryOp::And | ast::BinaryOp::Or => ScalarType::I32,
        };
        Ok(HirExpr::new(
            ValueType::Scalar(result_ty),
            HirExprKind::Binary {
                op: map_binary_op(op),
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            },
        ))
    }

    fn build_conditional(
        &mut self,
        cond: &ast::Expr,
        then_expr: &ast::Expr,
        else_expr: &ast::Expr,
    ) -> Result<HirExpr, CompileError> {
        let cond = self.build_condition(cond)?;
        let then_expr = self.build_expr(then_expr)?;
        let else_expr = self.build_expr(else_expr)?;
        match (then_expr.ty, else_expr.ty) {
            (ValueType::Scalar(lhs), ValueType::Scalar(rhs)) => {
                let result_ty = self.usual_arithmetic_type(lhs, rhs)?;
                let then_expr = self.cast_expr(then_expr, result_ty)?;
                let else_expr = self.cast_expr(else_expr, result_ty)?;
                Ok(HirExpr::new(
                    ValueType::Scalar(result_ty),
                    HirExprKind::Conditional {
                        cond: Box::new(cond),
                        then_expr: Box::new(then_expr),
                        else_expr: Box::new(else_expr),
                    },
                ))
            }
            (ValueType::Void, ValueType::Void) => Ok(HirExpr::new(
                ValueType::Void,
                HirExprKind::Conditional {
                    cond: Box::new(cond),
                    then_expr: Box::new(then_expr),
                    else_expr: Box::new(else_expr),
                },
            )),
            _ => Err(CompileError::new(
                "conditional branches must have compatible scalar or void types",
            )),
        }
    }

    fn build_assignment_expr(
        &mut self,
        target: &ast::LValue,
        op: ast::AssignOp,
        value: &ast::Expr,
    ) -> Result<HirExpr, CompileError> {
        let (target, target_ty) = self.build_assignment_target(target)?;
        if op == ast::AssignOp::Assign {
            let value = self.build_assignment_value(value, target_ty)?;
            return Ok(HirExpr::new(
                target_ty.value_type(),
                HirExprKind::Assign {
                    target,
                    value: Box::new(value),
                },
            ));
        }

        let AssignmentTargetType::Scalar(target_ty) = target_ty else {
            return Err(CompileError::new(
                "compound assignment requires scalar operands",
            ));
        };

        let rhs = self.build_expr(value)?;
        let rhs_ty = rhs
            .ty
            .scalar()
            .ok_or_else(|| CompileError::new("compound assignment requires scalar operands"))?;
        let integer_only = matches!(
            op,
            ast::AssignOp::Rem
                | ast::AssignOp::BitAnd
                | ast::AssignOp::BitOr
                | ast::AssignOp::BitXor
                | ast::AssignOp::Shl
                | ast::AssignOp::Shr
        );
        if integer_only
            && (self.integer_kind(target_ty).is_none() || self.integer_kind(rhs_ty).is_none())
        {
            return Err(CompileError::new(
                "remainder, bitwise, and shift assignments require integer operands",
            ));
        }
        let operation_ty = if matches!(op, ast::AssignOp::Shl | ast::AssignOp::Shr) {
            self.integer_promotion(target_ty)
        } else {
            self.usual_arithmetic_type(target_ty, rhs_ty)?
        };
        let rhs_ty = if matches!(op, ast::AssignOp::Shl | ast::AssignOp::Shr) {
            self.integer_promotion(rhs_ty)
        } else {
            operation_ty
        };
        let rhs = self.cast_expr(rhs, rhs_ty)?;
        Ok(HirExpr::new(
            ValueType::Scalar(target_ty),
            HirExprKind::CompoundAssign {
                target,
                op: map_assign_op(op)?,
                rhs: Box::new(rhs),
                operation_ty,
            },
        ))
    }

    fn build_update_expr(
        &mut self,
        target: &ast::LValue,
        op: ast::UpdateOp,
        prefix: bool,
    ) -> Result<HirExpr, CompileError> {
        let (target, target_ty) = self.build_assignment_target(target)?;
        let AssignmentTargetType::Scalar(target_ty) = target_ty else {
            return Err(CompileError::new("update operator requires scalar operand"));
        };
        let op = match op {
            ast::UpdateOp::Increment => HirUpdateOp::Increment,
            ast::UpdateOp::Decrement => HirUpdateOp::Decrement,
        };
        Ok(HirExpr::new(
            ValueType::Scalar(target_ty),
            HirExprKind::Update { target, op, prefix },
        ))
    }

    fn build_call(
        &mut self,
        name: &str,
        args: &[ast::Expr],
        line: usize,
    ) -> Result<HirExpr, CompileError> {
        if name.starts_with("__riscv_") {
            return self.build_rvv_intrinsic(name, args);
        }
        self.reject_reserved_type_alias_name(name, None)?;
        let callee = self
            .scopes
            .resolve(name)
            .ok_or_else(|| CompileError::new(format!("undefined function '{name}'")))?;
        let sig = self
            .symbol(callee)?
            .signature
            .clone()
            .ok_or_else(|| CompileError::new(format!("'{name}' is not callable")))?;
        let actual_args;
        let args = if matches!(name, "starttime" | "stoptime") {
            if !args.is_empty() {
                return Err(CompileError::new(format!(
                    "{name} takes no source arguments"
                )));
            }
            let line = i32::try_from(line)
                .map_err(|_| CompileError::new("source line number exceeds i32"))?;
            actual_args = vec![ast::Expr::Int(line.to_string())];
            actual_args.as_slice()
        } else {
            args
        };
        if args.len() != sig.params.len() {
            return Err(CompileError::new(format!(
                "function '{name}' expects {} arguments, got {}",
                sig.params.len(),
                args.len()
            )));
        }

        let mut hir_args = Vec::new();
        for (arg, param) in args.iter().zip(sig.params.iter()) {
            if param.is_pointer() {
                hir_args.push(self.build_pointer_arg(arg, param)?);
            } else {
                let target = param
                    .ty
                    .scalar()
                    .ok_or_else(|| CompileError::new("invalid non-scalar function parameter"))?;
                hir_args.push(self.build_expr_as(arg, target)?);
            }
        }
        Ok(HirExpr::new(
            sig.ret.value_type(),
            HirExprKind::Call {
                callee,
                args: hir_args,
            },
        ))
    }

    fn build_rvv_intrinsic(
        &mut self,
        name: &str,
        args: &[ast::Expr],
    ) -> Result<HirExpr, CompileError> {
        if !self
            .type_features
            .contains(TypeFeature::RvvVectorIntrinsics)
        {
            return Err(CompileError::new(format!(
                "RVV intrinsic '{name}' requires type feature 'rvv-vector-intrinsics'"
            )));
        }

        let Some(intrinsic) = VectorIntrinsic::from_source_name(name) else {
            return Err(CompileError::new(format!(
                "RVV intrinsic '{name}' is not supported by the enabled integer m1 subset"
            )));
        };
        let vector = intrinsic.vector_type();
        let mask = intrinsic.mask_type();
        let (result_ty, expected_args) = match intrinsic {
            VectorIntrinsic::SetVl { .. } => (
                ValueType::Scalar(ScalarType::CInteger(CIntegerKind::Long(IntSign::Unsigned))),
                1,
            ),
            VectorIntrinsic::Load { .. } | VectorIntrinsic::Splat { .. } => {
                (ValueType::Vector(vector), 2)
            }
            VectorIntrinsic::Binary { .. } => (ValueType::Vector(vector), 3),
            VectorIntrinsic::Store { .. } => (ValueType::Void, 3),
            VectorIntrinsic::MaskedStore { .. } => (ValueType::Void, 4),
            VectorIntrinsic::Compare { .. } => (ValueType::Mask(mask), 3),
        };
        if args.len() != expected_args {
            return Err(CompileError::new(format!(
                "RVV intrinsic '{name}' expects {expected_args} arguments, got {}",
                args.len()
            )));
        }

        let hir_args = match intrinsic {
            VectorIntrinsic::SetVl { .. } => vec![self.build_rvv_vl_arg(&args[0])?],
            VectorIntrinsic::Load { .. } => vec![
                self.build_rvv_address_arg(&args[0], vector.element())?,
                self.build_rvv_vl_arg(&args[1])?,
            ],
            VectorIntrinsic::Store { .. } => vec![
                self.build_rvv_address_arg(&args[0], vector.element())?,
                self.build_rvv_vector_arg(&args[1], vector)?,
                self.build_rvv_vl_arg(&args[2])?,
            ],
            VectorIntrinsic::MaskedStore { .. } => vec![
                self.build_rvv_mask_arg(&args[0], mask)?,
                self.build_rvv_address_arg(&args[1], vector.element())?,
                self.build_rvv_vector_arg(&args[2], vector)?,
                self.build_rvv_vl_arg(&args[3])?,
            ],
            VectorIntrinsic::Splat { .. } => vec![
                self.build_expr_as(&args[0], rvv_element_scalar(vector.element()))?,
                self.build_rvv_vl_arg(&args[1])?,
            ],
            VectorIntrinsic::Binary { .. } => vec![
                self.build_rvv_vector_arg(&args[0], vector)?,
                self.build_rvv_vector_arg(&args[1], vector)?,
                self.build_rvv_vl_arg(&args[2])?,
            ],
            VectorIntrinsic::Compare { .. } => vec![
                self.build_rvv_vector_arg(&args[0], vector)?,
                self.build_rvv_vector_arg(&args[1], vector)?,
                self.build_rvv_vl_arg(&args[2])?,
            ],
        };
        Ok(HirExpr::new(
            result_ty,
            HirExprKind::VectorIntrinsic {
                intrinsic,
                args: hir_args,
            },
        ))
    }

    fn build_rvv_vl_arg(&mut self, arg: &ast::Expr) -> Result<HirExpr, CompileError> {
        let arg = self.build_expr(arg)?;
        let Some(scalar) = arg.ty.scalar() else {
            return Err(CompileError::new(
                "RVV active vector length must be an integer scalar",
            ));
        };
        if self.integer_kind(scalar).is_none() {
            return Err(CompileError::new(
                "RVV active vector length must be an integer scalar",
            ));
        }
        Ok(arg)
    }

    fn build_rvv_vector_arg(
        &mut self,
        arg: &ast::Expr,
        expected: VectorType,
    ) -> Result<HirExpr, CompileError> {
        let arg = self.build_expr(arg)?;
        if arg.ty != ValueType::Vector(expected) {
            return Err(CompileError::new(format!(
                "RVV vector argument must have type {}",
                expected.name()
            )));
        }
        Ok(arg)
    }

    fn build_rvv_mask_arg(
        &mut self,
        arg: &ast::Expr,
        expected: MaskType,
    ) -> Result<HirExpr, CompileError> {
        let arg = self.build_expr(arg)?;
        if arg.ty != ValueType::Mask(expected) {
            return Err(CompileError::new(format!(
                "RVV mask argument must have type {}",
                expected.name()
            )));
        }
        Ok(arg)
    }

    fn build_rvv_address_arg(
        &mut self,
        arg: &ast::Expr,
        element: VectorElementType,
    ) -> Result<HirExpr, CompileError> {
        let ast::Expr::LValue(lvalue) = arg else {
            return Err(CompileError::new(
                "RVV load/store address must be a matching pointer, array, or indexed lvalue",
            ));
        };
        let place = self.build_place(lvalue)?;
        let expected = rvv_element_scalar(element);
        match &place.result {
            PlaceType::Scalar(actual) if *actual == expected => Ok(HirExpr::new(
                ValueType::Pointer { pointee: expected },
                HirExprKind::AddressOf(place),
            )),
            PlaceType::Array(array) if array.element == expected => Ok(HirExpr::new(
                ValueType::Pointer { pointee: expected },
                HirExprKind::Place(place),
            )),
            PlaceType::Pointer { pointee, .. } if *pointee == expected => Ok(HirExpr::new(
                ValueType::Pointer { pointee: expected },
                HirExprKind::Place(place),
            )),
            _ => Err(CompileError::new(format!(
                "RVV e{}/m1 load/store address must point to {} elements",
                element.bits(),
                element.name()
            ))),
        }
    }

    fn build_pointer_arg(
        &mut self,
        arg: &ast::Expr,
        param: &ParamSig,
    ) -> Result<HirExpr, CompileError> {
        let ast::Expr::LValue(lvalue) = arg else {
            return Err(CompileError::new("array argument must be an lvalue"));
        };
        let place = self.build_place(lvalue)?;
        let pointee = match param.ty {
            HirType::Pointer { pointee } => pointee,
            _ => {
                return Err(CompileError::new(
                    "internal error: expected pointer parameter",
                ));
            }
        };
        match place.result {
            PlaceType::Array(_) | PlaceType::Pointer { .. } | PlaceType::CommonCPointer { .. } => {
                Ok(HirExpr::new(
                    ValueType::Pointer { pointee },
                    HirExprKind::Place(place),
                ))
            }
            PlaceType::Scalar(_)
            | PlaceType::CommonCObject { .. }
            | PlaceType::Vector(_)
            | PlaceType::Mask(_) => Err(CompileError::new("array argument must not be scalar")),
        }
    }

    fn cast_expr(&self, expr: HirExpr, target: ScalarType) -> Result<HirExpr, CompileError> {
        let Some(source) = expr.ty.scalar() else {
            return Err(CompileError::new("cannot cast non-scalar expression"));
        };
        if source == target {
            return Ok(expr);
        }
        Ok(HirExpr::new(
            ValueType::Scalar(target),
            HirExprKind::Cast {
                expr: Box::new(expr),
                to: target,
            },
        ))
    }

    fn explicit_cast_target(
        &self,
        target: &ast::CommonCTypeSpec,
    ) -> Result<ScalarType, CompileError> {
        let ty = self.common_c_base_type_id(target)?;
        match self.type_context.def(ty).map_err(type_context_error)? {
            TypeDef::I32 | TypeDef::Enum(_) => Ok(ScalarType::I32),
            TypeDef::F32 => Ok(ScalarType::F32),
            TypeDef::F64 => Ok(ScalarType::F64),
            TypeDef::CInteger(kind) => Ok(ScalarType::CInteger(*kind)),
            TypeDef::Void
            | TypeDef::Pointer(_)
            | TypeDef::Array { .. }
            | TypeDef::Function { .. }
            | TypeDef::Record(_)
            | TypeDef::Vector(_)
            | TypeDef::Mask(_) => Err(CompileError::new(format!(
                "explicit cast target '{}' is not an arithmetic scalar type",
                self.type_context.display(ty)
            ))),
        }
    }

    fn parse_integer_literal(&self, text: &str) -> Result<(ScalarType, ConstValue), CompileError> {
        let literal = parse_c_integer_literal(text)?;
        if !self.type_features.contains(TypeFeature::ScalarIntegers) {
            if literal.suffix.has_suffix() {
                return Err(CompileError::new(
                    "integer literal suffix requires type feature 'scalar-integers'",
                ));
            }
            let value = i64::try_from(literal.value).map_err(|_| {
                CompileError::new(format!("integer literal '{text}' exceeds legacy i64 range"))
            })?;
            return Ok((ScalarType::I32, ConstValue::I32(value as i32)));
        }
        let ty = choose_integer_literal_type(&literal).ok_or_else(|| {
            CompileError::new(format!(
                "integer literal '{text}' is too large for 64-bit C integer types"
            ))
        })?;
        let value = match ty {
            ScalarType::I32 => ConstValue::I32(i32::try_from(literal.value).map_err(|_| {
                CompileError::new(format!("integer literal '{text}' exceeds signed int range"))
            })?),
            ScalarType::CInteger(_) => ConstValue::Integer {
                bits: literal.value as u64,
                ty,
            },
            ScalarType::F32 | ScalarType::F64 => {
                return Err(CompileError::new(
                    "internal error: integer literal selected float type",
                ));
            }
        };
        Ok((ty, value))
    }

    fn parse_float_literal(&self, text: &str) -> Result<(ScalarType, ConstValue), CompileError> {
        let (body, suffix) = match text.as_bytes().last().copied() {
            Some(suffix @ (b'f' | b'F' | b'l' | b'L')) => (&text[..text.len() - 1], Some(suffix)),
            _ => (text, None),
        };
        if matches!(suffix, Some(b'l' | b'L')) {
            return Err(CompileError::new(
                "long double literals are not supported for the RV64 LP64D target",
            ));
        }
        if suffix.is_some() && !self.type_features.contains(TypeFeature::ScalarFloats) {
            return Err(CompileError::new(
                "floating literal suffix requires type feature 'scalar-floats'",
            ));
        }
        let is_double = suffix.is_none()
            && self.profile.supports_common_c()
            && self.type_features.contains(TypeFeature::ScalarFloats);
        if is_double {
            Ok((
                ScalarType::F64,
                ConstValue::F64(parse_f64_literal(body)?.to_bits()),
            ))
        } else {
            Ok((
                ScalarType::F32,
                ConstValue::F32(parse_f32_literal(body)?.to_bits()),
            ))
        }
    }

    fn integer_kind(&self, ty: ScalarType) -> Option<CIntegerKind> {
        match ty {
            ScalarType::I32 => Some(CIntegerKind::Int(IntSign::Signed)),
            ScalarType::CInteger(kind) => Some(kind),
            ScalarType::F32 | ScalarType::F64 => None,
        }
    }

    fn scalar_from_integer_kind(&self, kind: CIntegerKind) -> ScalarType {
        if kind == CIntegerKind::Int(IntSign::Signed) {
            ScalarType::I32
        } else {
            ScalarType::CInteger(kind)
        }
    }

    fn integer_promotion(&self, ty: ScalarType) -> ScalarType {
        match self.integer_kind(ty) {
            Some(kind) => self.scalar_from_integer_kind(kind.promoted()),
            None => ty,
        }
    }

    fn usual_arithmetic_type(
        &self,
        lhs: ScalarType,
        rhs: ScalarType,
    ) -> Result<ScalarType, CompileError> {
        if lhs == ScalarType::F64 || rhs == ScalarType::F64 {
            return Ok(ScalarType::F64);
        }
        if lhs == ScalarType::F32 || rhs == ScalarType::F32 {
            return Ok(ScalarType::F32);
        }
        let Some(lhs) = self.integer_kind(self.integer_promotion(lhs)) else {
            return Err(CompileError::new(
                "arithmetic operator requires scalar operands",
            ));
        };
        let Some(rhs) = self.integer_kind(self.integer_promotion(rhs)) else {
            return Err(CompileError::new(
                "arithmetic operator requires scalar operands",
            ));
        };
        let result = if lhs == rhs {
            lhs
        } else if lhs.is_signed() == rhs.is_signed() {
            if lhs.rank() >= rhs.rank() { lhs } else { rhs }
        } else {
            let (signed, unsigned) = if lhs.is_signed() {
                (lhs, rhs)
            } else {
                (rhs, lhs)
            };
            if unsigned.rank() >= signed.rank() {
                unsigned
            } else if signed.bits() > unsigned.bits() {
                signed
            } else {
                signed.unsigned_variant()
            }
        };
        Ok(self.scalar_from_integer_kind(result))
    }

    fn build_assignment_target(
        &mut self,
        lvalue: &ast::LValue,
    ) -> Result<(HirPlace, AssignmentTargetType), CompileError> {
        let target = self.build_place(lvalue)?;
        let target_ty = match target.result {
            PlaceType::Scalar(ty) => AssignmentTargetType::Scalar(ty),
            PlaceType::CommonCPointer { pointee } => {
                AssignmentTargetType::CommonCPointer { pointee }
            }
            PlaceType::Vector(vector) => AssignmentTargetType::Vector(vector),
            PlaceType::Mask(mask) => AssignmentTargetType::Mask(mask),
            PlaceType::Pointer { .. } => {
                if let Some(pointee) = self.common_c_pointer_pointee_for_place(&target)? {
                    AssignmentTargetType::CommonCPointer { pointee }
                } else {
                    return Err(CompileError::new(
                        "assignment target must be a scalar or CommonC record pointer",
                    ));
                }
            }
            PlaceType::Array(_) | PlaceType::CommonCObject { .. } => {
                return Err(CompileError::new(
                    "assignment target must be a scalar or CommonC record pointer",
                ));
            }
        };
        let symbol = self.symbol(target.base)?;
        if symbol.kind == SymbolKind::ConstScalar || symbol.is_const {
            return Err(CompileError::new(format!(
                "cannot assign to constant '{}'",
                symbol.name
            )));
        }
        Ok((target, target_ty))
    }

    fn build_assignment_value(
        &mut self,
        value: &ast::Expr,
        target: AssignmentTargetType,
    ) -> Result<HirExpr, CompileError> {
        match target {
            AssignmentTargetType::Scalar(ty) => self.build_expr_as(value, ty),
            AssignmentTargetType::CommonCPointer { pointee } => {
                self.build_common_c_pointer_assignment_value(value, pointee)
            }
            AssignmentTargetType::Vector(vector) => {
                let value = self.build_expr(value)?;
                if value.ty != ValueType::Vector(vector) {
                    return Err(CompileError::new(format!(
                        "vector assignment requires value of type {}",
                        vector.name()
                    )));
                }
                Ok(value)
            }
            AssignmentTargetType::Mask(mask) => {
                let value = self.build_expr(value)?;
                if value.ty != ValueType::Mask(mask) {
                    return Err(CompileError::new(format!(
                        "predicate assignment requires value of type {}",
                        mask.name()
                    )));
                }
                Ok(value)
            }
        }
    }

    fn build_common_c_pointer_assignment_value(
        &mut self,
        value: &ast::Expr,
        target_pointee: TypeId,
    ) -> Result<HirExpr, CompileError> {
        let ast::Expr::LValue(lvalue) = value else {
            return Err(CompileError::new(
                "CommonC record pointer assignment requires a typed record pointer value",
            ));
        };
        let place = self.build_place(lvalue)?;
        let Some(pointee) = self.common_c_pointer_pointee_for_place(&place)? else {
            return Err(CompileError::new(
                "CommonC record pointer assignment requires a compatible record pointer",
            ));
        };
        if !self.common_c_types_compatible(pointee, target_pointee, &mut BTreeSet::new())? {
            return Err(CompileError::new(format!(
                "incompatible CommonC record pointer assignment: '{}' to '{}'",
                self.type_context.display(pointee),
                self.type_context.display(target_pointee)
            )));
        }
        Ok(HirExpr::new(
            place.result.value_type(),
            HirExprKind::Place(place),
        ))
    }

    fn common_c_pointer_pointee_for_place(
        &self,
        place: &HirPlace,
    ) -> Result<Option<TypeId>, CompileError> {
        if let PlaceType::CommonCPointer { pointee } = place.result {
            return Ok(Some(pointee));
        }
        if !matches!(place.result, PlaceType::Pointer { .. }) || !place.projections.is_empty() {
            return Ok(None);
        }
        let Some(ty) = self.symbol_types.get(&place.base).copied() else {
            return Ok(None);
        };
        let TypeDef::Pointer(pointee) = self.type_context.def(ty).map_err(type_context_error)?
        else {
            return Ok(None);
        };
        let complete_pointee = self
            .type_context
            .completed_record(*pointee)
            .map_err(type_context_error)?;
        if matches!(
            self.type_context
                .def(complete_pointee)
                .map_err(type_context_error)?,
            TypeDef::Record(_)
        ) {
            Ok(Some(complete_pointee))
        } else {
            Ok(None)
        }
    }

    fn build_place(&mut self, lvalue: &ast::LValue) -> Result<HirPlace, CompileError> {
        self.reject_reserved_type_alias_name(&lvalue.name, None)?;
        let id = self
            .scopes
            .resolve(&lvalue.name)
            .ok_or_else(|| CompileError::new(format!("undefined symbol '{}'", lvalue.name)))?;
        let symbol = self.symbol(id)?.clone();
        if symbol.kind == SymbolKind::Function || symbol.kind == SymbolKind::RuntimeFunction {
            return Err(CompileError::new(format!(
                "function '{}' cannot be used as a value",
                symbol.name
            )));
        }
        let mut projections = Vec::new();
        let mut current_ty = self
            .symbol_types
            .get(&id)
            .copied()
            .ok_or_else(|| CompileError::new("internal error: missing symbol type id"))?;
        let ast_projections;
        let ast_projections = if lvalue.projections.is_empty() && !lvalue.indices.is_empty() {
            ast_projections = lvalue
                .indices
                .iter()
                .cloned()
                .map(ast::LValueProjection::Index)
                .collect::<Vec<_>>();
            ast_projections.as_slice()
        } else {
            lvalue.projections.as_slice()
        };
        let mut saw_index = false;
        for projection in ast_projections {
            match projection {
                ast::LValueProjection::Index(index) => {
                    let index = self.build_expr_as(index, ScalarType::I32)?;
                    let (next_ty, stride) = self.index_projection_type(current_ty, saw_index)?;
                    saw_index = true;
                    current_ty = next_ty;
                    projections.push(HirPlaceProjection::Index {
                        index,
                        stride,
                        result: self.place_type_from_type(current_ty)?,
                    });
                }
                ast::LValueProjection::Member { name, via_pointer } => {
                    self.reject_reserved_type_alias_name(name, None)?;
                    let (record_ty, offset, field_ty, bit_field) =
                        self.field_projection_type(current_ty, name, *via_pointer)?;
                    current_ty = field_ty;
                    let result = self.place_type_from_type(current_ty)?;
                    let projection = if *via_pointer {
                        HirPlaceProjection::DerefField {
                            name: name.clone(),
                            offset,
                            bit_field,
                            result,
                        }
                    } else {
                        let _ = record_ty;
                        HirPlaceProjection::Field {
                            name: name.clone(),
                            offset,
                            bit_field,
                            result,
                        }
                    };
                    projections.push(projection);
                }
            }
        }
        let result = if projections.is_empty() {
            self.place_result_type(&symbol, 0)?
        } else {
            self.place_type_from_type(current_ty)?
        };
        Ok(HirPlace {
            base: id,
            projections,
            result,
        })
    }

    fn place_type_from_type(&self, ty: TypeId) -> Result<PlaceType, CompileError> {
        match self.type_context.def(ty).map_err(type_context_error)? {
            TypeDef::I32 | TypeDef::Enum(_) => Ok(PlaceType::Scalar(ScalarType::I32)),
            TypeDef::F32 => Ok(PlaceType::Scalar(ScalarType::F32)),
            TypeDef::F64 => Ok(PlaceType::Scalar(ScalarType::F64)),
            TypeDef::CInteger(kind) => Ok(PlaceType::Scalar(ScalarType::CInteger(*kind))),
            TypeDef::Vector(vector) => Ok(PlaceType::Vector(*vector)),
            TypeDef::Mask(mask) => Ok(PlaceType::Mask(*mask)),
            TypeDef::Array { .. } => {
                let (scalar, dims) = self.array_scalar_dims(ty)?;
                Ok(PlaceType::Array(ArrayType::new(scalar, dims)))
            }
            TypeDef::Pointer(pointee) => match self
                .type_context
                .def(*pointee)
                .map_err(type_context_error)?
            {
                TypeDef::I32 | TypeDef::Enum(_) => Ok(PlaceType::Pointer {
                    pointee: ScalarType::I32,
                    dims: Vec::new(),
                }),
                TypeDef::F32 => Ok(PlaceType::Pointer {
                    pointee: ScalarType::F32,
                    dims: Vec::new(),
                }),
                TypeDef::F64 => Ok(PlaceType::Pointer {
                    pointee: ScalarType::F64,
                    dims: Vec::new(),
                }),
                TypeDef::CInteger(kind) => Ok(PlaceType::Pointer {
                    pointee: ScalarType::CInteger(*kind),
                    dims: Vec::new(),
                }),
                TypeDef::Record(_) => Ok(PlaceType::CommonCPointer { pointee: *pointee }),
                _ => Err(CompileError::new(format!(
                    "CommonC pointer type '{}' cannot be used as a value",
                    self.type_context.display(ty)
                ))),
            },
            TypeDef::Record(_) => Ok(PlaceType::CommonCObject { ty }),
            TypeDef::Void | TypeDef::Function { .. } => Err(CompileError::new(format!(
                "CommonC type '{}' cannot be used as an object value",
                self.type_context.display(ty)
            ))),
        }
    }

    fn index_projection_type(
        &self,
        ty: TypeId,
        saw_index: bool,
    ) -> Result<(TypeId, usize), CompileError> {
        match self.type_context.def(ty).map_err(type_context_error)? {
            TypeDef::Array { element, .. } => {
                let stride = self.index_stride_words(*element)?;
                Ok((*element, stride))
            }
            TypeDef::Pointer(pointee) => {
                let stride = self.index_stride_words(*pointee)?;
                Ok((*pointee, stride))
            }
            _ if saw_index => Err(CompileError::new("too many array indices")),
            _ => Err(CompileError::new("scalar value indexed as array")),
        }
    }

    fn index_stride_words(&self, ty: TypeId) -> Result<usize, CompileError> {
        let layout = self
            .data_model
            .data_layout()
            .object_layout(&self.type_context, ty)
            .map_err(|error| CompileError::new(error.to_string()))?;
        let unit = self.projection_unit_bytes(ty)?.max(1);
        if layout.size % unit != 0 {
            return Err(CompileError::new(
                "CommonC array stride is not representable by scalar MIR places",
            ));
        }
        usize::try_from(layout.size / unit)
            .map_err(|_| CompileError::new("array stride overflows usize"))
    }

    fn projection_unit_bytes(&self, ty: TypeId) -> Result<u64, CompileError> {
        match self.type_context.def(ty).map_err(type_context_error)? {
            TypeDef::I32 | TypeDef::F32 | TypeDef::Enum(_) => {
                Ok(self.data_model.data_layout().scalar_layout().size)
            }
            TypeDef::F64 => Ok(ScalarType::F64.storage_bytes()),
            TypeDef::CInteger(kind) => {
                Ok(self.data_model.data_layout().c_integer_layout(*kind).size)
            }
            TypeDef::Pointer(_) => Ok(self.data_model.data_layout().pointer_layout().size),
            TypeDef::Array { element, .. } => self.projection_unit_bytes(*element),
            TypeDef::Record(_) => Ok(1),
            TypeDef::Vector(_) | TypeDef::Mask(_) => Err(CompileError::new(format!(
                "CommonC type '{}' is sizeless and cannot be projected as an object",
                self.type_context.display(ty)
            ))),
            TypeDef::Void | TypeDef::Function { .. } => Err(CompileError::new(format!(
                "CommonC type '{}' cannot be projected as an object",
                self.type_context.display(ty)
            ))),
        }
    }

    fn field_projection_type(
        &self,
        ty: TypeId,
        name: &str,
        via_pointer: bool,
    ) -> Result<(TypeId, u64, TypeId, Option<BitFieldLayout>), CompileError> {
        let (record_ty, offset, field_ty, bit_field, _) =
            self.field_projection_type_with_top_index(ty, name, via_pointer)?;
        Ok((record_ty, offset, field_ty, bit_field))
    }

    fn field_projection_type_with_top_index(
        &self,
        ty: TypeId,
        name: &str,
        via_pointer: bool,
    ) -> Result<(TypeId, u64, TypeId, Option<BitFieldLayout>, usize), CompileError> {
        let record_ty = if via_pointer {
            match self.type_context.def(ty).map_err(type_context_error)? {
                TypeDef::Pointer(pointee) => self.latest_complete_record_type(*pointee)?,
                _ => return Err(CompileError::new("-> requires pointer to record type")),
            }
        } else {
            self.latest_complete_record_type(ty)?
        };
        let layout = self
            .data_model
            .data_layout()
            .record_layout(&self.type_context, record_ty)
            .map_err(|error| CompileError::new(error.to_string()))?;
        if let Some((index, field)) = layout
            .fields
            .iter()
            .enumerate()
            .find(|(_, field)| !field.anonymous && field.name == name)
        {
            return Ok((record_ty, field.offset, field.ty, field.bit_field, index));
        }
        let mut found = None;
        for (index, field) in layout.fields.iter().enumerate() {
            if !field.anonymous {
                continue;
            }
            if let Some((offset, ty, bit_field)) =
                self.anonymous_field_projection(field.ty, name, field.offset)?
            {
                if found.is_some() {
                    return Err(CompileError::new(format!(
                        "record member '{name}' is ambiguous through anonymous members"
                    )));
                }
                found = Some((offset, ty, bit_field, index));
            }
        }
        let Some((offset, ty, bit_field, top_index)) = found else {
            return Err(CompileError::new(format!(
                "record has no member named '{name}'"
            )));
        };
        Ok((record_ty, offset, ty, bit_field, top_index))
    }

    fn anonymous_field_projection(
        &self,
        ty: TypeId,
        name: &str,
        base_offset: u64,
    ) -> Result<Option<(u64, TypeId, Option<BitFieldLayout>)>, CompileError> {
        let record_ty = self.latest_complete_record_type(ty)?;
        let layout = self
            .data_model
            .data_layout()
            .record_layout(&self.type_context, record_ty)
            .map_err(|error| CompileError::new(error.to_string()))?;
        if let Some(field) = layout
            .fields
            .iter()
            .find(|field| !field.anonymous && field.name == name)
        {
            let offset = base_offset
                .checked_add(field.offset)
                .ok_or_else(|| CompileError::new("record member offset overflows u64"))?;
            return Ok(Some((offset, field.ty, field.bit_field)));
        }
        let mut found = None;
        for field in &layout.fields {
            if !field.anonymous {
                continue;
            }
            let nested_offset = base_offset
                .checked_add(field.offset)
                .ok_or_else(|| CompileError::new("record member offset overflows u64"))?;
            if let Some(candidate) =
                self.anonymous_field_projection(field.ty, name, nested_offset)?
            {
                if found.is_some() {
                    return Err(CompileError::new(format!(
                        "record member '{name}' is ambiguous through anonymous members"
                    )));
                }
                found = Some(candidate);
            }
        }
        Ok(found)
    }

    fn latest_complete_record_type(&self, ty: TypeId) -> Result<TypeId, CompileError> {
        let ty = self
            .type_context
            .completed_record(ty)
            .map_err(type_context_error)?;
        let TypeDef::Record(_) = self.type_context.def(ty).map_err(type_context_error)? else {
            return Err(CompileError::new("member access requires record type"));
        };
        Ok(ty)
    }

    fn place_result_type(
        &self,
        symbol: &Symbol,
        index_count: usize,
    ) -> Result<PlaceType, CompileError> {
        if let HirType::Pointer { pointee } = symbol.ty {
            let dims = symbol
                .array
                .as_ref()
                .map(|array| array.dims.as_slice())
                .unwrap_or(&[]);
            let rank = dims.len() + 1;
            if index_count > rank {
                return Err(CompileError::new("too many array indices"));
            }
            if index_count == rank {
                return Ok(PlaceType::Scalar(pointee));
            }
            let remaining = if index_count == 0 {
                dims.to_vec()
            } else {
                dims.iter()
                    .skip(index_count.saturating_sub(1))
                    .copied()
                    .collect()
            };
            return Ok(PlaceType::Pointer {
                pointee,
                dims: remaining,
            });
        }
        if let Some(array) = &symbol.array {
            if index_count > array.dims.len() {
                return Err(CompileError::new("too many array indices"));
            }
            if index_count == array.dims.len() {
                return Ok(PlaceType::Scalar(array.element));
            }
            return Ok(PlaceType::Array(ArrayType::new(
                array.element,
                array.dims[index_count..].to_vec(),
            )));
        }
        if index_count > 0 {
            return Err(CompileError::new("scalar value indexed as array"));
        }
        match symbol.ty {
            HirType::Vector(vector) => return Ok(PlaceType::Vector(vector)),
            HirType::Mask(mask) => return Ok(PlaceType::Mask(mask)),
            _ => {}
        }
        let Some(scalar) = symbol.ty.scalar() else {
            return Err(CompileError::new("symbol does not name a scalar value"));
        };
        Ok(PlaceType::Scalar(scalar))
    }

    fn const_scalar_value(&self, lvalue: &ast::LValue) -> Result<Option<ConstValue>, CompileError> {
        if !lvalue.indices.is_empty() || !lvalue.projections.is_empty() {
            return Ok(None);
        }
        let Some(id) = self.scopes.resolve(&lvalue.name) else {
            return Ok(None);
        };
        Ok(self.symbol(id)?.const_value)
    }

    fn declare_symbol(&mut self, spec: SymbolSpec) -> Result<SymbolId, CompileError> {
        self.reject_reserved_type_alias_name(&spec.name, None)?;
        if self.scopes.contains_current(&spec.name)
            || self
                .typedef_scopes
                .last()
                .is_some_and(|scope| scope.contains_key(&spec.name))
        {
            return Err(CompileError::new(format!(
                "duplicate definition of '{}'",
                spec.name
            )));
        }
        let type_id = self.type_id_for_symbol(&spec)?;
        let mut symbol = empty_symbol(spec.name.clone(), spec.kind, spec.ty);
        symbol.array = spec.array;
        symbol.is_const = spec.is_const;
        symbol.const_value = spec.const_value;
        symbol.signature = spec.signature;
        symbol.common_c_signature = spec.common_c_signature;
        let id = self.symbols.alloc(symbol);
        self.symbol_types.insert(id, type_id);
        self.scopes.insert(spec.name, id)?;
        Ok(id)
    }

    fn type_id_for_symbol(&mut self, spec: &SymbolSpec) -> Result<TypeId, CompileError> {
        if let Some(signature) = &spec.signature {
            return self.function_type_id(signature);
        }
        if spec.kind == SymbolKind::Param {
            if let Some(array) = &spec.array {
                let element = self.scalar_type_id(array.element);
                let pointee = self.array_type_id(element, &array.dims)?;
                return self
                    .type_context
                    .pointer_to(pointee)
                    .map_err(type_context_error);
            }
        }
        self.object_type_id(spec.ty, spec.array.as_ref())
    }

    fn function_type_id(&mut self, signature: &FunctionSig) -> Result<TypeId, CompileError> {
        let ret = self.hir_type_id(signature.ret)?;
        let params = signature
            .params
            .iter()
            .map(|param| self.param_type_id(param))
            .collect::<Result<Vec<_>, _>>()?;
        self.type_context
            .function(ret, params)
            .map_err(type_context_error)
    }

    fn param_type_id(&mut self, param: &ParamSig) -> Result<TypeId, CompileError> {
        if let Some(array) = &param.array {
            let element = self.scalar_type_id(array.element);
            let pointee = self.array_type_id(element, &array.dims)?;
            return self
                .type_context
                .pointer_to(pointee)
                .map_err(type_context_error);
        }
        self.hir_type_id(param.ty)
    }

    fn object_type_id(
        &mut self,
        ty: HirType,
        array: Option<&ArrayType>,
    ) -> Result<TypeId, CompileError> {
        if let Some(array) = array {
            let element = self.scalar_type_id(array.element);
            return self.array_type_id(element, &array.dims);
        }
        self.hir_type_id(ty)
    }

    fn hir_type_id(&mut self, ty: HirType) -> Result<TypeId, CompileError> {
        match ty {
            HirType::Void => Ok(self.type_context.void()),
            HirType::I32 => Ok(self.type_context.i32()),
            HirType::F32 => Ok(self.type_context.f32()),
            HirType::F64 => Ok(self.type_context.f64()),
            HirType::CInteger(kind) => Ok(self.type_context.c_integer(kind)),
            HirType::Pointer { pointee } => {
                let pointee = self.scalar_type_id(pointee);
                self.type_context
                    .pointer_to(pointee)
                    .map_err(type_context_error)
            }
            HirType::Vector(vector) => self.type_context.vector(vector).map_err(type_context_error),
            HirType::Mask(mask) => self.type_context.mask(mask).map_err(type_context_error),
        }
    }

    fn scalar_type_id(&self, ty: ScalarType) -> TypeId {
        match ty {
            ScalarType::I32 => self.type_context.i32(),
            ScalarType::F32 => self.type_context.f32(),
            ScalarType::F64 => self.type_context.f64(),
            ScalarType::CInteger(kind) => self.type_context.c_integer(kind),
        }
    }

    fn array_type_id(&mut self, element: TypeId, dims: &[usize]) -> Result<TypeId, CompileError> {
        let mut ty = element;
        for len in dims.iter().rev() {
            ty = self
                .type_context
                .array_of(ty, *len as u64)
                .map_err(type_context_error)?;
        }
        Ok(ty)
    }

    fn symbol(&self, id: SymbolId) -> Result<&Symbol, CompileError> {
        self.symbols
            .get(id)
            .ok_or_else(|| CompileError::new("internal error: invalid symbol id"))
    }

    fn eval_dims(&self, dims: &[ast::Expr]) -> Result<Vec<usize>, CompileError> {
        dims.iter().map(|expr| self.eval_const_dim(expr)).collect()
    }

    fn eval_const_dim(&self, expr: &ast::Expr) -> Result<usize, CompileError> {
        let value = self.eval_const_value(expr)?.to_i32();
        if value <= 0 {
            return Err(CompileError::new("array dimension must be positive"));
        }
        Ok(value as usize)
    }

    fn const_init_scalar(
        &self,
        init: Option<&ast::Init>,
        ty: ScalarType,
    ) -> Result<ConstValue, CompileError> {
        match init {
            Some(init) => Ok(self.eval_const_init_scalar(init, ty)?.cast_to(ty)),
            None => Ok(ConstValue::zero(ty)),
        }
    }

    fn eval_const_init_scalar(
        &self,
        init: &ast::Init,
        ty: ScalarType,
    ) -> Result<ConstValue, CompileError> {
        match init {
            ast::Init::Expr(expr) => Ok(self.eval_const_value(expr)?.cast_to(ty)),
            ast::Init::Designated { .. } => Err(CompileError::new(
                "designated initializer requires aggregate object type",
            )),
            ast::Init::List(values) => {
                if let Some(first) = values.first() {
                    self.eval_const_init_scalar(first, ty)
                } else {
                    Ok(ConstValue::zero(ty))
                }
            }
        }
    }

    fn build_init_scalar(
        &mut self,
        init: &ast::Init,
        ty: ScalarType,
    ) -> Result<HirExpr, CompileError> {
        match init {
            ast::Init::Expr(expr) => self.build_expr_as(expr, ty),
            ast::Init::Designated { .. } => Err(CompileError::new(
                "designated initializer requires aggregate object type",
            )),
            ast::Init::List(values) => {
                if let Some(first) = values.first() {
                    self.build_init_scalar(first, ty)
                } else {
                    Ok(HirExpr::new(
                        ValueType::Scalar(ty),
                        HirExprKind::Const(ConstValue::zero(ty)),
                    ))
                }
            }
        }
    }

    fn normalize_runtime_record_init(
        &mut self,
        init: &ast::Init,
        ty: TypeId,
        dims: &[usize],
    ) -> Result<NormalizedInit, CompileError> {
        let mut elements = vec![None; product_or_one(dims)];
        let assigns = self.record_init_assignments(init, ty)?;
        for (offset, field_ty, bit_field, init) in assigns {
            let word = record_word_index(offset)?;
            if word >= elements.len() {
                return Err(CompileError::new(
                    "record initializer offset exceeds object size",
                ));
            }
            let (TypeDef::I32 | TypeDef::Enum(_)) = self
                .type_context
                .def(field_ty)
                .map_err(type_context_error)?
            else {
                return Err(CompileError::new(
                    "record initializer currently supports integer scalar members",
                ));
            };
            let value = self.build_init_scalar(init, ScalarType::I32)?;
            let value = if let Some(bit_field) = bit_field {
                self.bit_field_init_expr(value, bit_field)?
            } else {
                value
            };
            elements[word] = Some(match (elements[word].take(), bit_field) {
                (Some(existing), Some(bit_field)) => {
                    let cleared = self.hir_binary_const(
                        HirBinaryOp::BitAnd,
                        existing,
                        !bit_mask_i32(bit_field.bit_width)
                            .wrapping_shl(u32::from(bit_field.bit_offset)),
                    );
                    self.hir_binary(HirBinaryOp::BitOr, cleared, value)
                }
                (Some(_), None) => value,
                (None, _) => value,
            });
        }
        Ok(NormalizedInit {
            element: ScalarType::I32,
            dims: dims.to_vec(),
            elements,
        })
    }

    fn flatten_const_record_init(
        &self,
        init: &ast::Init,
        ty: TypeId,
        dims: &[usize],
    ) -> Result<Vec<u32>, CompileError> {
        let mut words = vec![0u32; product_or_one(dims)];
        let assigns = self.record_init_assignments(init, ty)?;
        for (offset, field_ty, bit_field, init) in assigns {
            let word = record_word_index(offset)?;
            if word >= words.len() {
                return Err(CompileError::new(
                    "record initializer offset exceeds object size",
                ));
            }
            let (TypeDef::I32 | TypeDef::Enum(_)) = self
                .type_context
                .def(field_ty)
                .map_err(type_context_error)?
            else {
                return Err(CompileError::new(
                    "record initializer currently supports integer scalar members",
                ));
            };
            let value = self.eval_const_init_scalar(init, ScalarType::I32)?.to_i32();
            if let Some(bit_field) = bit_field {
                let mask = bit_mask_i32(bit_field.bit_width);
                let shifted_mask = mask.wrapping_shl(u32::from(bit_field.bit_offset));
                let shifted_value = (value & mask).wrapping_shl(u32::from(bit_field.bit_offset));
                let current = words[word] as i32;
                words[word] = ((current & !shifted_mask) | shifted_value) as u32;
            } else {
                words[word] = value as u32;
            }
        }
        Ok(words)
    }

    fn record_init_assignments<'a>(
        &self,
        init: &'a ast::Init,
        ty: TypeId,
    ) -> Result<Vec<(u64, TypeId, Option<BitFieldLayout>, &'a ast::Init)>, CompileError> {
        let layout = self
            .data_model
            .data_layout()
            .record_layout(&self.type_context, ty)
            .map_err(|error| CompileError::new(error.to_string()))?;
        match init {
            ast::Init::Expr(_) | ast::Init::Designated { .. } => Err(CompileError::new(
                "record initializer must be a brace-enclosed list",
            )),
            ast::Init::List(values) => {
                let mut out = Vec::new();
                let positional = layout
                    .fields
                    .iter()
                    .filter(|field| !field.flexible_array_member)
                    .collect::<Vec<_>>();
                let mut next = 0usize;
                for value in values {
                    match value {
                        ast::Init::Designated {
                            member,
                            value,
                            span,
                        } => {
                            self.reject_reserved_type_alias_name(member, Some(*span))?;
                            if layout.fields.iter().any(|field| {
                                !field.anonymous
                                    && field.name == *member
                                    && field.flexible_array_member
                            }) {
                                return Err(CompileError::at(
                                    *span,
                                    "flexible array member cannot be initialized",
                                ));
                            }
                            let (_, offset, field_ty, bit_field, top_index) = self
                                .field_projection_type_with_top_index(ty, member, false)
                                .map_err(|error| CompileError::at(*span, error.to_string()))?;
                            out.push((offset, field_ty, bit_field, value.as_ref()));
                            let top_field = &layout.fields[top_index];
                            if let Some(index) = positional.iter().position(|field| {
                                field.name == top_field.name
                                    && field.offset == top_field.offset
                                    && field.anonymous == top_field.anonymous
                            }) {
                                next = index.saturating_add(1);
                            }
                        }
                        _ => {
                            if next >= positional.len() {
                                return Err(CompileError::new(
                                    "too many initializers for record object",
                                ));
                            }
                            let field = positional[next];
                            if field.anonymous {
                                return Err(CompileError::new(
                                    "positional initializer for anonymous member is not supported; use a designator",
                                ));
                            }
                            if field.flexible_array_member {
                                return Err(CompileError::new(
                                    "flexible array member cannot be initialized",
                                ));
                            }
                            out.push((field.offset, field.ty, field.bit_field, value));
                            next += 1;
                        }
                    }
                }
                Ok(out)
            }
        }
    }

    fn bit_field_init_expr(
        &self,
        value: HirExpr,
        bit_field: BitFieldLayout,
    ) -> Result<HirExpr, CompileError> {
        let masked = self.hir_binary_const(
            HirBinaryOp::BitAnd,
            value,
            bit_mask_i32(bit_field.bit_width),
        );
        if bit_field.bit_offset == 0 {
            return Ok(masked);
        }
        Ok(self.hir_binary_const(HirBinaryOp::Shl, masked, i32::from(bit_field.bit_offset)))
    }

    fn hir_binary_const(&self, op: HirBinaryOp, lhs: HirExpr, rhs: i32) -> HirExpr {
        self.hir_binary(
            op,
            lhs,
            HirExpr::new(
                ValueType::Scalar(ScalarType::I32),
                HirExprKind::Const(ConstValue::I32(rhs)),
            ),
        )
    }

    fn hir_binary(&self, op: HirBinaryOp, lhs: HirExpr, rhs: HirExpr) -> HirExpr {
        HirExpr::new(
            ValueType::Scalar(ScalarType::I32),
            HirExprKind::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            },
        )
    }

    fn normalize_runtime_init(
        &mut self,
        init: &ast::Init,
        dims: &[usize],
        ty: ScalarType,
    ) -> Result<NormalizedInit, CompileError> {
        let mut elements = vec![None; product_or_one(dims)];
        self.fill_runtime_init(init, dims, ty, &mut elements, 0)?;
        Ok(NormalizedInit {
            element: ty,
            dims: dims.to_vec(),
            elements,
        })
    }

    fn fill_runtime_init(
        &mut self,
        init: &ast::Init,
        dims: &[usize],
        ty: ScalarType,
        out: &mut [Option<HirExpr>],
        start: usize,
    ) -> Result<usize, CompileError> {
        let count = product_or_one(dims);
        match init {
            ast::Init::Expr(expr) => {
                if start < out.len() {
                    out[start] = Some(self.build_expr_as(expr, ty)?);
                }
                Ok(1)
            }
            ast::Init::Designated { .. } => Err(CompileError::new(
                "designated initializer requires CommonC aggregate object type",
            )),
            ast::Init::List(values) => {
                let mut offset = 0;
                for value in values {
                    if offset >= count {
                        break;
                    }
                    match value {
                        ast::Init::Expr(_) => {
                            offset +=
                                self.fill_runtime_init(value, &[], ty, out, start + offset)?;
                        }
                        ast::Init::Designated { .. } => {
                            return Err(CompileError::new(
                                "designated initializer requires CommonC aggregate object type",
                            ));
                        }
                        ast::Init::List(_) => {
                            let child_dims = nested_init_dims(dims);
                            let child_count = product_or_one(child_dims);
                            self.fill_runtime_init(value, child_dims, ty, out, start + offset)?;
                            offset += child_count;
                        }
                    }
                }
                Ok(count)
            }
        }
    }

    fn flatten_const_init(
        &self,
        init: &ast::Init,
        dims: &[usize],
        ty: ScalarType,
    ) -> Result<Vec<u32>, CompileError> {
        let mut values = vec![0; product_or_one(dims)];
        self.fill_const_init(init, dims, ty, &mut values, 0)?;
        Ok(values)
    }

    fn fill_const_init(
        &self,
        init: &ast::Init,
        dims: &[usize],
        ty: ScalarType,
        out: &mut [u32],
        start: usize,
    ) -> Result<usize, CompileError> {
        let count = product_or_one(dims);
        match init {
            ast::Init::Expr(expr) => {
                if start < out.len() {
                    out[start] = self.eval_const_value(expr)?.to_word(ty);
                }
                Ok(1)
            }
            ast::Init::Designated { .. } => Err(CompileError::new(
                "designated initializer requires CommonC aggregate object type",
            )),
            ast::Init::List(values) => {
                let mut offset = 0;
                for value in values {
                    if offset >= count {
                        break;
                    }
                    match value {
                        ast::Init::Expr(_) => {
                            offset += self.fill_const_init(value, &[], ty, out, start + offset)?;
                        }
                        ast::Init::Designated { .. } => {
                            return Err(CompileError::new(
                                "designated initializer requires CommonC aggregate object type",
                            ));
                        }
                        ast::Init::List(_) => {
                            let child_dims = nested_init_dims(dims);
                            let child_count = product_or_one(child_dims);
                            self.fill_const_init(value, child_dims, ty, out, start + offset)?;
                            offset += child_count;
                        }
                    }
                }
                Ok(count)
            }
        }
    }

    fn scalar_global_init(&self, value: ConstValue, ty: ScalarType) -> GlobalInit {
        if matches!(ty, ScalarType::CInteger(_) | ScalarType::F64) {
            GlobalInit::ConstBytes(const_value_bytes(value, ty))
        } else {
            GlobalInit::ConstWords(value.to_words(ty))
        }
    }

    fn array_global_init(
        &self,
        init: &ast::Init,
        dims: &[usize],
        ty: ScalarType,
    ) -> Result<GlobalInit, CompileError> {
        if matches!(ty, ScalarType::CInteger(_) | ScalarType::F64) {
            Ok(GlobalInit::ConstBytes(
                self.flatten_const_init_bytes(init, dims, ty)?,
            ))
        } else {
            Ok(GlobalInit::ConstWords(
                self.flatten_const_init(init, dims, ty)?,
            ))
        }
    }

    fn flatten_const_init_bytes(
        &self,
        init: &ast::Init,
        dims: &[usize],
        ty: ScalarType,
    ) -> Result<Vec<u8>, CompileError> {
        let width = ty.storage_bytes() as usize;
        let mut values = vec![0; product_or_one(dims) * width];
        self.fill_const_init_bytes(init, dims, ty, &mut values, 0)?;
        Ok(values)
    }

    fn fill_const_init_bytes(
        &self,
        init: &ast::Init,
        dims: &[usize],
        ty: ScalarType,
        out: &mut [u8],
        start: usize,
    ) -> Result<usize, CompileError> {
        let count = product_or_one(dims);
        match init {
            ast::Init::Expr(expr) => {
                let width = ty.storage_bytes() as usize;
                let byte_start = start.saturating_mul(width);
                let bytes = const_value_bytes(self.eval_const_value(expr)?, ty);
                if byte_start < out.len() {
                    for (index, byte) in bytes.into_iter().enumerate() {
                        if let Some(slot) = out.get_mut(byte_start + index) {
                            *slot = byte;
                        }
                    }
                }
                Ok(1)
            }
            ast::Init::Designated { .. } => Err(CompileError::new(
                "designated initializer requires CommonC aggregate object type",
            )),
            ast::Init::List(values) => {
                let mut offset = 0;
                for value in values {
                    if offset >= count {
                        break;
                    }
                    match value {
                        ast::Init::Expr(_) => {
                            offset +=
                                self.fill_const_init_bytes(value, &[], ty, out, start + offset)?;
                        }
                        ast::Init::Designated { .. } => {
                            return Err(CompileError::new(
                                "designated initializer requires CommonC aggregate object type",
                            ));
                        }
                        ast::Init::List(_) => {
                            let child_dims = nested_init_dims(dims);
                            let child_count = product_or_one(child_dims);
                            self.fill_const_init_bytes(value, child_dims, ty, out, start + offset)?;
                            offset += child_count;
                        }
                    }
                }
                Ok(count)
            }
        }
    }

    fn eval_const_value(&self, expr: &ast::Expr) -> Result<ConstValue, CompileError> {
        match expr {
            ast::Expr::Int(value) => Ok(self.parse_integer_literal(value)?.1),
            ast::Expr::Float(value) => Ok(self.parse_float_literal(value)?.1),
            ast::Expr::LValue(lvalue)
                if lvalue.indices.is_empty() && lvalue.projections.is_empty() =>
            {
                let Some(id) = self.scopes.resolve(&lvalue.name) else {
                    return Err(CompileError::new(format!(
                        "'{}' is not a known constant",
                        lvalue.name
                    )));
                };
                self.symbol(id)?.const_value.ok_or_else(|| {
                    CompileError::new(format!("'{}' is not a known constant", lvalue.name))
                })
            }
            ast::Expr::Unary { op, expr } => {
                let value = self.eval_const_value(expr)?;
                Ok(match (op, value) {
                    (ast::UnaryOp::Pos, ConstValue::F32(bits)) => ConstValue::F32(bits),
                    (ast::UnaryOp::Pos, ConstValue::F64(bits)) => ConstValue::F64(bits),
                    (ast::UnaryOp::Pos, value) => {
                        value.cast_to(const_integer_promotion(value.ty()))
                    }
                    (ast::UnaryOp::Neg, ConstValue::I32(value)) => {
                        if self.type_features.contains(TypeFeature::ScalarIntegers)
                            && value == i32::MIN
                        {
                            return Err(CompileError::new(
                                "signed integer constant expression overflows",
                            ));
                        }
                        ConstValue::I32(value.wrapping_neg())
                    }
                    (ast::UnaryOp::Neg, value @ ConstValue::Integer { ty, .. }) => {
                        let ty = const_integer_promotion(ty);
                        if const_checked_signed_integer(
                            ty,
                            self.type_features.contains(TypeFeature::ScalarIntegers),
                        ) && value.cast_to(ty).to_i128() == signed_min(ty)
                        {
                            return Err(CompileError::new(
                                "signed integer constant expression overflows",
                            ));
                        }
                        let bits = value.cast_to(ty).to_u64_bits();
                        ConstValue::Integer {
                            bits: 0u64.wrapping_sub(bits),
                            ty,
                        }
                        .cast_to(ty)
                    }
                    (ast::UnaryOp::Neg, ConstValue::F32(bits)) => {
                        ConstValue::F32((-f32::from_bits(bits)).to_bits())
                    }
                    (ast::UnaryOp::Neg, ConstValue::F64(bits)) => {
                        ConstValue::F64((-f64::from_bits(bits)).to_bits())
                    }
                    (ast::UnaryOp::Not, value) => ConstValue::I32(i32::from(!value.is_true())),
                    (ast::UnaryOp::BitNot, ConstValue::I32(value)) => ConstValue::I32(!value),
                    (ast::UnaryOp::BitNot, value @ ConstValue::Integer { ty, .. }) => {
                        let ty = const_integer_promotion(ty);
                        let bits = value.cast_to(ty).to_u64_bits();
                        ConstValue::Integer { bits: !bits, ty }.cast_to(ty)
                    }
                    (ast::UnaryOp::BitNot, ConstValue::F32(_) | ConstValue::F64(_)) => {
                        return Err(CompileError::new(
                            "bitwise not requires an integer constant",
                        ));
                    }
                })
            }
            ast::Expr::Cast { target, expr } => {
                let target = self.explicit_cast_target(target)?;
                Ok(self.eval_const_value(expr)?.cast_to(target))
            }
            ast::Expr::Binary {
                op: ast::BinaryOp::And,
                left,
                right,
            } => {
                let lhs = self.eval_const_value(left)?;
                if !lhs.is_true() {
                    Ok(ConstValue::I32(0))
                } else {
                    Ok(ConstValue::I32(i32::from(
                        self.eval_const_value(right)?.is_true(),
                    )))
                }
            }
            ast::Expr::Binary {
                op: ast::BinaryOp::Or,
                left,
                right,
            } => {
                let lhs = self.eval_const_value(left)?;
                if lhs.is_true() {
                    Ok(ConstValue::I32(1))
                } else {
                    Ok(ConstValue::I32(i32::from(
                        self.eval_const_value(right)?.is_true(),
                    )))
                }
            }
            ast::Expr::Binary { op, left, right } => {
                let lhs = self.eval_const_value(left)?;
                let rhs = self.eval_const_value(right)?;
                eval_const_binary(
                    *op,
                    lhs,
                    rhs,
                    self.type_features.contains(TypeFeature::ScalarIntegers),
                )
            }
            ast::Expr::Conditional {
                cond,
                then_expr,
                else_expr,
            } => {
                let then_ty = self.eval_const_expr_type(then_expr)?;
                let else_ty = self.eval_const_expr_type(else_expr)?;
                let result_ty = const_conditional_arithmetic_type(then_ty, else_ty);
                if self.eval_const_value(cond)?.is_true() {
                    Ok(self.eval_const_value(then_expr)?.cast_to(result_ty))
                } else {
                    Ok(self.eval_const_value(else_expr)?.cast_to(result_ty))
                }
            }
            ast::Expr::LValue(_)
            | ast::Expr::Call { .. }
            | ast::Expr::Assign { .. }
            | ast::Expr::Update { .. } => Err(CompileError::new("expression is not a constant")),
        }
    }

    fn eval_const_expr_type(&self, expr: &ast::Expr) -> Result<ScalarType, CompileError> {
        match expr {
            ast::Expr::Int(value) => Ok(self.parse_integer_literal(value)?.0),
            ast::Expr::Float(value) => Ok(self.parse_float_literal(value)?.0),
            ast::Expr::LValue(lvalue)
                if lvalue.indices.is_empty() && lvalue.projections.is_empty() =>
            {
                let Some(id) = self.scopes.resolve(&lvalue.name) else {
                    return Err(CompileError::new(format!(
                        "'{}' is not a known constant",
                        lvalue.name
                    )));
                };
                self.symbol(id)?
                    .const_value
                    .map(ConstValue::ty)
                    .ok_or_else(|| {
                        CompileError::new(format!("'{}' is not a known constant", lvalue.name))
                    })
            }
            ast::Expr::Unary { op, expr } => match op {
                ast::UnaryOp::Not => {
                    self.eval_const_expr_type(expr)?;
                    Ok(ScalarType::I32)
                }
                ast::UnaryOp::Pos => {
                    let ty = self.eval_const_expr_type(expr)?;
                    if matches!(ty, ScalarType::F32 | ScalarType::F64) {
                        Ok(ty)
                    } else {
                        Ok(const_integer_promotion(ty))
                    }
                }
                ast::UnaryOp::BitNot => {
                    let ty = self.eval_const_expr_type(expr)?;
                    if matches!(ty, ScalarType::F32 | ScalarType::F64) {
                        return Err(CompileError::new(
                            "bitwise not requires an integer constant",
                        ));
                    }
                    Ok(const_integer_promotion(ty))
                }
                ast::UnaryOp::Neg => {
                    let ty = self.eval_const_expr_type(expr)?;
                    if matches!(ty, ScalarType::F32 | ScalarType::F64) {
                        Ok(ty)
                    } else {
                        Ok(const_integer_promotion(ty))
                    }
                }
            },
            ast::Expr::Cast { target, .. } => self.explicit_cast_target(target),
            ast::Expr::Binary {
                op: ast::BinaryOp::And | ast::BinaryOp::Or,
                left,
                right,
            } => {
                self.eval_const_expr_type(left)?;
                self.eval_const_expr_type(right)?;
                Ok(ScalarType::I32)
            }
            ast::Expr::Binary { op, left, right } => {
                let lhs = self.eval_const_expr_type(left)?;
                let rhs = self.eval_const_expr_type(right)?;
                const_binary_arithmetic_type(*op, lhs, rhs)
            }
            ast::Expr::Conditional {
                cond,
                then_expr,
                else_expr,
            } => {
                self.eval_const_expr_type(cond)?;
                let then_ty = self.eval_const_expr_type(then_expr)?;
                let else_ty = self.eval_const_expr_type(else_expr)?;
                Ok(const_conditional_arithmetic_type(then_ty, else_ty))
            }
            ast::Expr::LValue(_)
            | ast::Expr::Call { .. }
            | ast::Expr::Assign { .. }
            | ast::Expr::Update { .. } => Err(CompileError::new("expression is not a constant")),
        }
    }

    fn eval_enum_const_i32(&self, expr: &ast::Expr, span: Span) -> Result<i32, CompileError> {
        if self.type_features.contains(TypeFeature::ScalarIntegers) {
            if self.enum_const_expr_contains_float(expr)? {
                return Err(CompileError::at(
                    span,
                    "enum value must be an integer constant expression",
                ));
            }
            let value = self.eval_const_value(expr)?;
            return match value {
                ConstValue::I32(value) => Ok(value),
                ConstValue::Integer { .. } => i32::try_from(value.to_i128()).map_err(|_| {
                    CompileError::at(span, "enum value exceeds the current signed int ABI range")
                }),
                ConstValue::F32(_) | ConstValue::F64(_) => Err(CompileError::at(
                    span,
                    "enum value must be an integer constant expression",
                )),
            };
        }
        let value = self.eval_enum_const_integer(expr)?;
        i32::try_from(value).map_err(|_| {
            CompileError::at(span, "enum value exceeds the current signed int ABI range")
        })
    }

    fn eval_enum_const_integer(&self, expr: &ast::Expr) -> Result<i128, CompileError> {
        match expr {
            ast::Expr::Int(value) => self.eval_enum_integer_literal(value),
            ast::Expr::Float(_) => Err(CompileError::new(
                "enum value must be an integer constant expression",
            )),
            ast::Expr::LValue(lvalue)
                if lvalue.indices.is_empty() && lvalue.projections.is_empty() =>
            {
                let Some(id) = self.scopes.resolve(&lvalue.name) else {
                    return Err(CompileError::new(format!(
                        "'{}' is not a known constant",
                        lvalue.name
                    )));
                };
                match self.symbol(id)?.const_value {
                    Some(ConstValue::I32(value)) => Ok(i128::from(value)),
                    Some(value @ ConstValue::Integer { .. }) => Ok(value.to_i128()),
                    Some(ConstValue::F32(_) | ConstValue::F64(_)) | None => Err(CompileError::new(
                        format!("'{}' is not an integer constant", lvalue.name),
                    )),
                }
            }
            ast::Expr::Unary { op, expr } => {
                let value = self.eval_enum_const_integer(expr)?;
                match op {
                    ast::UnaryOp::Pos => Ok(value),
                    ast::UnaryOp::Neg => value.checked_neg().ok_or_else(|| {
                        CompileError::new("enum constant expression overflows signed integer range")
                    }),
                    ast::UnaryOp::Not => Ok(i128::from(value == 0)),
                    ast::UnaryOp::BitNot => {
                        let value = i32::try_from(value).map_err(|_| {
                            CompileError::new("enum value exceeds the current signed int ABI range")
                        })?;
                        Ok(i128::from(!value))
                    }
                }
            }
            ast::Expr::Cast { target, expr } => {
                let target = self.explicit_cast_target(target)?;
                if matches!(target, ScalarType::F32 | ScalarType::F64) {
                    return Err(CompileError::new(
                        "enum value must be an integer constant expression",
                    ));
                }
                let value = self.eval_enum_const_integer(expr)? as i32;
                Ok(ConstValue::I32(value).cast_to(target).to_i128())
            }
            ast::Expr::Binary {
                op: ast::BinaryOp::And,
                left,
                right,
            } => {
                if self.eval_enum_const_integer(left)? == 0 {
                    Ok(0)
                } else {
                    Ok(i128::from(self.eval_enum_const_integer(right)? != 0))
                }
            }
            ast::Expr::Binary {
                op: ast::BinaryOp::Or,
                left,
                right,
            } => {
                if self.eval_enum_const_integer(left)? != 0 {
                    Ok(1)
                } else {
                    Ok(i128::from(self.eval_enum_const_integer(right)? != 0))
                }
            }
            ast::Expr::Binary { op, left, right } => {
                let lhs = self.eval_enum_const_integer(left)?;
                let rhs = self.eval_enum_const_integer(right)?;
                eval_enum_const_binary(*op, lhs, rhs)
            }
            ast::Expr::Conditional {
                cond,
                then_expr,
                else_expr,
            } => {
                if self.eval_enum_const_integer(cond)? != 0 {
                    self.eval_enum_const_integer(then_expr)
                } else {
                    self.eval_enum_const_integer(else_expr)
                }
            }
            ast::Expr::LValue(_)
            | ast::Expr::Call { .. }
            | ast::Expr::Assign { .. }
            | ast::Expr::Update { .. } => Err(CompileError::new("expression is not a constant")),
        }
    }

    fn eval_enum_integer_literal(&self, text: &str) -> Result<i128, CompileError> {
        if self.type_features.contains(TypeFeature::ScalarIntegers) {
            return Ok(self.parse_integer_literal(text)?.1.to_i128());
        }
        let literal = parse_c_integer_literal(text)?;
        if literal.suffix.has_suffix() {
            return Err(CompileError::new(
                "integer literal suffix requires type feature 'scalar-integers'",
            ));
        }
        i128::try_from(literal.value).map_err(|_| {
            CompileError::new(format!(
                "integer literal '{text}' exceeds signed integer range"
            ))
        })
    }

    fn enum_const_expr_contains_float(&self, expr: &ast::Expr) -> Result<bool, CompileError> {
        match expr {
            ast::Expr::Float(_) => Ok(true),
            ast::Expr::LValue(lvalue)
                if lvalue.indices.is_empty() && lvalue.projections.is_empty() =>
            {
                let Some(id) = self.scopes.resolve(&lvalue.name) else {
                    return Err(CompileError::new(format!(
                        "'{}' is not a known constant",
                        lvalue.name
                    )));
                };
                Ok(self
                    .symbol(id)?
                    .const_value
                    .is_some_and(|value| matches!(value.ty(), ScalarType::F32 | ScalarType::F64)))
            }
            ast::Expr::Unary { expr, .. } => self.enum_const_expr_contains_float(expr),
            ast::Expr::Cast { target, expr } => Ok(matches!(
                self.explicit_cast_target(target)?,
                ScalarType::F32 | ScalarType::F64
            ) || self
                .enum_const_expr_contains_float(expr)?),
            ast::Expr::Binary { left, right, .. } => Ok(self
                .enum_const_expr_contains_float(left)?
                || self.enum_const_expr_contains_float(right)?),
            ast::Expr::Conditional {
                cond,
                then_expr,
                else_expr,
            } => Ok(self.enum_const_expr_contains_float(cond)?
                || self.enum_const_expr_contains_float(then_expr)?
                || self.enum_const_expr_contains_float(else_expr)?),
            ast::Expr::Int(_)
            | ast::Expr::LValue(_)
            | ast::Expr::Call { .. }
            | ast::Expr::Assign { .. }
            | ast::Expr::Update { .. } => Ok(false),
        }
    }
}

impl Default for HirBuilder {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Clone, Copy)]
enum RuntimeBuiltin {
    GetInt,
    GetCh,
    GetFloat,
    GetArray,
    GetFArray,
    PutInt,
    PutCh,
    PutFloat,
    PutArray,
    PutFArray,
    StartTime,
    StopTime,
}

const SYSY2022_BUILTINS: &[RuntimeBuiltin] = &[
    RuntimeBuiltin::GetInt,
    RuntimeBuiltin::GetCh,
    RuntimeBuiltin::GetFloat,
    RuntimeBuiltin::GetArray,
    RuntimeBuiltin::GetFArray,
    RuntimeBuiltin::PutInt,
    RuntimeBuiltin::PutCh,
    RuntimeBuiltin::PutFloat,
    RuntimeBuiltin::PutArray,
    RuntimeBuiltin::PutFArray,
    RuntimeBuiltin::StartTime,
    RuntimeBuiltin::StopTime,
];

// CommonC is a source-language profile for the same SysY runtime target. Keep
// its catalog separate so either profile can evolve without silently changing
// the other profile's source-visible runtime ABI.
const COMMON_C_BUILTINS: &[RuntimeBuiltin] = &[
    RuntimeBuiltin::GetInt,
    RuntimeBuiltin::GetCh,
    RuntimeBuiltin::GetFloat,
    RuntimeBuiltin::GetArray,
    RuntimeBuiltin::GetFArray,
    RuntimeBuiltin::PutInt,
    RuntimeBuiltin::PutCh,
    RuntimeBuiltin::PutFloat,
    RuntimeBuiltin::PutArray,
    RuntimeBuiltin::PutFArray,
    RuntimeBuiltin::StartTime,
    RuntimeBuiltin::StopTime,
];

fn builtin_catalog(profile: ast::LanguageProfile) -> &'static [RuntimeBuiltin] {
    match profile {
        ast::LanguageProfile::SysY2022 => SYSY2022_BUILTINS,
        ast::LanguageProfile::CommonC => COMMON_C_BUILTINS,
    }
}

impl RuntimeBuiltin {
    fn signature(self) -> (&'static str, HirType, Vec<ParamSig>, bool) {
        match self {
            Self::GetInt => ("getint", HirType::I32, Vec::new(), false),
            Self::GetCh => ("getch", HirType::I32, Vec::new(), false),
            Self::GetFloat => ("getfloat", HirType::F32, Vec::new(), false),
            Self::GetArray => (
                "getarray",
                HirType::I32,
                vec![ParamSig::array(ScalarType::I32, Vec::new())],
                true,
            ),
            Self::GetFArray => (
                "getfarray",
                HirType::I32,
                vec![ParamSig::array(ScalarType::F32, Vec::new())],
                true,
            ),
            Self::PutInt => (
                "putint",
                HirType::I32,
                vec![ParamSig::scalar(HirType::I32)],
                false,
            ),
            Self::PutCh => (
                "putch",
                HirType::I32,
                vec![ParamSig::scalar(HirType::I32)],
                false,
            ),
            Self::PutFloat => (
                "putfloat",
                HirType::I32,
                vec![ParamSig::scalar(HirType::F32)],
                false,
            ),
            Self::PutArray => (
                "putarray",
                HirType::I32,
                vec![
                    ParamSig::scalar(HirType::I32),
                    ParamSig::array(ScalarType::I32, Vec::new()),
                ],
                false,
            ),
            Self::PutFArray => (
                "putfarray",
                HirType::I32,
                vec![
                    ParamSig::scalar(HirType::I32),
                    ParamSig::array(ScalarType::F32, Vec::new()),
                ],
                false,
            ),
            Self::StartTime => (
                "starttime",
                HirType::Void,
                vec![ParamSig::scalar(HirType::I32)],
                false,
            ),
            Self::StopTime => (
                "stoptime",
                HirType::Void,
                vec![ParamSig::scalar(HirType::I32)],
                false,
            ),
        }
    }
}

struct SymbolSpec {
    name: String,
    kind: SymbolKind,
    ty: HirType,
    array: Option<ArrayType>,
    is_const: bool,
    const_value: Option<ConstValue>,
    signature: Option<FunctionSig>,
    common_c_signature: Option<TypeId>,
}

struct CommonCFunctionInfo {
    name: String,
    function_ty: TypeId,
    signature: FunctionSig,
    params: Vec<CommonCParamInfo>,
}

struct CommonCParamInfo {
    name: String,
    sig: ParamSig,
    ty: TypeId,
}

fn nested_init_dims(dims: &[usize]) -> &[usize] {
    if dims.is_empty() { dims } else { &dims[1..] }
}

fn type_context_error(error: TypeContextError) -> CompileError {
    CompileError::new(format!("internal error: invalid HIR type context: {error}"))
}

const fn rvv_element_scalar(element: VectorElementType) -> ScalarType {
    match element {
        VectorElementType::I8 => ScalarType::CInteger(CIntegerKind::Char(IntSign::Signed)),
        VectorElementType::I16 => ScalarType::CInteger(CIntegerKind::Short(IntSign::Signed)),
        VectorElementType::I32 => ScalarType::I32,
        VectorElementType::I64 => ScalarType::CInteger(CIntegerKind::Long(IntSign::Signed)),
    }
}

fn map_binary_op(op: ast::BinaryOp) -> HirBinaryOp {
    match op {
        ast::BinaryOp::Or => HirBinaryOp::Or,
        ast::BinaryOp::And => HirBinaryOp::And,
        ast::BinaryOp::BitOr => HirBinaryOp::BitOr,
        ast::BinaryOp::BitXor => HirBinaryOp::BitXor,
        ast::BinaryOp::BitAnd => HirBinaryOp::BitAnd,
        ast::BinaryOp::Eq => HirBinaryOp::Eq,
        ast::BinaryOp::Ne => HirBinaryOp::Ne,
        ast::BinaryOp::Lt => HirBinaryOp::Lt,
        ast::BinaryOp::Le => HirBinaryOp::Le,
        ast::BinaryOp::Gt => HirBinaryOp::Gt,
        ast::BinaryOp::Ge => HirBinaryOp::Ge,
        ast::BinaryOp::Add => HirBinaryOp::Add,
        ast::BinaryOp::Sub => HirBinaryOp::Sub,
        ast::BinaryOp::Shl => HirBinaryOp::Shl,
        ast::BinaryOp::Shr => HirBinaryOp::Shr,
        ast::BinaryOp::Mul => HirBinaryOp::Mul,
        ast::BinaryOp::Div => HirBinaryOp::Div,
        ast::BinaryOp::Rem => HirBinaryOp::Rem,
    }
}

fn map_assign_op(op: ast::AssignOp) -> Result<HirBinaryOp, CompileError> {
    match op {
        ast::AssignOp::Assign => Err(CompileError::new(
            "internal error: plain assignment has no binary operator",
        )),
        ast::AssignOp::Add => Ok(HirBinaryOp::Add),
        ast::AssignOp::Sub => Ok(HirBinaryOp::Sub),
        ast::AssignOp::Mul => Ok(HirBinaryOp::Mul),
        ast::AssignOp::Div => Ok(HirBinaryOp::Div),
        ast::AssignOp::Rem => Ok(HirBinaryOp::Rem),
        ast::AssignOp::BitAnd => Ok(HirBinaryOp::BitAnd),
        ast::AssignOp::BitOr => Ok(HirBinaryOp::BitOr),
        ast::AssignOp::BitXor => Ok(HirBinaryOp::BitXor),
        ast::AssignOp::Shl => Ok(HirBinaryOp::Shl),
        ast::AssignOp::Shr => Ok(HirBinaryOp::Shr),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum IntegerLiteralBase {
    Decimal,
    Octal,
    Hex,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct IntegerLiteralSuffix {
    unsigned: bool,
    long_count: u8,
}

impl IntegerLiteralSuffix {
    const fn has_suffix(self) -> bool {
        self.unsigned || self.long_count != 0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ParsedIntegerLiteral {
    value: u128,
    base: IntegerLiteralBase,
    suffix: IntegerLiteralSuffix,
}

fn parse_c_integer_literal(text: &str) -> Result<ParsedIntegerLiteral, CompileError> {
    let (base, digits_start, radix) = if text.starts_with("0x") || text.starts_with("0X") {
        (IntegerLiteralBase::Hex, 2usize, 16u32)
    } else if text.len() > 1 && text.starts_with('0') {
        (IntegerLiteralBase::Octal, 0usize, 8u32)
    } else {
        (IntegerLiteralBase::Decimal, 0usize, 10u32)
    };
    let bytes = text.as_bytes();
    let mut digits_end = digits_start;
    while digits_end < bytes.len() && digit_value(bytes[digits_end]).is_some_and(|d| d < radix) {
        digits_end += 1;
    }
    if digits_end == digits_start {
        return Err(CompileError::new(format!(
            "invalid integer literal '{text}'"
        )));
    }
    if digits_end < bytes.len() {
        let ch = bytes[digits_end];
        if !matches!(ch, b'u' | b'U' | b'l' | b'L') {
            return Err(CompileError::new(format!(
                "invalid integer literal '{text}'"
            )));
        }
    }
    let digits = &text[digits_start..digits_end];
    let value = u128::from_str_radix(digits, radix)
        .map_err(|_| CompileError::new(format!("integer literal '{text}' is too large")))?;
    let suffix = parse_integer_suffix(&text[digits_end..])?;
    Ok(ParsedIntegerLiteral {
        value,
        base,
        suffix,
    })
}

fn parse_integer_suffix(suffix: &str) -> Result<IntegerLiteralSuffix, CompileError> {
    let mut rest = suffix;
    let mut unsigned = false;
    let mut long_count = 0u8;
    while !rest.is_empty() {
        if let Some(next) = rest.strip_prefix('u').or_else(|| rest.strip_prefix('U')) {
            if unsigned {
                return Err(CompileError::new(
                    "duplicate unsigned integer literal suffix",
                ));
            }
            unsigned = true;
            rest = next;
            continue;
        }
        if rest.len() >= 2 && rest[..2].chars().all(|ch| matches!(ch, 'l' | 'L')) {
            if long_count != 0 {
                return Err(CompileError::new("duplicate long integer literal suffix"));
            }
            long_count = 2;
            rest = &rest[2..];
            continue;
        }
        if let Some(next) = rest.strip_prefix('l').or_else(|| rest.strip_prefix('L')) {
            if long_count != 0 {
                return Err(CompileError::new("duplicate long integer literal suffix"));
            }
            long_count = 1;
            rest = next;
            continue;
        }
        return Err(CompileError::new("invalid integer literal suffix"));
    }
    Ok(IntegerLiteralSuffix {
        unsigned,
        long_count,
    })
}

fn digit_value(ch: u8) -> Option<u32> {
    match ch {
        b'0'..=b'9' => Some(u32::from(ch - b'0')),
        b'a'..=b'f' => Some(u32::from(ch - b'a') + 10),
        b'A'..=b'F' => Some(u32::from(ch - b'A') + 10),
        _ => None,
    }
}

fn choose_integer_literal_type(literal: &ParsedIntegerLiteral) -> Option<ScalarType> {
    integer_literal_candidates(literal)
        .into_iter()
        .find(|ty| integer_literal_fits(literal.value, *ty))
}

fn const_value_bytes(value: ConstValue, ty: ScalarType) -> Vec<u8> {
    let cast = value.cast_to(ty);
    let bits = cast.to_u64_bits();
    let width = ty.storage_bytes() as usize;
    bits.to_le_bytes()[..width].to_vec()
}

fn integer_literal_candidates(literal: &ParsedIntegerLiteral) -> Vec<ScalarType> {
    let int = ScalarType::I32;
    let uint = ScalarType::CInteger(CIntegerKind::Int(IntSign::Unsigned));
    let long = ScalarType::CInteger(CIntegerKind::Long(IntSign::Signed));
    let ulong = ScalarType::CInteger(CIntegerKind::Long(IntSign::Unsigned));
    let long_long = ScalarType::CInteger(CIntegerKind::LongLong(IntSign::Signed));
    let ulong_long = ScalarType::CInteger(CIntegerKind::LongLong(IntSign::Unsigned));
    match (
        literal.suffix.unsigned,
        literal.suffix.long_count,
        literal.base,
    ) {
        (false, 0, IntegerLiteralBase::Decimal) => vec![int, long, long_long],
        (false, 0, _) => vec![int, uint, long, ulong, long_long, ulong_long],
        (true, 0, _) => vec![uint, ulong, ulong_long],
        (false, 1, IntegerLiteralBase::Decimal) => vec![long, long_long],
        (false, 1, _) => vec![long, ulong, long_long, ulong_long],
        (true, 1, _) => vec![ulong, ulong_long],
        (false, 2, IntegerLiteralBase::Decimal) => vec![long_long],
        (false, 2, _) => vec![long_long, ulong_long],
        (true, 2, _) => vec![ulong_long],
        (_, _, _) => Vec::new(),
    }
}

fn integer_literal_fits(value: u128, ty: ScalarType) -> bool {
    match ty {
        ScalarType::I32 => value <= i32::MAX as u128,
        ScalarType::F32 | ScalarType::F64 => false,
        ScalarType::CInteger(kind) if kind.is_signed() => value <= signed_integer_max(kind),
        ScalarType::CInteger(kind) => value <= unsigned_integer_max(kind),
    }
}

fn signed_integer_max(kind: CIntegerKind) -> u128 {
    (1u128 << (kind.bits() - 1)) - 1
}

fn unsigned_integer_max(kind: CIntegerKind) -> u128 {
    if kind.bits() == 64 {
        u128::from(u64::MAX)
    } else {
        (1u128 << kind.bits()) - 1
    }
}

fn eval_const_binary(
    op: ast::BinaryOp,
    lhs: ConstValue,
    rhs: ConstValue,
    strict_signed_int_overflow: bool,
) -> Result<ConstValue, CompileError> {
    let use_f64 = lhs.ty() == ScalarType::F64 || rhs.ty() == ScalarType::F64;
    let use_float = use_f64 || lhs.ty() == ScalarType::F32 || rhs.ty() == ScalarType::F32;
    Ok(match op {
        ast::BinaryOp::Or => ConstValue::I32(i32::from(lhs.is_true() || rhs.is_true())),
        ast::BinaryOp::And => ConstValue::I32(i32::from(lhs.is_true() && rhs.is_true())),
        ast::BinaryOp::BitOr
        | ast::BinaryOp::BitXor
        | ast::BinaryOp::BitAnd
        | ast::BinaryOp::Shl
        | ast::BinaryOp::Shr
            if use_float =>
        {
            return Err(CompileError::new(
                "bitwise and shift operators require integer constants",
            ));
        }
        ast::BinaryOp::Eq if use_float => ConstValue::I32(i32::from(lhs.to_f64() == rhs.to_f64())),
        ast::BinaryOp::Ne if use_float => ConstValue::I32(i32::from(lhs.to_f64() != rhs.to_f64())),
        ast::BinaryOp::Lt if use_float => ConstValue::I32(i32::from(lhs.to_f64() < rhs.to_f64())),
        ast::BinaryOp::Le if use_float => ConstValue::I32(i32::from(lhs.to_f64() <= rhs.to_f64())),
        ast::BinaryOp::Gt if use_float => ConstValue::I32(i32::from(lhs.to_f64() > rhs.to_f64())),
        ast::BinaryOp::Ge if use_float => ConstValue::I32(i32::from(lhs.to_f64() >= rhs.to_f64())),
        ast::BinaryOp::Add if use_f64 => ConstValue::F64((lhs.to_f64() + rhs.to_f64()).to_bits()),
        ast::BinaryOp::Sub if use_f64 => ConstValue::F64((lhs.to_f64() - rhs.to_f64()).to_bits()),
        ast::BinaryOp::Mul if use_f64 => ConstValue::F64((lhs.to_f64() * rhs.to_f64()).to_bits()),
        ast::BinaryOp::Div if use_f64 => ConstValue::F64((lhs.to_f64() / rhs.to_f64()).to_bits()),
        ast::BinaryOp::Add if use_float => ConstValue::F32((lhs.to_f32() + rhs.to_f32()).to_bits()),
        ast::BinaryOp::Sub if use_float => ConstValue::F32((lhs.to_f32() - rhs.to_f32()).to_bits()),
        ast::BinaryOp::Mul if use_float => ConstValue::F32((lhs.to_f32() * rhs.to_f32()).to_bits()),
        ast::BinaryOp::Div if use_float => ConstValue::F32((lhs.to_f32() / rhs.to_f32()).to_bits()),
        ast::BinaryOp::Eq
        | ast::BinaryOp::Ne
        | ast::BinaryOp::Lt
        | ast::BinaryOp::Le
        | ast::BinaryOp::Gt
        | ast::BinaryOp::Ge
        | ast::BinaryOp::Add
        | ast::BinaryOp::Sub
        | ast::BinaryOp::Mul
        | ast::BinaryOp::Div
        | ast::BinaryOp::Rem
        | ast::BinaryOp::BitAnd
        | ast::BinaryOp::BitOr
        | ast::BinaryOp::BitXor
        | ast::BinaryOp::Shl
        | ast::BinaryOp::Shr => {
            eval_integer_const_binary(op, lhs, rhs, strict_signed_int_overflow)?
        }
    })
}

fn eval_integer_const_binary(
    op: ast::BinaryOp,
    lhs: ConstValue,
    rhs: ConstValue,
    strict_signed_int_overflow: bool,
) -> Result<ConstValue, CompileError> {
    if matches!(op, ast::BinaryOp::Shl | ast::BinaryOp::Shr) {
        let lhs_ty = const_integer_promotion(lhs.ty());
        let rhs_ty = const_integer_promotion(rhs.ty());
        return eval_integer_shift_const(
            op,
            lhs.cast_to(lhs_ty),
            rhs.cast_to(rhs_ty),
            strict_signed_int_overflow,
        );
    }
    let result_ty = const_usual_arithmetic_type(lhs.ty(), rhs.ty());
    let lhs = lhs.cast_to(result_ty);
    let rhs = rhs.cast_to(result_ty);
    let signed = const_integer_signed(result_ty);
    let result = if signed {
        eval_signed_integer_const_binary(
            op,
            lhs.to_i128(),
            rhs.to_i128(),
            result_ty,
            strict_signed_int_overflow,
        )?
    } else {
        eval_unsigned_integer_const_binary(op, lhs.to_u128(), rhs.to_u128(), result_ty)?
    };
    Ok(result)
}

fn eval_integer_shift_const(
    op: ast::BinaryOp,
    lhs: ConstValue,
    rhs: ConstValue,
    strict_signed_int_overflow: bool,
) -> Result<ConstValue, CompileError> {
    let ty = lhs.ty();
    let width = const_integer_bits(ty);
    let shift = rhs.to_u128();
    if shift >= u128::from(width) {
        return Err(CompileError::new(
            "shift count in constant expression exceeds operand width",
        ));
    }
    let shift = shift as u32;
    if op == ast::BinaryOp::Shl {
        if const_checked_signed_integer(ty, strict_signed_int_overflow) {
            let lhs_value = lhs.to_i128();
            if lhs_value < 0 {
                return Err(CompileError::new(
                    "signed left shift of negative constant expression",
                ));
            }
            let shifted = lhs_value
                .checked_shl(shift)
                .ok_or_else(signed_const_overflow)?;
            if !signed_value_fits(shifted, ty) {
                return Err(signed_const_overflow());
            }
            return Ok(integer_const_from_i128(shifted, ty));
        }
        return Ok(ConstValue::Integer {
            bits: lhs.to_u64_bits().wrapping_shl(shift),
            ty,
        }
        .cast_to(ty));
    }
    if const_integer_signed(ty) {
        Ok(integer_const_from_i128(lhs.to_i128() >> shift, ty))
    } else {
        Ok(ConstValue::Integer {
            bits: lhs.to_u64_bits().wrapping_shr(shift),
            ty,
        }
        .cast_to(ty))
    }
}

fn eval_signed_integer_const_binary(
    op: ast::BinaryOp,
    lhs: i128,
    rhs: i128,
    ty: ScalarType,
    strict_signed_int_overflow: bool,
) -> Result<ConstValue, CompileError> {
    Ok(match op {
        ast::BinaryOp::Eq => ConstValue::I32(i32::from(lhs == rhs)),
        ast::BinaryOp::Ne => ConstValue::I32(i32::from(lhs != rhs)),
        ast::BinaryOp::Lt => ConstValue::I32(i32::from(lhs < rhs)),
        ast::BinaryOp::Le => ConstValue::I32(i32::from(lhs <= rhs)),
        ast::BinaryOp::Gt => ConstValue::I32(i32::from(lhs > rhs)),
        ast::BinaryOp::Ge => ConstValue::I32(i32::from(lhs >= rhs)),
        ast::BinaryOp::Div | ast::BinaryOp::Rem if rhs == 0 => {
            return Err(CompileError::new("division by zero in constant expression"));
        }
        ast::BinaryOp::Add if const_checked_signed_integer(ty, strict_signed_int_overflow) => {
            checked_signed_integer_const(lhs.checked_add(rhs), ty)?
        }
        ast::BinaryOp::Sub if const_checked_signed_integer(ty, strict_signed_int_overflow) => {
            checked_signed_integer_const(lhs.checked_sub(rhs), ty)?
        }
        ast::BinaryOp::Mul if const_checked_signed_integer(ty, strict_signed_int_overflow) => {
            checked_signed_integer_const(lhs.checked_mul(rhs), ty)?
        }
        ast::BinaryOp::Div if const_checked_signed_integer(ty, strict_signed_int_overflow) => {
            checked_signed_integer_const(lhs.checked_div(rhs), ty)?
        }
        ast::BinaryOp::Rem if const_checked_signed_integer(ty, strict_signed_int_overflow) => {
            checked_signed_integer_const(lhs.checked_rem(rhs), ty)?
        }
        ast::BinaryOp::Add => integer_const_from_i128(lhs.wrapping_add(rhs), ty),
        ast::BinaryOp::Sub => integer_const_from_i128(lhs.wrapping_sub(rhs), ty),
        ast::BinaryOp::Mul => integer_const_from_i128(lhs.wrapping_mul(rhs), ty),
        ast::BinaryOp::Div => integer_const_from_i128(lhs.wrapping_div(rhs), ty),
        ast::BinaryOp::Rem => integer_const_from_i128(lhs.wrapping_rem(rhs), ty),
        ast::BinaryOp::BitAnd => integer_const_from_u128(lhs as u128 & rhs as u128, ty),
        ast::BinaryOp::BitOr => integer_const_from_u128(lhs as u128 | rhs as u128, ty),
        ast::BinaryOp::BitXor => integer_const_from_u128(lhs as u128 ^ rhs as u128, ty),
        _ => {
            return Err(CompileError::new(
                "invalid integer constant binary operator",
            ));
        }
    })
}

fn eval_unsigned_integer_const_binary(
    op: ast::BinaryOp,
    lhs: u128,
    rhs: u128,
    ty: ScalarType,
) -> Result<ConstValue, CompileError> {
    Ok(match op {
        ast::BinaryOp::Eq => ConstValue::I32(i32::from(lhs == rhs)),
        ast::BinaryOp::Ne => ConstValue::I32(i32::from(lhs != rhs)),
        ast::BinaryOp::Lt => ConstValue::I32(i32::from(lhs < rhs)),
        ast::BinaryOp::Le => ConstValue::I32(i32::from(lhs <= rhs)),
        ast::BinaryOp::Gt => ConstValue::I32(i32::from(lhs > rhs)),
        ast::BinaryOp::Ge => ConstValue::I32(i32::from(lhs >= rhs)),
        ast::BinaryOp::Div | ast::BinaryOp::Rem if rhs == 0 => {
            return Err(CompileError::new("division by zero in constant expression"));
        }
        ast::BinaryOp::Add => integer_const_from_u128(lhs.wrapping_add(rhs), ty),
        ast::BinaryOp::Sub => integer_const_from_u128(lhs.wrapping_sub(rhs), ty),
        ast::BinaryOp::Mul => integer_const_from_u128(lhs.wrapping_mul(rhs), ty),
        ast::BinaryOp::Div => integer_const_from_u128(lhs / rhs, ty),
        ast::BinaryOp::Rem => integer_const_from_u128(lhs % rhs, ty),
        ast::BinaryOp::BitAnd => integer_const_from_u128(lhs & rhs, ty),
        ast::BinaryOp::BitOr => integer_const_from_u128(lhs | rhs, ty),
        ast::BinaryOp::BitXor => integer_const_from_u128(lhs ^ rhs, ty),
        _ => {
            return Err(CompileError::new(
                "invalid integer constant binary operator",
            ));
        }
    })
}

fn integer_const_from_i128(value: i128, ty: ScalarType) -> ConstValue {
    integer_const_from_u128(value as u128, ty)
}

fn integer_const_from_u128(value: u128, ty: ScalarType) -> ConstValue {
    ConstValue::Integer {
        bits: value as u64,
        ty,
    }
    .cast_to(ty)
}

fn checked_signed_integer_const(
    value: Option<i128>,
    ty: ScalarType,
) -> Result<ConstValue, CompileError> {
    let value = value.ok_or_else(signed_const_overflow)?;
    if !signed_value_fits(value, ty) {
        return Err(signed_const_overflow());
    }
    Ok(integer_const_from_i128(value, ty))
}

fn signed_const_overflow() -> CompileError {
    CompileError::new("signed integer constant expression overflows")
}

fn const_c_integer_signed(ty: ScalarType) -> bool {
    matches!(ty, ScalarType::CInteger(kind) if kind.is_signed())
}

fn const_checked_signed_integer(ty: ScalarType, strict_signed_int_overflow: bool) -> bool {
    const_c_integer_signed(ty) || (strict_signed_int_overflow && ty == ScalarType::I32)
}

fn signed_value_fits(value: i128, ty: ScalarType) -> bool {
    value >= signed_min(ty) && value <= signed_max(ty)
}

fn signed_min(ty: ScalarType) -> i128 {
    let bits = const_integer_bits(ty);
    -(1i128 << u32::from(bits - 1))
}

fn signed_max(ty: ScalarType) -> i128 {
    let bits = const_integer_bits(ty);
    (1i128 << u32::from(bits - 1)) - 1
}

fn const_usual_arithmetic_type(lhs: ScalarType, rhs: ScalarType) -> ScalarType {
    let lhs = const_integer_promotion(lhs);
    let rhs = const_integer_promotion(rhs);
    if lhs == rhs {
        return lhs;
    }
    let Some(lhs_kind) = scalar_integer_kind(lhs) else {
        return ScalarType::I32;
    };
    let Some(rhs_kind) = scalar_integer_kind(rhs) else {
        return ScalarType::I32;
    };
    let result = if lhs_kind.is_signed() == rhs_kind.is_signed() {
        if lhs_kind.rank() >= rhs_kind.rank() {
            lhs_kind
        } else {
            rhs_kind
        }
    } else {
        let (signed, unsigned) = if lhs_kind.is_signed() {
            (lhs_kind, rhs_kind)
        } else {
            (rhs_kind, lhs_kind)
        };
        if unsigned.rank() >= signed.rank() {
            unsigned
        } else if signed.bits() > unsigned.bits() {
            signed
        } else {
            signed.unsigned_variant()
        }
    };
    scalar_from_const_integer_kind(result)
}

fn const_binary_arithmetic_type(
    op: ast::BinaryOp,
    lhs: ScalarType,
    rhs: ScalarType,
) -> Result<ScalarType, CompileError> {
    let has_f64 = lhs == ScalarType::F64 || rhs == ScalarType::F64;
    let has_float = has_f64 || lhs == ScalarType::F32 || rhs == ScalarType::F32;
    Ok(match op {
        ast::BinaryOp::Or
        | ast::BinaryOp::And
        | ast::BinaryOp::Eq
        | ast::BinaryOp::Ne
        | ast::BinaryOp::Lt
        | ast::BinaryOp::Le
        | ast::BinaryOp::Gt
        | ast::BinaryOp::Ge => ScalarType::I32,
        ast::BinaryOp::Shl | ast::BinaryOp::Shr if has_float => {
            return Err(CompileError::new(
                "shift operators require integer constants",
            ));
        }
        ast::BinaryOp::Shl | ast::BinaryOp::Shr => const_integer_promotion(lhs),
        ast::BinaryOp::Rem if has_float => {
            return Err(CompileError::new(
                "remainder operator requires integer constants",
            ));
        }
        ast::BinaryOp::BitAnd | ast::BinaryOp::BitOr | ast::BinaryOp::BitXor if has_float => {
            return Err(CompileError::new(
                "bitwise operators require integer constants",
            ));
        }
        ast::BinaryOp::Add
        | ast::BinaryOp::Sub
        | ast::BinaryOp::Mul
        | ast::BinaryOp::Div
        | ast::BinaryOp::Rem
        | ast::BinaryOp::BitAnd
        | ast::BinaryOp::BitOr
        | ast::BinaryOp::BitXor => {
            if has_float {
                if has_f64 {
                    ScalarType::F64
                } else {
                    ScalarType::F32
                }
            } else {
                const_usual_arithmetic_type(lhs, rhs)
            }
        }
    })
}

fn const_conditional_arithmetic_type(lhs: ScalarType, rhs: ScalarType) -> ScalarType {
    if lhs == ScalarType::F64 || rhs == ScalarType::F64 {
        ScalarType::F64
    } else if lhs == ScalarType::F32 || rhs == ScalarType::F32 {
        ScalarType::F32
    } else {
        const_usual_arithmetic_type(lhs, rhs)
    }
}

fn const_integer_promotion(ty: ScalarType) -> ScalarType {
    match scalar_integer_kind(ty) {
        Some(kind) => scalar_from_const_integer_kind(kind.promoted()),
        None => ty,
    }
}

fn scalar_integer_kind(ty: ScalarType) -> Option<CIntegerKind> {
    match ty {
        ScalarType::I32 => Some(CIntegerKind::Int(IntSign::Signed)),
        ScalarType::CInteger(kind) => Some(kind),
        ScalarType::F32 | ScalarType::F64 => None,
    }
}

fn scalar_from_const_integer_kind(kind: CIntegerKind) -> ScalarType {
    if kind == CIntegerKind::Int(IntSign::Signed) {
        ScalarType::I32
    } else {
        ScalarType::CInteger(kind)
    }
}

fn const_integer_signed(ty: ScalarType) -> bool {
    scalar_integer_kind(ty).is_none_or(CIntegerKind::is_signed)
}

fn const_integer_bits(ty: ScalarType) -> u8 {
    scalar_integer_kind(ty)
        .map(CIntegerKind::bits)
        .unwrap_or(32)
}

fn eval_enum_const_binary(op: ast::BinaryOp, lhs: i128, rhs: i128) -> Result<i128, CompileError> {
    match op {
        ast::BinaryOp::Or => Ok(i128::from(lhs != 0 || rhs != 0)),
        ast::BinaryOp::And => Ok(i128::from(lhs != 0 && rhs != 0)),
        ast::BinaryOp::Eq => Ok(i128::from(lhs == rhs)),
        ast::BinaryOp::Ne => Ok(i128::from(lhs != rhs)),
        ast::BinaryOp::Lt => Ok(i128::from(lhs < rhs)),
        ast::BinaryOp::Le => Ok(i128::from(lhs <= rhs)),
        ast::BinaryOp::Gt => Ok(i128::from(lhs > rhs)),
        ast::BinaryOp::Ge => Ok(i128::from(lhs >= rhs)),
        ast::BinaryOp::Add => lhs.checked_add(rhs).ok_or_else(enum_const_overflow),
        ast::BinaryOp::Sub => lhs.checked_sub(rhs).ok_or_else(enum_const_overflow),
        ast::BinaryOp::Mul => lhs.checked_mul(rhs).ok_or_else(enum_const_overflow),
        ast::BinaryOp::Div => {
            if rhs == 0 {
                return Err(CompileError::new("division by zero in constant expression"));
            }
            lhs.checked_div(rhs).ok_or_else(enum_const_overflow)
        }
        ast::BinaryOp::Rem => {
            if rhs == 0 {
                return Err(CompileError::new(
                    "remainder by zero in constant expression",
                ));
            }
            lhs.checked_rem(rhs).ok_or_else(enum_const_overflow)
        }
        ast::BinaryOp::BitAnd | ast::BinaryOp::BitOr | ast::BinaryOp::BitXor => {
            let lhs = i32::try_from(lhs).map_err(|_| {
                CompileError::new("enum value exceeds the current signed int ABI range")
            })?;
            let rhs = i32::try_from(rhs).map_err(|_| {
                CompileError::new("enum value exceeds the current signed int ABI range")
            })?;
            let value = match op {
                ast::BinaryOp::BitAnd => lhs & rhs,
                ast::BinaryOp::BitOr => lhs | rhs,
                ast::BinaryOp::BitXor => lhs ^ rhs,
                _ => {
                    return Err(CompileError::new(
                        "internal error: non-bitwise enum operator reached bitwise evaluator",
                    ));
                }
            };
            Ok(i128::from(value))
        }
        ast::BinaryOp::Shl | ast::BinaryOp::Shr => {
            if !(0..32).contains(&rhs) {
                return Err(CompileError::new(
                    "shift count in constant expression must be between 0 and 31",
                ));
            }
            let shift = u32::try_from(rhs).map_err(|_| {
                CompileError::new("shift count in constant expression must be between 0 and 31")
            })?;
            let value = if op == ast::BinaryOp::Shl {
                lhs.checked_shl(shift).ok_or_else(enum_const_overflow)?
            } else {
                let lhs = i32::try_from(lhs).map_err(|_| {
                    CompileError::new("enum value exceeds the current signed int ABI range")
                })?;
                i128::from(lhs.checked_shr(shift).ok_or_else(enum_const_overflow)?)
            };
            Ok(value)
        }
    }
}

fn enum_const_overflow() -> CompileError {
    CompileError::new("enum constant expression overflows signed integer range")
}

fn parse_f32_literal(text: &str) -> Result<f32, CompileError> {
    let lower = text.to_ascii_lowercase();
    if lower.starts_with("0x") {
        Ok(f32::from_bits(
            parse_hex_float_literal_bits(&lower, 24, -126, 127, 127, 149)? as u32,
        ))
    } else {
        text.parse::<f32>()
            .map_err(|_| CompileError::new(format!("invalid float literal '{text}'")))
    }
}

fn parse_f64_literal(text: &str) -> Result<f64, CompileError> {
    let lower = text.to_ascii_lowercase();
    if lower.starts_with("0x") {
        Ok(f64::from_bits(parse_hex_float_literal_bits(
            &lower, 53, -1022, 1023, 1023, 1074,
        )?))
    } else {
        text.parse::<f64>()
            .map_err(|_| CompileError::new(format!("invalid double literal '{text}'")))
    }
}

fn parse_hex_float_literal_bits(
    text: &str,
    precision: usize,
    min_normal_exponent: i128,
    max_exponent: i128,
    exponent_bias: i128,
    subnormal_shift: i128,
) -> Result<u64, CompileError> {
    let rest = text
        .strip_prefix("0x")
        .ok_or_else(|| CompileError::new(format!("invalid hexadecimal float literal '{text}'")))?;
    let (significand, exponent) = rest
        .split_once('p')
        .ok_or_else(|| CompileError::new(format!("invalid hexadecimal float literal '{text}'")))?;
    let exponent = parse_hex_float_exponent(exponent, text)?;
    let mut digits = Vec::new();
    let mut frac_digits = 0usize;
    let mut seen_dot = false;
    for ch in significand.chars() {
        if ch == '.' {
            if seen_dot {
                return Err(CompileError::new(format!(
                    "invalid hexadecimal float literal '{text}'"
                )));
            }
            seen_dot = true;
            continue;
        }
        let digit = ch.to_digit(16).ok_or_else(|| {
            CompileError::new(format!("invalid hexadecimal float literal '{text}'"))
        })?;
        digits.push(digit as u8);
        if seen_dot {
            frac_digits += 1;
        }
    }
    if digits.is_empty() {
        return Err(CompileError::new(format!(
            "invalid hexadecimal float literal '{text}'"
        )));
    }
    let Some(first_nonzero) = digits.iter().position(|digit| *digit != 0) else {
        return Ok(0);
    };
    let digits = &digits[first_nonzero..];
    let first_width = (u8::BITS - digits[0].leading_zeros()) as usize;
    let bit_length = (digits.len() - 1)
        .checked_mul(4)
        .and_then(|bits| bits.checked_add(first_width))
        .ok_or_else(|| CompileError::new("hexadecimal float literal is too long"))?;
    let fractional_bits = (frac_digits as i128).saturating_mul(4);
    let binary_exponent = exponent.saturating_sub(fractional_bits);
    let mut top_exponent = binary_exponent.saturating_add(bit_length as i128 - 1);

    // Keep the significand as an exact integer until the final IEEE-754
    // round-to-nearest, ties-to-even step. This avoids an intermediate f64.
    let fraction_bits = precision - 1;
    if top_exponent > max_exponent {
        return Ok(((max_exponent + exponent_bias + 1) as u64) << fraction_bits);
    }
    if top_exponent >= min_normal_exponent {
        let shift = bit_length as i128 - precision as i128;
        let mut rounded = round_hex_integer(digits, bit_length, shift);
        if rounded == 1u64 << precision {
            rounded >>= 1;
            top_exponent += 1;
            if top_exponent > max_exponent {
                return Ok(((max_exponent + exponent_bias + 1) as u64) << fraction_bits);
            }
        }
        let exponent_bits = ((top_exponent + exponent_bias) as u64) << fraction_bits;
        return Ok(exponent_bits | (rounded & ((1u64 << fraction_bits) - 1)));
    }

    let shift = binary_exponent
        .saturating_add(subnormal_shift)
        .saturating_neg();
    let rounded = round_hex_integer(digits, bit_length, shift);
    if rounded >= 1u64 << fraction_bits {
        Ok(1u64 << fraction_bits)
    } else {
        Ok(rounded)
    }
}

fn parse_hex_float_exponent(exponent: &str, literal: &str) -> Result<i128, CompileError> {
    let (negative, digits) = match exponent.as_bytes().first() {
        Some(b'+') => (false, &exponent[1..]),
        Some(b'-') => (true, &exponent[1..]),
        Some(_) => (false, exponent),
        None => {
            return Err(CompileError::new(format!(
                "invalid hexadecimal float literal '{literal}'"
            )));
        }
    };
    if digits.is_empty() || !digits.bytes().all(|digit| digit.is_ascii_digit()) {
        return Err(CompileError::new(format!(
            "invalid hexadecimal float literal '{literal}'"
        )));
    }
    let magnitude = digits.bytes().fold(0i128, |value, digit| {
        value
            .saturating_mul(10)
            .saturating_add(i128::from(digit - b'0'))
    });
    Ok(if negative { -magnitude } else { magnitude })
}

fn round_hex_integer(digits: &[u8], bit_length: usize, right_shift: i128) -> u64 {
    // Callers choose the shift so the rounded result occupies at most the
    // requested IEEE-754 significand width.
    if right_shift <= 0 {
        let left_shift = (-right_shift) as u32;
        let value = digits
            .iter()
            .fold(0u64, |value, digit| (value << 4) | u64::from(*digit));
        return value << left_shift;
    }
    if right_shift > bit_length as i128 {
        return 0;
    }
    let right_shift = right_shift as usize;
    let mut quotient = 0u64;
    for bit in (right_shift..bit_length).rev() {
        quotient = (quotient << 1) | u64::from(hex_integer_bit(digits, bit));
    }
    let round_bit = right_shift != 0 && hex_integer_bit(digits, right_shift - 1);
    let sticky = right_shift > 1 && any_hex_integer_bits_below(digits, right_shift - 1);
    if round_bit && (sticky || quotient & 1 != 0) {
        quotient += 1;
    }
    quotient
}

fn hex_integer_bit(digits: &[u8], bit: usize) -> bool {
    let digit = digits[digits.len() - 1 - bit / 4];
    digit & (1 << (bit % 4)) != 0
}

fn any_hex_integer_bits_below(digits: &[u8], bit_count: usize) -> bool {
    let full_digits = bit_count / 4;
    if digits[digits.len() - full_digits..]
        .iter()
        .any(|digit| *digit != 0)
    {
        return true;
    }
    let remaining = bit_count % 4;
    remaining != 0 && digits[digits.len() - 1 - full_digits] & ((1 << remaining) - 1) != 0
}

fn record_word_index(offset: u64) -> Result<usize, CompileError> {
    if offset % 4 != 0 {
        return Err(CompileError::new(
            "record member initializer is not representable by word storage",
        ));
    }
    usize::try_from(offset / 4)
        .map_err(|_| CompileError::new("record member offset overflows usize"))
}

fn bit_mask_i32(width: u8) -> i32 {
    if width >= 32 {
        -1
    } else {
        ((1u32 << u32::from(width)) - 1) as i32
    }
}
