use crate::error::CompileError;
use crate::frontend::ast::{
    AssignOp, BinaryOp, Block, BlockItem, CommonCDecl, CommonCDeclarator, CommonCEnumSpec,
    CommonCEnumVariant, CommonCFunction, CommonCFunctionDecl, CommonCFunctionParams,
    CommonCInitDeclarator, CommonCParam, CommonCRecordField, CommonCRecordKind, CommonCRecordSpec,
    CommonCStorage, CommonCTypeSpec, Decl, Expr, ForInit, Function, Init, Item, LValue,
    LValueProjection, Param, Program, Stmt, SwitchArm, SwitchLabel, Type, UnaryOp, UpdateOp,
    VarDef,
};
use crate::frontend::features::{CommonCFeature, CommonCFeatureSet};
use crate::frontend::lexer::{Lexer, Token, TokenKind};
use crate::frontend::type_spec::{
    ExecutableTypeSpec, TypeAliasBinding, TypeFeature, TypeFeatureSet, validate_type_configuration,
};
use crate::hir::types::{CIntegerKind, IntSign, RVV_BUILTIN_TYPE_NAMES};

use std::collections::BTreeMap;

pub use crate::frontend::ast::LanguageProfile;

pub struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    profile: LanguageProfile,
    common_c_features: CommonCFeatureSet,
    type_features: TypeFeatureSet,
    type_spec: Box<ExecutableTypeSpec>,
    ordinary_scopes: Vec<BTreeMap<String, OrdinaryName>>,
    tag_scopes: Vec<BTreeMap<String, CommonCTagKind>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OrdinaryName {
    Object,
    Function,
    Typedef,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CommonCTagKind {
    Struct,
    Union,
    Enum,
}

fn mark_reserved_type_alias_tokens(
    tokens: &mut [Token],
    type_spec: &ExecutableTypeSpec,
    type_features: TypeFeatureSet,
) {
    for token in tokens {
        let TokenKind::Ident(name) = &token.kind else {
            continue;
        };
        if type_spec
            .alias(name)
            .is_some_and(|alias| alias.binding() == TypeAliasBinding::Reserved)
            || (type_features.contains(TypeFeature::RvvVectorIntrinsics)
                && RVV_BUILTIN_TYPE_NAMES.contains(&name.as_str()))
        {
            token.kind = TokenKind::ReservedTypeAlias(name.clone());
        }
    }
}

impl Parser {
    pub fn new(source: &str) -> Result<Self, CompileError> {
        Self::new_with_profile(source, LanguageProfile::default())
    }

    pub fn new_with_profile(source: &str, profile: LanguageProfile) -> Result<Self, CompileError> {
        Self::new_with_profile_and_features(source, profile, CommonCFeatureSet::empty())
    }

    pub fn new_with_profile_and_features(
        source: &str,
        profile: LanguageProfile,
        common_c_features: CommonCFeatureSet,
    ) -> Result<Self, CompileError> {
        Self::new_with_profile_features_and_type_spec(
            source,
            profile,
            common_c_features,
            TypeFeatureSet::empty(),
            ExecutableTypeSpec::builtin(),
        )
    }

    pub fn new_with_profile_features_and_type_spec(
        source: &str,
        profile: LanguageProfile,
        common_c_features: CommonCFeatureSet,
        type_features: TypeFeatureSet,
        type_spec: ExecutableTypeSpec,
    ) -> Result<Self, CompileError> {
        common_c_features
            .validate_dependencies()
            .map_err(|error| CompileError::new(error.to_string()))?;
        if !profile.supports_common_c() && !common_c_features.list().is_empty() {
            return Err(CompileError::new(
                "CommonC features require the CommonC language profile",
            ));
        }
        validate_type_configuration(profile, type_features, &type_spec)
            .map_err(|error| CompileError::new(error.to_string()))?;
        let mut ordinary_scopes = vec![BTreeMap::new()];
        for alias in type_spec.aliases() {
            ordinary_scopes[0].insert(alias.name().to_string(), OrdinaryName::Typedef);
        }
        if type_features.contains(TypeFeature::RvvVectorIntrinsics) {
            for name in RVV_BUILTIN_TYPE_NAMES {
                ordinary_scopes[0].insert((*name).to_string(), OrdinaryName::Typedef);
            }
        }
        let mut tokens = Lexer::new_with_profile(source, profile).tokenize()?;
        mark_reserved_type_alias_tokens(&mut tokens, &type_spec, type_features);
        Ok(Self {
            tokens,
            pos: 0,
            profile,
            common_c_features,
            type_features,
            type_spec: Box::new(type_spec),
            ordinary_scopes,
            tag_scopes: vec![BTreeMap::new()],
        })
    }

    pub fn parse_program(&mut self) -> Result<Program, CompileError> {
        let mut items = Vec::new();
        while !self.at(&TokenKind::Eof) {
            items.push(self.parse_item()?);
        }
        Ok(Program {
            profile: self.profile,
            common_c_features: self.common_c_features,
            type_features: self.type_features,
            type_spec: self.type_spec.clone(),
            items,
        })
    }

    fn parse_item(&mut self) -> Result<Item, CompileError> {
        if self.starts_common_c_decl() {
            return self.parse_common_c_item();
        }
        if self.eat(&TokenKind::Const) {
            let ty = self.parse_btype()?;
            let defs = self.parse_var_defs()?;
            self.expect(&TokenKind::Semi)?;
            for def in &defs {
                self.insert_ordinary(def.name.clone(), OrdinaryName::Object)?;
            }
            return Ok(Item::Decl(Decl {
                is_const: true,
                ty,
                defs,
            }));
        }

        let ty = self.parse_type()?;
        let name = self.expect_ident()?;
        if self.eat(&TokenKind::LParen) {
            self.insert_ordinary(name.clone(), OrdinaryName::Object)?;
            self.push_ordinary_scope();
            let params = self.parse_params()?;
            self.expect(&TokenKind::RParen)?;
            let body = self.parse_block_in_current_scope()?;
            self.pop_ordinary_scope();
            Ok(Item::Function(Function {
                ret: ty,
                name,
                params,
                body,
            }))
        } else {
            if ty == Type::Void {
                return Err(self.error_here("variables cannot have type void"));
            }
            let mut defs = vec![self.parse_var_def_tail(name)?];
            while self.eat(&TokenKind::Comma) {
                defs.push(self.parse_var_def()?);
            }
            self.expect(&TokenKind::Semi)?;
            for def in &defs {
                self.insert_ordinary(def.name.clone(), OrdinaryName::Object)?;
            }
            Ok(Item::Decl(Decl {
                is_const: false,
                ty,
                defs,
            }))
        }
    }

    fn parse_common_c_item(&mut self) -> Result<Item, CompileError> {
        let decl = self.parse_common_c_decl_prefix()?;
        if decl.declarators.len() == 1
            && decl.storage.is_none()
            && self.at(&TokenKind::LBrace)
            && decl.declarators[0].init.is_none()
            && self.common_c_declarator_declares_function(&decl.declarators[0].declarator)
        {
            let function = self.parse_common_c_function_definition(&decl)?;
            return Ok(Item::CommonCFunction(function));
        }
        self.expect(&TokenKind::Semi)?;
        if decl.declarators.len() == 1
            && decl.storage.is_none()
            && decl.declarators[0].init.is_none()
            && self.common_c_declarator_declares_function(&decl.declarators[0].declarator)
        {
            return Ok(Item::CommonCFunctionDecl(CommonCFunctionDecl {
                base: decl.base,
                declarator: decl.declarators[0].declarator.clone(),
            }));
        }
        Ok(Item::CommonCDecl(decl))
    }

    fn parse_decl(&mut self) -> Result<Decl, CompileError> {
        let is_const = self.eat(&TokenKind::Const);
        let ty = self.parse_btype()?;
        let defs = self.parse_var_defs()?;
        self.expect(&TokenKind::Semi)?;
        for def in &defs {
            self.insert_ordinary(def.name.clone(), OrdinaryName::Object)?;
        }
        Ok(Decl { is_const, ty, defs })
    }

    fn parse_common_c_decl(&mut self) -> Result<CommonCDecl, CompileError> {
        let decl = self.parse_common_c_decl_prefix()?;
        self.expect(&TokenKind::Semi)?;
        Ok(decl)
    }

    fn parse_common_c_decl_prefix(&mut self) -> Result<CommonCDecl, CompileError> {
        let storage = if self.at(&TokenKind::Typedef) {
            self.require_common_c_feature(CommonCFeature::Typedefs, "typedef declaration")?;
            self.advance();
            Some(CommonCStorage::Typedef)
        } else {
            None
        };
        let base = self.parse_common_c_type_spec()?;
        if storage.is_none()
            && self.at(&TokenKind::Semi)
            && matches!(base, CommonCTypeSpec::Record(_) | CommonCTypeSpec::Enum(_))
        {
            return Ok(CommonCDecl {
                storage,
                base,
                declarators: Vec::new(),
            });
        }
        let mut declarators = Vec::new();
        loop {
            let declarator = self.parse_common_c_declarator()?;
            let Some((name, span)) = declarator.required_name() else {
                return Err(self.error_here("declarator requires an identifier"));
            };
            let kind = if storage == Some(CommonCStorage::Typedef) {
                OrdinaryName::Typedef
            } else if self.common_c_declarator_declares_function(&declarator) {
                OrdinaryName::Function
            } else {
                OrdinaryName::Object
            };
            self.insert_ordinary_at(name.to_string(), kind, span)?;
            let init = if self.eat(&TokenKind::Assign) {
                if storage == Some(CommonCStorage::Typedef) {
                    return Err(
                        self.error_at_previous("typedef declarator cannot have initializer")
                    );
                }
                Some(self.parse_init()?)
            } else {
                None
            };
            declarators.push(CommonCInitDeclarator { declarator, init });
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        Ok(CommonCDecl {
            storage,
            base,
            declarators,
        })
    }

    fn parse_common_c_function_definition(
        &mut self,
        decl: &CommonCDecl,
    ) -> Result<CommonCFunction, CompileError> {
        let Some((declarator, params, variadic)) =
            self.common_c_binding_function(&decl.declarators[0].declarator)
        else {
            return Err(self.error_here("expected function declarator"));
        };
        if variadic {
            return Err(self.error_here("variadic function definition is not supported"));
        }
        if declarator.required_name().is_none() {
            return Err(self.error_here("function definition requires a name"));
        }
        if !matches!(declarator, CommonCDeclarator::Identifier { .. }) {
            return Err(self.error_here("function pointer definition is not supported"));
        }
        self.push_ordinary_scope();
        if let CommonCFunctionParams::Prototype(params) = params {
            for param in params {
                if let Some((name, span)) = param.declarator.required_name() {
                    self.insert_ordinary_at(name.to_string(), OrdinaryName::Object, span)?;
                }
            }
        }
        let body = self.parse_block_in_current_scope()?;
        self.pop_ordinary_scope();
        Ok(CommonCFunction {
            base: decl.base.clone(),
            declarator: decl.declarators[0].declarator.clone(),
            body,
        })
    }

    fn common_c_declarator_declares_function(&self, declarator: &CommonCDeclarator) -> bool {
        match declarator {
            CommonCDeclarator::Function {
                declarator: inner, ..
            } => !Self::common_c_name_path_has_object_derived(inner),
            CommonCDeclarator::Pointer {
                declarator: inner, ..
            }
            | CommonCDeclarator::Array {
                declarator: inner, ..
            } => self.common_c_declarator_declares_function(inner),
            CommonCDeclarator::Abstract { .. } | CommonCDeclarator::Identifier { .. } => false,
        }
    }

    fn common_c_name_path_has_object_derived(declarator: &CommonCDeclarator) -> bool {
        match declarator {
            CommonCDeclarator::Pointer { .. } | CommonCDeclarator::Array { .. } => true,
            CommonCDeclarator::Function {
                declarator: inner, ..
            } => Self::common_c_name_path_has_object_derived(inner),
            CommonCDeclarator::Abstract { .. } | CommonCDeclarator::Identifier { .. } => false,
        }
    }

    fn common_c_binding_function<'a>(
        &self,
        declarator: &'a CommonCDeclarator,
    ) -> Option<(&'a CommonCDeclarator, &'a CommonCFunctionParams, bool)> {
        match declarator {
            CommonCDeclarator::Function {
                declarator: inner,
                params,
                variadic,
                ..
            } if !Self::common_c_name_path_has_object_derived(inner) => {
                Some((inner.as_ref(), params, *variadic))
            }
            CommonCDeclarator::Pointer {
                declarator: inner, ..
            }
            | CommonCDeclarator::Array {
                declarator: inner, ..
            }
            | CommonCDeclarator::Function {
                declarator: inner, ..
            } => self.common_c_binding_function(inner),
            CommonCDeclarator::Abstract { .. } | CommonCDeclarator::Identifier { .. } => None,
        }
    }

    fn common_c_declarator_has_incomplete_array(&self, declarator: &CommonCDeclarator) -> bool {
        match declarator {
            CommonCDeclarator::Array {
                declarator, len, ..
            } => len.is_none() || self.common_c_declarator_has_incomplete_array(declarator),
            CommonCDeclarator::Pointer { declarator, .. }
            | CommonCDeclarator::Function { declarator, .. } => {
                self.common_c_declarator_has_incomplete_array(declarator)
            }
            CommonCDeclarator::Abstract { .. } | CommonCDeclarator::Identifier { .. } => false,
        }
    }

    fn parse_common_c_type_spec(&mut self) -> Result<CommonCTypeSpec, CompileError> {
        if self.at(&TokenKind::Long) && self.next_token_is(&TokenKind::Double) {
            self.require_type_feature(TypeFeature::ScalarFloats, "long double type")?;
            self.advance();
            self.advance();
            Err(self.error_at_previous(
                "long double is not supported for the RV64 LP64D target; use double",
            ))
        } else if self.at(&TokenKind::IntKw) && self.next_token_is_c_integer_specifier() {
            self.parse_common_c_integer_type_spec()
        } else if self.eat(&TokenKind::IntKw) {
            Ok(CommonCTypeSpec::Builtin(Type::Int))
        } else if self.eat(&TokenKind::FloatKw) {
            Ok(CommonCTypeSpec::Builtin(Type::Float))
        } else if self.eat(&TokenKind::Double) {
            self.require_type_feature(TypeFeature::ScalarFloats, "double type")?;
            Ok(CommonCTypeSpec::Double)
        } else if self.eat(&TokenKind::Void) {
            Ok(CommonCTypeSpec::Builtin(Type::Void))
        } else if self.current_token_is_c_integer_specifier() {
            self.parse_common_c_integer_type_spec()
        } else if self.at(&TokenKind::Struct) || self.at(&TokenKind::Union) {
            self.parse_common_c_record_spec()
        } else if self.at(&TokenKind::Enum) {
            self.parse_common_c_enum_spec()
        } else if let Some(name) = self.current_typedef_name() {
            let name = name.to_string();
            if self.is_typedef_name(&name) {
                self.advance();
                Ok(CommonCTypeSpec::TypedefName(name))
            } else {
                Err(self.error_here("expected CommonC type specifier"))
            }
        } else {
            Err(self.error_here("expected CommonC type specifier"))
        }
    }

    fn parse_common_c_integer_type_spec(&mut self) -> Result<CommonCTypeSpec, CompileError> {
        self.require_type_feature(TypeFeature::ScalarIntegers, "scalar integer type")?;
        let mut signed = false;
        let mut unsigned = false;
        let mut short = false;
        let mut long_count = 0u8;
        let mut char_spec = false;
        let mut bool_spec = false;
        let mut int_spec = false;

        while self.current_token_is_c_integer_specifier() || self.at(&TokenKind::IntKw) {
            if self.eat(&TokenKind::Signed) {
                if signed || unsigned {
                    return Err(
                        self.error_at_previous("conflicting or duplicate integer sign specifier")
                    );
                }
                signed = true;
            } else if self.eat(&TokenKind::Unsigned) {
                if signed || unsigned {
                    return Err(
                        self.error_at_previous("conflicting or duplicate integer sign specifier")
                    );
                }
                unsigned = true;
            } else if self.eat(&TokenKind::Short) {
                if short || long_count != 0 || char_spec || bool_spec {
                    return Err(
                        self.error_at_previous("invalid short integer specifier combination")
                    );
                }
                short = true;
            } else if self.eat(&TokenKind::Long) {
                if short || char_spec || bool_spec || long_count >= 2 {
                    return Err(
                        self.error_at_previous("invalid long integer specifier combination")
                    );
                }
                long_count += 1;
            } else if self.eat(&TokenKind::Char) {
                if char_spec || bool_spec || int_spec || short || long_count != 0 {
                    return Err(
                        self.error_at_previous("invalid char integer specifier combination")
                    );
                }
                char_spec = true;
            } else if self.eat(&TokenKind::Bool) {
                if signed
                    || unsigned
                    || short
                    || long_count != 0
                    || char_spec
                    || bool_spec
                    || int_spec
                {
                    return Err(
                        self.error_at_previous("invalid _Bool integer specifier combination")
                    );
                }
                bool_spec = true;
            } else if self.eat(&TokenKind::IntKw) {
                if char_spec || bool_spec || int_spec {
                    return Err(self.error_at_previous("invalid int specifier combination"));
                }
                int_spec = true;
            } else {
                break;
            }
        }

        let sign = if unsigned {
            IntSign::Unsigned
        } else {
            IntSign::Signed
        };
        let kind = if bool_spec {
            CIntegerKind::Bool
        } else if char_spec {
            if signed || unsigned {
                CIntegerKind::Char(sign)
            } else {
                CIntegerKind::PlainChar
            }
        } else if short {
            CIntegerKind::Short(sign)
        } else if long_count == 2 {
            CIntegerKind::LongLong(sign)
        } else if long_count == 1 {
            CIntegerKind::Long(sign)
        } else {
            CIntegerKind::Int(sign)
        };
        Ok(CommonCTypeSpec::Integer(kind))
    }

    fn parse_common_c_record_spec(&mut self) -> Result<CommonCTypeSpec, CompileError> {
        let (kind, tag_kind, feature, construct) = if self.eat(&TokenKind::Struct) {
            (
                CommonCRecordKind::Struct,
                CommonCTagKind::Struct,
                CommonCFeature::Structs,
                "struct type",
            )
        } else {
            self.expect(&TokenKind::Union)?;
            (
                CommonCRecordKind::Union,
                CommonCTagKind::Union,
                CommonCFeature::Unions,
                "union type",
            )
        };
        self.require_common_c_feature(feature, construct)?;
        let span = self.previous().span;
        let tag = if self.current_token_is_identifier() && !self.next_token_is(&TokenKind::Colon) {
            Some(self.expect_ident()?)
        } else {
            None
        };
        if let Some(tag) = &tag {
            self.declare_or_check_tag(tag.clone(), tag_kind, span)?;
        }
        let fields = if self.eat(&TokenKind::LBrace) {
            let mut fields = Vec::new();
            while !self.at(&TokenKind::RBrace) {
                let base = self.parse_common_c_type_spec()?;
                loop {
                    let declarator = self.parse_common_c_declarator_impl(true)?;
                    if declarator.required_name().is_none() {
                        self.require_common_c_feature(
                            CommonCFeature::AnonymousMembers,
                            "anonymous record member",
                        )?;
                    }
                    if self.common_c_declarator_has_incomplete_array(&declarator) {
                        self.require_common_c_feature(
                            CommonCFeature::FlexibleArrayMembers,
                            "flexible array member",
                        )?;
                    }
                    let bit_width = if self.eat(&TokenKind::Colon) {
                        self.require_common_c_feature(CommonCFeature::BitFields, "bit-field")?;
                        Some(self.parse_expr()?)
                    } else {
                        None
                    };
                    fields.push(CommonCRecordField {
                        base: base.clone(),
                        declarator,
                        bit_width,
                    });
                    if !self.eat(&TokenKind::Comma) {
                        break;
                    }
                }
                self.expect(&TokenKind::Semi)?;
            }
            self.expect(&TokenKind::RBrace)?;
            Some(fields)
        } else {
            if tag.is_none() {
                return Err(self.error_here("anonymous record declaration requires a definition"));
            }
            None
        };
        Ok(CommonCTypeSpec::Record(CommonCRecordSpec {
            kind,
            tag,
            fields,
            span,
        }))
    }

    fn parse_common_c_enum_spec(&mut self) -> Result<CommonCTypeSpec, CompileError> {
        self.require_common_c_feature(CommonCFeature::Enums, "enum type")?;
        self.expect(&TokenKind::Enum)?;
        let span = self.previous().span;
        let tag = if self.current_token_is_identifier() {
            Some(self.expect_ident()?)
        } else {
            None
        };
        if let Some(tag) = &tag {
            self.declare_or_check_tag(tag.clone(), CommonCTagKind::Enum, span)?;
        }
        let variants = if self.eat(&TokenKind::LBrace) {
            let mut variants = Vec::new();
            while !self.at(&TokenKind::RBrace) {
                let span = self.peek().span;
                let name = self.expect_ident()?;
                let value = if self.eat(&TokenKind::Assign) {
                    Some(self.parse_expr()?)
                } else {
                    None
                };
                self.insert_ordinary_at(name.clone(), OrdinaryName::Object, span)?;
                variants.push(CommonCEnumVariant { name, value, span });
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
                if self.at(&TokenKind::RBrace) {
                    break;
                }
            }
            self.expect(&TokenKind::RBrace)?;
            Some(variants)
        } else {
            if tag.is_none() {
                return Err(self.error_here("anonymous enum declaration requires a definition"));
            }
            None
        };
        Ok(CommonCTypeSpec::Enum(CommonCEnumSpec {
            tag,
            variants,
            span,
        }))
    }

    fn parse_common_c_declarator(&mut self) -> Result<CommonCDeclarator, CompileError> {
        let declarator = self.parse_common_c_declarator_impl(false)?;
        if declarator.required_name().is_none() {
            return Err(self.error_here("declarator requires an identifier"));
        }
        Ok(declarator)
    }

    fn parse_common_c_declarator_impl(
        &mut self,
        allow_abstract: bool,
    ) -> Result<CommonCDeclarator, CompileError> {
        let mut pointer_spans = Vec::new();
        while self.eat(&TokenKind::Star) {
            pointer_spans.push(self.previous().span);
        }
        let mut declarator = self.parse_common_c_direct_declarator(allow_abstract)?;
        for span in pointer_spans.into_iter().rev() {
            declarator = CommonCDeclarator::Pointer {
                span,
                declarator: Box::new(declarator),
            };
        }
        Ok(declarator)
    }

    fn parse_common_c_direct_declarator(
        &mut self,
        allow_abstract: bool,
    ) -> Result<CommonCDeclarator, CompileError> {
        let mut declarator = if allow_abstract
            && self.at(&TokenKind::LParen)
            && self.next_token_starts_parameter_list()
        {
            CommonCDeclarator::Abstract {
                span: self.peek().span,
            }
        } else if self.eat(&TokenKind::LParen) {
            let inner = self.parse_common_c_declarator_impl(allow_abstract)?;
            self.expect(&TokenKind::RParen)?;
            inner
        } else {
            match self.peek().kind.clone() {
                TokenKind::Ident(name) => {
                    let span = self.advance().span;
                    CommonCDeclarator::Identifier { name, span }
                }
                TokenKind::ReservedTypeAlias(name) => {
                    return Err(self.error_here(format!("reserved type alias '{name}'")));
                }
                _ if allow_abstract => CommonCDeclarator::Abstract {
                    span: self.peek().span,
                },
                other => {
                    let token = self.advance().clone();
                    return Err(CompileError::at(
                        token.span,
                        format!("expected identifier, found {other:?}"),
                    ));
                }
            }
        };
        loop {
            if self.eat(&TokenKind::LBracket) {
                let span = self.previous().span;
                let len = if self.at(&TokenKind::RBracket) {
                    None
                } else {
                    Some(self.parse_expr()?)
                };
                self.expect(&TokenKind::RBracket)?;
                declarator = CommonCDeclarator::Array {
                    span,
                    declarator: Box::new(declarator),
                    len,
                };
                continue;
            }
            if self.eat(&TokenKind::LParen) {
                let span = self.previous().span;
                let (params, variadic) = self.parse_common_c_function_params()?;
                self.expect(&TokenKind::RParen)?;
                declarator = CommonCDeclarator::Function {
                    span,
                    declarator: Box::new(declarator),
                    params,
                    variadic,
                };
                continue;
            }
            break;
        }
        Ok(declarator)
    }

    fn parse_common_c_function_params(
        &mut self,
    ) -> Result<(CommonCFunctionParams, bool), CompileError> {
        if self.at(&TokenKind::RParen) {
            return Ok((CommonCFunctionParams::Unspecified, false));
        }
        self.push_ordinary_scope();
        let result = self.parse_common_c_function_params_scoped();
        self.pop_ordinary_scope();
        result
    }

    fn parse_common_c_function_params_scoped(
        &mut self,
    ) -> Result<(CommonCFunctionParams, bool), CompileError> {
        let mut params = Vec::new();
        let mut variadic = false;
        loop {
            if self.eat(&TokenKind::DotDotDot) {
                if params.is_empty() {
                    return Err(self.error_at_previous(
                        "variadic parameter list requires at least one fixed parameter",
                    ));
                }
                variadic = true;
                break;
            }
            let base = self.parse_common_c_type_spec()?;
            let declarator = self.parse_common_c_declarator_impl(true)?;
            let is_abstract = matches!(declarator, CommonCDeclarator::Abstract { .. });
            if base == CommonCTypeSpec::Builtin(Type::Void) && is_abstract {
                if !params.is_empty() || !self.at(&TokenKind::RParen) {
                    return Err(self.error_here("void parameter list must contain only void"));
                }
                return Ok((CommonCFunctionParams::Prototype(Vec::new()), false));
            }
            if let Some((name, span)) = declarator.required_name() {
                self.insert_ordinary_at(name.to_string(), OrdinaryName::Object, span)?;
            }
            params.push(CommonCParam { base, declarator });
            if !self.eat(&TokenKind::Comma) {
                break;
            }
            if self.at(&TokenKind::RParen) {
                return Err(self.error_here("expected parameter after comma"));
            }
        }
        Ok((CommonCFunctionParams::Prototype(params), variadic))
    }

    fn parse_var_defs(&mut self) -> Result<Vec<VarDef>, CompileError> {
        let mut defs = vec![self.parse_var_def()?];
        while self.eat(&TokenKind::Comma) {
            defs.push(self.parse_var_def()?);
        }
        Ok(defs)
    }

    fn parse_var_def(&mut self) -> Result<VarDef, CompileError> {
        let name = self.expect_ident()?;
        self.parse_var_def_tail(name)
    }

    fn parse_var_def_tail(&mut self, name: String) -> Result<VarDef, CompileError> {
        let mut dims = Vec::new();
        while self.eat(&TokenKind::LBracket) {
            dims.push(self.parse_expr()?);
            self.expect(&TokenKind::RBracket)?;
        }
        let init = if self.eat(&TokenKind::Assign) {
            Some(self.parse_init()?)
        } else {
            None
        };
        Ok(VarDef { name, dims, init })
    }

    fn parse_init(&mut self) -> Result<Init, CompileError> {
        if self.eat(&TokenKind::LBrace) {
            let mut values = Vec::new();
            if !self.eat(&TokenKind::RBrace) {
                loop {
                    if self.at(&TokenKind::Dot) {
                        self.expect(&TokenKind::Dot)?;
                        let span = self.previous().span;
                        self.require_common_c_feature(
                            CommonCFeature::DesignatedInitializers,
                            "designated initializer",
                        )?;
                        let member = self.expect_ident()?;
                        self.expect(&TokenKind::Assign)?;
                        values.push(Init::Designated {
                            member,
                            value: Box::new(self.parse_init()?),
                            span,
                        });
                    } else {
                        values.push(self.parse_init()?);
                    }
                    if self.eat(&TokenKind::Comma) {
                        if self.eat(&TokenKind::RBrace) {
                            break;
                        }
                    } else {
                        self.expect(&TokenKind::RBrace)?;
                        break;
                    }
                }
            }
            Ok(Init::List(values))
        } else {
            Ok(Init::Expr(self.parse_expr()?))
        }
    }

    fn parse_params(&mut self) -> Result<Vec<Param>, CompileError> {
        if self.at(&TokenKind::RParen) {
            return Ok(Vec::new());
        }
        let mut params = vec![self.parse_param()?];
        while self.eat(&TokenKind::Comma) {
            params.push(self.parse_param()?);
        }
        Ok(params)
    }

    fn parse_param(&mut self) -> Result<Param, CompileError> {
        let ty = self.parse_btype()?;
        let name = self.expect_ident()?;
        let mut dims = Vec::new();
        if self.eat(&TokenKind::LBracket) {
            self.expect(&TokenKind::RBracket)?;
            dims.push(None);
            while self.eat(&TokenKind::LBracket) {
                dims.push(Some(self.parse_expr()?));
                self.expect(&TokenKind::RBracket)?;
            }
        }
        self.insert_ordinary(name.clone(), OrdinaryName::Object)?;
        Ok(Param { ty, name, dims })
    }

    fn parse_block(&mut self) -> Result<Block, CompileError> {
        self.parse_block_with_scope(true)
    }

    fn parse_block_in_current_scope(&mut self) -> Result<Block, CompileError> {
        self.parse_block_with_scope(false)
    }

    fn parse_block_with_scope(&mut self, scoped: bool) -> Result<Block, CompileError> {
        self.expect(&TokenKind::LBrace)?;
        if scoped {
            self.push_ordinary_scope();
        }
        let mut items = Vec::new();
        while !self.eat(&TokenKind::RBrace) {
            if self.at(&TokenKind::Eof) {
                return Err(self.error_here("unterminated block"));
            }
            items.push(self.parse_block_item()?);
        }
        if scoped {
            self.pop_ordinary_scope();
        }
        Ok(Block { items })
    }

    fn parse_stmt(&mut self) -> Result<Stmt, CompileError> {
        if self.at(&TokenKind::LBrace) {
            return Ok(Stmt::Block(self.parse_block()?));
        }
        if self.eat(&TokenKind::Semi) {
            return Ok(Stmt::Empty);
        }
        if self.eat(&TokenKind::If) {
            self.expect(&TokenKind::LParen)?;
            let cond = self.parse_expr()?;
            self.expect(&TokenKind::RParen)?;
            let then_branch = Box::new(self.parse_stmt()?);
            let else_branch = if self.eat(&TokenKind::Else) {
                Some(Box::new(self.parse_stmt()?))
            } else {
                None
            };
            return Ok(Stmt::If {
                cond,
                then_branch,
                else_branch,
            });
        }
        if self.eat(&TokenKind::While) {
            self.expect(&TokenKind::LParen)?;
            let cond = self.parse_expr()?;
            self.expect(&TokenKind::RParen)?;
            let body = Box::new(self.parse_stmt()?);
            return Ok(Stmt::While { cond, body });
        }
        if self.at(&TokenKind::For) {
            self.require_common_c("for statement")?;
            self.advance();
            return self.parse_for_stmt();
        }
        if self.at(&TokenKind::Do) {
            self.require_common_c("do-while statement")?;
            self.advance();
            return self.parse_do_while_stmt();
        }
        if self.at(&TokenKind::Switch) {
            self.require_common_c("switch statement")?;
            self.advance();
            return self.parse_switch_stmt();
        }
        if self.at(&TokenKind::Case) || self.at(&TokenKind::Default) {
            return Err(self.error_here("case/default label used outside a switch body"));
        }
        if self.eat(&TokenKind::Break) {
            self.expect(&TokenKind::Semi)?;
            return Ok(Stmt::Break);
        }
        if self.eat(&TokenKind::Continue) {
            self.expect(&TokenKind::Semi)?;
            return Ok(Stmt::Continue);
        }
        if self.eat(&TokenKind::Return) {
            let expr = if self.eat(&TokenKind::Semi) {
                None
            } else {
                let expr = self.parse_expr()?;
                self.expect(&TokenKind::Semi)?;
                Some(expr)
            };
            return Ok(Stmt::Return(expr));
        }

        let expr = self.parse_expr()?;
        if !self.profile.supports_common_c() && self.eat(&TokenKind::Assign) {
            let Expr::LValue(target) = expr else {
                return Err(self.error_here("assignment target must be an lvalue"));
            };
            let value = self.parse_expr()?;
            self.expect(&TokenKind::Semi)?;
            Ok(Stmt::Assign { target, value })
        } else {
            self.expect(&TokenKind::Semi)?;
            Ok(Stmt::Expr(expr))
        }
    }

    fn parse_for_stmt(&mut self) -> Result<Stmt, CompileError> {
        self.expect(&TokenKind::LParen)?;
        self.push_ordinary_scope();
        let init = if self.eat(&TokenKind::Semi) {
            None
        } else if self.starts_decl() {
            if self.starts_common_c_decl() {
                let decl = self.parse_common_c_decl()?;
                Some(ForInit::CommonCDecl(decl))
            } else {
                Some(ForInit::Decl(self.parse_decl()?))
            }
        } else {
            let expr = self.parse_expr()?;
            self.expect(&TokenKind::Semi)?;
            Some(ForInit::Expr(expr))
        };
        let cond = if self.eat(&TokenKind::Semi) {
            None
        } else {
            let cond = self.parse_expr()?;
            self.expect(&TokenKind::Semi)?;
            Some(cond)
        };
        let step = if self.at(&TokenKind::RParen) {
            None
        } else {
            Some(self.parse_expr()?)
        };
        self.expect(&TokenKind::RParen)?;
        let body = Box::new(self.parse_stmt()?);
        self.pop_ordinary_scope();
        Ok(Stmt::For {
            init,
            cond,
            step,
            body,
        })
    }

    fn parse_do_while_stmt(&mut self) -> Result<Stmt, CompileError> {
        let body = Box::new(self.parse_stmt()?);
        self.expect(&TokenKind::While)?;
        self.expect(&TokenKind::LParen)?;
        let cond = self.parse_expr()?;
        self.expect(&TokenKind::RParen)?;
        self.expect(&TokenKind::Semi)?;
        Ok(Stmt::DoWhile { body, cond })
    }

    fn parse_switch_stmt(&mut self) -> Result<Stmt, CompileError> {
        self.expect(&TokenKind::LParen)?;
        let discr = self.parse_expr()?;
        self.expect(&TokenKind::RParen)?;
        self.expect(&TokenKind::LBrace)?;
        self.push_ordinary_scope();

        let mut prologue = Vec::new();
        let mut arms: Vec<SwitchArm> = Vec::new();
        while !self.eat(&TokenKind::RBrace) {
            if self.at(&TokenKind::Eof) {
                return Err(self.error_here("unterminated switch body"));
            }
            if self.eat(&TokenKind::Case) {
                let value = self.parse_expr()?;
                self.expect(&TokenKind::Colon)?;
                arms.push(SwitchArm {
                    label: SwitchLabel::Case(value),
                    items: Vec::new(),
                });
                continue;
            }
            if self.eat(&TokenKind::Default) {
                self.expect(&TokenKind::Colon)?;
                arms.push(SwitchArm {
                    label: SwitchLabel::Default,
                    items: Vec::new(),
                });
                continue;
            }

            let item = self.parse_block_item()?;
            if let Some(arm) = arms.last_mut() {
                arm.items.push(item);
            } else {
                prologue.push(item);
            }
        }
        self.pop_ordinary_scope();
        Ok(Stmt::Switch {
            discr,
            prologue,
            arms,
        })
    }

    fn parse_block_item(&mut self) -> Result<BlockItem, CompileError> {
        if self.starts_decl() {
            if self.starts_common_c_decl() {
                let decl = self.parse_common_c_decl()?;
                Ok(BlockItem::CommonCDecl(decl))
            } else {
                Ok(BlockItem::Decl(self.parse_decl()?))
            }
        } else {
            Ok(BlockItem::Stmt(self.parse_stmt()?))
        }
    }

    fn starts_decl(&self) -> bool {
        self.at(&TokenKind::Const)
            || self.at(&TokenKind::IntKw)
            || self.at(&TokenKind::FloatKw)
            || self.at(&TokenKind::Double)
            || self.starts_common_c_decl()
    }

    fn starts_common_c_decl(&self) -> bool {
        self.at(&TokenKind::Typedef)
            || self.at(&TokenKind::Struct)
            || self.at(&TokenKind::Union)
            || self.at(&TokenKind::Enum)
            || self.at(&TokenKind::Double)
            || self.current_token_is_c_integer_specifier()
            || (self.common_c_type_features_enabled()
                && matches!(
                    self.peek().kind,
                    TokenKind::IntKw | TokenKind::FloatKw | TokenKind::Void
                ))
            || self.current_typedef_name().is_some()
    }

    fn common_c_type_features_enabled(&self) -> bool {
        self.profile.supports_common_c()
            && (self.common_c_features.contains(CommonCFeature::Typedefs)
                || self
                    .common_c_features
                    .contains(CommonCFeature::FunctionPointers)
                || self.type_features.contains(TypeFeature::Aliases)
                || self.type_features.contains(TypeFeature::ScalarIntegers)
                || self.type_features.contains(TypeFeature::ScalarFloats)
                || self
                    .type_features
                    .contains(TypeFeature::RvvVectorIntrinsics))
    }

    fn current_token_is_c_integer_specifier(&self) -> bool {
        matches!(
            self.peek().kind,
            TokenKind::Bool
                | TokenKind::Char
                | TokenKind::Signed
                | TokenKind::Unsigned
                | TokenKind::Short
                | TokenKind::Long
        )
    }

    fn next_token_is_c_integer_specifier(&self) -> bool {
        let Some(token) = self.tokens.get(self.pos + 1) else {
            return false;
        };
        matches!(
            token.kind,
            TokenKind::Bool
                | TokenKind::Char
                | TokenKind::Signed
                | TokenKind::Unsigned
                | TokenKind::Short
                | TokenKind::Long
        )
    }

    fn require_type_feature(
        &self,
        feature: TypeFeature,
        construct: &str,
    ) -> Result<(), CompileError> {
        if self.type_features.contains(feature) {
            return Ok(());
        }
        Err(self.error_here(format!("{construct} requires type feature '{feature}'")))
    }

    fn parse_expr(&mut self) -> Result<Expr, CompileError> {
        self.parse_assignment()
    }

    fn parse_assignment(&mut self) -> Result<Expr, CompileError> {
        let expr = self.parse_conditional()?;
        let Some(op) = self.parse_assignment_op()? else {
            return Ok(expr);
        };
        let Expr::LValue(target) = expr else {
            return Err(self.error_at_previous("assignment target must be an lvalue"));
        };
        let value = self.parse_assignment()?;
        Ok(Expr::Assign {
            target,
            op,
            value: Box::new(value),
        })
    }

    fn parse_assignment_op(&mut self) -> Result<Option<AssignOp>, CompileError> {
        let op = if self.at(&TokenKind::Assign) {
            AssignOp::Assign
        } else if self.at(&TokenKind::PlusAssign) {
            AssignOp::Add
        } else if self.at(&TokenKind::MinusAssign) {
            AssignOp::Sub
        } else if self.at(&TokenKind::StarAssign) {
            AssignOp::Mul
        } else if self.at(&TokenKind::SlashAssign) {
            AssignOp::Div
        } else if self.at(&TokenKind::PercentAssign) {
            AssignOp::Rem
        } else if self.at(&TokenKind::AmpAssign) {
            AssignOp::BitAnd
        } else if self.at(&TokenKind::PipeAssign) {
            AssignOp::BitOr
        } else if self.at(&TokenKind::CaretAssign) {
            AssignOp::BitXor
        } else if self.at(&TokenKind::ShlAssign) {
            AssignOp::Shl
        } else if self.at(&TokenKind::ShrAssign) {
            AssignOp::Shr
        } else {
            return Ok(None);
        };
        if !self.profile.supports_common_c() && op == AssignOp::Assign {
            return Ok(None);
        }
        self.require_common_c("compound assignment operator")?;
        self.advance();
        Ok(Some(op))
    }

    fn parse_conditional(&mut self) -> Result<Expr, CompileError> {
        let cond = self.parse_logical_or()?;
        if !self.at(&TokenKind::Question) {
            return Ok(cond);
        }
        self.require_common_c("conditional operator")?;
        self.advance();
        let then_expr = self.parse_expr()?;
        self.expect(&TokenKind::Colon)?;
        let else_expr = self.parse_conditional()?;
        Ok(Expr::Conditional {
            cond: Box::new(cond),
            then_expr: Box::new(then_expr),
            else_expr: Box::new(else_expr),
        })
    }

    fn parse_logical_or(&mut self) -> Result<Expr, CompileError> {
        let mut expr = self.parse_logical_and()?;
        while self.eat(&TokenKind::OrOr) {
            let right = self.parse_logical_and()?;
            expr = Expr::Binary {
                op: BinaryOp::Or,
                left: Box::new(expr),
                right: Box::new(right),
            };
        }
        Ok(expr)
    }

    fn parse_logical_and(&mut self) -> Result<Expr, CompileError> {
        let mut expr = self.parse_bit_or()?;
        while self.eat(&TokenKind::AndAnd) {
            let right = self.parse_bit_or()?;
            expr = Expr::Binary {
                op: BinaryOp::And,
                left: Box::new(expr),
                right: Box::new(right),
            };
        }
        Ok(expr)
    }

    fn parse_bit_or(&mut self) -> Result<Expr, CompileError> {
        let mut expr = self.parse_bit_xor()?;
        while self.at(&TokenKind::Pipe) {
            self.require_common_c("bitwise-or operator")?;
            self.advance();
            let right = self.parse_bit_xor()?;
            expr = Expr::Binary {
                op: BinaryOp::BitOr,
                left: Box::new(expr),
                right: Box::new(right),
            };
        }
        Ok(expr)
    }

    fn parse_bit_xor(&mut self) -> Result<Expr, CompileError> {
        let mut expr = self.parse_bit_and()?;
        while self.at(&TokenKind::Caret) {
            self.require_common_c("bitwise-xor operator")?;
            self.advance();
            let right = self.parse_bit_and()?;
            expr = Expr::Binary {
                op: BinaryOp::BitXor,
                left: Box::new(expr),
                right: Box::new(right),
            };
        }
        Ok(expr)
    }

    fn parse_bit_and(&mut self) -> Result<Expr, CompileError> {
        let mut expr = self.parse_eq()?;
        while self.at(&TokenKind::Amp) {
            self.require_common_c("bitwise-and operator")?;
            self.advance();
            let right = self.parse_eq()?;
            expr = Expr::Binary {
                op: BinaryOp::BitAnd,
                left: Box::new(expr),
                right: Box::new(right),
            };
        }
        Ok(expr)
    }

    fn parse_eq(&mut self) -> Result<Expr, CompileError> {
        let mut expr = self.parse_rel()?;
        loop {
            let op = if self.eat(&TokenKind::EqEq) {
                BinaryOp::Eq
            } else if self.eat(&TokenKind::NotEq) {
                BinaryOp::Ne
            } else {
                break;
            };
            let right = self.parse_rel()?;
            expr = Expr::Binary {
                op,
                left: Box::new(expr),
                right: Box::new(right),
            };
        }
        Ok(expr)
    }

    fn parse_rel(&mut self) -> Result<Expr, CompileError> {
        let mut expr = self.parse_shift()?;
        loop {
            let op = if self.eat(&TokenKind::Lt) {
                BinaryOp::Lt
            } else if self.eat(&TokenKind::Le) {
                BinaryOp::Le
            } else if self.eat(&TokenKind::Gt) {
                BinaryOp::Gt
            } else if self.eat(&TokenKind::Ge) {
                BinaryOp::Ge
            } else {
                break;
            };
            let right = self.parse_shift()?;
            expr = Expr::Binary {
                op,
                left: Box::new(expr),
                right: Box::new(right),
            };
        }
        Ok(expr)
    }

    fn parse_shift(&mut self) -> Result<Expr, CompileError> {
        let mut expr = self.parse_add()?;
        loop {
            let op = if self.at(&TokenKind::Shl) {
                self.require_common_c("left-shift operator")?;
                self.advance();
                BinaryOp::Shl
            } else if self.at(&TokenKind::Shr) {
                self.require_common_c("right-shift operator")?;
                self.advance();
                BinaryOp::Shr
            } else {
                break;
            };
            let right = self.parse_add()?;
            expr = Expr::Binary {
                op,
                left: Box::new(expr),
                right: Box::new(right),
            };
        }
        Ok(expr)
    }

    fn parse_add(&mut self) -> Result<Expr, CompileError> {
        let mut expr = self.parse_mul()?;
        loop {
            let op = if self.eat(&TokenKind::Plus) {
                BinaryOp::Add
            } else if self.eat(&TokenKind::Minus) {
                BinaryOp::Sub
            } else {
                break;
            };
            let right = self.parse_mul()?;
            expr = Expr::Binary {
                op,
                left: Box::new(expr),
                right: Box::new(right),
            };
        }
        Ok(expr)
    }

    fn parse_mul(&mut self) -> Result<Expr, CompileError> {
        let mut expr = self.parse_unary()?;
        loop {
            let op = if self.eat(&TokenKind::Star) {
                BinaryOp::Mul
            } else if self.eat(&TokenKind::Slash) {
                BinaryOp::Div
            } else if self.eat(&TokenKind::Percent) {
                BinaryOp::Rem
            } else {
                break;
            };
            let right = self.parse_unary()?;
            expr = Expr::Binary {
                op,
                left: Box::new(expr),
                right: Box::new(right),
            };
        }
        Ok(expr)
    }

    fn parse_unary(&mut self) -> Result<Expr, CompileError> {
        if self.starts_explicit_cast() {
            self.require_common_c("explicit cast")?;
            self.expect(&TokenKind::LParen)?;
            let target = self.parse_common_c_type_spec()?;
            self.expect(&TokenKind::RParen)?;
            Ok(Expr::Cast {
                target,
                expr: Box::new(self.parse_unary()?),
            })
        } else if self.at(&TokenKind::PlusPlus) || self.at(&TokenKind::MinusMinus) {
            self.require_common_c("prefix increment/decrement")?;
            let op = if self.eat(&TokenKind::PlusPlus) {
                UpdateOp::Increment
            } else {
                self.advance();
                UpdateOp::Decrement
            };
            let operand = self.parse_unary()?;
            let Expr::LValue(target) = operand else {
                return Err(self.error_at_previous("prefix increment/decrement requires an lvalue"));
            };
            Ok(Expr::Update {
                target,
                op,
                prefix: true,
            })
        } else if self.eat(&TokenKind::Plus) {
            Ok(Expr::Unary {
                op: UnaryOp::Pos,
                expr: Box::new(self.parse_unary()?),
            })
        } else if self.eat(&TokenKind::Minus) {
            Ok(Expr::Unary {
                op: UnaryOp::Neg,
                expr: Box::new(self.parse_unary()?),
            })
        } else if self.eat(&TokenKind::Not) {
            Ok(Expr::Unary {
                op: UnaryOp::Not,
                expr: Box::new(self.parse_unary()?),
            })
        } else if self.at(&TokenKind::Tilde) {
            self.require_common_c("bitwise-not operator")?;
            self.advance();
            Ok(Expr::Unary {
                op: UnaryOp::BitNot,
                expr: Box::new(self.parse_unary()?),
            })
        } else {
            self.parse_postfix()
        }
    }

    fn starts_explicit_cast(&self) -> bool {
        if !self.at(&TokenKind::LParen) {
            return false;
        }
        let Some(token) = self.tokens.get(self.pos + 1) else {
            return false;
        };
        match &token.kind {
            TokenKind::IntKw
            | TokenKind::FloatKw
            | TokenKind::Double
            | TokenKind::Void
            | TokenKind::Bool
            | TokenKind::Char
            | TokenKind::Signed
            | TokenKind::Unsigned
            | TokenKind::Short
            | TokenKind::Long => true,
            TokenKind::Ident(name) | TokenKind::ReservedTypeAlias(name) => {
                self.is_typedef_name(name)
            }
            _ => false,
        }
    }

    fn parse_postfix(&mut self) -> Result<Expr, CompileError> {
        let mut expr = self.parse_primary()?;
        loop {
            if self.eat(&TokenKind::LBracket) {
                let index = self.parse_expr()?;
                self.expect(&TokenKind::RBracket)?;
                let Expr::LValue(mut target) = expr else {
                    return Err(self.error_at_previous("subscript requires an lvalue"));
                };
                target.indices.push(index.clone());
                target.projections.push(LValueProjection::Index(index));
                expr = Expr::LValue(target);
                continue;
            }
            if self.at(&TokenKind::Dot) || self.at(&TokenKind::Arrow) {
                self.require_common_c("record member access")?;
                let via_pointer = if self.eat(&TokenKind::Arrow) {
                    true
                } else {
                    self.expect(&TokenKind::Dot)?;
                    false
                };
                let name = self.expect_ident()?;
                let Expr::LValue(mut target) = expr else {
                    return Err(self.error_at_previous("record member access requires an lvalue"));
                };
                target
                    .projections
                    .push(LValueProjection::Member { name, via_pointer });
                expr = Expr::LValue(target);
                continue;
            }
            if self.at(&TokenKind::PlusPlus) || self.at(&TokenKind::MinusMinus) {
                self.require_common_c("postfix increment/decrement")?;
                let op = if self.eat(&TokenKind::PlusPlus) {
                    UpdateOp::Increment
                } else {
                    self.advance();
                    UpdateOp::Decrement
                };
                let Expr::LValue(target) = expr else {
                    return Err(
                        self.error_at_previous("postfix increment/decrement requires an lvalue")
                    );
                };
                expr = Expr::Update {
                    target,
                    op,
                    prefix: false,
                };
                continue;
            }
            break;
        }
        Ok(expr)
    }

    fn parse_primary(&mut self) -> Result<Expr, CompileError> {
        if self.eat(&TokenKind::LParen) {
            let expr = self.parse_expr()?;
            self.expect(&TokenKind::RParen)?;
            return Ok(expr);
        }
        let token = self.advance().clone();
        match token.kind {
            TokenKind::Int(value) => Ok(Expr::Int(value)),
            TokenKind::Float(value) => Ok(Expr::Float(value)),
            TokenKind::ReservedTypeAlias(name) => {
                Err(self.error_at_previous(format!("reserved type alias '{name}'")))
            }
            TokenKind::Ident(name) => {
                if self.eat(&TokenKind::LParen) {
                    let mut args = Vec::new();
                    if !self.at(&TokenKind::RParen) {
                        args.push(self.parse_expr()?);
                        while self.eat(&TokenKind::Comma) {
                            args.push(self.parse_expr()?);
                        }
                    }
                    self.expect(&TokenKind::RParen)?;
                    Ok(Expr::Call {
                        name,
                        args,
                        line: token.span.line,
                    })
                } else {
                    Ok(Expr::LValue(LValue {
                        name,
                        indices: Vec::new(),
                        projections: Vec::new(),
                    }))
                }
            }
            other => Err(self.error_at_previous(format!("expected expression, found {other:?}"))),
        }
    }

    fn parse_type(&mut self) -> Result<Type, CompileError> {
        if self.eat(&TokenKind::IntKw) {
            Ok(Type::Int)
        } else if self.eat(&TokenKind::FloatKw) {
            Ok(Type::Float)
        } else if self.eat(&TokenKind::Void) {
            Ok(Type::Void)
        } else {
            Err(self.error_here("expected type"))
        }
    }

    fn parse_btype(&mut self) -> Result<Type, CompileError> {
        match self.parse_type()? {
            Type::Void => Err(self.error_at_previous("expected int or float type")),
            ty => Ok(ty),
        }
    }

    fn expect_ident(&mut self) -> Result<String, CompileError> {
        match self.advance().kind.clone() {
            TokenKind::ReservedTypeAlias(name) => {
                Err(self.error_at_previous(format!("reserved type alias '{name}'")))
            }
            TokenKind::Ident(name) => Ok(name),
            other => Err(self.error_at_previous(format!("expected identifier, found {other:?}"))),
        }
    }

    fn expect(&mut self, expected: &TokenKind) -> Result<(), CompileError> {
        if self.eat(expected) {
            Ok(())
        } else {
            Err(self.error_here(format!(
                "expected {expected:?}, found {:?}",
                self.peek().kind
            )))
        }
    }

    fn require_common_c(&self, feature: &str) -> Result<(), CompileError> {
        if self.profile.supports_common_c() {
            Ok(())
        } else {
            Err(self.error_here(format!("{feature} requires the CommonC language profile")))
        }
    }

    fn require_common_c_feature(
        &self,
        feature: CommonCFeature,
        construct: &str,
    ) -> Result<(), CompileError> {
        self.require_common_c(construct)?;
        if self.common_c_features.contains(feature) {
            Ok(())
        } else {
            Err(self.error_here(format!(
                "{construct} requires CommonC feature '{}'",
                feature.as_str()
            )))
        }
    }

    fn push_ordinary_scope(&mut self) {
        self.ordinary_scopes.push(BTreeMap::new());
        self.tag_scopes.push(BTreeMap::new());
    }

    fn pop_ordinary_scope(&mut self) {
        if self.ordinary_scopes.len() > 1 {
            self.ordinary_scopes.pop();
        }
        if self.tag_scopes.len() > 1 {
            self.tag_scopes.pop();
        }
    }

    fn insert_ordinary(&mut self, name: String, kind: OrdinaryName) -> Result<(), CompileError> {
        if self.reserved_type_alias(&name) {
            return Err(CompileError::new(format!("reserved type alias '{name}'")));
        }
        let Some(scope) = self.ordinary_scopes.last_mut() else {
            return Err(CompileError::new("internal error: missing parser scope"));
        };
        if scope.contains_key(&name) {
            return Err(CompileError::new(format!(
                "duplicate definition of '{name}'"
            )));
        }
        scope.insert(name, kind);
        Ok(())
    }

    fn insert_ordinary_at(
        &mut self,
        name: String,
        kind: OrdinaryName,
        span: crate::error::Span,
    ) -> Result<(), CompileError> {
        if self.reserved_type_alias(&name) {
            return Err(CompileError::at(
                span,
                format!("reserved type alias '{name}'"),
            ));
        }
        let Some(scope) = self.ordinary_scopes.last_mut() else {
            return Err(CompileError::new("internal error: missing parser scope"));
        };
        if scope.get(&name).is_some_and(|existing| {
            !matches!(
                (*existing, kind),
                (OrdinaryName::Typedef, OrdinaryName::Typedef)
                    | (OrdinaryName::Function, OrdinaryName::Function)
                    | (OrdinaryName::Object, OrdinaryName::Function)
                    | (OrdinaryName::Function, OrdinaryName::Object)
            )
        }) {
            return Err(CompileError::at(
                span,
                format!("duplicate definition of '{name}'"),
            ));
        }
        scope.insert(name, kind);
        Ok(())
    }

    fn reserved_type_alias(&self, name: &str) -> bool {
        self.type_spec
            .alias(name)
            .is_some_and(|alias| alias.binding() == TypeAliasBinding::Reserved)
            || (self
                .type_features
                .contains(TypeFeature::RvvVectorIntrinsics)
                && RVV_BUILTIN_TYPE_NAMES.contains(&name))
    }

    fn is_typedef_name(&self, name: &str) -> bool {
        self.ordinary_scopes
            .iter()
            .rev()
            .find_map(|scope| scope.get(name).copied())
            == Some(OrdinaryName::Typedef)
    }

    fn declare_or_check_tag(
        &mut self,
        name: String,
        kind: CommonCTagKind,
        span: crate::error::Span,
    ) -> Result<(), CompileError> {
        let Some(scope) = self.tag_scopes.last_mut() else {
            return Err(CompileError::new("internal error: missing tag scope"));
        };
        if let Some(existing) = scope.get(&name) {
            if *existing != kind {
                return Err(CompileError::at(
                    span,
                    format!("tag '{name}' redeclared with different kind"),
                ));
            }
            return Ok(());
        }
        scope.insert(name, kind);
        Ok(())
    }

    fn current_token_is_identifier(&self) -> bool {
        matches!(
            self.peek().kind,
            TokenKind::Ident(_) | TokenKind::ReservedTypeAlias(_)
        )
    }

    fn current_typedef_name(&self) -> Option<&str> {
        match &self.peek().kind {
            TokenKind::Ident(name) | TokenKind::ReservedTypeAlias(name) => {
                self.is_typedef_name(name).then_some(name.as_str())
            }
            _ => None,
        }
    }

    fn next_token_is(&self, expected: &TokenKind) -> bool {
        self.tokens.get(self.pos + 1).is_some_and(|token| {
            std::mem::discriminant(&token.kind) == std::mem::discriminant(expected)
        })
    }

    fn next_token_starts_parameter_list(&self) -> bool {
        let Some(token) = self.tokens.get(self.pos + 1) else {
            return false;
        };
        match &token.kind {
            TokenKind::RParen
            | TokenKind::DotDotDot
            | TokenKind::IntKw
            | TokenKind::FloatKw
            | TokenKind::Double
            | TokenKind::Void
            | TokenKind::Bool
            | TokenKind::Char
            | TokenKind::Signed
            | TokenKind::Unsigned
            | TokenKind::Short
            | TokenKind::Long
            | TokenKind::Struct
            | TokenKind::Union
            | TokenKind::Enum => true,
            TokenKind::Ident(name) | TokenKind::ReservedTypeAlias(name) => {
                self.is_typedef_name(name)
            }
            _ => false,
        }
    }

    fn eat(&mut self, expected: &TokenKind) -> bool {
        if self.at(expected) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn at(&self, expected: &TokenKind) -> bool {
        std::mem::discriminant(&self.peek().kind) == std::mem::discriminant(expected)
    }

    fn advance(&mut self) -> &Token {
        let pos = self.pos;
        if !self.at(&TokenKind::Eof) {
            self.pos += 1;
        }
        &self.tokens[pos]
    }

    fn peek(&self) -> &Token {
        &self.tokens[self.pos]
    }

    fn previous(&self) -> &Token {
        &self.tokens[self.pos.saturating_sub(1)]
    }

    fn error_here(&self, message: impl Into<String>) -> CompileError {
        CompileError::at(self.peek().span, message)
    }

    fn error_at_previous(&self, message: impl Into<String>) -> CompileError {
        CompileError::at(self.previous().span, message)
    }
}
