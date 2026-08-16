use starlight_compiler::frontend::features::{CommonCFeature, CommonCFeatureSet};
use starlight_compiler::frontend::parser::{LanguageProfile, Parser};
use starlight_compiler::{CompilerConfig, build_typed_hir_with_config, compile_to_asm_with_config};

fn typedef_config() -> CompilerConfig {
    CompilerConfig::new()
        .with_language_profile(LanguageProfile::CommonC)
        .with_common_c_features(CommonCFeatureSet::empty().with(CommonCFeature::Typedefs))
}

fn typedef_and_function_pointer_config() -> CompilerConfig {
    typedef_config().with_common_c_features(
        CommonCFeatureSet::empty()
            .with(CommonCFeature::Typedefs)
            .with(CommonCFeature::FunctionPointers),
    )
}

fn error_string<T>(result: Result<T, starlight_compiler::error::CompileError>) -> String {
    match result {
        Ok(_) => panic!("expected compilation to fail"),
        Err(error) => error.to_string(),
    }
}

#[test]
fn typedef_is_default_off_under_common_c() {
    let config = CompilerConfig::new().with_language_profile(LanguageProfile::CommonC);
    let error = error_string(build_typed_hir_with_config(
        "typedef int I; int main(){ return 0; }",
        config,
    ));

    assert!(error.contains("typedef declaration"), "{error}");
    assert!(error.contains("typedefs"), "{error}");
}

#[test]
fn scalar_typedef_reaches_codegen() {
    let asm = match compile_to_asm_with_config(
        "typedef int I; int main(){ I x = 41; return x + 1; }",
        typedef_config(),
    ) {
        Ok(asm) => asm,
        Err(error) => panic!("{error}"),
    };

    assert!(asm.contains(".globl main"), "{asm}");
}

#[test]
fn array_typedef_keeps_canonical_array_type() {
    let program = match build_typed_hir_with_config(
        "typedef int Row[4]; Row g = {1,2,3,4}; int main(){ Row a = {4,3,2,1}; return a[1] + g[2]; }",
        typedef_config(),
    ) {
        Ok(program) => program,
        Err(error) => panic!("{error}"),
    };

    let context = program.type_context();
    let global = program
        .symbols
        .iter()
        .find(|(_, symbol)| symbol.name == "g")
        .and_then(|(id, _)| program.symbol_type(id))
        .map(|ty| context.display(ty).to_string());
    assert_eq!(global.as_deref(), Some("[i32; 4]"));
}

#[test]
fn typedef_scopes_shadow_and_do_not_leak() {
    let source = r#"
        typedef int I;
        int main() {
            I before = 1;
            {
                typedef float I;
                I inner = 2.0;
            }
            I after = 3;
            return before + after;
        }
    "#;

    if let Err(error) = build_typed_hir_with_config(source, typedef_config()) {
        panic!("{error}");
    }
}

#[test]
fn ordinary_identifier_shadows_typedef_name_in_inner_scope() {
    let source = r#"
        typedef int I;
        int main() {
            int I = 7;
            return I;
        }
    "#;

    if let Err(error) = build_typed_hir_with_config(source, typedef_config()) {
        panic!("{error}");
    }
}

#[test]
fn parameter_scope_is_shared_with_outer_function_body() {
    let source = r#"
        typedef int I;
        int f(int I) {
            return I;
        }
        int main() { return f(5); }
    "#;

    if let Err(error) = build_typed_hir_with_config(source, typedef_config()) {
        panic!("{error}");
    }
}

#[test]
fn recursive_declarator_distinguishes_array_of_pointer_and_pointer_to_array() {
    let source = "typedef int T; T *a[3]; T (*b)[3]; int main(){ return 0; }";
    let mut parser = match Parser::new_with_profile_and_features(
        source,
        LanguageProfile::CommonC,
        CommonCFeatureSet::empty()
            .with(CommonCFeature::Typedefs)
            .with(CommonCFeature::FunctionPointers),
    ) {
        Ok(parser) => parser,
        Err(error) => panic!("{error}"),
    };
    let ast = match parser.parse_program() {
        Ok(ast) => ast,
        Err(error) => panic!("{error}"),
    };

    let items = ast.items;
    let a_decl = match &items[1] {
        starlight_compiler::frontend::ast::Item::CommonCDecl(decl) => &decl.declarators[0],
        other => panic!("unexpected item: {other:?}"),
    };
    let b_decl = match &items[2] {
        starlight_compiler::frontend::ast::Item::CommonCDecl(decl) => &decl.declarators[0],
        other => panic!("unexpected item: {other:?}"),
    };

    assert!(format!("{:?}", a_decl.declarator).contains("Pointer"));
    assert!(format!("{:?}", a_decl.declarator).contains("Array"));
    assert_ne!(a_decl.declarator, b_decl.declarator);

    let array_of_pointer_error = error_string(build_typed_hir_with_config(
        "typedef int T; T *a[3]; int main(){ return 0; }",
        typedef_and_function_pointer_config(),
    ));
    assert!(
        array_of_pointer_error.contains("legacy scalar/array HIR"),
        "{array_of_pointer_error}"
    );
    assert!(
        array_of_pointer_error.contains("[*i32; 3]"),
        "{array_of_pointer_error}"
    );

    let pointer_to_array_error = error_string(build_typed_hir_with_config(
        "typedef int T; T (*b)[3]; int main(){ return 0; }",
        typedef_and_function_pointer_config(),
    ));
    assert!(
        pointer_to_array_error.contains("legacy scalar/array HIR"),
        "{pointer_to_array_error}"
    );
    assert!(
        pointer_to_array_error.contains("*[i32; 3]"),
        "{pointer_to_array_error}"
    );
}

#[test]
fn function_pointer_requires_gate_then_fails_closed_at_legacy_lowering() {
    let source = "typedef int I; I (*fp)(I); int main(){ return 0; }";
    let mut parser = match Parser::new_with_profile_and_features(
        source,
        LanguageProfile::CommonC,
        CommonCFeatureSet::empty()
            .with(CommonCFeature::Typedefs)
            .with(CommonCFeature::FunctionPointers),
    ) {
        Ok(parser) => parser,
        Err(error) => panic!("{error}"),
    };
    let ast = match parser.parse_program() {
        Ok(ast) => ast,
        Err(error) => panic!("{error}"),
    };
    let function_pointer_decl = match &ast.items[1] {
        starlight_compiler::frontend::ast::Item::CommonCDecl(decl) => &decl.declarators[0],
        other => panic!("unexpected item: {other:?}"),
    };
    let starlight_compiler::frontend::ast::CommonCDeclarator::Function {
        declarator, params, ..
    } = &function_pointer_decl.declarator
    else {
        panic!("expected function declarator");
    };
    let starlight_compiler::frontend::ast::CommonCDeclarator::Pointer { .. } = declarator.as_ref()
    else {
        panic!("expected pointer declarator");
    };
    let starlight_compiler::frontend::ast::CommonCFunctionParams::Prototype(params) = params else {
        panic!("expected prototype params");
    };
    assert!(matches!(
        params[0].declarator,
        starlight_compiler::frontend::ast::CommonCDeclarator::Abstract { .. }
    ));

    let gate_error = error_string(build_typed_hir_with_config(source, typedef_config()));
    assert!(gate_error.contains("function-pointers"), "{gate_error}");

    let lowering_error = error_string(build_typed_hir_with_config(
        source,
        typedef_and_function_pointer_config(),
    ));
    assert!(
        lowering_error.contains("legacy scalar/array HIR"),
        "{lowering_error}"
    );
    assert!(
        lowering_error.contains("fn(i32) -> i32"),
        "{lowering_error}"
    );
}

#[test]
fn void_parameter_list_is_zero_parameter_prototype() {
    if let Err(error) =
        build_typed_hir_with_config("int main(void) { return 0; }", typedef_config())
    {
        panic!("{error}");
    }

    let error = error_string(build_typed_hir_with_config(
        "typedef int I; I (*fp)(void); int main(void){ return 0; }",
        typedef_and_function_pointer_config(),
    ));
    assert!(error.contains("legacy scalar/array HIR"), "{error}");
    assert!(error.contains("fn() -> i32"), "{error}");
}

#[test]
fn typedef_void_parameter_list_is_zero_parameter_prototype_after_type_folding() {
    let error = error_string(build_typed_hir_with_config(
        "typedef void V; int (*fp)(V); int main(void){ return 0; }",
        typedef_and_function_pointer_config(),
    ));
    assert!(error.contains("legacy scalar/array HIR"), "{error}");
    assert!(error.contains("fn() -> i32"), "{error}");

    for (source, expected) in [
        (
            "typedef void V; int (*fp)(V x); int main(void){ return 0; }",
            "void parameter must not declare an object",
        ),
        (
            "typedef void V; int (*fp)(V, int); int main(void){ return 0; }",
            "void parameter list must contain only void",
        ),
        (
            "typedef void V; int (*fp)(V, ...); int main(void){ return 0; }",
            "void parameter list must contain only void",
        ),
    ] {
        let error = error_string(build_typed_hir_with_config(
            source,
            typedef_and_function_pointer_config(),
        ));
        assert!(error.contains(expected), "{error}");
    }
}

#[test]
fn void_pointer_parameter_is_not_treated_as_void_parameter_list() {
    let error = error_string(build_typed_hir_with_config(
        "int (*fp)(void *p); int main(void){ return 0; }",
        typedef_and_function_pointer_config(),
    ));
    assert!(error.contains("legacy scalar/array HIR"), "{error}");
    assert!(error.contains("fn(*void) -> i32"), "{error}");
}

#[test]
fn array_parameter_type_is_adjusted_to_pointer_canonical_type() {
    for source in [
        "int (*fp)(int a[3]); int main(void){ return 0; }",
        "int (*fp)(int *a); int main(void){ return 0; }",
    ] {
        let error = error_string(build_typed_hir_with_config(
            source,
            typedef_and_function_pointer_config(),
        ));
        assert!(error.contains("legacy scalar/array HIR"), "{error}");
        assert!(error.contains("fn(*i32) -> i32"), "{error}");
        assert!(!error.contains("[i32; 3]"), "{error}");
    }
}

#[test]
fn common_c_function_definition_keeps_recursive_declarator_ast() {
    let mut parser = match Parser::new_with_profile_and_features(
        "typedef int I; I f(I x) { return x + 1; }",
        LanguageProfile::CommonC,
        CommonCFeatureSet::empty().with(CommonCFeature::Typedefs),
    ) {
        Ok(parser) => parser,
        Err(error) => panic!("{error}"),
    };
    let ast = match parser.parse_program() {
        Ok(ast) => ast,
        Err(error) => panic!("{error}"),
    };

    let starlight_compiler::frontend::ast::Item::CommonCFunction(function) = &ast.items[1] else {
        panic!("expected CommonC function definition");
    };
    let starlight_compiler::frontend::ast::CommonCDeclarator::Function { params, .. } =
        &function.declarator
    else {
        panic!("expected recursive function declarator");
    };
    let starlight_compiler::frontend::ast::CommonCFunctionParams::Prototype(params) = params else {
        panic!("expected prototype parameters");
    };
    assert_eq!(function.declarator.name(), Some("f"));
    assert_eq!(params[0].declarator.name(), Some("x"));
}

#[test]
fn pointer_return_function_definitions_route_to_common_c_function() {
    for source in ["int *f(void) { return 0; }", "int *(f)(void) { return 0; }"] {
        let mut parser = match Parser::new_with_profile_and_features(
            source,
            LanguageProfile::CommonC,
            CommonCFeatureSet::empty().with(CommonCFeature::Typedefs),
        ) {
            Ok(parser) => parser,
            Err(error) => panic!("{error}"),
        };
        let ast = match parser.parse_program() {
            Ok(ast) => ast,
            Err(error) => panic!("{error}"),
        };
        assert!(
            matches!(
                &ast.items[0],
                starlight_compiler::frontend::ast::Item::CommonCFunction(_)
            ),
            "{ast:?}"
        );

        let error = error_string(build_typed_hir_with_config(source, typedef_config()));
        assert!(
            error.contains("function return type '*i32' cannot be lowered"),
            "{error}"
        );
    }
}

#[test]
fn function_pointer_object_stays_common_c_decl() {
    let mut parser = match Parser::new_with_profile_and_features(
        "int (*fp)(void);",
        LanguageProfile::CommonC,
        CommonCFeatureSet::empty()
            .with(CommonCFeature::Typedefs)
            .with(CommonCFeature::FunctionPointers),
    ) {
        Ok(parser) => parser,
        Err(error) => panic!("{error}"),
    };
    let ast = match parser.parse_program() {
        Ok(ast) => ast,
        Err(error) => panic!("{error}"),
    };
    assert!(
        matches!(
            &ast.items[0],
            starlight_compiler::frontend::ast::Item::CommonCDecl(_)
        ),
        "{ast:?}"
    );
}

#[test]
fn typedef_return_and_param_function_definition_reaches_codegen() {
    let asm = match compile_to_asm_with_config(
        "typedef int I; I f(I x) { return x + 1; } int main(void) { return f(41); }",
        typedef_config(),
    ) {
        Ok(asm) => asm,
        Err(error) => panic!("{error}"),
    };

    assert!(asm.contains(".globl f"), "{asm}");
    assert!(asm.contains(".globl main"), "{asm}");
}

#[test]
fn function_prototype_then_definition_is_accepted() {
    let asm = match compile_to_asm_with_config(
        "int f(int); int f(int x) { return x + 1; } int main(void) { return f(41); }",
        typedef_config(),
    ) {
        Ok(asm) => asm,
        Err(error) => panic!("{error}"),
    };

    assert!(asm.contains(".globl f"), "{asm}");
    assert!(asm.contains(".globl main"), "{asm}");
}

#[test]
fn unspecified_declaration_then_empty_definition_is_exact_prototype() {
    for source in [
        "int f(); int f() { return 7; } int main(void) { return f(); }",
        "int f(); int f(void) { return 7; } int main(void) { return f(); }",
    ] {
        let asm = match compile_to_asm_with_config(source, typedef_config()) {
            Ok(asm) => asm,
            Err(error) => panic!("{error}"),
        };

        assert!(asm.contains(".globl f"), "{asm}");
        assert!(asm.contains(".globl main"), "{asm}");
    }
}

#[test]
fn function_typedef_prototype_then_definition_is_accepted() {
    let asm = match compile_to_asm_with_config(
        "typedef int F(int); F f; int f(int x) { return x; } int main(void) { return f(7); }",
        typedef_config(),
    ) {
        Ok(asm) => asm,
        Err(error) => panic!("{error}"),
    };

    assert!(asm.contains(".globl f"), "{asm}");
    assert!(asm.contains(".globl main"), "{asm}");
}

#[test]
fn function_prototype_mismatch_and_duplicate_definition_are_rejected() {
    for (source, expected) in [
        (
            "int f(int); int f(float x) { return 0; } int main(void) { return 0; }",
            "incompatible function declaration for 'f'",
        ),
        (
            "int f(int); int f() { return 0; } int main(void) { return 0; }",
            "incompatible function declaration for 'f'",
        ),
        (
            "int f(int x) { return x; } int f(int x) { return x; } int main(void) { return 0; }",
            "duplicate definition of 'f'",
        ),
    ] {
        let error = error_string(build_typed_hir_with_config(source, typedef_config()));
        assert!(error.contains(expected), "{error}");
    }
}

#[test]
fn real_object_then_function_definition_conflict_is_rejected_by_hir() {
    let error = error_string(build_typed_hir_with_config(
        "int f; int f(int x) { return x; } int main(void) { return 0; }",
        typedef_config(),
    ));

    assert!(
        error.contains("incompatible function declaration for 'f'"),
        "{error}"
    );
}

#[test]
fn standalone_unspecified_function_declaration_fails_abi_planning() {
    for source in [
        "int f(); int main(void) { return 0; }",
        "int f(); int f(void); int main(void) { return 0; }",
    ] {
        let error = error_string(build_typed_hir_with_config(source, typedef_config()));
        assert!(
            error.contains("unspecified function parameter ABI classification is not supported"),
            "{error}"
        );
    }
}

#[test]
fn function_prototype_without_parameter_names_keeps_full_signature() {
    let error = error_string(build_typed_hir_with_config(
        "int f(int); int f(void) { return 0; } int main(void) { return f(1); }",
        typedef_config(),
    ));
    assert!(
        error.contains("incompatible function declaration for 'f'"),
        "{error}"
    );
}

#[test]
fn common_c_array_parameters_lower_to_existing_array_abi() {
    for source in [
        "int sum(int a[3]) { return a[0] + a[1] + a[2]; } int main(void) { int v[3] = {1,2,3}; return sum(v); }",
        "int first(int a[]) { return a[0]; } int main(void) { int v[1] = {7}; return first(v); }",
        "typedef int Row[3]; int sum(Row a) { return a[0] + a[1] + a[2]; } int main(void) { Row v = {1,2,3}; return sum(v); }",
    ] {
        let asm = match compile_to_asm_with_config(source, typedef_config()) {
            Ok(asm) => asm,
            Err(error) => panic!("{error}"),
        };
        assert!(asm.contains(".globl main"), "{asm}");
    }
}

#[test]
fn abstract_parameter_declarators_parse_and_type() {
    for (source, expected) in [
        (
            "int (*fp)(int *); int main(void){ return 0; }",
            "fn(*i32) -> i32",
        ),
        (
            "int (*fp)(int [3]); int main(void){ return 0; }",
            "fn(*i32) -> i32",
        ),
        (
            "int (*fp)(int (void)); int main(void){ return 0; }",
            "*fn() -> i32",
        ),
        (
            "int (*fp)(int (*)(int)); int main(void){ return 0; }",
            "*fn(i32) -> i32",
        ),
    ] {
        let error = error_string(build_typed_hir_with_config(
            source,
            typedef_and_function_pointer_config(),
        ));
        assert!(error.contains("legacy scalar/array HIR"), "{error}");
        assert!(error.contains(expected), "{error}");
    }
}

#[test]
fn function_parameter_type_is_adjusted_to_pointer_and_gated() {
    let source = "int (*fp)(int cb(void)); int main(void){ return 0; }";
    let gate_error = error_string(build_typed_hir_with_config(source, typedef_config()));
    assert!(gate_error.contains("function-pointers"), "{gate_error}");

    let lowering_error = error_string(build_typed_hir_with_config(
        source,
        typedef_and_function_pointer_config(),
    ));
    assert!(
        lowering_error.contains("legacy scalar/array HIR"),
        "{lowering_error}"
    );
    assert!(lowering_error.contains("*fn() -> i32"), "{lowering_error}");
}

#[test]
fn invalid_array_element_types_are_rejected_during_common_c_type_folding() {
    for (source, expected) in [
        (
            "void a[3]; int main(void) { return 0; }",
            "array cannot have element type void",
        ),
        (
            "typedef void V; V a[3]; int main(void) { return 0; }",
            "array cannot have element type void",
        ),
        (
            "typedef int F(void); F a[3]; int main(void) { return 0; }",
            "array cannot have function element type",
        ),
    ] {
        let error = error_string(build_typed_hir_with_config(source, typedef_config()));
        assert!(error.contains(expected), "{error}");
        assert!(!error.contains("legacy scalar/array HIR"), "{error}");
    }
}

#[test]
fn typedef_scope_begins_after_each_declarator_in_one_declaration() {
    if let Err(error) = build_typed_hir_with_config(
        "typedef int T, F(T); int main(void) { return 0; }",
        typedef_config(),
    ) {
        panic!("{error}");
    }
}

#[test]
fn invalid_void_and_variadic_parameter_lists_are_rejected() {
    for (source, expected) in [
        (
            "int f(void x) { return 0; }",
            "void parameter must not declare an object",
        ),
        (
            "int f(void, int x) { return 0; }",
            "void parameter list must contain only void",
        ),
        (
            "int f(...) { return 0; }",
            "variadic parameter list requires at least one fixed parameter",
        ),
        (
            "int f(void, ...) { return 0; }",
            "void parameter list must contain only void",
        ),
    ] {
        let error = error_string(build_typed_hir_with_config(source, typedef_config()));
        assert!(error.contains(expected), "{error}");
    }
}

#[test]
fn prototype_parameter_names_have_scope_during_parameter_parsing() {
    let shadow_error = error_string(build_typed_hir_with_config(
        "typedef int T; int f(int T, T x) { return T; } int main(void){ return 0; }",
        typedef_config(),
    ));
    assert!(
        shadow_error.contains("expected CommonC type specifier"),
        "{shadow_error}"
    );

    let duplicate_error = error_string(build_typed_hir_with_config(
        "int f(int x, int x) { return x; } int main(void){ return 0; }",
        typedef_config(),
    ));
    assert!(
        duplicate_error.contains("duplicate definition of 'x'"),
        "{duplicate_error}"
    );
}

#[test]
fn function_returning_array_is_rejected_precisely() {
    let error = error_string(build_typed_hir_with_config(
        "typedef int Row[4]; Row f(); int main(){ return 0; }",
        typedef_config(),
    ));

    assert!(
        error.contains("function cannot return array type"),
        "{error}"
    );
}

#[test]
fn typedef_object_same_scope_conflict_has_a_span() {
    let mut parser = match Parser::new_with_profile_and_features(
        "typedef int I; int I;",
        LanguageProfile::CommonC,
        CommonCFeatureSet::empty().with(CommonCFeature::Typedefs),
    ) {
        Ok(parser) => parser,
        Err(error) => panic!("{error}"),
    };
    let error = match parser.parse_program() {
        Ok(_) => panic!("expected redefinition to fail"),
        Err(error) => error,
    };

    assert!(error.to_string().contains("duplicate definition of 'I'"));
    assert!(
        error
            .diagnostics()
            .iter()
            .any(|diagnostic| diagnostic.span.is_some())
    );
}

#[test]
fn compatible_typedef_redeclaration_is_accepted_by_hir() {
    let asm = match compile_to_asm_with_config(
        "typedef int I; typedef int I; int main(void) { I x = 1; return x; }",
        typedef_config(),
    ) {
        Ok(asm) => asm,
        Err(error) => panic!("{error}"),
    };

    assert!(asm.contains(".globl main"), "{asm}");
}

#[test]
fn incompatible_typedef_redeclaration_is_rejected_by_hir_with_span() {
    let error = match build_typed_hir_with_config(
        "typedef int I; typedef float I; int main(void) { return 0; }",
        typedef_config(),
    ) {
        Ok(_) => panic!("expected compilation to fail"),
        Err(error) => error,
    };

    assert!(
        error
            .to_string()
            .contains("incompatible typedef redefinition of 'I'"),
        "{error}"
    );
    assert!(
        error
            .diagnostics()
            .iter()
            .any(|diagnostic| diagnostic.span.is_some())
    );
}
