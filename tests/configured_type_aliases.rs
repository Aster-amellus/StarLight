use starlight_compiler::error::Span;
use starlight_compiler::frontend::ast::{
    CommonCDeclarator, CommonCFunctionDecl, CommonCFunctionParams, CommonCParam, CommonCTypeSpec,
    Item, Program, Type,
};
use starlight_compiler::frontend::features::{CommonCFeature, CommonCFeatureSet};
use starlight_compiler::{
    CompilerConfig, DraftTypeSpec, LanguageProfile, TypeFeature, TypeFeatureSet,
    build_typed_hir_with_config, compile_to_asm_with_config, hir,
};

const CONTEXTUAL_ALIASES: &str = r#"
{
  "schema_version": 1,
  "aliases": [
    { "name": "INT", "target": "int", "binding": "contextual" },
    { "name": "REAL", "target": "float", "binding": "contextual" },
    { "name": "VOID", "target": "void", "binding": "contextual" }
  ]
}
"#;

const CONTEXTUAL_ALIASES_REORDERED: &str = r#"
{
  "schema_version": 1,
  "aliases": [
    { "binding": "contextual", "target": "void", "name": "VOID" },
    { "target": "float", "name": "REAL", "binding": "contextual" },
    { "name": "INT", "binding": "contextual", "target": "int" }
  ]
}
"#;

const RESERVED_INT_ALIAS: &str = r#"
{
  "schema_version": 1,
  "aliases": [
    { "name": "INT", "target": "int", "binding": "reserved" }
  ]
}
"#;

fn config_with_aliases(json: &str) -> CompilerConfig {
    let type_spec = DraftTypeSpec::from_json(json)
        .expect("valid draft type spec JSON was rejected")
        .validate()
        .expect("valid draft type spec did not validate");

    CompilerConfig::new()
        .with_language_profile(LanguageProfile::CommonC)
        .with_type_features(TypeFeatureSet::empty().with(TypeFeature::Aliases))
        .with_type_spec(type_spec)
}

fn config_with_aliases_and_typedefs(json: &str) -> CompilerConfig {
    config_with_aliases(json)
        .with_common_c_features(CommonCFeatureSet::empty().with(CommonCFeature::Typedefs))
}

fn config_with_aliases_and_common_c_features(
    json: &str,
    common_c_features: CommonCFeatureSet,
) -> CompilerConfig {
    config_with_aliases(json).with_common_c_features(common_c_features)
}

fn config_with_type_spec_but_no_alias_feature(json: &str) -> CompilerConfig {
    let type_spec = DraftTypeSpec::from_json(json)
        .expect("valid draft type spec JSON was rejected")
        .validate()
        .expect("valid draft type spec did not validate");

    CompilerConfig::new()
        .with_language_profile(LanguageProfile::CommonC)
        .with_type_spec(type_spec)
}

fn sysy_config_with_aliases(json: &str) -> CompilerConfig {
    let type_spec = DraftTypeSpec::from_json(json)
        .expect("valid draft type spec JSON was rejected")
        .validate()
        .expect("valid draft type spec did not validate");

    CompilerConfig::new()
        .with_type_features(TypeFeatureSet::empty().with(TypeFeature::Aliases))
        .with_type_spec(type_spec)
}

fn error_string<T>(result: Result<T, starlight_compiler::error::CompileError>) -> String {
    match result {
        Ok(_) => panic!("expected compilation to fail"),
        Err(error) => error.to_string(),
    }
}

fn assert_no_internal_error_or_panic(error: &str) {
    let lowered = error.to_ascii_lowercase();

    assert!(!lowered.contains("internal error"), "{error}");
    assert!(!lowered.contains("panic"), "{error}");
}

#[test]
fn contextual_int_float_and_void_aliases_reach_codegen() {
    let source = r#"
        INT global_count = 1;

        VOID store(VOID *destination) {
            return;
        }

        int main(void) {
            INT local_count = 41;
            {
                REAL scale = 2.0;
            }
            return global_count + local_count;
        }
    "#;

    let asm = match compile_to_asm_with_config(source, config_with_aliases(CONTEXTUAL_ALIASES)) {
        Ok(asm) => asm,
        Err(error) => panic!("{error}"),
    };

    assert!(asm.contains(".globl main"), "{asm}");
}

#[test]
fn contextual_alias_can_type_global_declarations() {
    let source = r#"
        INT counter = 7;
        int main(void) { return counter; }
    "#;

    if let Err(error) = build_typed_hir_with_config(source, config_with_aliases(CONTEXTUAL_ALIASES))
    {
        panic!("{error}");
    }
}

#[test]
fn contextual_alias_can_type_block_declarations() {
    let source = r#"
        int main(void) {
            INT counter = 7;
            return counter;
        }
    "#;

    if let Err(error) = build_typed_hir_with_config(source, config_with_aliases(CONTEXTUAL_ALIASES))
    {
        panic!("{error}");
    }
}

#[test]
fn contextual_alias_shadowed_by_inner_object_is_not_a_type_name() {
    let source = r#"
        int main(void) {
            int INT = 7;
            {
                INT counter = 1;
                return counter;
            }
        }
    "#;

    let error = error_string(build_typed_hir_with_config(
        source,
        config_with_aliases(CONTEXTUAL_ALIASES),
    ));

    assert_no_internal_error_or_panic(&error);
}

#[test]
fn reserved_alias_cannot_be_shadowed_by_object_declaration() {
    let source = "int main(void) { int INT = 1; return INT; }";
    let error = error_string(build_typed_hir_with_config(
        source,
        config_with_aliases(RESERVED_INT_ALIAS),
    ));

    assert!(error.contains("reserved type alias 'INT'"), "{error}");
}

#[test]
fn reserved_alias_cannot_be_shadowed_by_typedef_declaration() {
    let source = "typedef int INT; int main(void) { return 0; }";
    let error = error_string(build_typed_hir_with_config(
        source,
        config_with_aliases_and_typedefs(RESERVED_INT_ALIAS),
    ));

    assert!(error.contains("reserved type alias 'INT'"), "{error}");
}

#[test]
fn reserved_alias_cannot_be_shadowed_by_parameter_declaration() {
    let source =
        "int passthrough(int INT) { return INT; } int main(void) { return passthrough(1); }";
    let error = error_string(build_typed_hir_with_config(
        source,
        config_with_aliases(RESERVED_INT_ALIAS),
    ));

    assert!(error.contains("reserved type alias 'INT'"), "{error}");
}

#[test]
fn hir_rejects_reserved_alias_in_hand_built_function_prototype_parameter() {
    let type_spec = DraftTypeSpec::from_json(RESERVED_INT_ALIAS)
        .expect("valid draft type spec JSON was rejected")
        .validate()
        .expect("valid draft type spec did not validate");
    let span = Span::new(0, 0, 1, 1);
    let program = Program {
        profile: LanguageProfile::CommonC,
        common_c_features: CommonCFeatureSet::empty(),
        type_features: TypeFeatureSet::empty().with(TypeFeature::Aliases),
        type_spec: Box::new(type_spec),
        items: vec![Item::CommonCFunctionDecl(CommonCFunctionDecl {
            base: CommonCTypeSpec::Builtin(Type::Int),
            declarator: CommonCDeclarator::Function {
                span,
                declarator: Box::new(CommonCDeclarator::Identifier {
                    name: "prototype".to_string(),
                    span,
                }),
                params: CommonCFunctionParams::Prototype(vec![CommonCParam {
                    base: CommonCTypeSpec::Builtin(Type::Int),
                    declarator: CommonCDeclarator::Identifier {
                        name: "INT".to_string(),
                        span,
                    },
                }]),
                variadic: false,
            },
        })],
    };

    let error = error_string(hir::build_typed_hir(&program));

    assert!(error.contains("reserved type alias 'INT'"), "{error}");
}

#[test]
fn reserved_alias_can_still_be_used_as_a_type_name() {
    let source = r#"
        INT counter = 7;
        int main(void) {
            INT local = counter;
            return local;
        }
    "#;

    if let Err(error) = build_typed_hir_with_config(source, config_with_aliases(RESERVED_INT_ALIAS))
    {
        panic!("{error}");
    }
}

#[test]
fn reserved_alias_cannot_be_used_as_struct_tag() {
    let source = "struct INT { int value; }; int main(void) { return 0; }";
    let error = error_string(build_typed_hir_with_config(
        source,
        config_with_aliases_and_common_c_features(
            RESERVED_INT_ALIAS,
            CommonCFeatureSet::empty().with(CommonCFeature::Structs),
        ),
    ));

    assert!(error.contains("reserved type alias 'INT'"), "{error}");
}

#[test]
fn reserved_alias_cannot_be_used_as_record_member() {
    let source = "struct Box { int INT; }; int main(void) { return 0; }";
    let error = error_string(build_typed_hir_with_config(
        source,
        config_with_aliases_and_common_c_features(
            RESERVED_INT_ALIAS,
            CommonCFeatureSet::empty().with(CommonCFeature::Structs),
        ),
    ));

    assert!(error.contains("reserved type alias 'INT'"), "{error}");
}

#[test]
fn reserved_alias_cannot_be_used_as_enum_tag() {
    let source = "enum INT { VALUE }; int main(void) { return 0; }";
    let error = error_string(build_typed_hir_with_config(
        source,
        config_with_aliases_and_common_c_features(
            RESERVED_INT_ALIAS,
            CommonCFeatureSet::empty().with(CommonCFeature::Enums),
        ),
    ));

    assert!(error.contains("reserved type alias 'INT'"), "{error}");
}

#[test]
fn reserved_alias_cannot_be_used_as_enum_constant() {
    let source = "enum Color { INT }; int main(void) { return 0; }";
    let error = error_string(build_typed_hir_with_config(
        source,
        config_with_aliases_and_common_c_features(
            RESERVED_INT_ALIAS,
            CommonCFeatureSet::empty().with(CommonCFeature::Enums),
        ),
    ));

    assert!(error.contains("reserved type alias 'INT'"), "{error}");
}

#[test]
fn reserved_alias_cannot_be_used_in_member_access() {
    let source = r#"
        int main(void) {
            struct Box { int value; } box;
            return box.INT;
        }
    "#;
    let error = error_string(build_typed_hir_with_config(
        source,
        config_with_aliases_and_common_c_features(
            RESERVED_INT_ALIAS,
            CommonCFeatureSet::empty().with(CommonCFeature::Structs),
        ),
    ));

    assert!(error.contains("reserved type alias 'INT'"), "{error}");
}

#[test]
fn reserved_alias_cannot_be_used_as_designated_initializer_member() {
    let source = r#"
        struct Box { int value; } box = { .INT = 1 };
        int main(void) { return 0; }
    "#;
    let error = error_string(build_typed_hir_with_config(
        source,
        config_with_aliases_and_common_c_features(
            RESERVED_INT_ALIAS,
            CommonCFeatureSet::empty()
                .with(CommonCFeature::Structs)
                .with(CommonCFeature::DesignatedInitializers),
        ),
    ));

    assert!(error.contains("reserved type alias 'INT'"), "{error}");
}

#[test]
fn alias_type_spec_requires_alias_feature_gate() {
    let source = "INT counter = 1; int main(void) { return counter; }";
    let error = error_string(build_typed_hir_with_config(
        source,
        config_with_type_spec_but_no_alias_feature(CONTEXTUAL_ALIASES),
    ));

    assert!(error.contains("type aliases"), "{error}");
    assert!(error.contains("aliases"), "{error}");
}

#[test]
fn sysy_profile_rejects_alias_feature_even_when_enabled() {
    let source = "int main() { return 0; }";
    let error = error_string(build_typed_hir_with_config(
        source,
        sysy_config_with_aliases(CONTEXTUAL_ALIASES),
    ));

    assert!(error.contains("CommonC language profile"), "{error}");
    assert!(error.contains("aliases"), "{error}");
}

#[test]
fn alias_target_allows_compatible_c_typedef_redefinition() {
    let source = "typedef int INT; INT counter = 3; int main(void) { return counter; }";

    if let Err(error) =
        build_typed_hir_with_config(source, config_with_aliases_and_typedefs(CONTEXTUAL_ALIASES))
    {
        panic!("{error}");
    }
}

#[test]
fn alias_target_rejects_incompatible_c_typedef_redefinition() {
    let source = "typedef float INT; int main(void) { return 0; }";
    let error = error_string(build_typed_hir_with_config(
        source,
        config_with_aliases_and_typedefs(CONTEXTUAL_ALIASES),
    ));

    assert!(
        error.contains("incompatible typedef redefinition"),
        "{error}"
    );
    assert!(error.contains("INT"), "{error}");
}

#[test]
fn unknown_alias_name_is_not_guessed_from_configured_aliases() {
    let source = "COUNT counter = 1; int main(void) { return counter; }";
    let error = error_string(build_typed_hir_with_config(
        source,
        config_with_aliases(CONTEXTUAL_ALIASES),
    ));

    assert_no_internal_error_or_panic(&error);
}

#[test]
fn default_config_still_rejects_configured_alias_syntax() {
    let source = "INT counter = 1; int main(void) { return counter; }";
    let error = error_string(build_typed_hir_with_config(source, CompilerConfig::new()));

    assert!(error.contains("expected type"), "{error}");
}

#[test]
fn different_json_field_and_alias_order_has_same_alias_semantics() {
    let source = r#"
        INT count = 5;
        VOID sink(VOID *p) { return; }
        int main(void) {
            REAL value = 1.0;
            return count;
        }
    "#;

    if let Err(error) = build_typed_hir_with_config(source, config_with_aliases(CONTEXTUAL_ALIASES))
    {
        panic!("{error}");
    }
    if let Err(error) =
        build_typed_hir_with_config(source, config_with_aliases(CONTEXTUAL_ALIASES_REORDERED))
    {
        panic!("{error}");
    }
}
