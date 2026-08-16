use starlight_compiler::hir::{
    CIntegerKind, ConstValue, DataLayout, GlobalInit, HirBlockItem, HirExpr, HirExprKind, HirStmt,
    IntSign, ScalarType, TypeContext, ValueType,
};
use starlight_compiler::{
    CompileOptions, CompilerConfig, LanguageProfile, TypeFeature, TypeFeatureSet,
    build_typed_hir_with_config, compile_to_asm_with_config,
};

fn scalar_integer_config() -> CompilerConfig {
    CompilerConfig::new()
        .with_language_profile(LanguageProfile::CommonC)
        .with_type_features(TypeFeatureSet::empty().with(TypeFeature::ScalarIntegers))
}

fn scalar_integer_o1_config() -> CompilerConfig {
    scalar_integer_config().with_compile_options(CompileOptions { optimize: true })
}

fn error_string<T>(result: Result<T, starlight_compiler::error::CompileError>) -> String {
    match result {
        Ok(_) => panic!("expected compilation to fail"),
        Err(error) => error.to_string(),
    }
}

fn main_return_expr(source: &str) -> HirExpr {
    function_return_expr(source, "main")
}

fn function_return_expr(source: &str, name: &str) -> HirExpr {
    function_return_expr_with_config(source, name, scalar_integer_config())
}

fn function_return_expr_with_config(source: &str, name: &str, config: CompilerConfig) -> HirExpr {
    let program = match build_typed_hir_with_config(source, config) {
        Ok(program) => program,
        Err(error) => panic!("{error}"),
    };
    let Some(function) = program.functions.iter().find(|function| {
        matches!(
            program.symbols.get(function.symbol),
            Some(symbol) if symbol.name == name
        )
    }) else {
        panic!("expected function {name}");
    };
    let Some(HirBlockItem::Stmt(HirStmt::Return(Some(expr)))) = function.body.items.last() else {
        panic!("expected scalar return expression");
    };
    expr.clone()
}

fn global_bytes(source: &str, name: &str) -> Vec<u8> {
    let program = match build_typed_hir_with_config(source, scalar_integer_config()) {
        Ok(program) => program,
        Err(error) => panic!("{error}"),
    };
    let Some(global) = program.globals.iter().find(|global| {
        matches!(
            program.symbols.get(global.symbol),
            Some(symbol) if symbol.name == name
        )
    }) else {
        panic!("expected global {name}");
    };
    let GlobalInit::ConstBytes(bytes) = &global.init else {
        panic!("expected byte global initializer");
    };
    bytes.clone()
}

#[test]
fn scalar_integer_feature_is_default_off() {
    let source = "char value; int main(void) { return 0; }";
    let error = error_string(build_typed_hir_with_config(
        source,
        CompilerConfig::new().with_language_profile(LanguageProfile::CommonC),
    ));

    assert!(error.contains("scalar-integers"), "{error}");
}

#[test]
fn scalar_integer_feature_requires_common_c() {
    let source = "int main() { return 0; }";
    let error = error_string(build_typed_hir_with_config(
        source,
        CompilerConfig::new()
            .with_type_features(TypeFeatureSet::empty().with(TypeFeature::ScalarIntegers)),
    ));

    assert!(error.contains("CommonC language profile"), "{error}");
}

#[test]
fn parser_accepts_standard_integer_specifier_orders() {
    let source = r#"
        _Bool b;
        char c;
        signed char sc;
        unsigned char uc;
        short s;
        unsigned short us;
        signed int si;
        unsigned ui;
        long l;
        unsigned long ul;
        long long ll;
        unsigned long long ull;
        int main(void) { return 0; }
    "#;

    if let Err(error) = build_typed_hir_with_config(source, scalar_integer_config()) {
        panic!("{error}");
    }
}

#[test]
fn parser_rejects_conflicting_integer_specifiers() {
    let error = error_string(build_typed_hir_with_config(
        "unsigned signed int x; int main(void) { return 0; }",
        scalar_integer_config(),
    ));

    assert!(
        error.contains("conflicting") || error.contains("duplicate"),
        "{error}"
    );
}

#[test]
fn rv64_lp64d_integer_layouts_are_fixed() {
    let types = TypeContext::new();
    let layout = DataLayout::rv64_lp64d();

    assert_eq!(
        layout.object_layout(&types, types.c_integer(CIntegerKind::Bool)),
        Ok((1_u64, 1_u64).into())
    );
    assert_eq!(
        layout.object_layout(
            &types,
            types.c_integer(CIntegerKind::Short(IntSign::Unsigned)),
        ),
        Ok((2_u64, 2_u64).into())
    );
    assert_eq!(
        layout.object_layout(&types, types.c_integer(CIntegerKind::Long(IntSign::Signed)),),
        Ok((8_u64, 8_u64).into())
    );
}

#[test]
fn signed_int_spellings_share_legacy_int_type_identity() {
    let types = TypeContext::new();

    assert_eq!(
        types.c_integer(CIntegerKind::Int(IntSign::Signed)),
        types.i32()
    );
}

#[test]
fn narrow_integer_arithmetic_uses_integer_promotions() {
    let expr = main_return_expr(
        r#"
        int main(void) {
            unsigned char a = 250;
            signed char b = 3;
            return a + b;
        }
    "#,
    );

    let ValueType::Scalar(ScalarType::I32) = expr.ty else {
        panic!("expected promoted int expression, got {:?}", expr.ty);
    };
    let binary = match expr.kind {
        HirExprKind::Binary { lhs, rhs, .. } => (lhs, rhs),
        HirExprKind::Cast {
            expr,
            to: ScalarType::I32,
        } => match expr.kind {
            HirExprKind::Binary { lhs, rhs, .. } => (lhs, rhs),
            other => panic!("expected binary expression, got {other:?}"),
        },
        other => panic!("expected promoted binary expression, got {other:?}"),
    };
    let (lhs, rhs) = binary;
    assert_eq!(lhs.ty, ValueType::Scalar(ScalarType::I32));
    assert_eq!(rhs.ty, ValueType::Scalar(ScalarType::I32));
}

#[test]
fn mixed_signed_unsigned_uses_usual_arithmetic_conversions() {
    let expr = main_return_expr(
        r#"
        int main(void) {
            unsigned int u = 1;
            long l = -1;
            return u + l;
        }
    "#,
    );

    let HirExprKind::Cast {
        expr,
        to: ScalarType::I32,
    } = expr.kind
    else {
        panic!("expected return cast to int");
    };
    assert_eq!(
        expr.ty,
        ValueType::Scalar(ScalarType::CInteger(CIntegerKind::Long(IntSign::Signed)))
    );
}

#[test]
fn integer_literals_select_64_bit_suffix_types_without_truncation() {
    let expr = function_return_expr(
        r#"
        unsigned long long f(void) {
            return 18446744073709551615ULL;
        }
        int main(void) { return 0; }
    "#,
        "f",
    );

    assert_eq!(
        expr.ty,
        ValueType::Scalar(ScalarType::CInteger(CIntegerKind::LongLong(
            IntSign::Unsigned
        )))
    );
    let HirExprKind::Const(ConstValue::Integer { bits, ty }) = expr.kind else {
        panic!("expected typed integer literal");
    };
    assert_eq!(bits, u64::MAX);
    assert_eq!(
        ty,
        ScalarType::CInteger(CIntegerKind::LongLong(IntSign::Unsigned))
    );
}

#[test]
fn oversized_integer_literal_is_rejected() {
    let error = error_string(build_typed_hir_with_config(
        "unsigned long long g = 18446744073709551616ULL; int main(void) { return 0; }",
        scalar_integer_config(),
    ));

    assert!(error.contains("too large"), "{error}");
}

#[test]
fn legacy_integer_literals_keep_old_i64_then_i32_truncation() {
    let expr = function_return_expr_with_config(
        "int main() { return 4294967295; }",
        "main",
        CompilerConfig::new(),
    );

    let HirExprKind::Const(ConstValue::I32(value)) = expr.kind else {
        panic!("expected legacy i32 literal");
    };
    assert_eq!(value, -1);
}

#[test]
fn signed_negative_constant_extends_when_initialized_as_long() {
    let bytes = global_bytes("long g = -1; int main(void) { return 0; }", "g");

    assert_eq!(bytes, vec![0xff; 8]);
}

#[test]
fn bool_constant_initialization_canonicalizes_nonzero_to_one() {
    let bytes = global_bytes("_Bool g = 256; int main(void) { return 0; }", "g");

    assert_eq!(bytes, vec![1]);
}

#[test]
fn constant_shift_uses_promoted_lhs_type_not_uac() {
    let expr = function_return_expr(
        r#"
        unsigned long f(void) {
            return 1U << 1L;
        }
        int main(void) { return 0; }
    "#,
        "f",
    );

    let HirExprKind::Cast { expr, to } = expr.kind else {
        panic!("expected cast from shifted unsigned int to unsigned long");
    };
    assert_eq!(
        to,
        ScalarType::CInteger(CIntegerKind::Long(IntSign::Unsigned))
    );
    assert_eq!(
        expr.ty,
        ValueType::Scalar(ScalarType::CInteger(CIntegerKind::Int(IntSign::Unsigned)))
    );
}

#[test]
fn narrow_integer_objects_use_narrow_load_store_opcodes() {
    let source = r#"
        unsigned char g = 251;
        int main(void) {
            unsigned char x = g;
            x = x + 1;
            return x;
        }
    "#;

    let asm = match compile_to_asm_with_config(source, scalar_integer_config()) {
        Ok(asm) => asm,
        Err(error) => panic!("{error}"),
    };

    assert!(asm.contains("\tlbu "), "{asm}");
    assert!(asm.contains("\tsb "), "{asm}");
}

#[test]
fn plain_char_uses_unsigned_load_opcode_on_rv64_lp64d() {
    let source = r#"
        char g = 255;
        int main(void) {
            char x = g;
            return x;
        }
    "#;

    let asm = match compile_to_asm_with_config(source, scalar_integer_config()) {
        Ok(asm) => asm,
        Err(error) => panic!("{error}"),
    };

    assert!(asm.contains("\tlbu "), "{asm}");
}

#[test]
fn scalar_integer_global_arrays_use_exact_little_endian_object_bytes() {
    let long_bytes = global_bytes(
        "long g[2] = {0x1122334455667788L, -1L}; int main(void) { return 0; }",
        "g",
    );
    assert_eq!(
        long_bytes,
        vec![
            0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
            0xff, 0xff,
        ]
    );

    let short_bytes = global_bytes(
        "unsigned short h[3] = {1, 0x0203}; int main(void) { return 0; }",
        "h",
    );
    assert_eq!(short_bytes, vec![1, 0, 3, 2, 0, 0]);
}

#[test]
fn mixed_case_long_long_literal_suffix_is_accepted() {
    let expr = function_return_expr(
        r#"
        unsigned long long f(void) {
            return 1uLl;
        }
        int main(void) { return 0; }
    "#,
        "f",
    );

    assert_eq!(
        expr.ty,
        ValueType::Scalar(ScalarType::CInteger(CIntegerKind::LongLong(
            IntSign::Unsigned
        )))
    );
}

#[test]
fn signed_long_constant_overflow_is_rejected() {
    let error = error_string(build_typed_hir_with_config(
        "long g = 9223372036854775807L + 1L; int main(void) { return 0; }",
        scalar_integer_config(),
    ));

    assert!(error.contains("overflows"), "{error}");
}

#[test]
fn scalar_integer_gate_controls_signed_int_constant_overflow_policy() {
    build_typed_hir_with_config(
        "int g = 2147483647 + 1; int main() { return 0; }",
        CompilerConfig::new(),
    )
    .unwrap_or_else(|error| panic!("{error}"));

    let error = error_string(build_typed_hir_with_config(
        "int g = 2147483647 + 1; int main(void) { return 0; }",
        scalar_integer_config(),
    ));

    assert!(error.contains("overflows"), "{error}");
}

#[test]
fn o1_scalar_integer_program_lowers_without_i32_constant_fallbacks() {
    let source = r#"
        unsigned int bump(unsigned int x) {
            return x + 1U;
        }
        unsigned long long f(unsigned char a, unsigned int b, unsigned long long c) {
            unsigned int y = bump(b);
            return c + y + a;
        }
        int main(void) {
            return f(255, 4294967295U, 1ULL) == 4294967551ULL;
        }
    "#;

    let asm = match compile_to_asm_with_config(source, scalar_integer_o1_config()) {
        Ok(asm) => asm,
        Err(error) => panic!("{error}"),
    };
    assert!(asm.contains("\t.globl main"), "{asm}");
}

#[test]
fn float_integer_casts_select_width_and_signedness_opcodes() {
    let source = r#"
        float from_uint(unsigned int x) { return x; }
        float from_ull(unsigned long long x) { return x; }
        unsigned int to_uint(float x) { return x; }
        unsigned long long to_ull(float x) { return x; }
        long to_long(float x) { return x; }
        _Bool to_bool(float x) { return x; }
        int main(void) { return 0; }
    "#;

    let asm = match compile_to_asm_with_config(source, scalar_integer_config()) {
        Ok(asm) => asm,
        Err(error) => panic!("{error}"),
    };

    for opcode in [
        "\tfcvt.s.wu ",
        "\tfcvt.s.lu ",
        "\tfcvt.wu.s ",
        "\tfcvt.lu.s ",
        "\tfcvt.l.s ",
        "\tfeq.s ",
        "\txori ",
    ] {
        assert!(asm.contains(opcode), "missing {opcode} in:\n{asm}");
    }
}
