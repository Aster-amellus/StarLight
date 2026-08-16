use starlight_compiler::hir::{
    CIntegerKind, DataLayout, HirBlockItem, HirExpr, HirExprKind, HirStmt, IntSign, ScalarType,
    TypeContext, ValueType,
};
use starlight_compiler::{
    CompilerConfig, LanguageProfile, TypeFeature, TypeFeatureSet, build_typed_hir_with_config,
    compile_to_asm_with_config,
};

fn scalar_integer_config() -> CompilerConfig {
    CompilerConfig::new()
        .with_language_profile(LanguageProfile::CommonC)
        .with_type_features(TypeFeatureSet::empty().with(TypeFeature::ScalarIntegers))
}

fn error_string<T>(result: Result<T, starlight_compiler::error::CompileError>) -> String {
    match result {
        Ok(_) => panic!("expected compilation to fail"),
        Err(error) => error.to_string(),
    }
}

fn main_return_expr(source: &str) -> HirExpr {
    let program = match build_typed_hir_with_config(source, scalar_integer_config()) {
        Ok(program) => program,
        Err(error) => panic!("{error}"),
    };
    let Some(function) = program.functions.iter().find(|function| {
        matches!(
            program.symbols.get(function.symbol),
            Some(symbol) if symbol.name == "main"
        )
    }) else {
        panic!("expected main function");
    };
    let Some(HirBlockItem::Stmt(HirStmt::Return(Some(expr)))) = function.body.items.last() else {
        panic!("expected scalar return expression");
    };
    expr.clone()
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
