use starlight_compiler::hir::{
    CIntegerKind, ConstValue, DataLayout, GlobalInit, HirBlockItem, HirExpr, HirExprKind, HirStmt,
    IntSign, ScalarType, TypeContext, ValueType, symbol::SymbolId,
};
use starlight_compiler::lir::LirGlobal;
use starlight_compiler::mir::{
    MirObjectType, MirType, Operand, Rvalue, Statement, verify_mir_program,
};
use starlight_compiler::{
    CommonCFeature, CommonCFeatureSet, CompileOptions, CompilerConfig, LanguageProfile,
    RiscvInstructionTiming, RiscvModuloSchedulerConfig, RiscvSchedResource, TypeFeature,
    TypeFeatureSet, build_mir_with_config, build_typed_hir_with_config,
    codegen::riscv::machine::{MachineOpcode, RvOpcode, global_bytes as lir_global_bytes},
    compile_to_asm_with_config,
};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static TEMP_ID: AtomicU64 = AtomicU64::new(0);

fn scalar_integer_config() -> CompilerConfig {
    CompilerConfig::new()
        .with_language_profile(LanguageProfile::CommonC)
        .with_type_features(TypeFeatureSet::empty().with(TypeFeature::ScalarIntegers))
}

fn scalar_integer_o1_config() -> CompilerConfig {
    scalar_integer_config().with_compile_options(CompileOptions { optimize: true })
}

fn modulo_scheduler_config() -> CompilerConfig {
    scalar_integer_o1_config().with_modulo_scheduler(
        RiscvModuloSchedulerConfig::enabled(2, 2, 1).with_opcode_timing(
            MachineOpcode::Rv(RvOpcode::Lw),
            RiscvInstructionTiming::single_resource(3, 1, RiscvSchedResource::LoadStore, 1),
        ),
    )
}

fn scalar_integer_enum_config() -> CompilerConfig {
    scalar_integer_config()
        .with_common_c_features(CommonCFeatureSet::empty().with(CommonCFeature::Enums))
}

fn scalar_integer_typedef_config() -> CompilerConfig {
    scalar_integer_config()
        .with_common_c_features(CommonCFeatureSet::empty().with(CommonCFeature::Typedefs))
}

fn error_string<T>(result: Result<T, starlight_compiler::error::CompileError>) -> String {
    match result {
        Ok(_) => panic!("expected compilation to fail"),
        Err(error) => error.to_string(),
    }
}

fn temp_path(ext: &str) -> std::path::PathBuf {
    let id = TEMP_ID.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "starlight-common-c-scalars-{}-{id}.{ext}",
        std::process::id()
    ))
}

fn run_starlight(source: &str, config: CompilerConfig) -> i32 {
    let asm = match compile_to_asm_with_config(source, config) {
        Ok(asm) => asm,
        Err(error) => panic!("{error}"),
    };
    run_starlight_assembly(&asm)
}

fn run_starlight_assembly(asm: &str) -> i32 {
    let asm_path = temp_path("s");
    let bin_path = temp_path("bin");
    std::fs::write(&asm_path, asm).unwrap();
    let status = Command::new("riscv64-linux-gnu-gcc")
        .arg("-march=rv64gc")
        .arg("-mabi=lp64d")
        .arg("-static")
        .arg(&asm_path)
        .arg("-o")
        .arg(&bin_path)
        .status()
        .unwrap();
    assert!(status.success(), "failed to link generated assembly");
    let status = Command::new("/usr/bin/qemu-riscv64")
        .arg(&bin_path)
        .status()
        .unwrap();
    let _ = std::fs::remove_file(&asm_path);
    let _ = std::fs::remove_file(&bin_path);
    status.code().unwrap_or(-1)
}

fn run_starlight_with_c_harness(
    starlight_source: &str,
    harness_source: &str,
    config: CompilerConfig,
) -> i32 {
    let asm = match compile_to_asm_with_config(starlight_source, config) {
        Ok(asm) => asm,
        Err(error) => panic!("{error}"),
    };
    let asm_path = temp_path("s");
    let harness_path = temp_path("c");
    let bin_path = temp_path("harness-bin");
    std::fs::write(&asm_path, asm).unwrap();
    std::fs::write(&harness_path, harness_source).unwrap();
    let output = Command::new("riscv64-linux-gnu-gcc")
        .arg("-std=gnu11")
        .arg("-march=rv64gc")
        .arg("-mabi=lp64d")
        .arg("-static")
        .arg(&asm_path)
        .arg(&harness_path)
        .arg("-o")
        .arg(&bin_path)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "failed to link generated assembly with C harness:\n{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let status = Command::new("/usr/bin/qemu-riscv64")
        .arg(&bin_path)
        .status()
        .unwrap();
    let _ = std::fs::remove_file(&asm_path);
    let _ = std::fs::remove_file(&harness_path);
    let _ = std::fs::remove_file(&bin_path);
    status.code().unwrap_or(-1)
}

#[test]
fn modulo_scheduler_executes_a_long_counted_memory_loop() {
    let source = r#"
        int input[37];
        int output[37];
        int main() {
            int i = 0;
            while (i < 37) {
                output[i] = input[i] + 7;
                i = i + 1;
            }
            return output[36];
        }
    "#;
    assert_eq!(run_starlight(source, modulo_scheduler_config()), 7);
}

#[test]
fn modulo_scheduler_executes_a_reduction_live_out() {
    let source = r#"
        int input[37];
        int main() {
            int i = 0;
            int sum = 0;
            while (i < 37) {
                sum = sum + input[i] + 3;
                i = i + 1;
            }
            return sum;
        }
    "#;
    let baseline = compile_to_asm_with_config(source, scalar_integer_o1_config())
        .unwrap_or_else(|error| panic!("baseline reduction compile failed: {error}"));
    let scheduled = compile_to_asm_with_config(source, modulo_scheduler_config())
        .unwrap_or_else(|error| panic!("scheduled reduction compile failed: {error}"));
    assert_ne!(
        scheduled, baseline,
        "the reduction must reach modulo code generation"
    );
    assert_eq!(run_starlight_assembly(&scheduled), 111);
}

#[test]
fn modulo_scheduler_executes_an_if_converted_conditional_loop() {
    let source = r#"
        int main() {
            int i = 0;
            int sum = 0;
            while (i < 8) {
                if (i < 4) {
                    sum = sum + i;
                }
                i = i + 1;
            }
            return sum;
        }
    "#;
    let baseline = compile_to_asm_with_config(source, scalar_integer_o1_config())
        .unwrap_or_else(|error| panic!("baseline conditional compile failed: {error}"));
    let scheduled = compile_to_asm_with_config(source, modulo_scheduler_config())
        .unwrap_or_else(|error| panic!("scheduled conditional compile failed: {error}"));
    assert_ne!(
        scheduled, baseline,
        "the safely if-converted loop must reach modulo code generation"
    );
    assert_eq!(run_starlight_assembly(&scheduled), 6);
}

#[test]
fn modulo_scheduler_executes_a_constant_induction_break() {
    let source = r#"
        int input[37];
        int main() {
            int i = 0;
            int sum = 0;
            while (i < 37) {
                if (i == 5) {
                    break;
                }
                sum = sum + input[i] + 1;
                i = i + 1;
            }
            return sum;
        }
    "#;
    let baseline = compile_to_asm_with_config(source, scalar_integer_o1_config())
        .unwrap_or_else(|error| panic!("baseline break compile failed: {error}"));
    let scheduled = compile_to_asm_with_config(source, modulo_scheduler_config())
        .unwrap_or_else(|error| panic!("scheduled break compile failed: {error}"));
    assert_ne!(
        scheduled, baseline,
        "the proven constant-IV break must reach modulo code generation"
    );
    assert_eq!(run_starlight_assembly(&scheduled), 5);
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

fn global_i32_with_config(source: &str, name: &str, config: CompilerConfig) -> i32 {
    let program = match build_typed_hir_with_config(source, config) {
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
    let GlobalInit::ConstWords(words) = &global.init else {
        panic!("expected word global initializer");
    };
    let [word] = words.as_slice() else {
        panic!("expected one word initializer");
    };
    *word as i32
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
fn explicit_scalar_casts_preserve_width_signedness_and_bool_semantics() {
    let source = r#"
        int main(void) {
            unsigned long long wide = 0x123456789abcdef0ULL;
            if ((unsigned char)wide != 0xf0U) {
                return 1;
            }
            if ((signed char)255 != -1) {
                return 2;
            }
            if ((_Bool)256 != 1) {
                return 3;
            }
            return (int)(unsigned long long)0;
        }
    "#;

    assert_eq!(run_starlight(source, scalar_integer_config()), 0);
    assert_eq!(run_starlight(source, scalar_integer_o1_config()), 0);
}

#[test]
fn explicit_casts_fold_in_constant_initializers() {
    assert_eq!(
        global_bytes(
            "unsigned char value = (unsigned char)0x1234U; int main(void) { return 0; }",
            "value",
        ),
        vec![0x34]
    );
}

#[test]
fn parenthesized_shadowing_object_is_not_parsed_as_a_typedef_cast() {
    let source = r#"
        typedef unsigned char byte;
        int main(void) {
            byte outer = (byte)255;
            {
                int byte = 7;
                return (byte) == 7 && outer == 255;
            }
        }
    "#;

    assert_eq!(run_starlight(source, scalar_integer_typedef_config()), 1);
}

#[test]
fn explicit_casts_remain_profile_and_type_feature_gated() {
    let profile_error = error_string(build_typed_hir_with_config(
        "int main() { return (int)1; }",
        CompilerConfig::new(),
    ));
    assert!(profile_error.contains("CommonC"), "{profile_error}");

    let feature_error = error_string(build_typed_hir_with_config(
        "int main() { return (unsigned char)1; }",
        CompilerConfig::new().with_language_profile(LanguageProfile::CommonC),
    ));
    assert!(feature_error.contains("scalar-integers"), "{feature_error}");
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
fn legacy_non_c_integer_global_bytes_keep_four_byte_units() {
    let pointer = LirGlobal {
        symbol: SymbolId::from_raw(1),
        ty: MirType::Pointer {
            pointee: ScalarType::I32,
        },
        object: None,
        layout: None,
        init: GlobalInit::Zero,
        compiler_internal: false,
    };
    assert_eq!(lir_global_bytes(&pointer).expect("global bytes"), 4);

    let legacy_array = LirGlobal {
        symbol: SymbolId::from_raw(2),
        ty: MirType::I32,
        object: Some(MirObjectType {
            element: ScalarType::I32,
            dims: vec![3],
            layout: None,
        }),
        layout: None,
        init: GlobalInit::Zero,
        compiler_internal: false,
    };
    assert_eq!(lir_global_bytes(&legacy_array).expect("global bytes"), 12);

    let scalar_integer_array = LirGlobal {
        symbol: SymbolId::from_raw(3),
        ty: MirType::CInteger(CIntegerKind::LongLong(IntSign::Unsigned)),
        object: Some(MirObjectType {
            element: ScalarType::CInteger(CIntegerKind::LongLong(IntSign::Unsigned)),
            dims: vec![2],
            layout: None,
        }),
        layout: None,
        init: GlobalInit::Zero,
        compiler_internal: false,
    };
    assert_eq!(
        lir_global_bytes(&scalar_integer_array).expect("global bytes"),
        16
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
fn signed_narrow_constant_cast_sign_extends_to_i32() {
    let signed_char = ScalarType::CInteger(CIntegerKind::Char(IntSign::Signed));
    let value = ConstValue::Integer {
        bits: 0xf9,
        ty: signed_char,
    };

    assert_eq!(value.cast_to(ScalarType::I32), ConstValue::I32(-7));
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
fn runtime_scalar_integer_shifts_normalize_the_count_for_mir() {
    let source = r#"
        int main(void) {
            unsigned int narrow = 0x80000000U;
            unsigned long long wide = 0x0123456789abcdefULL;
            if ((narrow >> 31) != 1U) {
                return 1;
            }
            if ((wide << 13) != 0x68acf13579bde000ULL) {
                return 2;
            }
            return 0;
        }
    "#;

    assert_eq!(run_starlight(source, scalar_integer_config()), 0);
    assert_eq!(run_starlight(source, scalar_integer_o1_config()), 0);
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
fn scalar_integer_gate_controls_signed_int_unary_neg_overflow_policy() {
    build_typed_hir_with_config(
        "int g = -(-2147483647 - 1); int main() { return 0; }",
        CompilerConfig::new(),
    )
    .unwrap_or_else(|error| panic!("{error}"));

    let error = error_string(build_typed_hir_with_config(
        "int g = -(-2147483647 - 1); int main(void) { return 0; }",
        scalar_integer_config(),
    ));

    assert!(error.contains("overflows"), "{error}");
}

#[test]
fn scalar_integer_enum_ice_uses_unsigned_uac_for_compare_arithmetic_and_shift() {
    let source = r#"
        enum E {
            A = 0xffffffffU > -1,
            B = 1U << 31 > 0,
            C = 0xffffffffU / 2U == 2147483647U
        };
        int a = A;
        int b = B;
        int c = C;
        int main(void) { return 0; }
    "#;
    let config = scalar_integer_enum_config();

    assert_eq!(global_i32_with_config(source, "a", config.clone()), 0);
    assert_eq!(global_i32_with_config(source, "b", config.clone()), 1);
    assert_eq!(global_i32_with_config(source, "c", config), 1);
}

#[test]
fn scalar_integer_enum_ice_rejects_float_subexpressions() {
    let error = error_string(build_typed_hir_with_config(
        "enum E { A = 1.0 == 1.0 }; int g = A; int main(void) { return 0; }",
        scalar_integer_enum_config(),
    ));

    assert!(error.contains("integer constant expression"), "{error}");

    let error = error_string(build_typed_hir_with_config(
        "const float f = 1.0; enum E { A = !f }; int g = A; int main(void) { return 0; }",
        scalar_integer_enum_config(),
    ));

    assert!(error.contains("integer constant expression"), "{error}");
}

#[test]
fn conditional_constant_expression_uses_branch_common_type_without_evaluating_unselected_branch() {
    let source = r#"
        long g = (1 ? 0U : -1L) - 1;
        long h = (1 ? 0L : 1 / 0);
        int main(void) { return 0; }
    "#;

    assert_eq!(global_bytes(source, "g"), (-1i64).to_le_bytes());
    assert_eq!(global_bytes(source, "h"), 0i64.to_le_bytes());
}

#[test]
fn conditional_constant_expression_rejects_invalid_unselected_branch_types() {
    let error = error_string(build_typed_hir_with_config(
        "int g = 1 ? 1 : ~1.0; int main(void) { return 0; }",
        scalar_integer_config(),
    ));

    assert!(error.contains("integer constant"), "{error}");

    let error = error_string(build_typed_hir_with_config(
        "int foo(void); int g = 1 ? 1 : !foo(); int main(void) { return 0; }",
        scalar_integer_config(),
    ));

    assert!(error.contains("constant"), "{error}");

    let error = error_string(build_typed_hir_with_config(
        "int foo(void); int g = 1 ? 1 : (1 || foo()); int main(void) { return 0; }",
        scalar_integer_config(),
    ));

    assert!(error.contains("constant"), "{error}");
}

#[test]
fn conditional_constant_expression_preserves_float_unary_plus_type() {
    let program = match build_typed_hir_with_config(
        "float g = 1 ? +1.5 : +2.5; int main(void) { return 0; }",
        scalar_integer_config(),
    ) {
        Ok(program) => program,
        Err(error) => panic!("{error}"),
    };
    let Some(global) = program.globals.iter().find(|global| {
        matches!(
            program.symbols.get(global.symbol),
            Some(symbol) if symbol.name == "g"
        )
    }) else {
        panic!("expected global g");
    };
    let GlobalInit::ConstWords(words) = &global.init else {
        panic!("expected word global initializer");
    };

    assert_eq!(words.as_slice(), &[1.5f32.to_bits()]);
}

#[test]
fn mir_verifier_rejects_scalar_integer_i32_const_operand_mismatch() {
    let mut program = match build_mir_with_config(
        "unsigned int f(unsigned int x) { return x + 1U; } int main(void) { return 0; }",
        scalar_integer_config(),
    ) {
        Ok(program) => program,
        Err(error) => panic!("{error}"),
    };
    let mut changed = false;
    for function in &mut program.functions {
        for (_, block) in function.blocks.iter_mut() {
            for statement in &mut block.statements {
                let Statement::Assign {
                    rvalue:
                        Rvalue::Binary {
                            rhs,
                            ty: ScalarType::CInteger(CIntegerKind::Int(IntSign::Unsigned)),
                            ..
                        },
                    ..
                } = statement
                else {
                    continue;
                };
                *rhs = Operand::Const(ConstValue::I32(1));
                changed = true;
                break;
            }
            if changed {
                break;
            }
        }
        if changed {
            break;
        }
    }
    assert!(changed, "expected to find unsigned int binary assignment");

    let error = match verify_mir_program(&program) {
        Ok(()) => panic!("expected verifier to reject mismatched typed constant"),
        Err(error) => error.to_string(),
    };
    assert!(error.contains("binary rhs type mismatch"), "{error}");
}

#[test]
fn runtime_scalar_integer_abi_globals_and_conversions_match_gcc_o0_o1() {
    let starlight_source = r#"
        unsigned char bytes[3] = {1, 255, 2};
        unsigned short halves[2] = {0x1234U, 0xabcdU};
        unsigned long long words[2] = {
            0x1122334455667788ULL,
            0xfedcba9876543210ULL
        };

        unsigned int check_stack(
            int a0, int a1, int a2, int a3,
            int a4, int a5, int a6, int a7,
            unsigned char c8, unsigned int u9, unsigned long long x10
        ) {
            return a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + c8 + u9 + x10;
        }

        unsigned int ret_u32(void) { return 4294967295U; }
        unsigned long long ret_u64(void) { return 18446744073709551615ULL; }
        long ret_s64(void) { return -9223372036854775807L - 1L; }
        long add_two_long(long a, long b) { return a + b; }
        _Bool bool_from_float(float x) { return x; }
        unsigned int to_uint(float x) { return x; }
        unsigned long long to_ull(float x) { return x; }
        long to_long(float x) { return x; }
        float from_uint(unsigned int x) { return x; }
        float from_ull(unsigned long long x) { return x; }
    "#;
    let harness_source = r#"
        extern unsigned char bytes[3];
        extern unsigned short halves[2];
        extern unsigned long long words[2];
        extern unsigned int check_stack(
            int, int, int, int, int, int, int, int,
            unsigned char, unsigned int, unsigned long long
        );
        extern unsigned int ret_u32(void);
        extern unsigned long long ret_u64(void);
        extern long ret_s64(void);
        extern long add_two_long(long, long);
        extern _Bool bool_from_float(float);
        extern unsigned int to_uint(float);
        extern unsigned long long to_ull(float);
        extern long to_long(float);
        extern float from_uint(unsigned int);
        extern float from_ull(unsigned long long);

        int main(void) {
            if (bytes[0] != 1 || bytes[1] != 255 || bytes[2] != 2) return 1;
            if (halves[0] != 0x1234U || halves[1] != 0xabcdU) return 2;
            if (words[0] != 0x1122334455667788ULL) return 3;
            if (words[1] != 0xfedcba9876543210ULL) return 4;
            if (check_stack(1,2,3,4,5,6,7,8,255,4294967295U,1ULL) != 291U) return 5;
            if (ret_u32() != 4294967295U) return 6;
            if (ret_u64() != 18446744073709551615ULL) return 7;
            if (ret_s64() >= 0) return 8;
            if (add_two_long(1L, 2L) != 3L) return 16;
            if (bool_from_float(0.0f)) return 9;
            if (!bool_from_float(0.5f)) return 10;
            if (to_uint(42.75f) != 42U) return 11;
            if (to_ull(42.75f) != 42ULL) return 12;
            if (to_long(-42.75f) != -42L) return 13;
            if (from_uint(16777216U) != 16777216.0f) return 14;
            if (from_ull(16777216ULL) != 16777216.0f) return 15;
            return 0;
        }
    "#;

    assert_eq!(
        run_starlight_with_c_harness(starlight_source, harness_source, scalar_integer_config()),
        0
    );
    assert_eq!(
        run_starlight_with_c_harness(starlight_source, harness_source, scalar_integer_o1_config()),
        0
    );

    let caller_source = format!(
        r#"
        {starlight_source}
        int main(void) {{
            if (check_stack(1,2,3,4,5,6,7,8,255,4294967295U,1ULL) != 291U) return 1;
            if (ret_u32() != 4294967295U) return 2;
            if (ret_u64() != 18446744073709551615ULL) return 3;
            if (ret_s64() >= 0) return 4;
            if (add_two_long(1L, 2L) != 3L) return 5;
            return 0;
        }}
        "#
    );
    assert_eq!(run_starlight(&caller_source, scalar_integer_config()), 0);

    let starlight_caller_source = r#"
        unsigned int gcc_check_stack(
            int a0, int a1, int a2, int a3,
            int a4, int a5, int a6, int a7,
            unsigned char c8, unsigned int u9, unsigned long long x10
        );
        unsigned int gcc_ret_u32(void);
        unsigned long long gcc_ret_u64(void);
        long gcc_ret_s64(void);
        long gcc_add_two_long(long a, long b);
        _Bool gcc_bool_from_float(float x);
        unsigned int gcc_to_uint(float x);
        unsigned long long gcc_to_ull(float x);
        long gcc_to_long(float x);
        float gcc_from_uint(unsigned int x);
        float gcc_from_ull(unsigned long long x);

        int main(void) {
            if (gcc_check_stack(1,2,3,4,5,6,7,8,255,4294967295U,1ULL) != 291U) return 1;
            if (gcc_ret_u32() != 4294967295U) return 2;
            if (gcc_ret_u64() != 18446744073709551615ULL) return 3;
            if (gcc_ret_s64() >= 0) return 4;
            if (gcc_add_two_long(1L, 2L) != 3L) return 5;
            if (gcc_bool_from_float(0.0)) return 6;
            if (!gcc_bool_from_float(0.5)) return 7;
            if (gcc_to_uint(42.75) != 42U) return 8;
            if (gcc_to_ull(42.75) != 42ULL) return 9;
            if (gcc_to_long(-42.75) != -42L) return 10;
            if (gcc_from_uint(16777216U) != 16777216.0) return 11;
            if (gcc_from_ull(16777216ULL) != 16777216.0) return 12;
            return 0;
        }
    "#;
    let gcc_callee_source = r#"
        unsigned int gcc_check_stack(
            int a0, int a1, int a2, int a3,
            int a4, int a5, int a6, int a7,
            unsigned char c8, unsigned int u9, unsigned long long x10
        ) {
            return a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + c8 + u9 + x10;
        }
        unsigned int gcc_ret_u32(void) { return 4294967295U; }
        unsigned long long gcc_ret_u64(void) { return 18446744073709551615ULL; }
        long gcc_ret_s64(void) { return -9223372036854775807L - 1L; }
        long gcc_add_two_long(long a, long b) { return a + b; }
        _Bool gcc_bool_from_float(float x) { return x; }
        unsigned int gcc_to_uint(float x) { return x; }
        unsigned long long gcc_to_ull(float x) { return x; }
        long gcc_to_long(float x) { return x; }
        float gcc_from_uint(unsigned int x) { return x; }
        float gcc_from_ull(unsigned long long x) { return x; }
    "#;
    assert_eq!(
        run_starlight_with_c_harness(
            starlight_caller_source,
            gcc_callee_source,
            scalar_integer_config()
        ),
        0
    );
    assert_eq!(
        run_starlight_with_c_harness(
            starlight_caller_source,
            gcc_callee_source,
            scalar_integer_o1_config()
        ),
        0
    );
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
