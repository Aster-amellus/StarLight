use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use starlight_compiler::frontend::features::{CommonCFeature, CommonCFeatureSet};
use starlight_compiler::hir::{DataLayout, TypeContext};
use starlight_compiler::{
    CompileOptions, CompilerConfig, DraftTypeSpec, LanguageProfile, TypeFeature, TypeFeatureSet,
    build_typed_hir_with_config, compile_to_asm_with_config,
};

static TEMP_ID: AtomicU64 = AtomicU64::new(0);

fn scalar_float_config(optimize: bool) -> CompilerConfig {
    CompilerConfig::new()
        .with_language_profile(LanguageProfile::CommonC)
        .with_type_features(
            TypeFeatureSet::empty()
                .with(TypeFeature::ScalarIntegers)
                .with(TypeFeature::ScalarFloats),
        )
        .with_compile_options(CompileOptions { optimize })
}

fn scalar_float_record_config(optimize: bool) -> CompilerConfig {
    scalar_float_config(optimize)
        .with_common_c_features(CommonCFeatureSet::empty().with(CommonCFeature::Structs))
}

fn error_string<T>(result: Result<T, starlight_compiler::error::CompileError>) -> String {
    match result {
        Ok(_) => panic!("expected compilation to fail"),
        Err(error) => error.to_string(),
    }
}

fn temp_path(extension: &str) -> std::path::PathBuf {
    let id = TEMP_ID.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "starlight-common-c-double-{}-{id}.{extension}",
        std::process::id()
    ))
}

fn run_generated(source: &str, optimize: bool) -> i32 {
    let assembly = compile_to_asm_with_config(source, scalar_float_config(optimize))
        .unwrap_or_else(|error| panic!("compile generated program: {error}"));
    link_and_run(&assembly, None)
}

fn run_with_c(assembly_source: &str, c_source: &str, optimize: bool) -> i32 {
    let assembly = compile_to_asm_with_config(assembly_source, scalar_float_config(optimize))
        .unwrap_or_else(|error| panic!("compile generated program: {error}"));
    link_and_run(&assembly, Some(c_source))
}

fn link_and_run(assembly: &str, c_source: Option<&str>) -> i32 {
    let asm_path = temp_path("s");
    let c_path = c_source.map(|_| temp_path("c"));
    let bin_path = temp_path("bin");
    std::fs::write(&asm_path, assembly).unwrap_or_else(|error| panic!("write assembly: {error}"));
    if let (Some(path), Some(source)) = (&c_path, c_source) {
        std::fs::write(path, source).unwrap_or_else(|error| panic!("write C harness: {error}"));
    }

    let mut gcc = Command::new("riscv64-linux-gnu-gcc");
    gcc.args(["-std=gnu11", "-march=rv64gc", "-mabi=lp64d", "-static"])
        .arg(&asm_path);
    if let Some(path) = &c_path {
        gcc.arg(path);
    }
    let output = gcc
        .arg("-o")
        .arg(&bin_path)
        .output()
        .unwrap_or_else(|error| panic!("run RISC-V GCC: {error}"));
    assert!(
        output.status.success(),
        "link failed:\n{}{}\nassembly:\n{assembly}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let status = Command::new("/usr/bin/qemu-riscv64")
        .arg(&bin_path)
        .status()
        .unwrap_or_else(|error| panic!("run qemu-riscv64: {error}"));

    let _ = std::fs::remove_file(&asm_path);
    if let Some(path) = c_path {
        let _ = std::fs::remove_file(path);
    }
    let _ = std::fs::remove_file(&bin_path);
    status.code().unwrap_or(-1)
}

#[test]
fn double_is_explicitly_feature_gated() {
    let source = "double value; int main(void) { return 0; }";
    let error = error_string(build_typed_hir_with_config(
        source,
        CompilerConfig::new().with_language_profile(LanguageProfile::CommonC),
    ));
    assert!(error.contains("scalar-floats"), "{error}");

    let error = error_string(build_typed_hir_with_config(
        "int main() { return 0; }",
        CompilerConfig::new()
            .with_type_features(TypeFeatureSet::empty().with(TypeFeature::ScalarFloats)),
    ));
    assert!(error.contains("CommonC language profile"), "{error}");
}

#[test]
fn lp64d_double_layout_is_eight_bytes_and_eight_aligned() {
    let context = TypeContext::new();
    let layout = DataLayout::rv64_lp64d()
        .object_layout(&context, context.f64())
        .unwrap_or_else(|error| panic!("layout f64: {error}"));
    assert_eq!((layout.size, layout.align), (8, 8));
}

#[test]
fn long_double_is_rejected_instead_of_being_narrowed() {
    let error = error_string(build_typed_hir_with_config(
        "long double value; int main(void) { return 0; }",
        scalar_float_config(false),
    ));
    assert!(error.contains("long double is not supported"), "{error}");

    let error = error_string(build_typed_hir_with_config(
        "int main(void) { double x = 2.0; return (int)(x % 1.0); }",
        scalar_float_config(false),
    ));
    assert!(
        error.contains("float remainder is not supported"),
        "{error}"
    );
}

#[test]
fn configured_double_alias_requires_and_uses_scalar_float_support() {
    let type_spec = DraftTypeSpec::from_json(
        r#"{
            "schema_version": 1,
            "aliases": [
                { "name": "real64", "target": "double", "binding": "contextual" }
            ]
        }"#,
    )
    .unwrap_or_else(|error| panic!("parse double alias: {error}"))
    .validate()
    .unwrap_or_else(|error| panic!("validate double alias: {error}"));
    let missing_feature = CompilerConfig::new()
        .with_language_profile(LanguageProfile::CommonC)
        .with_type_features(TypeFeatureSet::empty().with(TypeFeature::Aliases))
        .with_type_spec(type_spec.clone());
    let error = error_string(build_typed_hir_with_config(
        "real64 value; int main(void) { return 0; }",
        missing_feature,
    ));
    assert!(error.contains("scalar-floats"), "{error}");

    let config = CompilerConfig::new()
        .with_language_profile(LanguageProfile::CommonC)
        .with_type_features(
            TypeFeatureSet::empty()
                .with(TypeFeature::Aliases)
                .with(TypeFeature::ScalarIntegers)
                .with(TypeFeature::ScalarFloats),
        )
        .with_type_spec(type_spec);
    let assembly = compile_to_asm_with_config(
        "real64 twice(real64 x) { return x + x; } int main(void) { return twice(2.5) == 5.0 ? 0 : 1; }",
        config,
    )
    .unwrap_or_else(|error| panic!("compile double alias: {error}"));
    assert_eq!(link_and_run(&assembly, None), 0);
}

#[test]
fn double_emits_rv64d_arithmetic_memory_and_conversion_ops() {
    let source = r#"
        double values[2];
        double calculate(double left, double right) {
            values[0] = left + right;
            values[1] = (double)(long)values[0];
            return values[0] * values[1];
        }
        int main(void) { return (int)calculate(1.5, 2.5); }
    "#;
    let assembly = compile_to_asm_with_config(source, scalar_float_config(false))
        .unwrap_or_else(|error| panic!("compile RV64D operations: {error}"));
    for mnemonic in ["fadd.d", "fmul.d", "fld", "fsd", "fcvt.l.d", "fcvt.d.l"] {
        assert!(
            assembly.contains(mnemonic),
            "missing {mnemonic}:\n{assembly}"
        );
    }
}

#[test]
fn double_literals_arithmetic_arrays_and_casts_execute() {
    let source = r#"
        double values[3] = { 1.5, 2.25f, 0x1.8p1 };
        int main(void) {
            double sum = values[0] + values[1] + values[2];
            if (sum != 6.75) return 1;
            if ((long)sum != 6L) return 2;
            if ((double)(unsigned long)9UL != 9.0) return 3;
            if (0x1.00000000000008p0 != 1.0) return 4;
            return 0;
        }
    "#;
    assert_eq!(run_generated(source, false), 0);
    assert_eq!(run_generated(source, true), 0);
}

#[test]
fn double_pointer_index_and_record_field_layout_execute() {
    let source = r#"
        struct Box { unsigned char tag; double value; };
        struct Box box;

        double store_second(double *values) {
            box.tag = 7U;
            box.value = values[1];
            return box.value;
        }

        int main(void) {
            double values[2] = { 1.25, 3.5 };
            double result = store_second(values);
            if (box.tag != 7U) return 1;
            return result == 3.5 ? 0 : 2;
        }
    "#;
    for optimize in [false, true] {
        let assembly = compile_to_asm_with_config(source, scalar_float_record_config(optimize))
            .unwrap_or_else(|error| panic!("compile double pointer/record case: {error}"));
        assert_eq!(link_and_run(&assembly, None), 0, "optimize={optimize}");
    }
}

#[test]
fn gcc_calls_generated_double_function_with_register_and_fallback_arguments() {
    let generated = r#"
        double sum10(
            double a0, double a1, double a2, double a3, double a4,
            double a5, double a6, double a7, double a8, double a9
        ) {
            return a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + a9;
        }
    "#;
    let harness = r#"
        extern double sum10(
            double, double, double, double, double,
            double, double, double, double, double
        );
        int main(void) {
            double value = sum10(1.0, 2.0, 3.0, 4.0, 5.0,
                                 6.0, 7.0, 8.0, 9.0, 10.0);
            return value == 55.0 ? 0 : 1;
        }
    "#;
    assert_eq!(run_with_c(generated, harness, false), 0);
    assert_eq!(run_with_c(generated, harness, true), 0);
}

#[test]
fn generated_code_calls_gcc_double_function() {
    let generated = r#"
        double external_mix(double, float, long, double, double, double, double, double, double);
        int main(void) {
            double value = external_mix(1.25, 2.5f, 3L, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0);
            return value == 45.75 ? 0 : 1;
        }
    "#;
    let harness = r#"
        double external_mix(
            double a, float b, long c, double d, double e,
            double f, double g, double h, double i
        ) {
            return a + b + (double)c + d + e + f + g + h + i;
        }
    "#;
    assert_eq!(run_with_c(generated, harness, false), 0);
    assert_eq!(run_with_c(generated, harness, true), 0);
}

#[test]
fn double_register_pressure_uses_eight_byte_spills() {
    let generated = r#"
        double pressure(
            double a0, double a1, double a2, double a3, double a4, double a5,
            double a6, double a7, double a8, double a9, double a10, double a11,
            double a12, double a13, double a14, double a15, double a16, double a17
        ) {
            double b0 = a0 + 1.0; double b1 = a1 + 2.0; double b2 = a2 + 3.0;
            double b3 = a3 + 4.0; double b4 = a4 + 5.0; double b5 = a5 + 6.0;
            double b6 = a6 + 7.0; double b7 = a7 + 8.0; double b8 = a8 + 9.0;
            double b9 = a9 + 10.0; double b10 = a10 + 11.0; double b11 = a11 + 12.0;
            double b12 = a12 + 13.0; double b13 = a13 + 14.0; double b14 = a14 + 15.0;
            double b15 = a15 + 16.0; double b16 = a16 + 17.0; double b17 = a17 + 18.0;
            return b0 + b1 + b2 + b3 + b4 + b5 + b6 + b7 + b8
                 + b9 + b10 + b11 + b12 + b13 + b14 + b15 + b16 + b17;
        }
    "#;
    let harness = r#"
        extern double pressure(
            double, double, double, double, double, double,
            double, double, double, double, double, double,
            double, double, double, double, double, double
        );
        int main(void) {
            double value = pressure(
                1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
                1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
                1.0, 1.0, 1.0, 1.0, 1.0, 1.0
            );
            return value == 189.0 ? 0 : 1;
        }
    "#;
    assert_eq!(run_with_c(generated, harness, false), 0);
    assert_eq!(run_with_c(generated, harness, true), 0);
}
