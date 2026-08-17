use starlight_compiler::codegen::vector::{ElementWidth, Lmul, VectorOperation};
use starlight_compiler::{
    BuiltinProfile, CompileOptions, CompilerConfig, LanguageProfile, RvvBackendCapabilities,
    RvvBackendCapability, TypeFeature, TypeFeatureSet, compile_to_asm_with_config,
};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static TEMP_ID: AtomicU64 = AtomicU64::new(0);

fn rvv_config(optimize: bool) -> CompilerConfig {
    CompilerConfig::new()
        .with_language_profile(LanguageProfile::CommonC)
        .with_type_features(
            TypeFeatureSet::empty()
                .with(TypeFeature::ScalarIntegers)
                .with(TypeFeature::RvvVectorIntrinsics),
        )
        .with_compile_options(CompileOptions { optimize })
        .with_builtin_target(BuiltinProfile::Rvv10Scalable {
            minimum_vector_bits: 128,
        })
}

const VECTOR_ADD: &str = r#"
int add_arrays(int *dst, int *lhs, int *rhs, unsigned long n) {
    unsigned long i = 0;
    while (i < n) {
        unsigned long vl = __riscv_vsetvl_e32m1(n - i);
        vint32m1_t a = __riscv_vle32_v_i32m1(lhs[i], vl);
        vint32m1_t b = __riscv_vle32_v_i32m1(rhs[i], vl);
        vint32m1_t c = __riscv_vadd_vv_i32m1(a, b, vl);
        __riscv_vse32_v_i32m1(dst[i], c, vl);
        i += vl;
    }
    return 0;
}

int main() {
    int dst[17];
    int lhs[17];
    int rhs[17];
    int i = 0;
    while (i < 17) {
        lhs[i] = i * 3 - 7;
        rhs[i] = i * 5 + 11;
        i += 1;
    }
    add_arrays(dst, lhs, rhs, 17);
    i = 0;
    while (i < 17) {
        if (dst[i] != lhs[i] + rhs[i]) {
            return 1;
        }
        i += 1;
    }
    return 0;
}
"#;

const VECTOR_INTEGER_OPS: &str = r#"
int exercise_ops(int *dst, int *lhs, int *rhs, unsigned long n) {
    unsigned long i = 0;
    while (i < n) {
        unsigned long vl = __riscv_vsetvl_e32m1(n - i);
        vint32m1_t a = __riscv_vle32_v_i32m1(lhs[i], vl);
        vint32m1_t b = __riscv_vle32_v_i32m1(rhs[i], vl);
        vint32m1_t seven = __riscv_vmv_v_x_i32m1(7, vl);
        vint32m1_t added = __riscv_vadd_vv_i32m1(a, b, vl);
        vint32m1_t subtracted = __riscv_vsub_vv_i32m1(added, seven, vl);
        vint32m1_t multiplied = __riscv_vmul_vv_i32m1(subtracted, seven, vl);
        vint32m1_t intersected = __riscv_vand_vv_i32m1(multiplied, a, vl);
        vint32m1_t united = __riscv_vor_vv_i32m1(intersected, b, vl);
        vint32m1_t result = __riscv_vxor_vv_i32m1(united, seven, vl);
        __riscv_vse32_v_i32m1(dst[i], result, vl);
        i += vl;
    }
    return 0;
}

int main() {
    int dst[19];
    int lhs[19];
    int rhs[19];
    int i = 0;
    while (i < 19) {
        lhs[i] = i * 3 - 17;
        rhs[i] = i * 5 + 9;
        i += 1;
    }
    exercise_ops(dst, lhs, rhs, 19);
    i = 0;
    while (i < 19) {
        int expected = (((((lhs[i] + rhs[i]) - 7) * 7) & lhs[i]) | rhs[i]) ^ 7;
        if (dst[i] != expected) {
            return 1;
        }
        i += 1;
    }
    return 0;
}
"#;

const VECTOR_I16_INTEGER_OPS: &str = r#"
int exercise_i16(short *dst, short *lhs, short *rhs, unsigned long n) {
    unsigned long i = 0;
    while (i < n) {
        unsigned long vl = __riscv_vsetvl_e16m1(n - i);
        vint16m1_t a = __riscv_vle16_v_i16m1(lhs[i], vl);
        vint16m1_t b = __riscv_vle16_v_i16m1(rhs[i], vl);
        vint16m1_t three = __riscv_vmv_v_x_i16m1(3, vl);
        vint16m1_t added = __riscv_vadd_vv_i16m1(a, b, vl);
        vint16m1_t subtracted = __riscv_vsub_vv_i16m1(added, three, vl);
        vint16m1_t multiplied = __riscv_vmul_vv_i16m1(subtracted, three, vl);
        vint16m1_t intersected = __riscv_vand_vv_i16m1(multiplied, a, vl);
        vint16m1_t united = __riscv_vor_vv_i16m1(intersected, b, vl);
        vint16m1_t result = __riscv_vxor_vv_i16m1(united, three, vl);
        __riscv_vse16_v_i16m1(dst[i], result, vl);
        i += vl;
    }
    return 0;
}

int main() {
    short dst[23];
    short lhs[23];
    short rhs[23];
    int i = 0;
    while (i < 23) {
        lhs[i] = i * 3 + 1;
        rhs[i] = i * 2 + 5;
        i += 1;
    }
    exercise_i16(dst, lhs, rhs, 23);
    i = 0;
    while (i < 23) {
        int expected = (((((lhs[i] + rhs[i]) - 3) * 3) & lhs[i]) | rhs[i]) ^ 3;
        if (dst[i] != expected) {
            return 1;
        }
        i += 1;
    }
    return 0;
}
"#;

const VECTOR_MASKED_STORE: &str = r#"
int store_equal_sums(int *dst, int *lhs, int *rhs, unsigned long n) {
    unsigned long i = 0;
    while (i < n) {
        unsigned long vl = __riscv_vsetvl_e32m1(n - i);
        vint32m1_t a = __riscv_vle32_v_i32m1(lhs[i], vl);
        vint32m1_t b = __riscv_vle32_v_i32m1(rhs[i], vl);
        vbool32_t equal = __riscv_vmseq_vv_i32m1_b32(a, b, vl);
        vint32m1_t sum = __riscv_vadd_vv_i32m1(a, b, vl);
        __riscv_vse32_v_i32m1_m(equal, dst[i], sum, vl);
        i += vl;
    }
    return 0;
}

int main() {
    int dst[21];
    int lhs[21];
    int rhs[21];
    int i = 0;
    while (i < 21) {
        dst[i] = -99;
        lhs[i] = i * 3 + 2;
        if ((i & 1) == 0) {
            rhs[i] = lhs[i];
        } else {
            rhs[i] = lhs[i] + 1;
        }
        i += 1;
    }
    store_equal_sums(dst, lhs, rhs, 21);
    i = 0;
    while (i < 21) {
        if ((i & 1) == 0) {
            if (dst[i] != lhs[i] + rhs[i]) {
                return 1;
            }
        } else if (dst[i] != -99) {
            return 2;
        }
        i += 1;
    }
    return 0;
}
"#;

const VECTOR_I8_AND_I64: &str = r#"
int add_i8(signed char *dst, signed char *lhs, signed char *rhs, unsigned long n) {
    unsigned long i = 0;
    while (i < n) {
        unsigned long vl = __riscv_vsetvl_e8m1(n - i);
        vint8m1_t a = __riscv_vle8_v_i8m1(lhs[i], vl);
        vint8m1_t b = __riscv_vle8_v_i8m1(rhs[i], vl);
        vint8m1_t result = __riscv_vadd_vv_i8m1(a, b, vl);
        __riscv_vse8_v_i8m1(dst[i], result, vl);
        i += vl;
    }
    return 0;
}

int multiply_i64(long *dst, long *lhs, unsigned long n) {
    unsigned long i = 0;
    while (i < n) {
        unsigned long vl = __riscv_vsetvl_e64m1(n - i);
        vint64m1_t a = __riscv_vle64_v_i64m1(lhs[i], vl);
        vint64m1_t three = __riscv_vmv_v_x_i64m1(3, vl);
        vint64m1_t result = __riscv_vmul_vv_i64m1(a, three, vl);
        vbool64_t active = __riscv_vmseq_vv_i64m1_b64(a, a, vl);
        __riscv_vse64_v_i64m1_m(active, dst[i], result, vl);
        i += vl;
    }
    return 0;
}

int main() {
    signed char dst8[29];
    signed char lhs8[29];
    signed char rhs8[29];
    long dst64[11];
    long lhs64[11];
    int i = 0;
    while (i < 29) {
        lhs8[i] = i - 10;
        rhs8[i] = 3;
        i += 1;
    }
    i = 0;
    while (i < 11) {
        lhs64[i] = i * 1000 - 17;
        i += 1;
    }
    add_i8(dst8, lhs8, rhs8, 29);
    multiply_i64(dst64, lhs64, 11);
    i = 0;
    while (i < 29) {
        if (dst8[i] != lhs8[i] + rhs8[i]) {
            return 1;
        }
        i += 1;
    }
    i = 0;
    while (i < 11) {
        if (dst64[i] != lhs64[i] * 3) {
            return 2;
        }
        i += 1;
    }
    return 0;
}
"#;

fn temp_path(extension: &str) -> std::path::PathBuf {
    let id = TEMP_ID.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "starlight-explicit-rvv-{}-{id}.{extension}",
        std::process::id()
    ))
}

fn run_under_qemu(source: &str, optimize: bool, vlen: u16) -> i32 {
    let asm = compile_to_asm_with_config(source, rvv_config(optimize))
        .unwrap_or_else(|error| panic!("explicit RVV compile failed: {error}"));
    let asm_path = temp_path("s");
    let start_path = temp_path("s");
    let bin_path = temp_path("bin");
    std::fs::write(&asm_path, asm).unwrap_or_else(|error| panic!("write assembly: {error}"));
    std::fs::write(
        &start_path,
        r#"
.text
.globl _start
.type _start, @function
_start:
    call main
    li a7, 93
    ecall
"#,
    )
    .unwrap_or_else(|error| panic!("write RVV process entry: {error}"));
    let output = Command::new("riscv64-linux-gnu-gcc")
        .arg("-march=rv64gcv")
        .arg("-mabi=lp64d")
        .arg("-static")
        .arg("-nostdlib")
        .arg("-nostartfiles")
        .arg("-Wl,-e,_start")
        .arg(&asm_path)
        .arg(&start_path)
        .arg("-o")
        .arg(&bin_path)
        .output()
        .unwrap_or_else(|error| panic!("start RVV linker: {error}"));
    assert!(
        output.status.success(),
        "RVV link failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let status = Command::new("/usr/bin/qemu-riscv64")
        .arg("-cpu")
        .arg(format!("rv64,v=true,vlen={vlen},elen=64"))
        .arg(&bin_path)
        .status()
        .unwrap_or_else(|error| panic!("start qemu-riscv64: {error}"));
    if !status.success() {
        panic!(
            "qemu-riscv64 failed at O{optimize}, VLEN={vlen}: {status:?}; asm={}, bin={}",
            asm_path.display(),
            bin_path.display()
        );
    }
    let _ = std::fs::remove_file(&asm_path);
    let _ = std::fs::remove_file(&start_path);
    let _ = std::fs::remove_file(&bin_path);
    status.code().unwrap_or(-1)
}

#[test]
fn explicit_rvv_intrinsics_emit_at_o0_and_o1() {
    for optimize in [false, true] {
        let asm = compile_to_asm_with_config(VECTOR_ADD, rvv_config(optimize))
            .unwrap_or_else(|error| panic!("explicit RVV compile failed at O{optimize}: {error}"));
        assert!(asm.contains("\tvsetvli "), "{asm}");
        assert!(asm.contains("\tvle32.v "), "{asm}");
        assert!(asm.contains("\tvadd.vv "), "{asm}");
        assert!(asm.contains("\tvse32.v "), "{asm}");
        assert!(!asm.contains("call __riscv_"), "{asm}");
    }
}

#[test]
fn explicit_rvv_intrinsics_run_for_multiple_vlen_values() {
    for optimize in [false, true] {
        for vlen in [128, 256] {
            assert_eq!(
                run_under_qemu(VECTOR_ADD, optimize, vlen),
                0,
                "O{optimize}, VLEN={vlen}"
            );
        }
    }
}

#[test]
fn explicit_rvv_integer_subset_runs_end_to_end() {
    assert_eq!(run_under_qemu(VECTOR_INTEGER_OPS, true, 256), 0);
}

#[test]
fn explicit_rvv_i16_subset_runs_at_o0_and_o1_with_different_vlen() {
    for (optimize, vlen) in [(false, 128), (true, 256)] {
        assert_eq!(
            run_under_qemu(VECTOR_I16_INTEGER_OPS, optimize, vlen),
            0,
            "O{optimize}, VLEN={vlen}"
        );
    }
}

#[test]
fn explicit_rvv_compare_and_masked_store_run_end_to_end() {
    for (optimize, vlen) in [(false, 128), (true, 256)] {
        assert_eq!(
            run_under_qemu(VECTOR_MASKED_STORE, optimize, vlen),
            0,
            "O{optimize}, VLEN={vlen}"
        );
    }
}

#[test]
fn explicit_rvv_i8_and_i64_width_specific_paths_run_end_to_end() {
    assert_eq!(run_under_qemu(VECTOR_I8_AND_I64, true, 128), 0);
}

#[test]
fn explicit_rvv_intrinsic_rejects_scalar_target() {
    let config = rvv_config(false).with_builtin_target(BuiltinProfile::ScalarRv64Gc);
    let error = compile_to_asm_with_config(VECTOR_ADD, config)
        .expect_err("explicit RVV must not lower for a scalar target");
    assert!(
        error
            .to_string()
            .contains("does not support target profile"),
        "{error}"
    );
}

#[test]
fn scalable_vector_rejects_static_storage() {
    let error = compile_to_asm_with_config(
        "vint32m1_t global; int main() { return 0; }",
        rvv_config(false),
    )
    .expect_err("scalable vector global must be rejected");
    assert!(
        error.to_string().contains("static storage duration"),
        "{error}"
    );
}

#[test]
fn explicit_rvv_subset_fails_closed_at_public_boundaries() {
    let feature_disabled = rvv_config(false)
        .with_type_features(TypeFeatureSet::empty().with(TypeFeature::ScalarIntegers));
    let error = compile_to_asm_with_config(
        "int main() { return __riscv_vsetvl_e32m1(4); }",
        feature_disabled,
    )
    .expect_err("RVV source intrinsics must require their type feature");
    assert!(
        error.to_string().contains("requires type feature"),
        "{error}"
    );

    for (source, expected) in [
        (
            "int main() { vint32m1_t value; return 0; }",
            "must be initialized",
        ),
        (
            "int consume(vint32m1_t value) { return 0; } int main() { return 0; }",
            "not supported in the function ABI",
        ),
        (
            "vint32m1_t values[2]; int main() { return 0; }",
            "static storage duration",
        ),
        (
            "int main() { vint32m1_t values[2]; return 0; }",
            "cannot contain scalable vector",
        ),
        (
            "int main() { return __riscv_unknown_i32m1(1); }",
            "not supported by the enabled integer m1 subset",
        ),
    ] {
        let error = compile_to_asm_with_config(source, rvv_config(false))
            .expect_err("unsupported explicit RVV boundary must be rejected");
        assert!(error.to_string().contains(expected), "{error}");
    }

    let add = RvvBackendCapability::new(
        VectorOperation::IntegerAdd,
        ElementWidth::Bits32,
        Lmul::One,
        false,
    );
    let config = rvv_config(false)
        .with_rvv_backend_capabilities(RvvBackendCapabilities::current().without(add));
    let error = compile_to_asm_with_config(VECTOR_ADD, config)
        .expect_err("explicit RVV must not scalar-fallback when a capability is disabled");
    assert!(
        error.to_string().contains("capability is disabled"),
        "{error}"
    );
}
