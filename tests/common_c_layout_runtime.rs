use starlight_compiler::{
    CommonCFeature, CommonCFeatureSet, CompileOptions, CompilerConfig, LanguageProfile,
    TypeFeature, TypeFeatureSet, compile_to_asm_with_config,
};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static TEMP_ID: AtomicU64 = AtomicU64::new(0);

fn scalar_integer_config(optimize: bool) -> CompilerConfig {
    CompilerConfig::new()
        .with_language_profile(LanguageProfile::CommonC)
        .with_common_c_features(CommonCFeatureSet::empty().with(CommonCFeature::Structs))
        .with_type_features(TypeFeatureSet::empty().with(TypeFeature::ScalarIntegers))
        .with_compile_options(CompileOptions { optimize })
}

fn temp_path(ext: &str) -> std::path::PathBuf {
    let id = TEMP_ID.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "starlight-common-c-layout-runtime-{}-{id}.{ext}",
        std::process::id()
    ))
}

fn run_starlight(source: &str, optimize: bool) -> i32 {
    let asm = match compile_to_asm_with_config(source, scalar_integer_config(optimize)) {
        Ok(asm) => asm,
        Err(error) => panic!("{error}"),
    };
    let asm_path = temp_path("s");
    let bin_path = temp_path("starlight-bin");
    std::fs::write(&asm_path, asm).unwrap();
    let output = Command::new("riscv64-linux-gnu-gcc")
        .arg("-std=gnu11")
        .arg("-march=rv64gc")
        .arg("-mabi=lp64d")
        .arg("-static")
        .arg(&asm_path)
        .arg("-o")
        .arg(&bin_path)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "failed to link generated assembly:\n{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let status = Command::new("/usr/bin/qemu-riscv64")
        .arg(&bin_path)
        .status()
        .unwrap();
    let _ = std::fs::remove_file(&asm_path);
    let _ = std::fs::remove_file(&bin_path);
    status.code().unwrap_or(-1)
}

fn run_gcc(source: &str) -> i32 {
    let source_path = temp_path("c");
    let bin_path = temp_path("gcc-bin");
    std::fs::write(&source_path, source).unwrap();
    let output = Command::new("riscv64-linux-gnu-gcc")
        .arg("-std=gnu11")
        .arg("-march=rv64gc")
        .arg("-mabi=lp64d")
        .arg("-static")
        .arg(&source_path)
        .arg("-o")
        .arg(&bin_path)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "GCC failed:\n{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let status = Command::new("/usr/bin/qemu-riscv64")
        .arg(&bin_path)
        .status()
        .unwrap();
    let _ = std::fs::remove_file(&source_path);
    let _ = std::fs::remove_file(&bin_path);
    status.code().unwrap_or(-1)
}

fn run_starlight_with_c_harness(
    starlight_source: &str,
    harness_source: &str,
    optimize: bool,
) -> i32 {
    let asm = match compile_to_asm_with_config(starlight_source, scalar_integer_config(optimize)) {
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

fn assert_starlight_o0_o1_match_gcc(source: &str) {
    let gcc = run_gcc(source);
    let starlight_o0 = run_starlight(source, false);
    let starlight_o1 = run_starlight(source, true);
    assert_eq!(
        (starlight_o0, starlight_o1),
        (gcc, gcc),
        "source:\n{source}"
    );
}

fn assert_starlight_o0_o1_with_c_harness_matches_gcc(
    starlight_source: &str,
    harness_source: &str,
    gcc_source: &str,
) {
    let gcc = run_gcc(gcc_source);
    let starlight_o0 = run_starlight_with_c_harness(starlight_source, harness_source, false);
    let starlight_o1 = run_starlight_with_c_harness(starlight_source, harness_source, true);
    assert_eq!(
        (starlight_o0, starlight_o1),
        (gcc, gcc),
        "StarLight source:\n{starlight_source}\nC harness:\n{harness_source}"
    );
}

#[test]
fn reads_global_narrow_and_wide_array_initializers_with_c_element_stride() {
    let source = r#"
        unsigned char bytes[6] = { 7, 19, 31, 43, 55, 67 };
        unsigned short halves[4] = { 0x1234U, 0x4567U, 0x89abU, 0xcdefU };
        unsigned long long words[3] = {
            0x1122334455667788ULL,
            0x0102030405060708ULL,
            0xfedcba9876543210ULL
        };

        int main(void) {
            if (bytes[1] != 19U) return 1;
            if (bytes[5] != 67U) return 2;
            if (halves[1] != 0x4567U) return 3;
            if (halves[3] != 0xcdefU) return 4;
            if (words[1] != 0x0102030405060708ULL) return 5;
            return 0;
        }
    "#;

    assert_starlight_o0_o1_match_gcc(source);
}

#[test]
fn reads_global_nested_arrays_with_c_row_and_element_stride() {
    let source = r#"
        unsigned char grid[3][5] = {
            { 1, 2, 3, 4, 5 },
            { 6, 7, 8, 9, 10 },
            { 11, 12, 13, 14, 15 }
        };
        unsigned short halves[2][3] = {
            { 0x101U, 0x202U, 0x303U },
            { 0x404U, 0x505U, 0x606U }
        };
        unsigned long long lanes[2][2] = {
            { 0x1111111122222222ULL, 0x3333333344444444ULL },
            { 0x5555555566666666ULL, 0x7777777788888888ULL }
        };

        int main(void) {
            if (grid[1][3] != 9U) return 1;
            if (grid[2][4] != 15U) return 2;
            if (halves[1][2] != 0x606U) return 3;
            if (lanes[1][1] != 0x7777777788888888ULL) return 4;
            return 0;
        }
    "#;

    assert_starlight_o0_o1_match_gcc(source);
}

#[test]
fn zero_initializes_missing_global_array_elements_with_c_element_stride() {
    let source = r#"
        unsigned char bytes[6] = { 11, 22 };
        unsigned short halves[4] = { 0x1234U };
        unsigned long long words[3] = { 0x1122334455667788ULL };

        int main(void) {
            if (bytes[0] != 11U) return 1;
            if (bytes[1] != 22U) return 2;
            if (bytes[4] != 0U) return 3;
            if (halves[0] != 0x1234U) return 4;
            if (halves[2] != 0U) return 5;
            if (words[0] != 0x1122334455667788ULL) return 6;
            if (words[2] != 0ULL) return 7;
            return 0;
        }
    "#;

    assert_starlight_o0_o1_match_gcc(source);
}

#[test]
fn reads_and_writes_local_arrays_with_c_element_stride() {
    let source = r#"
        int main(void) {
            unsigned int before = 0x13572468U;
            unsigned char bytes[6];
            unsigned short halves[4];
            unsigned long long words[3];
            unsigned char grid[2][5];
            unsigned short matrix[2][3];
            unsigned long long lanes[2][2];
            unsigned int after = 0x24681357U;
            bytes[0] = 3;
            bytes[1] = 5;
            bytes[5] = 17;
            halves[0] = 0x1111U;
            halves[1] = 0x2222U;
            halves[3] = 0x3333U;
            words[0] = 0x100000000ULL + bytes[1];
            words[1] = 0x200000000ULL + halves[1];
            words[2] = words[0] + words[1] + bytes[5];
            grid[0][0] = 1;
            grid[0][4] = 5;
            grid[1][0] = 6;
            grid[1][3] = 9;
            matrix[0][0] = 0x101U;
            matrix[0][2] = 0x303U;
            matrix[1][0] = 0x404U;
            matrix[1][2] = 0x606U;
            lanes[0][0] = 0x1111111122222222ULL;
            lanes[0][1] = 0x3333333344444444ULL;
            lanes[1][0] = 0x5555555566666666ULL;
            lanes[1][1] = 0x7777777788888888ULL;
            if (before != 0x13572468U) return 10;
            if (bytes[1] != 5U) return 1;
            if (bytes[5] != 17U) return 2;
            if (halves[1] != 0x2222U) return 3;
            if (halves[3] != 0x3333U) return 4;
            if (words[2] != 0x300002239ULL) return 5;
            if (grid[1][3] != 9U) return 6;
            if (matrix[1][2] != 0x606U) return 7;
            if (lanes[1][1] != 0x7777777788888888ULL) return 8;
            if (after != 0x24681357U) return 9;
            return 0;
        }
    "#;

    assert_starlight_o0_o1_match_gcc(source);
}

#[test]
fn zero_initializes_missing_local_array_elements_with_c_element_stride() {
    let source = r#"
        int main(void) {
            unsigned int before = 0x13572468U;
            unsigned char bytes[6] = { 11, 22 };
            unsigned short halves[4] = { 0x1234U };
            unsigned long long words[3] = { 0x1122334455667788ULL };
            unsigned char grid[2][5] = { { 1, 2 }, { 6 } };
            unsigned short matrix[2][3] = { { 0x101U }, { 0x404U, 0x505U } };
            unsigned long long lanes[2][2] = { { 0x1111111122222222ULL } };
            unsigned int after = 0x24681357U;
            if (before != 0x13572468U) return 10;
            if (bytes[0] != 11U) return 1;
            if (bytes[1] != 22U) return 2;
            if (bytes[4] != 0U) return 3;
            if (halves[0] != 0x1234U) return 4;
            if (halves[2] != 0U) return 5;
            if (words[0] != 0x1122334455667788ULL) return 6;
            if (words[2] != 0ULL) return 7;
            if (grid[1][0] != 6U) return 8;
            if (grid[1][3] != 0U) return 9;
            if (matrix[1][1] != 0x505U) return 11;
            if (matrix[1][2] != 0U) return 12;
            if (lanes[1][1] != 0ULL) return 13;
            if (after != 0x24681357U) return 14;
            return 0;
        }
    "#;

    assert_starlight_o0_o1_match_gcc(source);
}

#[test]
fn accesses_scalar_integer_struct_members_at_c_field_offsets() {
    let source = r#"
        struct Packet {
            unsigned char tag;
            unsigned short code;
            unsigned long long payload;
            unsigned char tail;
        };

        int main(void) {
            struct Packet packet;
            packet.tag = 3;
            packet.code = 0x4567U;
            packet.payload = 0x1122334455667788ULL;
            packet.tail = 9;
            packet.code = packet.code + packet.tag;
            packet.tail = packet.tail + 1U;
            if (packet.tag != 3U) return 1;
            if (packet.code != 0x456aU) return 2;
            if (packet.payload != 0x1122334455667788ULL) return 3;
            if (packet.tail != 10U) return 4;
            return 0;
        }
    "#;

    assert_starlight_o0_o1_match_gcc(source);
}

#[test]
fn accesses_nested_scalar_integer_record_members_at_c_field_offsets() {
    let source = r#"
        struct Outer {
            unsigned char lead;
            struct {
                unsigned char x;
                unsigned short y;
            } inner;
            long z;
        };

        int main(void) {
            struct Outer outer;
            outer.lead = 2;
            outer.inner.x = 3;
            outer.inner.y = 0x4455U;
            outer.z = 7L;
            outer.inner.y = outer.inner.y + outer.inner.x;
            if (outer.lead != 2U) return 1;
            if (outer.inner.x != 3U) return 2;
            if (outer.inner.y != 0x4458U) return 3;
            if (outer.z != 7L) return 4;
            return 0;
        }
    "#;

    assert_starlight_o0_o1_match_gcc(source);
}

#[test]
fn accesses_pointer_valued_record_field_slots_without_by_value_abi() {
    let starlight_source = r#"
        struct Node {
            unsigned char tag;
            unsigned short code;
            struct Node *next;
            int value;
        };

        int link_nodes(struct Node *a, struct Node *b) {
            a->tag = 5;
            a->code = 0x1234U;
            a->next = b;
            b->value = 37;
            return a->next->value + a->tag + a->code;
        }
    "#;

    let harness_source = r#"
        struct Node {
            unsigned char tag;
            unsigned short code;
            struct Node *next;
            int value;
        };

        int link_nodes(struct Node *a, struct Node *b);

        int main(void) {
            struct Node a;
            struct Node b;
            int got = link_nodes(&a, &b);
            if (got != 0x125aU) return 1;
            if (a.tag != 5U) return 2;
            if (a.code != 0x1234U) return 3;
            if (a.next->value != 37) return 4;
            return 0;
        }
    "#;

    let gcc_source = r#"
        struct Node {
            unsigned char tag;
            unsigned short code;
            struct Node *next;
            int value;
        };

        int link_nodes(struct Node *a, struct Node *b) {
            a->tag = 5;
            a->code = 0x1234U;
            a->next = b;
            b->value = 37;
            return a->next->value + a->tag + a->code;
        }

        int main(void) {
            struct Node a;
            struct Node b;
            int got = link_nodes(&a, &b);
            if (got != 0x125aU) return 1;
            if (a.tag != 5U) return 2;
            if (a.code != 0x1234U) return 3;
            if (a.next->value != 37) return 4;
            return 0;
        }
    "#;

    assert_starlight_o0_o1_with_c_harness_matches_gcc(starlight_source, harness_source, gcc_source);
}
