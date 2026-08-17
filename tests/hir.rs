use starlight_compiler::hir::SymbolKind;
use starlight_compiler::{build_typed_hir, compile_to_hir_dump};

fn hir_dump(source: &str) -> String {
    match compile_to_hir_dump(source) {
        Ok(dump) => dump,
        Err(err) => panic!("{err}"),
    }
}

fn hir_error(source: &str) -> String {
    match build_typed_hir(source) {
        Ok(_) => panic!("expected HIR build to fail"),
        Err(err) => err.to_string(),
    }
}

#[test]
fn dumps_minimal_main() {
    let dump = hir_dump("int main(){ return 0; }");
    assert!(dump.contains("hir module"));
    assert!(dump.contains("fn main() -> i32"));
    assert!(dump.contains("return i32:0: i32"));
}

#[test]
fn inserts_float_casts() {
    let dump = hir_dump(
        r#"
        int main() {
            float x = 1 + 2.5;
            return x;
        }
        "#,
    );
    assert!(dump.contains("cast<i32 -> f32>"));
    assert!(dump.contains("cast<f32 -> i32>"));
}

#[test]
fn resolves_shadowed_locals_to_distinct_symbols() {
    let program = match build_typed_hir(
        r#"
        int main() {
            int x = 1;
            {
                int x = 2;
                x = x + 1;
            }
            return x;
        }
        "#,
    ) {
        Ok(program) => program,
        Err(err) => panic!("{err}"),
    };
    let local_x_count = program
        .symbols
        .iter()
        .filter(|(_, symbol)| symbol.kind == SymbolKind::LocalObject && symbol.name == "x")
        .count();
    assert_eq!(local_x_count, 2);
}

#[test]
fn normalizes_nested_array_initializers() {
    let dump = hir_dump(
        r#"
        int main() {
            int a[4][2] = {1, 2, {3}, {5}, 7, 8};
            return a[2][1];
        }
        "#,
    );
    assert!(dump.contains("let a: [i32; 4][2]"));
    assert!(dump.contains(
        "[i32:1: i32, i32:2: i32, i32:3: i32, zero, i32:5: i32, zero, i32:7: i32, i32:8: i32]"
    ));
}

#[test]
fn types_runtime_calls_and_implicit_timers() {
    let dump = hir_dump(
        r#"
        int main() {
            int a[2];
            starttime();
            getarray(a);
            putarray(2, a);
            stoptime();
            return 0;
        }
        "#,
    );
    assert!(dump.contains("call starttime(i32:4: i32): void"));
    assert!(dump.contains("call getarray(a: *i32): i32"));
    assert!(dump.contains("call putarray(i32:2: i32, a: *i32): i32"));
    assert!(dump.contains("call stoptime(i32:7: i32): void"));
}

#[test]
fn rounds_hex_float_literals_directly_to_f32() {
    let dump = hir_dump(
        r#"
        float above_midpoint = 0x1.00000100000001p0;
        float exact_midpoint = 0x1.000001p0;
        float min_subnormal = 0x1p-149;
        float underflow_midpoint = 0x1p-150;
        float above_underflow_midpoint = 0x1.0000000000001p-150;
        int main() {
            float local = 0x1.00000100000001p0;
            return local == above_midpoint;
        }
        "#,
    );
    assert!(
        dump.contains("global var above_midpoint: f32 = f32:0x3f800001"),
        "{dump}"
    );
    assert!(
        dump.contains("global var exact_midpoint: f32 = f32:0x3f800000"),
        "{dump}"
    );
    assert!(
        dump.contains("global var min_subnormal: f32 = f32:0x00000001"),
        "{dump}"
    );
    assert!(
        dump.contains("global var underflow_midpoint: f32 = f32:0x00000000"),
        "{dump}"
    );
    assert!(
        dump.contains("global var above_underflow_midpoint: f32 = f32:0x00000001"),
        "{dump}"
    );
    assert!(dump.contains("let local: f32 = f32:0x3f800001"), "{dump}");
}

#[test]
fn resolves_global_const_in_param_array_dims() {
    let dump = hir_dump(
        r#"
        const int N = 4;
        int sum(int a[][N]) {
            return a[1][2];
        }
        int main() {
            int a[2][N];
            return sum(a);
        }
        "#,
    );
    assert!(dump.contains("fn sum(a: [i32; 4]) -> i32"));
    assert!(dump.contains("call sum(a: *i32): i32"));
}

#[test]
fn reports_core_hir_diagnostics() {
    assert!(hir_error("int main(){ return missing; }").contains("undefined symbol"));
    assert!(hir_error("int f(int x){ return x; } int main(){ return f(); }").contains("expects 1"));
    assert!(hir_error("void f(){} int main(){ return f(); }").contains("cannot cast non-scalar"));
    assert!(hir_error("const int x = 1; int main(){ x = 2; return x; }").contains("constant"));
    assert!(
        hir_error("int main(){ int a[2]; return a[0][1]; }").contains("too many array indices")
    );
}

#[test]
fn builds_hir_for_all_functional_cases() {
    let handle = match std::thread::Builder::new()
        .name("hir-functional-cases".to_string())
        .stack_size(64 * 1024 * 1024)
        .spawn(builds_hir_for_all_functional_cases_inner)
    {
        Ok(handle) => handle,
        Err(err) => panic!("failed to spawn HIR functional test thread: {err}"),
    };
    match handle.join() {
        Ok(()) => {}
        Err(_) => panic!("HIR functional test thread panicked"),
    }
}

fn builds_hir_for_all_functional_cases_inner() {
    let cases_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("Test_Cases/functional");
    let entries = match std::fs::read_dir(&cases_dir) {
        Ok(entries) => entries,
        Err(err) => panic!("failed to read '{}': {err}", cases_dir.display()),
    };
    let mut checked = 0usize;
    for entry in entries {
        let entry = match entry {
            Ok(entry) => entry,
            Err(err) => panic!("failed to read case entry: {err}"),
        };
        let path = entry.path();
        if path.extension().and_then(|ext| ext.to_str()) != Some("sy") {
            continue;
        }
        let source = match std::fs::read_to_string(&path) {
            Ok(source) => source,
            Err(err) => panic!("failed to read '{}': {err}", path.display()),
        };
        if let Err(err) = build_typed_hir(&source) {
            panic!("HIR build failed for '{}': {err}", path.display());
        }
        checked += 1;
    }
    assert!(checked > 0);
}
