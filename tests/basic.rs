use starlight_compiler::collection::Id;
use starlight_compiler::{
    CompileOptions, CompilerDebugOptions, compile_to_asm, compile_to_asm_with_debug,
};

#[test]
fn ids_order_by_raw_value() {
    let a = Id::<u8>::from_raw(1);
    let b = Id::<u8>::from_raw(2);

    assert!(a < b);
}

#[test]
fn emits_minimal_main() {
    let source = "int main(){ return 0; }";
    let asm = match compile_to_asm(source, CompileOptions::default()) {
        Ok(asm) => asm,
        Err(err) => panic!("{err}"),
    };
    assert!(asm.contains(".globl main"));
    assert!(asm.contains("li a0, 0"));
    assert!(asm.contains("\tret"));
}

#[test]
fn verify_each_debug_builds_full_pipeline() {
    let source = r#"
        int inc(int x) { return x + 1; }
        int main() {
            int a[2] = {1, 2};
            return inc(a[0]);
        }
    "#;
    let mut debug = CompilerDebugOptions::default();
    debug.mir.verify_each = true;
    debug.verify_ssa = true;
    debug.verify_lir = true;

    let asm = match compile_to_asm_with_debug(source, CompileOptions { optimize: true }, &debug) {
        Ok(asm) => asm,
        Err(err) => panic!("{err}"),
    };
    assert!(asm.contains(".globl main"));
}

#[test]
fn emits_control_flow_and_calls() {
    let source = r#"
        int inc(int x) { return x + 1; }
        int main() {
            int i = 0;
            int acc = 0;
            while (i < 4) {
                acc = acc + inc(i);
                i = i + 1;
            }
            putint(acc);
            return acc;
        }
    "#;
    let asm = match compile_to_asm(source, CompileOptions { optimize: true }) {
        Ok(asm) => asm,
        Err(err) => panic!("{err}"),
    };
    assert!(!asm.contains("call inc"));
    assert!(asm.contains("call putint"));
    assert!(asm.contains(".L_main_bb"));
    assert!(
        ["beqz", "bnez", "blt", "bge", "beq", "bne"]
            .iter()
            .any(|branch| asm.contains(branch))
    );
}

#[test]
fn emits_shape_aware_array_initializers() {
    let source = r#"
        int main() {
            int a[4][2] = {1, 2, {3}, {5}, 7, 8};
            return a[2][1];
        }
    "#;
    let asm = match compile_to_asm(source, CompileOptions::default()) {
        Ok(asm) => asm,
        Err(err) => panic!("{err}"),
    };
    assert!(asm.contains("sw zero"));
    assert!(has_li_imm(&asm, 5));
    assert!(has_li_imm(&asm, 7));
}

fn has_li_imm(asm: &str, value: i32) -> bool {
    let suffix = format!(", {value}");
    asm.lines()
        .map(str::trim)
        .any(|line| line.starts_with("li ") && line.ends_with(&suffix))
}

#[test]
fn emits_float_operations_and_calls() {
    let source = r#"
        float add(float a, float b) { return a + b; }
        int main() {
            float x = add(1.5, 2);
            putfloat(x);
            return x;
        }
    "#;
    let asm = match compile_to_asm(source, CompileOptions::default()) {
        Ok(asm) => asm,
        Err(err) => panic!("{err}"),
    };
    assert!(asm.contains("fadd.s"));
    assert!(asm.contains("call add"));
    assert!(asm.contains("call putfloat"));
    assert!(asm.contains("fcvt.w.s"));
}

#[test]
fn emits_exact_hex_float_bits_at_o0_and_o1() {
    let source = r#"
        int main() {
            float value = 0x1.00000100000001p0;
            putfloat(value);
            return 0;
        }
    "#;
    for optimize in [false, true] {
        let asm = match compile_to_asm(source, CompileOptions { optimize }) {
            Ok(asm) => asm,
            Err(err) => panic!("{err}"),
        };
        assert!(has_li_imm(&asm, 0x3f80_0001), "optimize={optimize}\n{asm}");
    }
}

#[test]
fn emits_timer_call_site_lines_at_o0_and_o1() {
    let source = "int main() {\n  starttime();\n  stoptime();\n  return 0;\n}";
    for optimize in [false, true] {
        let asm = match compile_to_asm(source, CompileOptions { optimize }) {
            Ok(asm) => asm,
            Err(err) => panic!("{err}"),
        };
        assert!(asm.contains("call _sysy_starttime"), "{asm}");
        assert!(asm.contains("call _sysy_stoptime"), "{asm}");
        assert!(has_li_imm(&asm, 2), "optimize={optimize}\n{asm}");
        assert!(has_li_imm(&asm, 3), "optimize={optimize}\n{asm}");
    }
}

#[test]
fn indexes_pointer_params_by_loaded_pointer() {
    let source = r#"
        int read(int a[]) { return a[1]; }
        int main() {
            int a[2] = {3, 4};
            return read(a);
        }
    "#;
    let asm = match compile_to_asm(source, CompileOptions::default()) {
        Ok(asm) => asm,
        Err(err) => panic!("{err}"),
    };
    let read = asm.split("\nmain:").next().unwrap_or("");
    // Indexing a pointer parameter must use the loaded pointer value, not the
    // address of the parameter's stack slot.
    assert!(read.contains("\tlw "), "{read}");
    assert!(read.contains("4("), "{read}");
    assert!(!read.contains("\taddi a0, s0,"));
}

#[test]
fn emits_integer_not_without_redundant_truth_normalization() {
    let source = r#"
        int main() {
            int x = getint();
            return !x;
        }
    "#;
    let asm = match compile_to_asm(source, CompileOptions::default()) {
        Ok(asm) => asm,
        Err(err) => panic!("{err}"),
    };
    assert!(asm.contains("\tseqz ") || asm.contains("\tsltiu "));
    assert!(!asm.contains("\tsnez t0, t0\n\tseqz t0, t0"));
    assert!(!asm.contains("\tsnez s1, s1\n\tseqz s1, s1"));
    assert!(!asm.contains("\tsnez s2, s2\n\tseqz s2, s2"));
    assert!(!asm.contains("\tsnez s3, s3\n\tseqz s3, s3"));
    assert!(!asm.contains("\tandi "));
}

#[test]
fn writes_simple_i32_assignments_directly_to_allocated_registers() {
    let source = r#"
        int main() {
            int x = getint();
            int y = x + 7;
            return y;
        }
    "#;
    let asm = match compile_to_asm(source, CompileOptions { optimize: true }) {
        Ok(asm) => asm,
        Err(err) => panic!("{err}"),
    };
    assert!(!asm.contains("\taddiw t0, t0, 7"));
    assert!(
        (0..=7).any(|index| asm.contains(&format!("\taddiw a{index}, a{index}, 7")))
            || (1..=11).any(|index| asm.contains(&format!("\taddiw s{index}, s{index}, 7")))
    );
}

#[test]
fn emits_zero_globals_in_bss_and_const_globals_in_data() {
    let source = r#"
        int zero_arr[1024];
        int const_arr[2] = {1, 2};
        int main() {
            return const_arr[0];
        }
    "#;
    let asm = match compile_to_asm(source, CompileOptions::default()) {
        Ok(asm) => asm,
        Err(err) => panic!("{err}"),
    };
    assert!(asm.contains("\t.data\n"));
    assert!(asm.contains("const_arr:\n\t.word 0x00000001"));
    assert!(asm.contains("\t.bss\n"));
    assert!(asm.contains("zero_arr:\n\t.zero 4096"));
}

#[test]
fn cascades_small_function_inlining_at_o1() {
    let source = r#"
        int leaf(int x) {
            return x + 1;
        }
        int mid(int x) {
            return leaf(x) + leaf(x);
        }
        int main() {
            return mid(getint());
        }
    "#;
    let asm = match compile_to_asm(source, CompileOptions { optimize: true }) {
        Ok(asm) => asm,
        Err(err) => panic!("{err}"),
    };
    assert!(!asm.contains("call leaf"));
    assert!(!asm.contains("call mid"));
}

#[test]
fn inlines_small_pointer_helpers_at_o1() {
    let source = r#"
        int bump(int a[], int i) {
            a[i] = a[i] + 1;
            return a[i];
        }
        int main() {
            int a[4] = {1, 2, 3, 4};
            return bump(a, getint() % 4);
        }
    "#;
    let asm = match compile_to_asm(source, CompileOptions { optimize: true }) {
        Ok(asm) => asm,
        Err(err) => panic!("{err}"),
    };
    assert!(!asm.contains("call bump"));
}

#[test]
fn inlines_medium_arithmetic_helpers_at_o1() {
    let mut source = String::from("int helper(int x) {");
    for _ in 0..96 {
        source.push_str("x = x + 1;");
    }
    source.push_str("return x;} int main() { return helper(getint()); }");

    let asm = match compile_to_asm(&source, CompileOptions { optimize: true }) {
        Ok(asm) => asm,
        Err(err) => panic!("{err}"),
    };
    assert!(!asm.contains("call helper"));
}

#[test]
fn inlines_larger_arithmetic_helpers_at_o1() {
    let mut source = String::from("int helper(int x) {");
    for _ in 0..220 {
        source.push_str("x = x + 1;");
    }
    source.push_str("return x;} int main() { return helper(getint()); }");

    let asm = match compile_to_asm(&source, CompileOptions { optimize: true }) {
        Ok(asm) => asm,
        Err(err) => panic!("{err}"),
    };
    assert!(!asm.contains("call helper"));
}
