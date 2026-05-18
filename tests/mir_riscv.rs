use starlight_compiler::{CompileOptions, compile_to_asm};

fn lir_asm(source: &str) -> String {
    match compile_to_asm(source, CompileOptions::default()) {
        Ok(asm) => asm,
        Err(err) => panic!("{err}"),
    }
}

fn optimized_lir_asm(source: &str) -> String {
    match compile_to_asm(source, CompileOptions { optimize: true }) {
        Ok(asm) => asm,
        Err(err) => panic!("{err}"),
    }
}

#[test]
fn emits_minimal_main_from_lir() {
    let asm = lir_asm("int main(){ return 3; }");
    assert!(asm.contains(".globl main"));
    assert!(asm.contains("li t0, 3"));
    assert!(asm.contains("mv a0, t0"));
}

#[test]
fn emits_control_flow_from_lir() {
    let asm = lir_asm(
        r#"
        int main() {
            int i = 0;
            int acc = 0;
            while (i < 4) {
                acc = acc + i;
                i = i + 1;
            }
            return acc;
        }
        "#,
    );
    assert!(asm.contains("bb"));
    assert!(asm.contains("slt"));
    assert!(asm.contains("addw"));
}

#[test]
fn emits_calls_and_arrays_from_lir() {
    let asm = lir_asm(
        r#"
        int main() {
            int a[2] = {1, 2};
            putarray(2, a);
            return a[1];
        }
        "#,
    );
    assert!(asm.contains("call putarray"));
    assert!(asm.contains("sw zero"));
    assert!(asm.contains("mul") || asm.contains("slli"));
}

#[test]
fn passes_register_call_args_without_stack_bounce() {
    let asm = lir_asm(
        r#"
        int main() {
            putch(10);
            return 0;
        }
        "#,
    );
    assert!(asm.contains("\tli a0, 10\n\tcall putch"));
    assert!(!asm.contains("\tsd t0, 0(sp)\n\tld a0,"));
}

#[test]
fn stages_only_call_args_that_would_be_clobbered() {
    let asm = lir_asm(
        r#"
        int foo(int a, int b, int c) {
            return a + b + c;
        }
        int keep(int p0, int p1, int p2) {
            return foo(p1, p0, p2);
        }
        int main() {
            return keep(1, 2, 3);
        }
        "#,
    );
    assert!(asm.contains("\tcall foo"));
    assert!(asm.matches("\tsd t0, 0(sp)").count() <= 1, "{asm}");
}

#[test]
fn unrolls_small_zero_init() {
    let asm = lir_asm(
        r#"
        int main() {
            int a[4] = {1};
            return a[3];
        }
        "#,
    );
    assert!(asm.contains("\tsw zero, 0(t0)"));
    assert!(asm.contains("\tsw zero, 12(t0)"));
    assert!(!asm.contains("_zero_"));
}

#[test]
fn emits_float_ops_from_lir() {
    let asm = lir_asm(
        r#"
        float add(float a, float b) { return a + b; }
        int main() {
            float x = add(1.5, 2.0);
            putfloat(x);
            return x;
        }
        "#,
    );
    assert!(asm.contains("fadd.s"));
    assert!(asm.contains("call add"));
    assert!(asm.contains("call putfloat"));
    assert!(asm.contains("fcvt.w.s"));
}

#[test]
fn keeps_scalar_locals_in_callee_saved_registers() {
    let asm = lir_asm(
        r#"
        int main() {
            int x = 1;
            int y = x + 2;
            return y;
        }
        "#,
    );
    assert!(asm.contains("\tli a0, 1"));
    assert!(asm.contains("\taddiw a1, a1, 2"));
    assert!(!asm.contains("\tsw t0,"));
    assert!(!asm.contains("\tlw t0,"));
}

#[test]
fn emits_large_call_stack_adjustments_without_illegal_addi() {
    let params = (0..700)
        .map(|index| format!("int p{index}"))
        .collect::<Vec<_>>()
        .join(", ");
    let args = (0..700)
        .map(|index| index.to_string())
        .collect::<Vec<_>>()
        .join(", ");
    let source = format!(
        r#"
        int f({params}) {{
            return p0;
        }}
        int main() {{
            return f({args});
        }}
        "#
    );
    let asm = lir_asm(&source);
    assert!(!asm.contains("addi sp, sp, -5536"));
    assert!(!asm.contains("addi sp, sp, 5616"));
    assert!(asm.contains("\tli t6, 5536"));
    assert!(asm.contains("\tli t6, 5616"));
}

#[test]
fn strength_reduces_signed_div_rem_by_power_of_two() {
    let asm = lir_asm(
        r#"
        int main() {
            int x = getint();
            return x / 16 + x % 16;
        }
        "#,
    );
    assert!(asm.contains("sraiw"));
    assert!(asm.contains("slliw"));
    assert!(!asm.contains("divw"));
    assert!(!asm.contains("remw"));
}

#[test]
fn emits_legal_large_masks_for_power_of_two_div_rem() {
    let asm = lir_asm(
        r#"
        int main() {
            int x = getint();
            return x / 131072 + x % 1073741824;
        }
        "#,
    );
    assert!(!asm.contains("andi t1, t1, 131071"));
    assert!(!asm.contains("andi t3, t3, 1073741823"));
    assert!(asm.contains("\tli t6, 131071"));
    assert!(asm.contains("\tand t1, t1, t6"));
    assert!(asm.contains("\tli t6, 1073741823"));
    assert!(asm.contains("\tand t3, t3, t6"));
}

#[test]
fn avoids_stack_temp_for_simple_i32_binary_rhs() {
    let asm = optimized_lir_asm(
        r#"
        int main() {
            int x = getint();
            int y = getint();
            return x < y;
        }
        "#,
    );
    assert!(asm.contains("slt"));
    assert!(!asm.contains("\taddi sp, sp, -8"));
}

#[test]
fn avoids_stack_temp_for_simple_lhs_complex_lir_rhs() {
    let asm = optimized_lir_asm(
        r#"
        int a[16];
        int main() {
            int x = getint();
            int i = getint() % 16;
            return x + a[i];
        }
        "#,
    );
    assert!(asm.contains("\taddw "));
    assert!(!asm.contains("\tsd t0, 0(sp)"));
    assert!(!asm.contains("\tld t1, 0(sp)"));
}

#[test]
fn combines_small_i32_immediates_like_goat_rv_instcombine() {
    let asm = lir_asm(
        r#"
        int main() {
            int x = getint();
            return x + 7 + (x - 5);
        }
        "#,
    );
    assert!(asm.contains("\taddiw a2, a2, 7"));
    assert!(asm.contains("\taddiw a3, a3, -5"));
    assert!(!asm.contains("\tli t0, 7"));
    assert!(!asm.contains("\tli t0, 5"));
}

#[test]
fn strength_reduces_i32_mul_by_simple_constants() {
    let asm = lir_asm(
        r#"
        int main() {
            int x = getint();
            return x * 8 + x * 10;
        }
        "#,
    );
    assert!(asm.contains("\tslliw a2, a2, 3"));
    assert!(asm.contains("\tslliw t1, a3, 1"));
    assert!(asm.contains("\tslliw a3, a3, 3"));
    assert!(asm.contains("\taddw a3, t1, a3"));
    assert!(!asm.contains("\tmulw"));
}

#[test]
fn avoids_stack_temp_for_simple_index_address() {
    let asm = optimized_lir_asm(
        r#"
        int a[4];
        int main() {
            int i = getint();
            return a[i];
        }
        "#,
    );
    assert!(asm.contains("\tslli t0, t0, 2"));
    assert!(!asm.contains("\tsd t0, 0(sp)"));
    assert!(!asm.contains("\tld t3, 0(sp)"));
}

#[test]
fn folds_const_pointer_index_into_load_offset() {
    let asm = lir_asm(
        r#"
        int read(int a[]) {
            return a[1];
        }
        int main() {
            int a[2] = {3, 4};
            return read(a);
        }
        "#,
    );
    let read = asm.split("\nmain:").next().unwrap_or("");
    assert!(read.contains("\tlw t0, 4("), "{read}");
    assert!(!read.contains("\taddi t0, t0, 4\n\tlw t0, 0(t0)"));
}

#[test]
fn folds_const_pointer_index_into_store_offset() {
    let asm = lir_asm(
        r#"
        void write(int a[], int x) {
            a[1] = x;
        }
        int main() {
            int a[2] = {0, 0};
            write(a, 7);
            return a[1];
        }
        "#,
    );
    let write = asm.split("\nmain:").next().unwrap_or("");
    assert!(write.contains("\tsw t0, 4("), "{write}");
    assert!(!write.contains("\taddi t0, t0, 4\n\tmv t3, t0"));
    assert!(!write.contains("\tsw t0, 0(t3)"));
}

#[test]
fn strength_reduces_large_lir_index_strides() {
    let asm = lir_asm(
        r#"
        int a[4][500];
        int main() {
            int i = getint() % 4;
            int j = getint() % 500;
            return a[i][j];
        }
        "#,
    );
    assert!(asm.contains("\tslli t4, t0, 11"));
    assert!(asm.contains("\tsub t0, t4, t1"));
    assert!(!asm.contains("\tli t4, 2000\n\tmul t0, t0, t4"));
}

#[test]
fn fuses_i32_compare_into_lir_branch() {
    let asm = optimized_lir_asm(
        r#"
        int main() {
            int x = getint();
            if (x < 10) {
                return 1;
            }
            return 0;
        }
        "#,
    );
    assert!(asm.contains("\tblt ") || asm.contains("\tbge "));
    assert!(!asm.contains("\tslt "));
}

#[test]
fn fuses_i32_zero_compare_without_loading_zero() {
    let asm = optimized_lir_asm(
        r#"
        int main() {
            int x = getint();
            if (x > 0) {
                return 1;
            }
            return 0;
        }
        "#,
    );
    assert!(asm.contains("zero, "));
    assert!(!asm.contains("\tli t0, 0\n\tblt"));
    assert!(!asm.contains("\tli t0, 0\n\tbge"));
    assert!(!asm.contains("\tslt "));
}

#[test]
fn inlines_small_loop_function_at_o1() {
    let asm = optimized_lir_asm(
        r#"
        const int base = 16;
        int getNumPos(int num, int pos) {
            int i = 0;
            while (i < pos) {
                num = num / base;
                i = i + 1;
            }
            return num % base;
        }
        int main() {
            return getNumPos(getint(), 2);
        }
        "#,
    );
    assert!(!asm.contains("call getNumPos"));
    assert!(asm.contains("sraiw"));
    assert!(asm.contains("slliw"));
}

#[test]
fn lir_codegen_emits_zero_globals_in_bss() {
    let asm = lir_asm(
        r#"
        int zero_arr[1024];
        int main() {
            return 0;
        }
        "#,
    );
    assert!(asm.contains("\t.bss\n"));
    assert!(asm.contains("zero_arr:\n\t.zero 4096"));
}
