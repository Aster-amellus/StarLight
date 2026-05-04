use starlight_compiler::{CompileOptions, compile_to_asm_via_mir};

fn mir_asm(source: &str) -> String {
    match compile_to_asm_via_mir(source, CompileOptions::default()) {
        Ok(asm) => asm,
        Err(err) => panic!("{err}"),
    }
}

#[test]
fn emits_minimal_main_from_mir() {
    let asm = mir_asm("int main(){ return 3; }");
    assert!(asm.contains(".globl main"));
    assert!(asm.contains("li t0, 3"));
    assert!(asm.contains("mv a0, t0"));
}

#[test]
fn emits_control_flow_from_mir() {
    let asm = mir_asm(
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
fn emits_calls_and_arrays_from_mir() {
    let asm = mir_asm(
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
    assert!(asm.contains("mul"));
}

#[test]
fn emits_float_ops_from_mir() {
    let asm = mir_asm(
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
