use starlight_compiler::codegen::riscv::machine::{
    MachineFunction, MachineInst, MachineOpcode, MachineOperand, MachineReg, PseudoOpcode,
    RvOpcode, emit_machine_function, fold_physical_producer_copies, lower_lir_function_to_machine,
    target::{A0, A1, T0, T1, ZERO},
    verify_machine_function,
};
use starlight_compiler::hir::symbol::SymbolId;
use starlight_compiler::hir::symbol::SymbolTable;
use starlight_compiler::{CompileOptions, build_lir, compile_to_asm};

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

fn has_addiw_imm(asm: &str, imm: i32) -> bool {
    asm.lines().any(|line| {
        let line = line.trim();
        line.ends_with(&format!(", {imm}")) && line.starts_with("addiw ")
    })
}

fn has_li_imm(asm: &str, imm: i64) -> bool {
    asm.lines()
        .map(str::trim)
        .any(|line| parse_li_reg_imm(line).is_some_and(|(_, value)| value == imm))
}

fn has_load_offset(asm: &str, offset: i32) -> bool {
    asm.lines().any(|line| {
        let line = line.trim();
        line.starts_with("lw ") && line.contains(&format!("{offset}("))
    })
}

fn has_load_from_base(asm: &str, base: &str) -> bool {
    asm.lines().any(|line| {
        let line = line.trim();
        line.starts_with("lw ") && line.ends_with(&format!("({base})"))
    })
}

fn has_store_offset(asm: &str, offset: i32) -> bool {
    asm.lines().any(|line| {
        let line = line.trim();
        line.starts_with("sw ") && line.contains(&format!("{offset}("))
    })
}

fn has_large_stack_adjust(asm: &str, op: &str) -> bool {
    let lines = asm.lines().map(str::trim).collect::<Vec<_>>();
    lines.windows(2).any(|pair| {
        let Some((reg, imm)) = parse_li_reg_imm(pair[0]) else {
            return false;
        };
        imm.abs() > 2047 && pair[1] == format!("{op} sp, sp, {reg}")
    })
}

fn parse_li_reg_imm(line: &str) -> Option<(&str, i64)> {
    let rest = line.strip_prefix("li ")?;
    let (reg, imm) = rest.split_once(", ")?;
    Some((reg, imm.parse().ok()?))
}

#[test]
fn machine_lowers_float_pointer_store_as_fsw() {
    let source = r#"
        float input[4];
        float output[4];
        int main() {
            output[0] = input[0];
            return 0;
        }
    "#;
    let program = match build_lir(source, CompileOptions { optimize: true }) {
        Ok(program) => program,
        Err(err) => panic!("{err}"),
    };
    let function = match program.functions.iter().find(|function| {
        program
            .symbols
            .get(function.symbol)
            .is_some_and(|symbol| symbol.name == "main")
    }) {
        Some(function) => function,
        None => panic!("missing main"),
    };
    let machine = match lower_lir_function_to_machine(&program.symbols, function) {
        Ok(machine) => machine,
        Err(err) => panic!("{err}"),
    };
    if let Err(err) = verify_machine_function(&machine) {
        panic!("{err}");
    }
    assert!(
        machine.blocks.iter().any(|(_, block)| block
            .insts
            .iter()
            .any(|inst| inst.opcode == MachineOpcode::Rv(RvOpcode::Fsw))),
        "machine lowering should store through float pointers with fsw"
    );
}

#[test]
fn emits_minimal_main_from_lir() {
    let asm = lir_asm("int main(){ return 3; }");
    assert!(asm.contains(".globl main"));
    assert!(asm.contains("li a0, 3"));
    assert!(asm.contains("\tret"));
}

#[test]
fn default_asm_does_not_emit_compressed_instructions() {
    let asm = lir_asm(
        r#"
        int main() {
            int a[8] = {1};
            int i = getint() % 8;
            if (i == 0) {
                return a[0];
            }
            return a[i] + 1;
        }
        "#,
    );
    assert!(
        !asm.lines().any(|line| line.trim_start().starts_with("c.")),
        "{asm}"
    );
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
    assert!(
        asm.contains("\tblt") || asm.contains("\tbge") || asm.contains("\tbeq"),
        "{asm}"
    );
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
    assert!(
        has_load_offset(&asm, 4) || has_load_from_base(&asm, "s0"),
        "{asm}"
    );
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
    assert!(has_store_offset(&asm, 0), "{asm}");
    assert!(has_store_offset(&asm, 12), "{asm}");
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
    assert!(has_li_imm(&asm, 1), "{asm}");
    assert!(has_addiw_imm(&asm, 2), "{asm}");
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
    assert!(has_large_stack_adjust(&asm, "sub"), "{asm}");
    assert!(has_large_stack_adjust(&asm, "add"), "{asm}");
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
fn strength_reduces_signed_rem_by_two_without_quotient_shift() {
    let asm = lir_asm(
        r#"
        int main() {
            int x = getint();
            return x % 2;
        }
        "#,
    );
    assert!(asm.contains("andi"));
    assert!(asm.contains("sraiw"));
    assert!(asm.contains("xor"));
    assert!(asm.contains("subw"));
    assert!(!asm.contains("slliw"));
    assert!(!asm.contains("remw"));
}

#[test]
fn fuses_signed_rem_pow2_zero_branch_to_mask_test() {
    let asm = optimized_lir_asm(
        r#"
        int main() {
            int x = getint();
            if (x % 2 == 0) {
                return 1;
            }
            return 0;
        }
        "#,
    );
    assert!(asm.contains("andi"), "{asm}");
    assert!(!asm.contains("remw"), "{asm}");
    assert!(!asm.contains("sraiw"), "{asm}");
    assert!(!asm.contains("xor"), "{asm}");
    assert!(!asm.contains("subw"), "{asm}");
}

#[test]
fn fuses_mul_rem_two_zero_branch_to_parity_test() {
    let asm = optimized_lir_asm(
        r#"
        int main() {
            int x = getint();
            int y = getint();
            if (x * y % 2 == 0) {
                return 1;
            }
            return 0;
        }
        "#,
    );
    assert!(asm.contains("\tand "), "{asm}");
    assert!(asm.contains("andi"), "{asm}");
    assert!(!asm.contains("mulw"), "{asm}");
    assert!(!asm.contains("remw"), "{asm}");
    assert!(!asm.contains("sraiw"), "{asm}");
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
    assert!(asm.contains("\tli "));
    assert!(asm.contains("131071"));
    assert!(asm.contains("1073741823"));
    assert!(asm.contains("\tand "));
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
    assert!(has_addiw_imm(&asm, 7), "{asm}");
    assert!(has_addiw_imm(&asm, -5), "{asm}");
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
    assert!(asm.matches("\tslliw ").count() >= 3, "{asm}");
    assert!(asm.contains("\taddw "));
    assert!(!asm.contains("\tmulw"));
}

#[test]
fn lowers_signed_zero_compare_through_zero_register() {
    let asm = lir_asm(
        r#"
        int main() {
            int x = getint();
            return x < 0;
        }
        "#,
    );
    assert!(
        asm.lines()
            .map(str::trim)
            .any(|line| { line.starts_with("slt ") && line.ends_with(", zero") }),
        "{asm}"
    );
    assert!(
        !asm.lines()
            .map(str::trim)
            .any(|line| parse_li_reg_imm(line).is_some_and(|(_, value)| value == 0)),
        "{asm}"
    );
}

#[test]
fn folds_physical_counter_update_copy_chains() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let entry = function.entry;
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Addiw),
            vec![
                MachineOperand::reg(MachineReg::phys(T0)),
                MachineOperand::reg(MachineReg::phys(A0)),
                MachineOperand::imm(1),
            ],
        ),
    );
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Addi),
            vec![
                MachineOperand::reg(MachineReg::phys(T1)),
                MachineOperand::reg(MachineReg::phys(A1)),
                MachineOperand::imm(4),
            ],
        ),
    );
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::Copy),
            vec![
                MachineOperand::reg(MachineReg::phys(A0)),
                MachineOperand::reg(MachineReg::phys(T0)),
            ],
        ),
    );
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::Copy),
            vec![
                MachineOperand::reg(MachineReg::phys(A1)),
                MachineOperand::reg(MachineReg::phys(T1)),
            ],
        ),
    );

    let stats = fold_physical_producer_copies(&mut function);
    let block = function.blocks.get(entry).unwrap();
    assert_eq!(stats.physical_producer_copies_folded, 2);
    assert_eq!(block.insts.len(), 2);
    assert_eq!(
        block.insts[0].operands[0],
        MachineOperand::reg(MachineReg::phys(A0))
    );
    assert_eq!(
        block.insts[1].operands[0],
        MachineOperand::reg(MachineReg::phys(A1))
    );
}

#[test]
fn folds_physical_shift_producer_copy() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let entry = function.entry;
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Slliw),
            vec![
                MachineOperand::reg(MachineReg::phys(T0)),
                MachineOperand::reg(MachineReg::phys(A0)),
                MachineOperand::imm(3),
            ],
        ),
    );
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::Copy),
            vec![
                MachineOperand::reg(MachineReg::phys(A0)),
                MachineOperand::reg(MachineReg::phys(T0)),
            ],
        ),
    );

    let stats = fold_physical_producer_copies(&mut function);
    let block = function.blocks.get(entry).unwrap();
    assert_eq!(stats.physical_producer_copies_folded, 1);
    assert_eq!(block.insts.len(), 1);
    assert_eq!(
        block.insts[0].operands[0],
        MachineOperand::reg(MachineReg::phys(A0))
    );
}

#[test]
fn folds_physical_copy_after_independent_latch_updates() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let entry = function.entry;
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Addiw),
            vec![
                MachineOperand::reg(MachineReg::phys(T0)),
                MachineOperand::reg(MachineReg::phys(A0)),
                MachineOperand::imm(1),
            ],
        ),
    );
    for offset in [4, 8, 12, 16] {
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Addi),
                vec![
                    MachineOperand::reg(MachineReg::phys(T1)),
                    MachineOperand::reg(MachineReg::phys(A1)),
                    MachineOperand::imm(offset),
                ],
            ),
        );
    }
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::Copy),
            vec![
                MachineOperand::reg(MachineReg::phys(A0)),
                MachineOperand::reg(MachineReg::phys(T0)),
            ],
        ),
    );

    let stats = fold_physical_producer_copies(&mut function);
    let block = function.blocks.get(entry).unwrap();
    assert_eq!(stats.physical_producer_copies_folded, 1);
    assert_eq!(block.insts.len(), 5);
    assert_eq!(
        block.insts[0].operands[0],
        MachineOperand::reg(MachineReg::phys(A0))
    );
}

#[test]
fn physical_copy_fold_keeps_intervening_uses() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let entry = function.entry;
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Addiw),
            vec![
                MachineOperand::reg(MachineReg::phys(T0)),
                MachineOperand::reg(MachineReg::phys(A0)),
                MachineOperand::imm(1),
            ],
        ),
    );
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Addiw),
            vec![
                MachineOperand::reg(MachineReg::phys(T1)),
                MachineOperand::reg(MachineReg::phys(A0)),
                MachineOperand::imm(1),
            ],
        ),
    );
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::Copy),
            vec![
                MachineOperand::reg(MachineReg::phys(A0)),
                MachineOperand::reg(MachineReg::phys(T0)),
            ],
        ),
    );

    let stats = fold_physical_producer_copies(&mut function);
    let block = function.blocks.get(entry).unwrap();
    assert_eq!(stats.physical_producer_copies_folded, 0);
    assert_eq!(block.insts.len(), 3);
    assert_eq!(
        block.insts[0].operands[0],
        MachineOperand::reg(MachineReg::phys(T0))
    );
}

#[test]
fn physical_copy_fold_keeps_source_live_out_to_successor() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let entry = function.entry;
    let successor = function.append_block(Some("successor".to_string()));
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Addiw),
            vec![
                MachineOperand::reg(MachineReg::phys(T0)),
                MachineOperand::reg(MachineReg::phys(A0)),
                MachineOperand::imm(1),
            ],
        ),
    );
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::Copy),
            vec![
                MachineOperand::reg(MachineReg::phys(A1)),
                MachineOperand::reg(MachineReg::phys(T0)),
            ],
        ),
    );
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Jal),
            vec![
                MachineOperand::reg(MachineReg::phys(ZERO)),
                MachineOperand::block(successor),
            ],
        ),
    );
    function.append_inst(
        successor,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Addiw),
            vec![
                MachineOperand::reg(MachineReg::phys(A0)),
                MachineOperand::reg(MachineReg::phys(T0)),
                MachineOperand::imm(1),
            ],
        ),
    );

    let stats = fold_physical_producer_copies(&mut function);
    let block = function.blocks.get(entry).unwrap();
    assert_eq!(stats.physical_producer_copies_folded, 0);
    assert_eq!(block.insts.len(), 3);
    assert_eq!(
        block.insts[0].operands[0],
        MachineOperand::reg(MachineReg::phys(T0))
    );
}

#[test]
fn emits_reserved_scratch_long_branch_for_far_targets() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let entry = function.entry;
    let filler = function.append_block(Some("filler".to_string()));
    let target = function.append_block(Some("target".to_string()));

    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Beq),
            vec![
                MachineOperand::reg(MachineReg::phys(A0)),
                MachineOperand::reg(MachineReg::phys(ZERO)),
                MachineOperand::block(target),
            ],
        ),
    );
    for _ in 0..1000 {
        function.append_inst(
            filler,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Addi),
                vec![
                    MachineOperand::reg(MachineReg::phys(T0)),
                    MachineOperand::reg(MachineReg::phys(T0)),
                    MachineOperand::imm(0),
                ],
            ),
        );
    }

    let asm = emit_machine_function(&function, &SymbolTable::new())
        .expect("machine emission should succeed")
        .join("\n");
    assert!(asm.contains("\tbne a0, zero, .L_main_longbr0"), "{asm}");
    assert!(asm.contains("\tlla t6, .L_main_bb2"), "{asm}");
    assert!(asm.contains("\tjalr zero, t6, 0"), "{asm}");
    assert!(asm.contains(".L_main_longbr0:"), "{asm}");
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
    assert!(asm.contains("\tslli "));
    assert!(asm.contains(", 2"));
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
    assert!(has_load_offset(read, 4), "{read}");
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
    assert!(has_store_offset(write, 4), "{write}");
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
    assert!(asm.contains("\tslli "));
    assert!(asm.contains(", 11"));
    assert!(asm.contains("\tsub"));
    assert!(!asm.contains("\tmulw"));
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
fn materializes_i32_zero_compare_without_subtracting_zero() {
    let eq_asm = optimized_lir_asm(
        r#"
        int main() {
            int x = getint();
            return x == 0;
        }
        "#,
    );
    assert!(eq_asm.contains("\tsltiu "), "{eq_asm}");
    assert!(!eq_asm.contains("\tsub "), "{eq_asm}");

    let ne_asm = optimized_lir_asm(
        r#"
        int main() {
            int x = getint();
            return 0 != x;
        }
        "#,
    );
    assert!(ne_asm.contains("\tsltu "), "{ne_asm}");
    assert!(!ne_asm.contains("\tsub "), "{ne_asm}");
}

#[test]
fn lowers_dense_if_chain_to_relative_jump_table() {
    let asm = optimized_lir_asm(
        r#"
        int main() {
            int n = getint();
            if (n == 1) return 11;
            if (n == 2) return 12;
            if (n == 3) return 13;
            if (n == 4) return 14;
            if (n == 5) return 15;
            if (n == 6) return 16;
            if (n == 7) return 17;
            if (n == 8) return 18;
            return 10;
        }
        "#,
    );
    assert!(asm.contains("\tjalr zero, t4, 0"));
    assert!(asm.contains("\t.word .L_main_bb"));
    assert!(asm.contains(" - .L_main_jt"));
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
