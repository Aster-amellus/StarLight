use starlight_compiler::codegen::riscv::machine::{
    GreedyMachineAllocator, GreedyMachineAllocatorConfig, MachineAllocationMatrix, MachineBlockId,
    MachineFramePlan, MachineFunction, MachineInst, MachineOpcode, MachineOperand, MachineReg,
    MachineVRegId, PhysReg, PseudoOpcode, RegClass, Rv64GcTarget, RvOpcode,
    analyze_machine_liveness, coalesce_machine_copies, eliminate_machine_loop_control_iv,
    emit_machine_function, finalize_machine_frame_operands, fold_physical_producer_copies,
    fold_post_schedule_physical_identities, hoist_machine_loop_constants, is_callee_saved,
    lower_lir_function_to_machine, plan_machine_frame, rewrite_machine_spills,
    rotate_machine_loop_branches, schedule_machine_function, strength_reduce_machine_loop_divisors,
    target::{A0, A1, A2, A3, A4, FA0, FA1, FA2, S0, S1, S2, S3, S4, T0, T1, T2, T4, T5, ZERO},
    verify_machine_function,
};
use starlight_compiler::hir::symbol::SymbolId;
use starlight_compiler::hir::symbol::SymbolTable;
use starlight_compiler::hir::types::ScalarType;
use starlight_compiler::mir::MirType;
use starlight_compiler::{
    CompileOptions, CompilerDebugOptions, build_lir, compile_to_asm, compile_to_asm_with_debug,
};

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

fn optimized_verified_lir_asm(source: &str) -> String {
    let mut debug = CompilerDebugOptions::default();
    debug.mir.verify_each = true;
    debug.verify_ssa = true;
    debug.verify_lir = true;
    match compile_to_asm_with_debug(source, CompileOptions { optimize: true }, &debug) {
        Ok(asm) => asm,
        Err(err) => panic!("{err}"),
    }
}

#[test]
fn default_pipeline_admits_two_independent_loop_global_addresses() {
    let asm = optimized_lir_asm(
        r#"
        int first[8][1024];
        int second[8][1024];

        int main() {
            int n = getint();
            int sum = 0;
            int row = 0;
            while (row < 8) {
                int column = 0;
                while (column < n) {
                    sum = sum + first[row][column];
                    column = column + 1;
                }
                row = row + 1;
            }
            row = 0;
            while (row < 8) {
                int column = 0;
                while (column < n) {
                    sum = sum + second[row][column];
                    column = column + 1;
                }
                row = row + 1;
            }
            return sum;
        }
        "#,
    );

    assert_eq!(
        asm.matches("\tlla ").count(),
        2,
        "the transform must move, rather than duplicate, each exact address:\n{asm}"
    );
    let materialized_in_loop_body = asm
        .lines()
        .collect::<Vec<_>>()
        .windows(2)
        .filter(|lines| lines[0].starts_with(".L_main_bb") && lines[1].starts_with("\tlla "))
        .count();
    assert_eq!(
        materialized_in_loop_body, 0,
        "both independent inner-loop addresses must be paid on their true-entry edges:\n{asm}"
    );
}

#[test]
fn default_pipeline_summarizes_long_linear_transition_with_scalar_fallback() {
    let asm = optimized_lir_asm(
        r#"
        int main() {
            int iterations = getint();
            int a = 1;
            int b = 2;
            int c = 3;
            int d = 4;
            int i = 0;
            while (i < iterations) {
                a = a + b;
                b = b + c;
                c = c + d;
                d = d + a;
                i = i + 1;
            }
            int first = a + b + c + d;

            a = 1;
            b = 2;
            c = 3;
            d = 4;
            i = 0;
            while (i < iterations) {
                int next_a = a + b;
                int next_b = b + c;
                int next_c = c + d;
                int next_d = d + a;
                a = next_a;
                b = next_b;
                c = next_c;
                d = next_d;
                i = i + 1;
            }
            return first + a + b + c + d;
        }
        "#,
    );

    assert_eq!(
        asm.matches("\n__starlight_linear_transition_").count(),
        2,
        "the two distinct ordered transitions need separate power tables:\n{asm}"
    );
    assert!(
        !asm.contains("\t.globl __starlight_linear_transition_"),
        "compiler-owned tables must not acquire source linkage:\n{asm}"
    );
    assert!(
        asm.contains("\tandi ") && asm.contains("\tmulw "),
        "the long-trip table bit scan is missing:\n{asm}"
    );
    assert!(
        asm.contains("\tblt "),
        "the exact short-trip scalar fallback vanished:\n{asm}"
    );
    assert!(
        !asm.lines().any(|line| {
            let line = line.trim_start();
            (line.starts_with("lw ") || line.starts_with("sw "))
                && (line.contains("(sp)") || line.contains("(s0)"))
        }),
        "the summary introduced word spills or reloads:\n{asm}"
    );
}

#[test]
fn default_pipeline_strength_reduces_shared_loop_invariant_dynamic_divrem() {
    let asm = optimized_lir_asm(
        r#"
        int main() {
            int limit = getint();
            int divisor = getint();
            int quotient_sum = 0;
            int remainder_sum = 0;
            int i = 0;
            while (i < limit) {
                quotient_sum = quotient_sum + i / divisor;
                remainder_sum = remainder_sum + i % divisor;
                i = i + 1;
            }
            return quotient_sum + remainder_sum;
        }
        "#,
    );

    assert!(!asm.contains("\tdivw "), "direct division remains:\n{asm}");
    assert!(!asm.contains("\tremw "), "direct remainder remains:\n{asm}");
    assert_eq!(
        asm.matches("\tdivu ").count(),
        1,
        "the shared divisor needs exactly one reciprocal setup:\n{asm}"
    );
}

#[test]
fn default_pipeline_strength_reduces_nested_invariant_dynamic_division() {
    let asm = optimized_lir_asm(
        r#"
        int main() {
            int outer = getint();
            int inner = getint();
            int divisor = getint();
            int sum = 0;
            int i = 0;
            while (i < outer) {
                int j = 0;
                while (j < inner) {
                    sum = sum + (i + j) / divisor;
                    j = j + 1;
                }
                i = i + 1;
            }
            return sum;
        }
        "#,
    );

    assert!(!asm.contains("\tdivw "), "direct division remains:\n{asm}");
    assert_eq!(
        asm.matches("\tdivu ").count(),
        1,
        "the inner loop needs one reciprocal setup per outer iteration:\n{asm}"
    );
    assert!(
        asm.contains("\tmulhu "),
        "the exact reciprocal multiply is missing:\n{asm}"
    );
}

#[test]
fn default_pipeline_shares_invariant_divisor_across_disjoint_loops() {
    let asm = optimized_lir_asm(
        r#"
        int main() {
            int first_limit = getint();
            int second_limit = getint();
            int divisor = getint();
            int sum = 0;
            int i = 0;
            while (i < first_limit) {
                sum = sum + i % divisor;
                i = i + 1;
            }
            int j = 0;
            while (j < second_limit) {
                sum = sum + j % divisor;
                j = j + 1;
            }
            return sum;
        }
        "#,
    );

    assert!(
        !asm.contains("\tremw "),
        "the disjoint loops still contain direct remainders:\n{asm}"
    );
    assert_eq!(
        asm.matches("\tdivu ").count(),
        1,
        "both loops must share one reciprocal setup:\n{asm}"
    );
}

#[test]
fn default_pipeline_does_not_share_invariant_divisor_across_call() {
    let asm = optimized_lir_asm(
        r#"
        int main() {
            int first_limit = getint();
            int second_limit = getint();
            int divisor = getint();
            int sum = 0;
            int i = 0;
            while (i < first_limit) {
                sum = sum + i % divisor;
                i = i + 1;
            }
            putint(sum);
            int j = 0;
            while (j < second_limit) {
                sum = sum + j % divisor;
                j = j + 1;
            }
            return sum;
        }
        "#,
    );

    assert_eq!(
        asm.matches("\tremw ").count(),
        2,
        "a reciprocal must not stay live across the call:\n{asm}"
    );
    assert_eq!(
        asm.matches("\tdivu ").count(),
        0,
        "the rejected group left an unused reciprocal setup:\n{asm}"
    );
}

#[test]
fn default_pipeline_does_not_share_invariant_divisor_across_exclusive_loops() {
    let asm = optimized_lir_asm(
        r#"
        int main() {
            int choose_first = getint();
            int limit = getint();
            int divisor = getint();
            int sum = 0;
            if (choose_first != 0) {
                int i = 0;
                while (i < limit) {
                    sum = sum + i % divisor;
                    i = i + 1;
                }
            } else {
                int j = 0;
                while (j < limit) {
                    sum = sum + j % divisor;
                    j = j + 1;
                }
            }
            return sum;
        }
        "#,
    );

    assert_eq!(
        asm.matches("\tremw ").count(),
        2,
        "mutually exclusive loops cannot amortize a shared setup:\n{asm}"
    );
    assert_eq!(
        asm.matches("\tdivu ").count(),
        0,
        "the exclusive loops left an unused reciprocal setup:\n{asm}"
    );
}

#[test]
fn schedules_independent_loop_loads_and_fills_the_dependent_use_gap() {
    let asm = optimized_lir_asm(
        r#"
        int lhs[16];
        int rhs[16];

        int main() {
            int limit = getint();
            int scalar = getint();
            int i = 0;
            while (i < limit) {
                lhs[i] = lhs[i] * scalar + rhs[i];
                i = i + 1;
            }
            return lhs[0];
        }
        "#,
    );
    let lines = asm.lines().map(str::trim).collect::<Vec<_>>();
    let scheduled = lines.windows(4).any(|window| {
        window[0].starts_with("lw ")
            && window[1].starts_with("lw ")
            && window[2].starts_with("addi ")
            && window[3].starts_with("mulw ")
    });

    // Both loads use loop-carried addresses. Scheduling while they are still
    // virtual registers makes their results overlap, so GreedyRA cannot reuse
    // one physical register and block the profitable order. After allocation,
    // the independent pointer update fills the remaining load-use slot.
    assert!(
        scheduled,
        "expected two loads and a pointer update before multiply:\n{asm}"
    );
}

#[test]
fn machine_scheduler_hoists_independent_virtual_load_before_multiply() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let entry = function.entry;
    let c_ptr = function.add_vreg(RegClass::Int, None, Some("c.ptr".to_string()));
    let b_ptr = function.add_vreg(RegClass::Int, None, Some("b.ptr".to_string()));
    let scalar = function.add_vreg(RegClass::Int, None, Some("scalar".to_string()));
    let c = function.add_vreg(RegClass::Int, None, Some("c".to_string()));
    let product = function.add_vreg(RegClass::Int, None, Some("product".to_string()));
    let b = function.add_vreg(RegClass::Int, None, Some("b".to_string()));
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Lw),
            vec![
                MachineOperand::reg(MachineReg::virt(c)),
                MachineOperand::reg(MachineReg::virt(c_ptr)),
                MachineOperand::imm(0),
            ],
        ),
    );
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Mulw),
            vec![
                MachineOperand::reg(MachineReg::virt(product)),
                MachineOperand::reg(MachineReg::virt(c)),
                MachineOperand::reg(MachineReg::virt(scalar)),
            ],
        ),
    );
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Lw),
            vec![
                MachineOperand::reg(MachineReg::virt(b)),
                MachineOperand::reg(MachineReg::virt(b_ptr)),
                MachineOperand::imm(0),
            ],
        ),
    );

    let stats = schedule_machine_function(&mut function);
    let block = function.blocks.get(entry).unwrap();
    assert_eq!(stats.loads_hoisted, 1);
    assert_eq!(block.insts[0].opcode, MachineOpcode::Rv(RvOpcode::Lw));
    assert_eq!(block.insts[1].opcode, MachineOpcode::Rv(RvOpcode::Lw));
    assert_eq!(block.insts[2].opcode, MachineOpcode::Rv(RvOpcode::Mulw));

    // A second pre/post-RA invocation must be stable once the load reaches its
    // earliest dependency-safe position.
    assert_eq!(schedule_machine_function(&mut function).loads_hoisted, 0);
}

#[test]
fn machine_scheduler_keeps_load_after_its_address_definition() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let entry = function.entry;
    let base = function.add_vreg(RegClass::Int, None, Some("base".to_string()));
    let address = function.add_vreg(RegClass::Int, None, Some("address".to_string()));
    let value = function.add_vreg(RegClass::Int, None, Some("value".to_string()));
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Addi),
            vec![
                MachineOperand::reg(MachineReg::virt(address)),
                MachineOperand::reg(MachineReg::virt(base)),
                MachineOperand::imm(4),
            ],
        ),
    );
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Lw),
            vec![
                MachineOperand::reg(MachineReg::virt(value)),
                MachineOperand::reg(MachineReg::virt(address)),
                MachineOperand::imm(0),
            ],
        ),
    );

    let legacy_stats = schedule_machine_function(&mut function);
    assert_eq!(legacy_stats.loads_hoisted, 0);
    let stats = schedule_machine_function(&mut function);
    let block = function.blocks.get(entry).unwrap();
    assert_eq!(stats.loads_hoisted, 0);
    assert_eq!(block.insts[0].opcode, MachineOpcode::Rv(RvOpcode::Addi));
    assert_eq!(block.insts[1].opcode, MachineOpcode::Rv(RvOpcode::Lw));
}

#[test]
fn machine_scheduler_keeps_stack_arg_load_after_abi_param_capture() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "callee");
    let entry = function.entry;
    let register_param = function.add_vreg(RegClass::Int, None, Some("param".to_string()));
    let stack_param = function.add_vreg(RegClass::Int, None, Some("stack.param".to_string()));
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::Copy),
            vec![
                MachineOperand::reg(MachineReg::virt(register_param)),
                MachineOperand::reg(MachineReg::phys(A0)),
            ],
        ),
    );
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Ld),
            vec![
                MachineOperand::reg(MachineReg::virt(stack_param)),
                MachineOperand::reg(MachineReg::phys(S0)),
                MachineOperand::imm(0),
            ],
        ),
    );

    let legacy_stats = schedule_machine_function(&mut function);
    assert_eq!(legacy_stats.loads_hoisted, 0);
    let stats = schedule_machine_function(&mut function);
    let block = function.blocks.get(entry).unwrap();

    // The incoming value in a0 exists only at function entry. If the stack
    // load moves first, GreedyRA may allocate its short-lived result to a0
    // and overwrite the parameter before this copy captures it.
    assert_eq!(stats.loads_hoisted, 0);
    assert_eq!(
        block.insts[0].opcode,
        MachineOpcode::Pseudo(PseudoOpcode::Copy)
    );
    assert_eq!(block.insts[1].opcode, MachineOpcode::Rv(RvOpcode::Ld));
}

#[test]
fn machine_scheduler_keeps_store_load_memory_order() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let entry = function.entry;
    let store_ptr = function.add_vreg(RegClass::Int, None, Some("store.ptr".to_string()));
    let load_ptr = function.add_vreg(RegClass::Int, None, Some("load.ptr".to_string()));
    let stored = function.add_vreg(RegClass::Int, None, Some("stored".to_string()));
    let loaded = function.add_vreg(RegClass::Int, None, Some("loaded".to_string()));
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Sw),
            vec![
                MachineOperand::reg(MachineReg::virt(stored)),
                MachineOperand::reg(MachineReg::virt(store_ptr)),
                MachineOperand::imm(0),
            ],
        ),
    );
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Lw),
            vec![
                MachineOperand::reg(MachineReg::virt(loaded)),
                MachineOperand::reg(MachineReg::virt(load_ptr)),
                MachineOperand::imm(0),
            ],
        ),
    );

    let legacy_stats = schedule_machine_function(&mut function);
    assert_eq!(legacy_stats.loads_hoisted, 0);
    let stats = schedule_machine_function(&mut function);
    let block = function.blocks.get(entry).unwrap();
    assert_eq!(stats.loads_hoisted, 0);
    assert_eq!(block.insts[0].opcode, MachineOpcode::Rv(RvOpcode::Sw));
    assert_eq!(block.insts[1].opcode, MachineOpcode::Rv(RvOpcode::Lw));
}

#[test]
fn machine_scheduler_keeps_load_after_csr_barrier() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let entry = function.entry;
    let csr_old = function.add_vreg(RegClass::Int, None, Some("csr.old".to_string()));
    let csr_new = function.add_vreg(RegClass::Int, None, Some("csr.new".to_string()));
    let load_ptr = function.add_vreg(RegClass::Int, None, Some("load.ptr".to_string()));
    let loaded = function.add_vreg(RegClass::Int, None, Some("loaded".to_string()));
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Csrrw),
            vec![
                MachineOperand::reg(MachineReg::virt(csr_old)),
                MachineOperand::reg(MachineReg::virt(csr_new)),
                MachineOperand::imm(0x300),
            ],
        ),
    );
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Lw),
            vec![
                MachineOperand::reg(MachineReg::virt(loaded)),
                MachineOperand::reg(MachineReg::virt(load_ptr)),
                MachineOperand::imm(0),
            ],
        ),
    );

    let legacy_stats = schedule_machine_function(&mut function);
    assert_eq!(legacy_stats.loads_hoisted, 0);
    let stats = schedule_machine_function(&mut function);
    let block = function.blocks.get(entry).unwrap();
    assert_eq!(stats.loads_hoisted, 0);
    assert_eq!(block.insts[0].opcode, MachineOpcode::Rv(RvOpcode::Csrrw));
    assert_eq!(block.insts[1].opcode, MachineOpcode::Rv(RvOpcode::Lw));
}

#[test]
fn machine_scheduler_fills_load_use_gap_with_independent_copy() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let entry = function.entry;
    let address = function.add_vreg(RegClass::Int, None, Some("address".to_string()));
    let loaded = function.add_vreg(RegClass::Int, None, Some("loaded".to_string()));
    let addend = function.add_vreg(RegClass::Int, None, Some("addend".to_string()));
    let result = function.add_vreg(RegClass::Int, None, Some("result".to_string()));
    let copy_src = function.add_vreg(RegClass::Int, None, Some("copy.src".to_string()));
    let copy_dst = function.add_vreg(RegClass::Int, None, Some("copy.dst".to_string()));
    function.append_inst(entry, load_word(loaded, address));
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Addw),
            vec![
                MachineOperand::reg(MachineReg::virt(result)),
                MachineOperand::reg(MachineReg::virt(loaded)),
                MachineOperand::reg(MachineReg::virt(addend)),
            ],
        ),
    );
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::Copy),
            vec![
                MachineOperand::reg(MachineReg::virt(copy_dst)),
                MachineOperand::reg(MachineReg::virt(copy_src)),
            ],
        ),
    );

    let stats = schedule_machine_function(&mut function);
    let insts = &function.blocks.get(entry).unwrap().insts;
    assert_eq!(stats.load_use_gaps_filled, 1);
    assert_eq!(insts[0], load_word(loaded, address));
    assert_eq!(insts[1].opcode, MachineOpcode::Pseudo(PseudoOpcode::Copy));
    assert_eq!(insts[2].opcode, MachineOpcode::Rv(RvOpcode::Addw));
    assert_eq!(
        schedule_machine_function(&mut function).load_use_gaps_filled,
        0
    );
}

#[test]
fn machine_scheduler_fills_two_load_use_slots_without_reordering_candidates() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let entry = function.entry;
    let address = function.add_vreg(RegClass::Int, None, Some("address".to_string()));
    let loaded = function.add_vreg(RegClass::Int, None, Some("loaded".to_string()));
    let addend = function.add_vreg(RegClass::Int, None, Some("addend".to_string()));
    let result = function.add_vreg(RegClass::Int, None, Some("result".to_string()));
    let first_src = function.add_vreg(RegClass::Int, None, Some("first.src".to_string()));
    let first_dst = function.add_vreg(RegClass::Int, None, Some("first.dst".to_string()));
    let second_src = function.add_vreg(RegClass::Int, None, Some("second.src".to_string()));
    let second_dst = function.add_vreg(RegClass::Int, None, Some("second.dst".to_string()));
    function.append_inst(entry, load_word(loaded, address));
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Addw),
            vec![
                MachineOperand::reg(MachineReg::virt(result)),
                MachineOperand::reg(MachineReg::virt(loaded)),
                MachineOperand::reg(MachineReg::virt(addend)),
            ],
        ),
    );
    function.append_inst(entry, machine_copy(first_dst, first_src));
    function.append_inst(entry, machine_copy(second_dst, second_src));

    let stats = schedule_machine_function(&mut function);
    let insts = &function.blocks.get(entry).unwrap().insts;
    assert_eq!(stats.load_use_gaps_filled, 2);
    assert_eq!(insts[0], load_word(loaded, address));
    assert_eq!(insts[1], machine_copy(first_dst, first_src));
    assert_eq!(insts[2], machine_copy(second_dst, second_src));
    assert_eq!(insts[3].opcode, MachineOpcode::Rv(RvOpcode::Addw));
}

#[test]
fn machine_scheduler_moves_late_physical_self_update_into_load_use_gap() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let entry = function.entry;
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Lw),
            vec![
                MachineOperand::reg(MachineReg::phys(T0)),
                MachineOperand::reg(MachineReg::phys(A0)),
                MachineOperand::imm(0),
            ],
        ),
    );
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Mulw),
            vec![
                MachineOperand::reg(MachineReg::phys(T1)),
                MachineOperand::reg(MachineReg::phys(T0)),
                MachineOperand::reg(MachineReg::phys(A1)),
            ],
        ),
    );
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Sw),
            vec![
                MachineOperand::reg(MachineReg::phys(T1)),
                MachineOperand::reg(MachineReg::phys(A2)),
                MachineOperand::imm(0),
            ],
        ),
    );
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Addi),
            vec![
                MachineOperand::reg(MachineReg::phys(A0)),
                MachineOperand::reg(MachineReg::phys(A0)),
                MachineOperand::imm(4),
            ],
        ),
    );

    let stats = schedule_machine_function(&mut function);
    let insts = &function.blocks.get(entry).unwrap().insts;
    assert_eq!(stats.late_load_use_gaps_filled, 1);
    assert_eq!(insts[0].opcode, MachineOpcode::Rv(RvOpcode::Lw));
    assert_eq!(insts[1].opcode, MachineOpcode::Rv(RvOpcode::Addi));
    assert_eq!(insts[2].opcode, MachineOpcode::Rv(RvOpcode::Mulw));
    assert_eq!(insts[3].opcode, MachineOpcode::Rv(RvOpcode::Sw));
    assert_eq!(
        schedule_machine_function(&mut function).late_load_use_gaps_filled,
        0
    );
}

#[test]
fn machine_scheduler_moves_late_physical_integer_work_into_load_use_gap() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let entry = function.entry;
    function.append_inst(entry, physical_load_word(T0, A0));
    function.append_inst(entry, physical_r3(RvOpcode::Mulw, T1, T0, A1));
    function.append_inst(entry, physical_store_word(T1, A2));
    function.append_inst(entry, physical_r3(RvOpcode::Addw, T2, A3, A4));

    let stats = schedule_machine_function(&mut function);
    let insts = &function.blocks.get(entry).unwrap().insts;
    assert_eq!(stats.late_load_use_gaps_filled, 1);
    assert_eq!(insts[0].opcode, MachineOpcode::Rv(RvOpcode::Lw));
    assert_eq!(insts[1].opcode, MachineOpcode::Rv(RvOpcode::Addw));
    assert_eq!(insts[2].opcode, MachineOpcode::Rv(RvOpcode::Mulw));
    assert_eq!(insts[3].opcode, MachineOpcode::Rv(RvOpcode::Sw));
}

#[test]
fn machine_scheduler_keeps_late_integer_work_after_crossed_war() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let entry = function.entry;
    function.append_inst(entry, physical_load_word(T0, A0));
    function.append_inst(entry, physical_r3(RvOpcode::Mulw, T1, T0, A1));
    function.append_inst(entry, physical_store_word(T1, A2));
    function.append_inst(entry, physical_r3(RvOpcode::Addw, A2, A3, A4));

    let stats = schedule_machine_function(&mut function);
    let insts = &function.blocks.get(entry).unwrap().insts;
    assert_eq!(stats.late_load_use_gaps_filled, 0);
    assert_eq!(insts[1].opcode, MachineOpcode::Rv(RvOpcode::Mulw));
    assert_eq!(insts[2].opcode, MachineOpcode::Rv(RvOpcode::Sw));
    assert_eq!(insts[3].opcode, MachineOpcode::Rv(RvOpcode::Addw));
}

#[test]
fn machine_scheduler_keeps_late_integer_work_after_crossed_raw() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let entry = function.entry;
    function.append_inst(entry, physical_load_word(T0, A0));
    function.append_inst(entry, physical_r3(RvOpcode::Mulw, T1, T0, A1));
    function.append_inst(entry, physical_store_word(T1, A2));
    function.append_inst(entry, physical_r3(RvOpcode::Addw, T2, T1, A3));

    let stats = schedule_machine_function(&mut function);
    let insts = &function.blocks.get(entry).unwrap().insts;
    assert_eq!(stats.late_load_use_gaps_filled, 0);
    assert_eq!(insts[1].opcode, MachineOpcode::Rv(RvOpcode::Mulw));
    assert_eq!(insts[2].opcode, MachineOpcode::Rv(RvOpcode::Sw));
    assert_eq!(insts[3].opcode, MachineOpcode::Rv(RvOpcode::Addw));
}

#[test]
fn machine_scheduler_keeps_late_float_copy_out_of_integer_load_gap() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let entry = function.entry;
    function.append_inst(entry, physical_load_word(T0, A0));
    function.append_inst(entry, physical_r3(RvOpcode::Mulw, T1, T0, A1));
    function.append_inst(entry, physical_store_word(T1, A2));
    function.append_inst(entry, physical_copy(FA1, FA0));

    let stats = schedule_machine_function(&mut function);
    let insts = &function.blocks.get(entry).unwrap().insts;
    assert_eq!(stats.late_load_use_gaps_filled, 0);
    assert_eq!(insts[1].opcode, MachineOpcode::Rv(RvOpcode::Mulw));
    assert_eq!(insts[2].opcode, MachineOpcode::Rv(RvOpcode::Sw));
    assert_eq!(insts[3].opcode, MachineOpcode::Pseudo(PseudoOpcode::Copy));
}

#[test]
fn machine_scheduler_keeps_late_work_with_an_inflight_input() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let entry = function.entry;
    function.append_inst(entry, physical_load_word(T0, A0));
    function.append_inst(entry, physical_r3(RvOpcode::Mulw, T1, A3, A4));
    function.append_inst(entry, physical_r3(RvOpcode::Mulw, T2, T0, A1));
    function.append_inst(entry, physical_r3(RvOpcode::Addw, A3, T1, A2));

    let stats = schedule_machine_function(&mut function);
    let insts = &function.blocks.get(entry).unwrap().insts;
    assert_eq!(stats.late_load_use_gaps_filled, 0);
    assert_eq!(insts[1].opcode, MachineOpcode::Rv(RvOpcode::Mulw));
    assert_eq!(insts[2].opcode, MachineOpcode::Rv(RvOpcode::Mulw));
    assert_eq!(insts[3].opcode, MachineOpcode::Rv(RvOpcode::Addw));
}

#[test]
fn machine_scheduler_prefers_a_late_self_update_over_nearer_integer_work() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let entry = function.entry;
    function.append_inst(entry, physical_load_word(T0, A0));
    function.append_inst(entry, physical_r3(RvOpcode::Mulw, T1, T0, A1));
    function.append_inst(entry, physical_store_word(T1, A2));
    function.append_inst(entry, physical_r3(RvOpcode::Addw, T2, A3, A4));
    function.append_inst(entry, physical_addi(A0, A0, 4));

    let stats = schedule_machine_function(&mut function);
    let insts = &function.blocks.get(entry).unwrap().insts;
    assert_eq!(stats.late_load_use_gaps_filled, 2);
    assert_eq!(insts[0].opcode, MachineOpcode::Rv(RvOpcode::Lw));
    assert_eq!(insts[1].opcode, MachineOpcode::Rv(RvOpcode::Addi));
    assert_eq!(insts[2].opcode, MachineOpcode::Rv(RvOpcode::Addw));
    assert_eq!(insts[3].opcode, MachineOpcode::Rv(RvOpcode::Mulw));
    assert_eq!(insts[4].opcode, MachineOpcode::Rv(RvOpcode::Sw));
}

fn physical_load_word(destination: PhysReg, address: PhysReg) -> MachineInst {
    MachineInst::new(
        MachineOpcode::Rv(RvOpcode::Lw),
        vec![
            MachineOperand::reg(MachineReg::phys(destination)),
            MachineOperand::reg(MachineReg::phys(address)),
            MachineOperand::imm(0),
        ],
    )
}

fn physical_store_word(value: PhysReg, address: PhysReg) -> MachineInst {
    MachineInst::new(
        MachineOpcode::Rv(RvOpcode::Sw),
        vec![
            MachineOperand::reg(MachineReg::phys(value)),
            MachineOperand::reg(MachineReg::phys(address)),
            MachineOperand::imm(0),
        ],
    )
}

fn physical_r3(opcode: RvOpcode, destination: PhysReg, lhs: PhysReg, rhs: PhysReg) -> MachineInst {
    MachineInst::new(
        MachineOpcode::Rv(opcode),
        vec![
            MachineOperand::reg(MachineReg::phys(destination)),
            MachineOperand::reg(MachineReg::phys(lhs)),
            MachineOperand::reg(MachineReg::phys(rhs)),
        ],
    )
}

fn physical_addi(destination: PhysReg, source: PhysReg, immediate: i64) -> MachineInst {
    MachineInst::new(
        MachineOpcode::Rv(RvOpcode::Addi),
        vec![
            MachineOperand::reg(MachineReg::phys(destination)),
            MachineOperand::reg(MachineReg::phys(source)),
            MachineOperand::imm(immediate),
        ],
    )
}

fn physical_copy(destination: PhysReg, source: PhysReg) -> MachineInst {
    MachineInst::new(
        MachineOpcode::Pseudo(PseudoOpcode::Copy),
        vec![
            MachineOperand::reg(MachineReg::phys(destination)),
            MachineOperand::reg(MachineReg::phys(source)),
        ],
    )
}

#[test]
fn machine_scheduler_keeps_late_update_after_old_address_use() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let entry = function.entry;
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Lw),
            vec![
                MachineOperand::reg(MachineReg::phys(T0)),
                MachineOperand::reg(MachineReg::phys(A0)),
                MachineOperand::imm(0),
            ],
        ),
    );
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Mulw),
            vec![
                MachineOperand::reg(MachineReg::phys(T1)),
                MachineOperand::reg(MachineReg::phys(T0)),
                MachineOperand::reg(MachineReg::phys(A1)),
            ],
        ),
    );
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Sw),
            vec![
                MachineOperand::reg(MachineReg::phys(T1)),
                MachineOperand::reg(MachineReg::phys(A0)),
                MachineOperand::imm(0),
            ],
        ),
    );
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Addi),
            vec![
                MachineOperand::reg(MachineReg::phys(A0)),
                MachineOperand::reg(MachineReg::phys(A0)),
                MachineOperand::imm(4),
            ],
        ),
    );

    let stats = schedule_machine_function(&mut function);
    let insts = &function.blocks.get(entry).unwrap().insts;
    assert_eq!(stats.late_load_use_gaps_filled, 0);
    assert_eq!(insts[1].opcode, MachineOpcode::Rv(RvOpcode::Mulw));
    assert_eq!(insts[2].opcode, MachineOpcode::Rv(RvOpcode::Sw));
    assert_eq!(insts[3].opcode, MachineOpcode::Rv(RvOpcode::Addi));
}

#[test]
fn machine_scheduler_keeps_late_update_after_fence() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let entry = function.entry;
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Lw),
            vec![
                MachineOperand::reg(MachineReg::phys(T0)),
                MachineOperand::reg(MachineReg::phys(A0)),
                MachineOperand::imm(0),
            ],
        ),
    );
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Mulw),
            vec![
                MachineOperand::reg(MachineReg::phys(T1)),
                MachineOperand::reg(MachineReg::phys(T0)),
                MachineOperand::reg(MachineReg::phys(A1)),
            ],
        ),
    );
    function.append_inst(
        entry,
        MachineInst::new(MachineOpcode::Rv(RvOpcode::Fence), Vec::new()),
    );
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Addi),
            vec![
                MachineOperand::reg(MachineReg::phys(A0)),
                MachineOperand::reg(MachineReg::phys(A0)),
                MachineOperand::imm(4),
            ],
        ),
    );

    let stats = schedule_machine_function(&mut function);
    let insts = &function.blocks.get(entry).unwrap().insts;
    assert_eq!(stats.late_load_use_gaps_filled, 0);
    assert_eq!(insts[1].opcode, MachineOpcode::Rv(RvOpcode::Mulw));
    assert_eq!(insts[2].opcode, MachineOpcode::Rv(RvOpcode::Fence));
    assert_eq!(insts[3].opcode, MachineOpcode::Rv(RvOpcode::Addi));
}

#[test]
fn machine_scheduler_does_not_extend_virtual_self_update_lifetime() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let entry = function.entry;
    let address = function.add_vreg(RegClass::Int, None, Some("address".to_string()));
    let loaded = function.add_vreg(RegClass::Int, None, Some("loaded".to_string()));
    let factor = function.add_vreg(RegClass::Int, None, Some("factor".to_string()));
    let product = function.add_vreg(RegClass::Int, None, Some("product".to_string()));
    let stored_at = function.add_vreg(RegClass::Int, None, Some("stored.at".to_string()));
    function.append_inst(entry, load_word(loaded, address));
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Mulw),
            vec![
                MachineOperand::reg(MachineReg::virt(product)),
                MachineOperand::reg(MachineReg::virt(loaded)),
                MachineOperand::reg(MachineReg::virt(factor)),
            ],
        ),
    );
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Sw),
            vec![
                MachineOperand::reg(MachineReg::virt(product)),
                MachineOperand::reg(MachineReg::virt(stored_at)),
                MachineOperand::imm(0),
            ],
        ),
    );
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Addi),
            vec![
                MachineOperand::reg(MachineReg::virt(address)),
                MachineOperand::reg(MachineReg::virt(address)),
                MachineOperand::imm(4),
            ],
        ),
    );

    let stats = schedule_machine_function(&mut function);
    let insts = &function.blocks.get(entry).unwrap().insts;
    assert_eq!(stats.late_load_use_gaps_filled, 0);
    assert_eq!(insts[1].opcode, MachineOpcode::Rv(RvOpcode::Mulw));
    assert_eq!(insts[2].opcode, MachineOpcode::Rv(RvOpcode::Sw));
    assert_eq!(insts[3].opcode, MachineOpcode::Rv(RvOpcode::Addi));
}

#[test]
fn machine_scheduler_does_not_move_value_needed_by_load_use() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let entry = function.entry;
    let address = function.add_vreg(RegClass::Int, None, Some("address".to_string()));
    let loaded = function.add_vreg(RegClass::Int, None, Some("loaded".to_string()));
    let addend = function.add_vreg(RegClass::Int, None, Some("addend".to_string()));
    let result = function.add_vreg(RegClass::Int, None, Some("result".to_string()));
    let copied = function.add_vreg(RegClass::Int, None, Some("copied".to_string()));
    function.append_inst(entry, load_word(loaded, address));
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Addw),
            vec![
                MachineOperand::reg(MachineReg::virt(result)),
                MachineOperand::reg(MachineReg::virt(loaded)),
                MachineOperand::reg(MachineReg::virt(addend)),
            ],
        ),
    );
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::Copy),
            vec![
                MachineOperand::reg(MachineReg::virt(copied)),
                MachineOperand::reg(MachineReg::virt(result)),
            ],
        ),
    );

    let stats = schedule_machine_function(&mut function);
    assert_eq!(stats.load_use_gaps_filled, 0);
    assert_eq!(
        function.blocks.get(entry).unwrap().insts[1].opcode,
        MachineOpcode::Rv(RvOpcode::Addw)
    );
}

fn load_word(
    destination: starlight_compiler::codegen::riscv::machine::MachineVRegId,
    address: starlight_compiler::codegen::riscv::machine::MachineVRegId,
) -> MachineInst {
    MachineInst::new(
        MachineOpcode::Rv(RvOpcode::Lw),
        vec![
            MachineOperand::reg(MachineReg::virt(destination)),
            MachineOperand::reg(MachineReg::virt(address)),
            MachineOperand::imm(0),
        ],
    )
}

fn machine_copy(
    destination: starlight_compiler::codegen::riscv::machine::MachineVRegId,
    source: starlight_compiler::codegen::riscv::machine::MachineVRegId,
) -> MachineInst {
    MachineInst::new(
        MachineOpcode::Pseudo(PseudoOpcode::Copy),
        vec![
            MachineOperand::reg(MachineReg::virt(destination)),
            MachineOperand::reg(MachineReg::virt(source)),
        ],
    )
}

fn load_imm(destination: MachineVRegId, value: i64) -> MachineInst {
    MachineInst::new(
        MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
        vec![
            MachineOperand::reg(MachineReg::virt(destination)),
            MachineOperand::imm(value),
        ],
    )
}

#[test]
fn machine_loop_rotation_keeps_guard_and_builds_bottom_backedge() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let preheader = function.entry;
    let header = function.append_block(Some("header".to_string()));
    let body = function.append_block(Some("body".to_string()));
    let exit = function.append_block(Some("exit".to_string()));
    let induction = function.add_vreg(RegClass::Int, None, Some("i".to_string()));
    let limit = function.add_vreg(RegClass::Int, None, Some("limit".to_string()));
    let next = function.add_vreg(RegClass::Int, None, Some("next".to_string()));
    function.append_inst(preheader, jump_to(header));
    function.append_inst(
        header,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Bge),
            vec![
                MachineOperand::reg(MachineReg::virt(induction)),
                MachineOperand::reg(MachineReg::virt(limit)),
                MachineOperand::block(exit),
            ],
        ),
    );
    function.append_inst(header, jump_to(body));
    function.append_inst(
        body,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Addiw),
            vec![
                MachineOperand::reg(MachineReg::virt(next)),
                MachineOperand::reg(MachineReg::virt(induction)),
                MachineOperand::imm(1),
            ],
        ),
    );
    function.append_inst(
        body,
        MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::Copy),
            vec![
                MachineOperand::reg(MachineReg::virt(induction)),
                MachineOperand::reg(MachineReg::virt(next)),
            ],
        ),
    );
    function.append_inst(body, jump_to(header));

    let stats = rotate_machine_loop_branches(&mut function);
    let header_insts = &function.blocks.get(header).unwrap().insts;
    let body_insts = &function.blocks.get(body).unwrap().insts;
    assert_eq!(stats.loops_rotated, 1);
    // The original header remains the zero-trip guard.
    assert_eq!(header_insts[0].opcode, MachineOpcode::Rv(RvOpcode::Bge));
    assert_eq!(header_insts[1], jump_to(body));
    // The copied induction value is tested after its update. A true `i < n`
    // edge stays in the body; the false edge leaves through the cold jump.
    assert_eq!(
        body_insts[body_insts.len() - 2],
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Blt),
            vec![
                MachineOperand::reg(MachineReg::virt(induction)),
                MachineOperand::reg(MachineReg::virt(limit)),
                MachineOperand::block(body),
            ],
        )
    );
    assert_eq!(body_insts[body_insts.len() - 1], jump_to(exit));
}

#[test]
fn machine_loop_rotation_rejects_body_entry_that_bypasses_guard() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let header = function.append_block(Some("header".to_string()));
    let body = function.append_block(Some("body".to_string()));
    let bypass = function.append_block(Some("bypass".to_string()));
    let exit = function.append_block(Some("exit".to_string()));
    let induction = function.add_vreg(RegClass::Int, None, Some("i".to_string()));
    let limit = function.add_vreg(RegClass::Int, None, Some("limit".to_string()));
    function.append_inst(function.entry, jump_to(header));
    function.append_inst(
        header,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Bge),
            vec![
                MachineOperand::reg(MachineReg::virt(induction)),
                MachineOperand::reg(MachineReg::virt(limit)),
                MachineOperand::block(exit),
            ],
        ),
    );
    function.append_inst(header, jump_to(body));
    function.append_inst(body, jump_to(header));
    function.append_inst(bypass, jump_to(body));

    assert_eq!(rotate_machine_loop_branches(&mut function).loops_rotated, 0);
    assert_eq!(
        function.blocks.get(body).unwrap().insts,
        vec![jump_to(header)]
    );
}

#[test]
fn machine_loop_rotation_rejects_sparse_switch_edge_missing_from_cfg() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let header = function.append_block(Some("header".to_string()));
    let body = function.append_block(Some("body".to_string()));
    let exit = function.append_block(Some("exit".to_string()));
    let induction = function.add_vreg(RegClass::Int, None, Some("i".to_string()));
    let bound = function.add_vreg(RegClass::Int, None, Some("bound".to_string()));
    let selector = function.add_vreg(RegClass::Int, None, Some("selector".to_string()));
    let next_selector = function.add_vreg(RegClass::Int, None, Some("next.selector".to_string()));

    // This is the sparse-switch shape that the compact successor API cannot
    // represent: the early branch enters the body without executing the guard,
    // while a materialization separates it from the final jump bundle.
    function.append_inst(
        function.entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Bne),
            vec![
                MachineOperand::reg(MachineReg::virt(selector)),
                MachineOperand::reg(MachineReg::phys(ZERO)),
                MachineOperand::block(body),
            ],
        ),
    );
    function.append_inst(function.entry, load_imm(next_selector, 1));
    function.append_inst(function.entry, jump_to(header));
    function.append_inst(header, load_imm(bound, 64));
    function.append_inst(
        header,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Bge),
            vec![
                MachineOperand::reg(MachineReg::virt(induction)),
                MachineOperand::reg(MachineReg::virt(bound)),
                MachineOperand::block(exit),
            ],
        ),
    );
    function.append_inst(header, jump_to(body));
    function.append_inst(body, jump_to(header));

    let stats = rotate_machine_loop_branches(&mut function);
    assert_eq!(stats.rejected_cfg, 1);
    assert_eq!(stats.loops_rotated, 0);
    assert_eq!(
        function.blocks.get(body).unwrap().insts,
        vec![jump_to(header)]
    );
}

#[test]
fn machine_loop_rotation_reuses_invariant_header_bound() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let header = function.append_block(Some("header".to_string()));
    let body = function.append_block(Some("body".to_string()));
    let exit = function.append_block(Some("exit".to_string()));
    let induction = function.add_vreg(RegClass::Int, None, Some("i".to_string()));
    let bound = function.add_vreg(RegClass::Int, None, Some("bound".to_string()));
    let next = function.add_vreg(RegClass::Int, None, Some("next".to_string()));
    function.append_inst(function.entry, jump_to(header));
    function.append_inst(header, load_imm(bound, 300));
    function.append_inst(
        header,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Bge),
            vec![
                MachineOperand::reg(MachineReg::virt(induction)),
                MachineOperand::reg(MachineReg::virt(bound)),
                MachineOperand::block(exit),
            ],
        ),
    );
    function.append_inst(header, jump_to(body));
    function.append_inst(
        body,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Addiw),
            vec![
                MachineOperand::reg(MachineReg::virt(next)),
                MachineOperand::reg(MachineReg::virt(induction)),
                MachineOperand::imm(1),
            ],
        ),
    );
    function.append_inst(body, machine_copy(induction, next));
    function.append_inst(body, jump_to(header));

    let stats = rotate_machine_loop_branches(&mut function);
    let body_insts = &function.blocks.get(body).unwrap().insts;
    assert_eq!(stats.loops_rotated, 1);
    assert_eq!(stats.invariant_headers_rotated, 1);
    assert_eq!(stats.multi_block_loops_rotated, 0);
    // The bound remains in the guarded header but is no longer re-materialized
    // on the steady-state backedge.
    assert_eq!(
        function.blocks.get(header).unwrap().insts[0],
        load_imm(bound, 300)
    );
    assert_eq!(
        body_insts[body_insts.len() - 2],
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Blt),
            vec![
                MachineOperand::reg(MachineReg::virt(induction)),
                MachineOperand::reg(MachineReg::virt(bound)),
                MachineOperand::block(body),
            ],
        )
    );
    assert_eq!(body_insts[body_insts.len() - 1], jump_to(exit));
}

#[test]
fn machine_loop_rotation_accepts_single_entry_diamond() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let header = function.append_block(Some("header".to_string()));
    let body = function.append_block(Some("body".to_string()));
    let then_block = function.append_block(Some("then".to_string()));
    let else_block = function.append_block(Some("else".to_string()));
    let latch = function.append_block(Some("latch".to_string()));
    let exit = function.append_block(Some("exit".to_string()));
    let induction = function.add_vreg(RegClass::Int, None, Some("i".to_string()));
    let bound = function.add_vreg(RegClass::Int, None, Some("bound".to_string()));
    let predicate = function.add_vreg(RegClass::Int, None, Some("predicate".to_string()));
    let next = function.add_vreg(RegClass::Int, None, Some("next".to_string()));
    function.append_inst(function.entry, jump_to(header));
    function.append_inst(header, load_imm(bound, 64));
    function.append_inst(
        header,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Bge),
            vec![
                MachineOperand::reg(MachineReg::virt(induction)),
                MachineOperand::reg(MachineReg::virt(bound)),
                MachineOperand::block(exit),
            ],
        ),
    );
    function.append_inst(header, jump_to(body));
    function.append_inst(
        body,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Bne),
            vec![
                MachineOperand::reg(MachineReg::virt(predicate)),
                MachineOperand::reg(MachineReg::phys(ZERO)),
                MachineOperand::block(then_block),
            ],
        ),
    );
    function.append_inst(body, jump_to(else_block));
    function.append_inst(then_block, jump_to(latch));
    function.append_inst(else_block, jump_to(latch));
    function.append_inst(
        latch,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Addiw),
            vec![
                MachineOperand::reg(MachineReg::virt(next)),
                MachineOperand::reg(MachineReg::virt(induction)),
                MachineOperand::imm(1),
            ],
        ),
    );
    function.append_inst(latch, machine_copy(induction, next));
    function.append_inst(latch, jump_to(header));

    let stats = rotate_machine_loop_branches(&mut function);
    let latch_insts = &function.blocks.get(latch).unwrap().insts;
    assert_eq!(stats.loops_rotated, 1);
    assert_eq!(stats.invariant_headers_rotated, 1);
    assert_eq!(stats.multi_block_loops_rotated, 1);
    assert_eq!(
        latch_insts[latch_insts.len() - 2].operands.last(),
        Some(&MachineOperand::block(body))
    );
    assert_eq!(latch_insts[latch_insts.len() - 1], jump_to(exit));
}

#[test]
fn machine_loop_rotation_rejects_invariant_bound_redefined_in_body() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let header = function.append_block(Some("header".to_string()));
    let body = function.append_block(Some("body".to_string()));
    let exit = function.append_block(Some("exit".to_string()));
    let induction = function.add_vreg(RegClass::Int, None, Some("i".to_string()));
    let bound = function.add_vreg(RegClass::Int, None, Some("bound".to_string()));
    function.append_inst(function.entry, jump_to(header));
    function.append_inst(header, load_imm(bound, 64));
    function.append_inst(
        header,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Bge),
            vec![
                MachineOperand::reg(MachineReg::virt(induction)),
                MachineOperand::reg(MachineReg::virt(bound)),
                MachineOperand::block(exit),
            ],
        ),
    );
    function.append_inst(header, jump_to(body));
    function.append_inst(body, load_imm(bound, 32));
    function.append_inst(body, jump_to(header));

    assert_eq!(rotate_machine_loop_branches(&mut function).loops_rotated, 0);
    assert_eq!(
        function.blocks.get(body).unwrap().insts.last(),
        Some(&jump_to(header))
    );
}

#[test]
fn machine_loop_rotation_rejects_multiple_backedges() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let header = function.append_block(Some("header".to_string()));
    let body = function.append_block(Some("body".to_string()));
    let left_latch = function.append_block(Some("left.latch".to_string()));
    let right_latch = function.append_block(Some("right.latch".to_string()));
    let exit = function.append_block(Some("exit".to_string()));
    let induction = function.add_vreg(RegClass::Int, None, Some("i".to_string()));
    let bound = function.add_vreg(RegClass::Int, None, Some("bound".to_string()));
    let predicate = function.add_vreg(RegClass::Int, None, Some("predicate".to_string()));
    function.append_inst(function.entry, jump_to(header));
    function.append_inst(header, load_imm(bound, 64));
    function.append_inst(
        header,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Bge),
            vec![
                MachineOperand::reg(MachineReg::virt(induction)),
                MachineOperand::reg(MachineReg::virt(bound)),
                MachineOperand::block(exit),
            ],
        ),
    );
    function.append_inst(header, jump_to(body));
    function.append_inst(
        body,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Bne),
            vec![
                MachineOperand::reg(MachineReg::virt(predicate)),
                MachineOperand::reg(MachineReg::phys(ZERO)),
                MachineOperand::block(left_latch),
            ],
        ),
    );
    function.append_inst(body, jump_to(right_latch));
    function.append_inst(left_latch, jump_to(header));
    function.append_inst(right_latch, jump_to(header));

    assert_eq!(rotate_machine_loop_branches(&mut function).loops_rotated, 0);
    assert_eq!(
        function.blocks.get(left_latch).unwrap().insts,
        vec![jump_to(header)]
    );
    assert_eq!(
        function.blocks.get(right_latch).unwrap().insts,
        vec![jump_to(header)]
    );
}

#[test]
fn machine_loop_rotation_ranks_and_caps_invariant_candidates() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let mut loops = Vec::new();
    for (index, bound_value) in [10_i64, 20, 30, 40, 1000].into_iter().enumerate() {
        let header = function.append_block(Some(format!("loop{index}.header")));
        let body = function.append_block(Some(format!("loop{index}.body")));
        let induction = function.add_vreg(RegClass::Int, None, Some(format!("loop{index}.i")));
        let bound = function.add_vreg(RegClass::Int, None, Some(format!("loop{index}.bound")));
        loops.push((header, body, induction, bound, bound_value));
    }
    let exit = function.append_block(Some("exit".to_string()));
    function.append_inst(function.entry, jump_to(loops[0].0));
    for (index, &(header, body, induction, bound, bound_value)) in loops.iter().enumerate() {
        let successor = loops.get(index + 1).map_or(exit, |next| next.0);
        function.append_inst(header, load_imm(bound, bound_value));
        function.append_inst(
            header,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Bge),
                vec![
                    MachineOperand::reg(MachineReg::virt(induction)),
                    MachineOperand::reg(MachineReg::virt(bound)),
                    MachineOperand::block(successor),
                ],
            ),
        );
        function.append_inst(header, jump_to(body));
        function.append_inst(body, jump_to(header));
    }

    let stats = rotate_machine_loop_branches(&mut function);
    assert_eq!(stats.loops_rotated, 4);
    assert_eq!(stats.invariant_headers_rotated, 4);
    assert_eq!(
        function.blocks.get(loops[0].1).unwrap().insts,
        vec![jump_to(loops[0].0)]
    );
    for (index, &(_, body, ..)) in loops.iter().enumerate().skip(1) {
        let successor = loops.get(index + 1).map_or(exit, |next| next.0);
        assert_eq!(
            function.blocks.get(body).unwrap().insts.last(),
            Some(&jump_to(successor))
        );
    }
}

#[test]
fn machine_loop_rotation_caps_constant_free_multi_block_candidates() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let first_header = function.append_block(Some("first.header".to_string()));
    let first_body = function.append_block(Some("first.body".to_string()));
    let first_latch = function.append_block(Some("first.latch".to_string()));
    let second_header = function.append_block(Some("second.header".to_string()));
    let second_body = function.append_block(Some("second.body".to_string()));
    let second_latch = function.append_block(Some("second.latch".to_string()));
    let exit = function.append_block(Some("exit".to_string()));
    let first_i = function.add_vreg(RegClass::Int, None, Some("first.i".to_string()));
    let first_bound = function.add_vreg(RegClass::Int, None, Some("first.bound".to_string()));
    let second_i = function.add_vreg(RegClass::Int, None, Some("second.i".to_string()));
    let second_bound = function.add_vreg(RegClass::Int, None, Some("second.bound".to_string()));
    function.append_inst(function.entry, jump_to(first_header));
    function.append_inst(
        first_header,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Bge),
            vec![
                MachineOperand::reg(MachineReg::virt(first_i)),
                MachineOperand::reg(MachineReg::virt(first_bound)),
                MachineOperand::block(second_header),
            ],
        ),
    );
    function.append_inst(first_header, jump_to(first_body));
    function.append_inst(first_body, jump_to(first_latch));
    function.append_inst(first_latch, jump_to(first_header));
    function.append_inst(
        second_header,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Bge),
            vec![
                MachineOperand::reg(MachineReg::virt(second_i)),
                MachineOperand::reg(MachineReg::virt(second_bound)),
                MachineOperand::block(exit),
            ],
        ),
    );
    function.append_inst(second_header, jump_to(second_body));
    function.append_inst(second_body, jump_to(second_latch));
    function.append_inst(second_latch, jump_to(second_header));

    let stats = rotate_machine_loop_branches(&mut function);
    assert_eq!(stats.loops_rotated, 1);
    assert_eq!(stats.invariant_headers_rotated, 0);
    assert_eq!(stats.multi_block_loops_rotated, 1);
    assert_eq!(
        function.blocks.get(first_latch).unwrap().insts.last(),
        Some(&jump_to(second_header))
    );
    assert_eq!(
        function.blocks.get(second_latch).unwrap().insts,
        vec![jump_to(second_header)]
    );
}

struct MachineCursorLoopFixture {
    function: MachineFunction,
    preheader: MachineBlockId,
    loop_block: MachineBlockId,
    exit: MachineBlockId,
    bound: MachineVRegId,
    iv: MachineVRegId,
    cursor0: MachineVRegId,
    cursor1: MachineVRegId,
    cursor0_next: MachineVRegId,
    cursor1_next: MachineVRegId,
}

fn machine_cursor_loop_fixture() -> MachineCursorLoopFixture {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let preheader = function.entry;
    let loop_block = function.append_block(Some("loop".to_string()));
    let exit = function.append_block(Some("exit".to_string()));
    let pointer = MirType::Pointer {
        pointee: ScalarType::I32,
    };
    let bound = function.add_vreg(RegClass::Int, Some(MirType::I32), Some("bound".to_string()));
    let zero = function.add_vreg(RegClass::Int, Some(MirType::I32), Some("zero".to_string()));
    let iv = function.add_vreg(RegClass::Int, Some(MirType::I32), Some("iv".to_string()));
    let iv_next = function.add_vreg(
        RegClass::Int,
        Some(MirType::I32),
        Some("iv.next".to_string()),
    );
    let start0 = function.add_vreg(RegClass::Int, Some(pointer), Some("start0".to_string()));
    let start1 = function.add_vreg(RegClass::Int, Some(pointer), Some("start1".to_string()));
    let cursor0 = function.add_vreg(RegClass::Int, Some(pointer), Some("cursor0".to_string()));
    let cursor1 = function.add_vreg(RegClass::Int, Some(pointer), Some("cursor1".to_string()));
    let cursor0_next = function.add_vreg(
        RegClass::Int,
        Some(pointer),
        Some("cursor0.next".to_string()),
    );
    let cursor1_next = function.add_vreg(
        RegClass::Int,
        Some(pointer),
        Some("cursor1.next".to_string()),
    );
    let value0 = function.add_vreg(
        RegClass::Int,
        Some(MirType::I32),
        Some("value0".to_string()),
    );
    let value1 = function.add_vreg(
        RegClass::Int,
        Some(MirType::I32),
        Some("value1".to_string()),
    );

    function.append_inst(
        preheader,
        MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
            vec![
                MachineOperand::reg(MachineReg::virt(zero)),
                MachineOperand::imm(0),
            ],
        ),
    );
    function.append_inst(preheader, machine_copy(iv, zero));
    function.append_inst(preheader, machine_copy(cursor0, start0));
    function.append_inst(preheader, machine_copy(cursor1, start1));
    function.append_inst(
        preheader,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Bge),
            vec![
                MachineOperand::reg(MachineReg::virt(iv)),
                MachineOperand::reg(MachineReg::virt(bound)),
                MachineOperand::block(exit),
            ],
        ),
    );
    function.append_inst(preheader, jump_to(loop_block));

    function.append_inst(loop_block, load_word(value0, cursor0));
    function.append_inst(loop_block, load_word(value1, cursor1));
    function.append_inst(
        loop_block,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Addiw),
            vec![
                MachineOperand::reg(MachineReg::virt(iv_next)),
                MachineOperand::reg(MachineReg::virt(iv)),
                MachineOperand::imm(1),
            ],
        ),
    );
    function.append_inst(
        loop_block,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Addi),
            vec![
                MachineOperand::reg(MachineReg::virt(cursor0_next)),
                MachineOperand::reg(MachineReg::virt(cursor0)),
                MachineOperand::imm(4),
            ],
        ),
    );
    function.append_inst(
        loop_block,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Addi),
            vec![
                MachineOperand::reg(MachineReg::virt(cursor1_next)),
                MachineOperand::reg(MachineReg::virt(cursor1)),
                MachineOperand::imm(4),
            ],
        ),
    );
    function.append_inst(loop_block, machine_copy(iv, iv_next));
    function.append_inst(loop_block, machine_copy(cursor0, cursor0_next));
    function.append_inst(loop_block, machine_copy(cursor1, cursor1_next));
    function.append_inst(
        loop_block,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Blt),
            vec![
                MachineOperand::reg(MachineReg::virt(iv)),
                MachineOperand::reg(MachineReg::virt(bound)),
                MachineOperand::block(loop_block),
            ],
        ),
    );
    function.append_inst(loop_block, jump_to(exit));
    function.append_inst(
        exit,
        MachineInst::new(MachineOpcode::Pseudo(PseudoOpcode::Return), Vec::new()),
    );

    MachineCursorLoopFixture {
        function,
        preheader,
        loop_block,
        exit,
        bound,
        iv,
        cursor0,
        cursor1,
        cursor0_next,
        cursor1_next,
    }
}

fn wrap_machine_cursor_in_outer_counted_loop(
    fixture: &mut MachineCursorLoopFixture,
    outer_start: i64,
    share_bound: bool,
) {
    let outer_entry = fixture
        .function
        .append_block(Some("outer.entry".to_string()));
    let outer_header = fixture
        .function
        .append_block(Some("outer.header".to_string()));
    let outer_latch = fixture
        .function
        .append_block(Some("outer.latch".to_string()));
    let outer_exit = fixture
        .function
        .append_block(Some("outer.exit".to_string()));
    let outer_zero = fixture.function.add_vreg(
        RegClass::Int,
        Some(MirType::I32),
        Some("outer.zero".to_string()),
    );
    let outer_iv = fixture.function.add_vreg(
        RegClass::Int,
        Some(MirType::I32),
        Some("outer.iv".to_string()),
    );
    let outer_next = fixture.function.add_vreg(
        RegClass::Int,
        Some(MirType::I32),
        Some("outer.next".to_string()),
    );
    let outer_bound = if share_bound {
        fixture.bound
    } else {
        let bound = fixture.function.add_vreg(
            RegClass::Int,
            Some(MirType::I32),
            Some("outer.bound".to_string()),
        );
        fixture
            .function
            .append_inst(outer_entry, load_imm(bound, 8));
        bound
    };

    fixture.function.entry = outer_entry;
    fixture
        .function
        .append_inst(outer_entry, load_imm(outer_zero, outer_start));
    fixture
        .function
        .append_inst(outer_entry, machine_copy(outer_iv, outer_zero));
    fixture
        .function
        .append_inst(outer_entry, jump_to(outer_header));
    fixture.function.append_inst(
        outer_header,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Bge),
            vec![
                MachineOperand::reg(MachineReg::virt(outer_iv)),
                MachineOperand::reg(MachineReg::virt(outer_bound)),
                MachineOperand::block(outer_exit),
            ],
        ),
    );
    fixture
        .function
        .append_inst(outer_header, jump_to(fixture.preheader));
    fixture.function.blocks.get_mut(fixture.exit).unwrap().insts = vec![jump_to(outer_latch)];
    fixture.function.append_inst(
        outer_latch,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Addiw),
            vec![
                MachineOperand::reg(MachineReg::virt(outer_next)),
                MachineOperand::reg(MachineReg::virt(outer_iv)),
                MachineOperand::imm(1),
            ],
        ),
    );
    fixture
        .function
        .append_inst(outer_latch, machine_copy(outer_iv, outer_next));
    fixture
        .function
        .append_inst(outer_latch, jump_to(outer_header));
    fixture.function.append_inst(
        outer_exit,
        MachineInst::new(MachineOpcode::Pseudo(PseudoOpcode::Return), Vec::new()),
    );
}

#[test]
fn machine_loop_cursor_removes_entry_guard_in_same_positive_outer_domain() {
    let mut fixture = machine_cursor_loop_fixture();
    wrap_machine_cursor_in_outer_counted_loop(&mut fixture, 0, true);

    let stats = eliminate_machine_loop_control_iv(&mut fixture.function);

    assert_eq!(stats.control_ivs_eliminated, 1);
    assert_eq!(stats.entry_guards_eliminated, 1);
    let preheader = &fixture
        .function
        .blocks
        .get(fixture.preheader)
        .unwrap()
        .insts;
    assert!(
        preheader
            .iter()
            .all(|inst| inst.opcode != MachineOpcode::Rv(RvOpcode::Bge)),
        "the entered zero-based outer loop proves the shared bound positive"
    );
}

#[test]
fn machine_loop_cursor_keeps_entry_guard_without_same_positive_outer_domain() {
    for (outer_start, share_bound) in [(-1, true), (0, false)] {
        let mut fixture = machine_cursor_loop_fixture();
        wrap_machine_cursor_in_outer_counted_loop(&mut fixture, outer_start, share_bound);

        let stats = eliminate_machine_loop_control_iv(&mut fixture.function);

        assert_eq!(stats.control_ivs_eliminated, 1);
        assert_eq!(stats.entry_guards_eliminated, 0);
        assert!(
            fixture
                .function
                .blocks
                .get(fixture.preheader)
                .unwrap()
                .insts
                .iter()
                .any(|inst| inst.opcode == MachineOpcode::Rv(RvOpcode::Bge)),
            "outer_start={outer_start}, share_bound={share_bound}"
        );
    }
}

#[test]
fn machine_loop_cursor_keeps_entry_guard_for_outer_variant_bound() {
    let mut fixture = machine_cursor_loop_fixture();
    wrap_machine_cursor_in_outer_counted_loop(&mut fixture, 0, true);
    let exit = fixture.function.blocks.get_mut(fixture.exit).unwrap();
    exit.insts.insert(0, load_imm(fixture.bound, 1));

    let stats = eliminate_machine_loop_control_iv(&mut fixture.function);

    assert_eq!(stats.control_ivs_eliminated, 1);
    assert_eq!(stats.entry_guards_eliminated, 0);
    assert!(
        fixture
            .function
            .blocks
            .get(fixture.preheader)
            .unwrap()
            .insts
            .iter()
            .any(|inst| inst.opcode == MachineOpcode::Rv(RvOpcode::Bge))
    );
}

fn make_second_machine_cursor_dynamic(fixture: &mut MachineCursorLoopFixture) -> MachineVRegId {
    let stride = fixture.function.add_vreg(
        RegClass::Int,
        Some(MirType::I32),
        Some("dynamic.stride".to_string()),
    );
    let preheader = fixture.function.blocks.get_mut(fixture.preheader).unwrap();
    let guard_index = preheader
        .insts
        .iter()
        .position(MachineInst::is_branch)
        .unwrap();
    preheader.insts.insert(
        guard_index,
        MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
            vec![
                MachineOperand::reg(MachineReg::virt(stride)),
                MachineOperand::imm(4),
            ],
        ),
    );

    let loop_data = fixture.function.blocks.get_mut(fixture.loop_block).unwrap();
    let update = loop_data
        .insts
        .iter_mut()
        .find(|inst| {
            inst.operands.first()
                == Some(&MachineOperand::reg(MachineReg::virt(fixture.cursor1_next)))
        })
        .unwrap();
    *update = MachineInst::new(
        MachineOpcode::Rv(RvOpcode::Add),
        vec![
            MachineOperand::reg(MachineReg::virt(fixture.cursor1_next)),
            MachineOperand::reg(MachineReg::virt(fixture.cursor1)),
            MachineOperand::reg(MachineReg::virt(stride)),
        ],
    );
    stride
}

fn set_first_machine_cursor_step(fixture: &mut MachineCursorLoopFixture, step: i64) {
    let loop_data = fixture.function.blocks.get_mut(fixture.loop_block).unwrap();
    let update = loop_data
        .insts
        .iter_mut()
        .find(|inst| {
            inst.operands.first()
                == Some(&MachineOperand::reg(MachineReg::virt(fixture.cursor0_next)))
        })
        .unwrap();
    *update.operands.last_mut().unwrap() = MachineOperand::imm(step);
}

#[test]
fn machine_loop_cursor_replaces_dead_control_iv_with_end_pointer() {
    let mut fixture = machine_cursor_loop_fixture();
    let stats = eliminate_machine_loop_control_iv(&mut fixture.function);

    assert_eq!(stats.control_ivs_eliminated, 1);
    let preheader = &fixture
        .function
        .blocks
        .get(fixture.preheader)
        .unwrap()
        .insts;
    let guard = &preheader[preheader.len() - 2];
    assert_eq!(guard.opcode, MachineOpcode::Rv(RvOpcode::Bge));
    assert_eq!(
        guard.operands.first(),
        Some(&MachineOperand::reg(MachineReg::phys(ZERO)))
    );
    assert!(
        preheader
            .iter()
            .any(|inst| inst.opcode == MachineOpcode::Rv(RvOpcode::Slli))
    );
    assert!(
        preheader
            .iter()
            .any(|inst| inst.opcode == MachineOpcode::Rv(RvOpcode::Add))
    );
    let byte_offset = fixture
        .function
        .vregs
        .iter()
        .find_map(|(vreg, declaration)| {
            (declaration.name.as_deref() == Some("loop.end.byte_offset")).then_some(vreg)
        })
        .expect("scaled cursor loop must materialize a byte offset");
    assert!(
        matches!(
            fixture
                .function
                .vregs
                .get(byte_offset)
                .and_then(|decl| decl.ty),
            Some(MirType::Pointer { .. })
        ),
        "the RV64 byte offset must retain an eight-byte spill width"
    );

    let loop_insts = &fixture
        .function
        .blocks
        .get(fixture.loop_block)
        .unwrap()
        .insts;
    assert!(
        loop_insts
            .iter()
            .all(|inst| inst.opcode != MachineOpcode::Rv(RvOpcode::Addiw))
    );
    let backedge = &loop_insts[loop_insts.len() - 2];
    assert_eq!(backedge.opcode, MachineOpcode::Rv(RvOpcode::Bne));
    assert_eq!(
        backedge.operands.first(),
        Some(&MachineOperand::reg(MachineReg::virt(fixture.cursor0)))
    );
    assert_eq!(
        backedge.operands.last(),
        Some(&MachineOperand::block(fixture.loop_block))
    );
    assert!(
        fixture
            .function
            .blocks
            .iter()
            .flat_map(|(_, block)| &block.insts)
            .all(|inst| {
                inst.operands.first() != Some(&MachineOperand::reg(MachineReg::virt(fixture.iv)))
            })
    );

    let rewrite = rewrite_machine_spills(&mut fixture.function, &[byte_offset]);
    let spill_slot = rewrite
        .frame_slots
        .get(&byte_offset.raw())
        .and_then(|slot| fixture.function.frame_objects.get(*slot))
        .expect("forced byte-offset spill must allocate a frame slot");
    assert_eq!(spill_slot.bytes, 8);
}

#[test]
fn machine_loop_cursor_uses_single_constant_cursor_beside_dynamic_cowalker() {
    let mut fixture = machine_cursor_loop_fixture();
    let dynamic_stride = make_second_machine_cursor_dynamic(&mut fixture);

    let stats = eliminate_machine_loop_control_iv(&mut fixture.function);

    assert_eq!(stats.control_ivs_eliminated, 1);
    let loop_insts = &fixture
        .function
        .blocks
        .get(fixture.loop_block)
        .unwrap()
        .insts;
    assert!(
        loop_insts
            .iter()
            .all(|inst| inst.opcode != MachineOpcode::Rv(RvOpcode::Addiw))
    );
    let backedge = &loop_insts[loop_insts.len() - 2];
    assert_eq!(backedge.opcode, MachineOpcode::Rv(RvOpcode::Bne));
    assert_eq!(
        backedge.operands.first(),
        Some(&MachineOperand::reg(MachineReg::virt(fixture.cursor0)))
    );
    assert!(loop_insts.iter().any(|inst| {
        inst.opcode == MachineOpcode::Rv(RvOpcode::Add)
            && inst.operands.last() == Some(&MachineOperand::reg(MachineReg::virt(dynamic_stride)))
    }));
}

#[test]
fn machine_loop_cursor_prefers_existing_pair_over_lower_id_singleton() {
    let mut fixture = machine_cursor_loop_fixture();
    set_first_machine_cursor_step(&mut fixture, 8);
    assert!(
        fixture.cursor0.raw() < fixture.cursor1.raw(),
        "the fixture must place the singleton before the established pair"
    );
    let pointer = MirType::Pointer {
        pointee: ScalarType::I32,
    };
    let start2 =
        fixture
            .function
            .add_vreg(RegClass::Int, Some(pointer), Some("start2".to_string()));
    let cursor2 =
        fixture
            .function
            .add_vreg(RegClass::Int, Some(pointer), Some("cursor2".to_string()));
    let cursor2_next = fixture.function.add_vreg(
        RegClass::Int,
        Some(pointer),
        Some("cursor2.next".to_string()),
    );
    let value2 = fixture.function.add_vreg(
        RegClass::Int,
        Some(MirType::I32),
        Some("value2".to_string()),
    );

    let preheader = fixture.function.blocks.get_mut(fixture.preheader).unwrap();
    let guard_index = preheader
        .insts
        .iter()
        .position(MachineInst::is_branch)
        .unwrap();
    preheader
        .insts
        .insert(guard_index, machine_copy(cursor2, start2));

    let loop_data = fixture.function.blocks.get_mut(fixture.loop_block).unwrap();
    loop_data.insts.insert(0, load_word(value2, cursor2));
    let iv_latch_index = loop_data
        .insts
        .iter()
        .position(|inst| {
            inst.opcode == MachineOpcode::Pseudo(PseudoOpcode::Copy)
                && inst.operands.first() == Some(&MachineOperand::reg(MachineReg::virt(fixture.iv)))
        })
        .unwrap();
    loop_data.insts.insert(
        iv_latch_index,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Addi),
            vec![
                MachineOperand::reg(MachineReg::virt(cursor2_next)),
                MachineOperand::reg(MachineReg::virt(cursor2)),
                MachineOperand::imm(4),
            ],
        ),
    );
    let backedge_index = loop_data
        .insts
        .iter()
        .position(|inst| inst.opcode == MachineOpcode::Rv(RvOpcode::Blt))
        .unwrap();
    loop_data
        .insts
        .insert(backedge_index, machine_copy(cursor2, cursor2_next));

    let stats = eliminate_machine_loop_control_iv(&mut fixture.function);

    assert_eq!(stats.control_ivs_eliminated, 1);
    let loop_insts = &fixture
        .function
        .blocks
        .get(fixture.loop_block)
        .unwrap()
        .insts;
    let backedge = &loop_insts[loop_insts.len() - 2];
    assert_eq!(backedge.opcode, MachineOpcode::Rv(RvOpcode::Bne));
    assert_eq!(
        backedge.operands.first(),
        Some(&MachineOperand::reg(MachineReg::virt(fixture.cursor1))),
        "the established same-step pair must outrank the lower-id singleton"
    );
}

#[test]
fn machine_loop_cursor_rejects_non_positive_and_non_power_of_two_steps() {
    for step in [-4, 0, 3] {
        let mut fixture = machine_cursor_loop_fixture();
        make_second_machine_cursor_dynamic(&mut fixture);
        set_first_machine_cursor_step(&mut fixture, step);
        let before =
            starlight_compiler::codegen::riscv::machine::dump_machine_function(&fixture.function);

        let stats = eliminate_machine_loop_control_iv(&mut fixture.function);

        assert_eq!(stats.control_ivs_eliminated, 0, "step {step}");
        assert_eq!(stats.rejected_cursor, 1, "step {step}");
        assert_eq!(
            starlight_compiler::codegen::riscv::machine::dump_machine_function(&fixture.function),
            before,
            "step {step}"
        );
    }
}

#[test]
fn machine_loop_cursor_rejects_non_pointer_next_value() {
    let mut fixture = machine_cursor_loop_fixture();
    make_second_machine_cursor_dynamic(&mut fixture);
    fixture
        .function
        .vregs
        .get_mut(fixture.cursor0_next)
        .unwrap()
        .ty = Some(MirType::I32);
    let before =
        starlight_compiler::codegen::riscv::machine::dump_machine_function(&fixture.function);

    let stats = eliminate_machine_loop_control_iv(&mut fixture.function);

    assert_eq!(stats.control_ivs_eliminated, 0);
    assert_eq!(stats.rejected_cursor, 1);
    assert_eq!(
        starlight_compiler::codegen::riscv::machine::dump_machine_function(&fixture.function),
        before
    );
}

#[test]
fn machine_loop_cursor_preserves_selected_cursor_live_out() {
    let mut fixture = machine_cursor_loop_fixture();
    make_second_machine_cursor_dynamic(&mut fixture);
    let live_out = fixture.function.add_vreg(
        RegClass::Int,
        Some(MirType::I32),
        Some("cursor.live_out".to_string()),
    );
    fixture
        .function
        .blocks
        .get_mut(fixture.exit)
        .unwrap()
        .insts
        .insert(0, load_word(live_out, fixture.cursor0));

    let stats = eliminate_machine_loop_control_iv(&mut fixture.function);

    assert_eq!(stats.control_ivs_eliminated, 1);
    assert_eq!(
        fixture.function.blocks.get(fixture.exit).unwrap().insts[0],
        load_word(live_out, fixture.cursor0)
    );
}

#[test]
fn machine_loop_cursor_rejects_control_iv_with_exit_use() {
    let mut fixture = machine_cursor_loop_fixture();
    let sink = fixture.function.add_vreg(
        RegClass::Int,
        Some(MirType::I32),
        Some("iv.exit".to_string()),
    );
    fixture
        .function
        .blocks
        .get_mut(fixture.exit)
        .unwrap()
        .insts
        .insert(
            0,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Addw),
                vec![
                    MachineOperand::reg(MachineReg::virt(sink)),
                    MachineOperand::reg(MachineReg::virt(fixture.iv)),
                    MachineOperand::reg(MachineReg::phys(ZERO)),
                ],
            ),
        );
    let before =
        starlight_compiler::codegen::riscv::machine::dump_machine_function(&fixture.function);

    let stats = eliminate_machine_loop_control_iv(&mut fixture.function);

    assert_eq!(stats.control_ivs_eliminated, 0);
    assert_eq!(stats.rejected_control, 1);
    assert_eq!(
        starlight_compiler::codegen::riscv::machine::dump_machine_function(&fixture.function),
        before
    );
}

#[test]
fn machine_loop_cursor_rejects_control_iv_with_body_use() {
    let mut fixture = machine_cursor_loop_fixture();
    let sink = fixture.function.add_vreg(
        RegClass::Int,
        Some(MirType::I32),
        Some("iv.visible".to_string()),
    );
    let loop_data = fixture.function.blocks.get_mut(fixture.loop_block).unwrap();
    let update_index = loop_data
        .insts
        .iter()
        .position(|inst| inst.opcode == MachineOpcode::Rv(RvOpcode::Addiw))
        .unwrap();
    loop_data.insts.insert(
        update_index,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Addw),
            vec![
                MachineOperand::reg(MachineReg::virt(sink)),
                MachineOperand::reg(MachineReg::virt(fixture.iv)),
                MachineOperand::reg(MachineReg::phys(ZERO)),
            ],
        ),
    );
    let before =
        starlight_compiler::codegen::riscv::machine::dump_machine_function(&fixture.function);

    let stats = eliminate_machine_loop_control_iv(&mut fixture.function);
    assert_eq!(stats.control_ivs_eliminated, 0);
    assert_eq!(stats.rejected_control, 1);
    assert_eq!(
        starlight_compiler::codegen::riscv::machine::dump_machine_function(&fixture.function),
        before
    );
}

#[test]
fn machine_loop_cursor_rejects_call_and_bypass_cfg() {
    let mut call_fixture = machine_cursor_loop_fixture();
    let call_loop = call_fixture
        .function
        .blocks
        .get_mut(call_fixture.loop_block)
        .unwrap();
    call_loop.insts.insert(
        0,
        MachineInst::new(MachineOpcode::Pseudo(PseudoOpcode::Call), Vec::new()),
    );
    let call_stats = eliminate_machine_loop_control_iv(&mut call_fixture.function);
    assert_eq!(call_stats.control_ivs_eliminated, 0);
    assert_eq!(call_stats.rejected_call, 1);

    let mut cfg_fixture = machine_cursor_loop_fixture();
    let bypass = cfg_fixture
        .function
        .append_block(Some("bypass".to_string()));
    cfg_fixture
        .function
        .append_inst(bypass, jump_to(cfg_fixture.loop_block));
    let cfg_stats = eliminate_machine_loop_control_iv(&mut cfg_fixture.function);
    assert_eq!(cfg_stats.control_ivs_eliminated, 0);
    assert_eq!(cfg_stats.rejected_cfg, 1);
}

#[test]
fn machine_loop_cursor_rejects_high_integer_pressure() {
    let mut fixture = machine_cursor_loop_fixture();
    let mut copies = Vec::new();
    for index in 0..24 {
        let live = fixture.function.add_vreg(
            RegClass::Int,
            Some(MirType::I32),
            Some(format!("pressure.live.{index}")),
        );
        let sink = fixture.function.add_vreg(
            RegClass::Int,
            Some(MirType::I32),
            Some(format!("pressure.sink.{index}")),
        );
        let preheader = fixture.function.blocks.get_mut(fixture.preheader).unwrap();
        let guard_index = preheader.insts.len() - 2;
        preheader.insts.insert(
            guard_index,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                vec![
                    MachineOperand::reg(MachineReg::virt(live)),
                    MachineOperand::imm(index),
                ],
            ),
        );
        copies.push(MachineOperand::reg(MachineReg::virt(sink)));
        copies.push(MachineOperand::reg(MachineReg::virt(live)));
    }
    fixture
        .function
        .blocks
        .get_mut(fixture.exit)
        .unwrap()
        .insts
        .insert(
            0,
            MachineInst::new(MachineOpcode::Pseudo(PseudoOpcode::ParallelCopy), copies),
        );
    let before =
        starlight_compiler::codegen::riscv::machine::dump_machine_function(&fixture.function);

    let stats = eliminate_machine_loop_control_iv(&mut fixture.function);
    assert_eq!(stats.control_ivs_eliminated, 0);
    assert_eq!(stats.rejected_pressure, 1);
    assert_eq!(
        starlight_compiler::codegen::riscv::machine::dump_machine_function(&fixture.function),
        before
    );
}

#[test]
fn machine_loop_cursor_rejects_loop_without_zero_trip_guard() {
    let mut fixture = machine_cursor_loop_fixture();
    let preheader = fixture.function.blocks.get_mut(fixture.preheader).unwrap();
    preheader.insts.remove(preheader.insts.len() - 2);

    let stats = eliminate_machine_loop_control_iv(&mut fixture.function);
    assert_eq!(stats.control_ivs_eliminated, 0);
    assert_eq!(stats.rejected_control, 1);
}

struct MachineSplitCopyLatchFixture {
    function: MachineFunction,
    preheader: MachineBlockId,
    body: MachineBlockId,
    latch: MachineBlockId,
    carrier: MachineVRegId,
}

fn machine_split_copy_latch_fixture() -> MachineSplitCopyLatchFixture {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let preheader = function.entry;
    let body = function.append_block(Some("loop.body".to_string()));
    let latch = function.append_block(Some("loop.latch".to_string()));
    let exit = function.append_block(Some("loop.exit".to_string()));
    let seed = function.add_vreg(RegClass::Int, None, Some("seed".to_string()));
    let carrier = function.add_vreg(RegClass::Int, None, Some("carrier".to_string()));
    let next = function.add_vreg(RegClass::Int, None, Some("next".to_string()));
    let limit = function.add_vreg(RegClass::Int, None, Some("limit".to_string()));

    function.append_inst(
        preheader,
        MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
            vec![
                MachineOperand::reg(MachineReg::virt(seed)),
                MachineOperand::imm(0),
            ],
        ),
    );
    function.append_inst(
        preheader,
        MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
            vec![
                MachineOperand::reg(MachineReg::virt(limit)),
                MachineOperand::imm(4),
            ],
        ),
    );
    function.append_inst(
        preheader,
        MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::Copy),
            vec![
                MachineOperand::reg(MachineReg::virt(carrier)),
                MachineOperand::reg(MachineReg::virt(seed)),
            ],
        ),
    );
    function.append_inst(
        preheader,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Bge),
            vec![
                MachineOperand::reg(MachineReg::virt(carrier)),
                MachineOperand::reg(MachineReg::virt(limit)),
                MachineOperand::block(exit),
            ],
        ),
    );
    function.append_inst(preheader, jump_to(body));

    function.append_inst(
        body,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Addiw),
            vec![
                MachineOperand::reg(MachineReg::virt(next)),
                MachineOperand::reg(MachineReg::virt(carrier)),
                MachineOperand::imm(1),
            ],
        ),
    );
    function.append_inst(
        body,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Bge),
            vec![
                MachineOperand::reg(MachineReg::virt(next)),
                MachineOperand::reg(MachineReg::virt(limit)),
                MachineOperand::block(exit),
            ],
        ),
    );
    function.append_inst(body, jump_to(latch));

    function.append_inst(
        latch,
        MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::Copy),
            vec![
                MachineOperand::reg(MachineReg::virt(carrier)),
                MachineOperand::reg(MachineReg::virt(next)),
            ],
        ),
    );
    function.append_inst(latch, jump_to(body));
    function.append_inst(
        exit,
        MachineInst::new(MachineOpcode::Pseudo(PseudoOpcode::Return), Vec::new()),
    );

    MachineSplitCopyLatchFixture {
        function,
        preheader,
        body,
        latch,
        carrier,
    }
}

#[test]
fn machine_invariant_divisor_rewrites_shared_divrem_after_zero_trip_guard() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let preheader = function.entry;
    let loop_block = function.append_block(Some("loop".to_string()));
    let exit = function.append_block(Some("exit".to_string()));
    let i32_vreg = |function: &mut MachineFunction, name: &str| {
        function.add_vreg(RegClass::Int, Some(MirType::I32), Some(name.to_string()))
    };
    let divisor = i32_vreg(&mut function, "divisor");
    let first = i32_vreg(&mut function, "first");
    let quotient = i32_vreg(&mut function, "quotient");
    let remainder = i32_vreg(&mut function, "remainder");
    let induction = i32_vreg(&mut function, "induction");
    let limit = i32_vreg(&mut function, "limit");
    for (destination, value) in [
        (divisor, -7),
        (first, i32::MIN as i64),
        (divisor, 3),
        (induction, 0),
        (limit, 8),
    ] {
        function.append_inst(
            preheader,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                vec![
                    MachineOperand::reg(MachineReg::virt(destination)),
                    MachineOperand::imm(value),
                ],
            ),
        );
    }
    function.append_inst(
        preheader,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Bge),
            vec![
                MachineOperand::reg(MachineReg::virt(induction)),
                MachineOperand::reg(MachineReg::virt(limit)),
                MachineOperand::block(exit),
            ],
        ),
    );
    function.append_inst(preheader, jump_to(loop_block));
    function.append_inst(
        loop_block,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Remw),
            vec![
                MachineOperand::reg(MachineReg::virt(remainder)),
                MachineOperand::reg(MachineReg::virt(first)),
                MachineOperand::reg(MachineReg::virt(divisor)),
            ],
        ),
    );
    function.append_inst(
        loop_block,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Divw),
            vec![
                MachineOperand::reg(MachineReg::virt(quotient)),
                MachineOperand::reg(MachineReg::virt(first)),
                MachineOperand::reg(MachineReg::virt(divisor)),
            ],
        ),
    );
    function.append_inst(
        loop_block,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Blt),
            vec![
                MachineOperand::reg(MachineReg::virt(induction)),
                MachineOperand::reg(MachineReg::virt(limit)),
                MachineOperand::block(loop_block),
            ],
        ),
    );
    function.append_inst(loop_block, jump_to(exit));

    let stats = strength_reduce_machine_loop_divisors(&mut function);

    assert_eq!(stats.divisors_reduced, 1);
    assert_eq!(stats.divrem_rewritten, 2);
    let loop_insts = &function.blocks.get(loop_block).unwrap().insts;
    assert!(loop_insts.iter().all(|inst| {
        !matches!(
            inst.opcode,
            MachineOpcode::Rv(RvOpcode::Divw | RvOpcode::Remw)
        )
    }));
    assert_eq!(
        loop_insts
            .iter()
            .filter(|inst| inst.opcode == MachineOpcode::Rv(RvOpcode::Mulhu))
            .count(),
        1,
        "the dominating remainder must publish its quotient instead of recomputing it"
    );
    let preheader_insts = &function.blocks.get(preheader).unwrap().insts;
    let guard = preheader_insts
        .iter()
        .position(|inst| inst.opcode == MachineOpcode::Rv(RvOpcode::Bge))
        .unwrap();
    let setup_division = preheader_insts
        .iter()
        .position(|inst| inst.opcode == MachineOpcode::Rv(RvOpcode::Divu))
        .unwrap();
    let jump = preheader_insts
        .iter()
        .rposition(|inst| inst.opcode == MachineOpcode::Rv(RvOpcode::Jal))
        .unwrap();
    assert!(guard < setup_division && setup_division < jump);
}

#[test]
fn machine_invariant_divisor_rejects_shallow_single_operation() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let preheader = function.entry;
    let loop_block = function.append_block(Some("loop".to_string()));
    let exit = function.append_block(Some("exit".to_string()));
    let divisor = function.add_vreg(
        RegClass::Int,
        Some(MirType::I32),
        Some("divisor".to_string()),
    );
    let numerator = function.add_vreg(
        RegClass::Int,
        Some(MirType::I32),
        Some("numerator".to_string()),
    );
    let quotient = function.add_vreg(
        RegClass::Int,
        Some(MirType::I32),
        Some("quotient".to_string()),
    );
    function.append_inst(
        preheader,
        MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
            vec![
                MachineOperand::reg(MachineReg::virt(divisor)),
                MachineOperand::imm(3),
            ],
        ),
    );
    function.append_inst(preheader, jump_to(loop_block));
    let division = MachineInst::new(
        MachineOpcode::Rv(RvOpcode::Divw),
        vec![
            MachineOperand::reg(MachineReg::virt(quotient)),
            MachineOperand::reg(MachineReg::virt(numerator)),
            MachineOperand::reg(MachineReg::virt(divisor)),
        ],
    );
    function.append_inst(loop_block, division.clone());
    function.append_inst(
        loop_block,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Bne),
            vec![
                MachineOperand::reg(MachineReg::virt(numerator)),
                MachineOperand::reg(MachineReg::phys(ZERO)),
                MachineOperand::block(loop_block),
            ],
        ),
    );
    function.append_inst(loop_block, jump_to(exit));

    let stats = strength_reduce_machine_loop_divisors(&mut function);

    assert_eq!(stats.divrem_rewritten, 0);
    assert_eq!(stats.rejected_unprofitable, 1);
    assert!(
        function
            .blocks
            .get(loop_block)
            .unwrap()
            .insts
            .contains(&division)
    );
}

#[test]
fn machine_invariant_divisor_does_not_share_across_a_redefinition() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let first_preheader = function.entry;
    let first_loop = function.append_block(Some("first_loop".to_string()));
    let second_preheader = function.append_block(Some("second_preheader".to_string()));
    let second_loop = function.append_block(Some("second_loop".to_string()));
    let exit = function.append_block(Some("exit".to_string()));
    let i32_vreg = |function: &mut MachineFunction, name: &str| {
        function.add_vreg(RegClass::Int, Some(MirType::I32), Some(name.to_string()))
    };
    let divisor = i32_vreg(&mut function, "divisor");
    let numerator = i32_vreg(&mut function, "numerator");
    let first_remainder = i32_vreg(&mut function, "first_remainder");
    let second_remainder = i32_vreg(&mut function, "second_remainder");

    function.append_inst(
        first_preheader,
        MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
            vec![
                MachineOperand::reg(MachineReg::virt(divisor)),
                MachineOperand::imm(3),
            ],
        ),
    );
    function.append_inst(first_preheader, jump_to(first_loop));
    function.append_inst(
        first_loop,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Remw),
            vec![
                MachineOperand::reg(MachineReg::virt(first_remainder)),
                MachineOperand::reg(MachineReg::virt(numerator)),
                MachineOperand::reg(MachineReg::virt(divisor)),
            ],
        ),
    );
    function.append_inst(
        first_loop,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Bne),
            vec![
                MachineOperand::reg(MachineReg::virt(numerator)),
                MachineOperand::reg(MachineReg::phys(ZERO)),
                MachineOperand::block(first_loop),
            ],
        ),
    );
    function.append_inst(first_loop, jump_to(second_preheader));

    function.append_inst(
        second_preheader,
        MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
            vec![
                MachineOperand::reg(MachineReg::virt(divisor)),
                MachineOperand::imm(5),
            ],
        ),
    );
    function.append_inst(second_preheader, jump_to(second_loop));
    function.append_inst(
        second_loop,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Remw),
            vec![
                MachineOperand::reg(MachineReg::virt(second_remainder)),
                MachineOperand::reg(MachineReg::virt(numerator)),
                MachineOperand::reg(MachineReg::virt(divisor)),
            ],
        ),
    );
    function.append_inst(
        second_loop,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Bne),
            vec![
                MachineOperand::reg(MachineReg::virt(numerator)),
                MachineOperand::reg(MachineReg::phys(ZERO)),
                MachineOperand::block(second_loop),
            ],
        ),
    );
    function.append_inst(second_loop, jump_to(exit));
    function.append_inst(
        exit,
        MachineInst::new(MachineOpcode::Pseudo(PseudoOpcode::Return), Vec::new()),
    );

    let stats = strength_reduce_machine_loop_divisors(&mut function);

    assert_eq!(stats.divrem_rewritten, 0);
    assert_eq!(stats.rejected_unprofitable, 2);
    assert_eq!(
        function
            .blocks
            .iter()
            .flat_map(|(_, block)| &block.insts)
            .filter(|inst| inst.opcode == MachineOpcode::Rv(RvOpcode::Remw))
            .count(),
        2
    );
    assert!(
        function
            .blocks
            .iter()
            .flat_map(|(_, block)| &block.insts)
            .all(|inst| inst.opcode != MachineOpcode::Rv(RvOpcode::Divu))
    );
}

#[test]
fn machine_invariant_divisor_rejects_loop_variant_divisor() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let preheader = function.entry;
    let loop_block = function.append_block(Some("loop".to_string()));
    let exit = function.append_block(Some("exit".to_string()));
    let divisor = function.add_vreg(
        RegClass::Int,
        Some(MirType::I32),
        Some("divisor".to_string()),
    );
    let numerator = function.add_vreg(
        RegClass::Int,
        Some(MirType::I32),
        Some("numerator".to_string()),
    );
    let quotient = function.add_vreg(
        RegClass::Int,
        Some(MirType::I32),
        Some("quotient".to_string()),
    );
    function.append_inst(preheader, jump_to(loop_block));
    function.append_inst(
        loop_block,
        MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
            vec![
                MachineOperand::reg(MachineReg::virt(divisor)),
                MachineOperand::imm(3),
            ],
        ),
    );
    for _ in 0..2 {
        function.append_inst(
            loop_block,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Divw),
                vec![
                    MachineOperand::reg(MachineReg::virt(quotient)),
                    MachineOperand::reg(MachineReg::virt(numerator)),
                    MachineOperand::reg(MachineReg::virt(divisor)),
                ],
            ),
        );
    }
    function.append_inst(
        loop_block,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Bne),
            vec![
                MachineOperand::reg(MachineReg::virt(numerator)),
                MachineOperand::reg(MachineReg::phys(ZERO)),
                MachineOperand::block(loop_block),
            ],
        ),
    );
    function.append_inst(loop_block, jump_to(exit));

    let stats = strength_reduce_machine_loop_divisors(&mut function);

    assert_eq!(stats.divrem_rewritten, 0);
    assert_eq!(stats.rejected_variant_divisor, 2);
}

#[test]
fn machine_loop_constant_hoist_moves_large_immediate_to_unique_preheader() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let preheader = function.entry;
    let loop_block = function.append_block(Some("loop".to_string()));
    let exit = function.append_block(Some("exit".to_string()));
    let stride = function.add_vreg(RegClass::Int, None, Some("stride".to_string()));
    let address = function.add_vreg(RegClass::Int, None, Some("address".to_string()));
    let next_address = function.add_vreg(RegClass::Int, None, Some("next_address".to_string()));
    let induction = function.add_vreg(RegClass::Int, None, Some("induction".to_string()));
    let limit = function.add_vreg(RegClass::Int, None, Some("limit".to_string()));
    let load_stride = MachineInst::new(
        MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
        vec![
            MachineOperand::reg(MachineReg::virt(stride)),
            MachineOperand::imm(4096),
        ],
    );

    function.append_inst(
        preheader,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Bge),
            vec![
                MachineOperand::reg(MachineReg::virt(induction)),
                MachineOperand::reg(MachineReg::virt(limit)),
                MachineOperand::block(exit),
            ],
        ),
    );
    function.append_inst(preheader, jump_to(loop_block));
    function.append_inst(loop_block, load_stride.clone());
    function.append_inst(
        loop_block,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Add),
            vec![
                MachineOperand::reg(MachineReg::virt(next_address)),
                MachineOperand::reg(MachineReg::virt(address)),
                MachineOperand::reg(MachineReg::virt(stride)),
            ],
        ),
    );
    function.append_inst(
        loop_block,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Blt),
            vec![
                MachineOperand::reg(MachineReg::virt(induction)),
                MachineOperand::reg(MachineReg::virt(limit)),
                MachineOperand::block(loop_block),
            ],
        ),
    );
    function.append_inst(loop_block, jump_to(exit));

    let stats = hoist_machine_loop_constants(&mut function);
    assert_eq!(stats.constants_hoisted, 1);
    assert_eq!(
        function.blocks.get(preheader).unwrap().insts,
        vec![
            load_stride,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Bge),
                vec![
                    MachineOperand::reg(MachineReg::virt(induction)),
                    MachineOperand::reg(MachineReg::virt(limit)),
                    MachineOperand::block(exit),
                ],
            ),
            jump_to(loop_block),
        ]
    );
    assert!(
        function
            .blocks
            .get(loop_block)
            .unwrap()
            .insts
            .iter()
            .all(|inst| inst.opcode != MachineOpcode::Pseudo(PseudoOpcode::LoadImm))
    );

    // A second pass sees no loop-local definition and therefore makes no change.
    assert_eq!(
        hoist_machine_loop_constants(&mut function).constants_hoisted,
        0
    );
}

#[test]
fn machine_natural_loop_constant_hoist_prefers_cse_and_limits_live_ranges() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let preheader = function.entry;
    let header = function.append_block(Some("loop.header".to_string()));
    let left = function.append_block(Some("loop.left".to_string()));
    let right = function.append_block(Some("loop.right".to_string()));
    let latch = function.append_block(Some("loop.latch".to_string()));
    let exit = function.append_block(Some("exit".to_string()));
    let predicate = function.add_vreg(RegClass::Int, None, Some("predicate".to_string()));
    let induction = function.add_vreg(RegClass::Int, None, Some("induction".to_string()));
    let left_constant = function.add_vreg(RegClass::Int, None, Some("left.constant".to_string()));
    let right_constant = function.add_vreg(RegClass::Int, None, Some("right.constant".to_string()));
    let singleton_constant =
        function.add_vreg(RegClass::Int, None, Some("singleton.constant".to_string()));
    let left_result = function.add_vreg(RegClass::Int, None, Some("left.result".to_string()));
    let right_result = function.add_vreg(RegClass::Int, None, Some("right.result".to_string()));
    let singleton_result =
        function.add_vreg(RegClass::Int, None, Some("singleton.result".to_string()));
    let load_left = MachineInst::new(
        MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
        vec![
            MachineOperand::reg(MachineReg::virt(left_constant)),
            MachineOperand::imm(5600),
        ],
    );
    let load_right = MachineInst::new(
        MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
        vec![
            MachineOperand::reg(MachineReg::virt(right_constant)),
            MachineOperand::imm(5600),
        ],
    );
    let load_singleton = MachineInst::new(
        MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
        vec![
            MachineOperand::reg(MachineReg::virt(singleton_constant)),
            MachineOperand::imm(4096),
        ],
    );

    function.append_inst(preheader, jump_to(header));
    function.append_inst(
        header,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Beq),
            vec![
                MachineOperand::reg(MachineReg::virt(predicate)),
                MachineOperand::reg(MachineReg::phys(ZERO)),
                MachineOperand::block(left),
            ],
        ),
    );
    function.append_inst(header, jump_to(right));
    function.append_inst(left, load_left.clone());
    function.append_inst(
        left,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Add),
            vec![
                MachineOperand::reg(MachineReg::virt(left_result)),
                MachineOperand::reg(MachineReg::virt(induction)),
                MachineOperand::reg(MachineReg::virt(left_constant)),
            ],
        ),
    );
    function.append_inst(left, load_singleton.clone());
    function.append_inst(
        left,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Add),
            vec![
                MachineOperand::reg(MachineReg::virt(singleton_result)),
                MachineOperand::reg(MachineReg::virt(left_result)),
                MachineOperand::reg(MachineReg::virt(singleton_constant)),
            ],
        ),
    );
    function.append_inst(left, jump_to(latch));
    function.append_inst(right, load_right.clone());
    function.append_inst(
        right,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Add),
            vec![
                MachineOperand::reg(MachineReg::virt(right_result)),
                MachineOperand::reg(MachineReg::virt(induction)),
                MachineOperand::reg(MachineReg::virt(right_constant)),
            ],
        ),
    );
    function.append_inst(right, jump_to(latch));
    function.append_inst(
        latch,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Bne),
            vec![
                MachineOperand::reg(MachineReg::virt(induction)),
                MachineOperand::reg(MachineReg::phys(ZERO)),
                MachineOperand::block(header),
            ],
        ),
    );
    function.append_inst(latch, jump_to(exit));

    let stats = hoist_machine_loop_constants(&mut function);

    assert_eq!(stats.constants_hoisted, 1);
    assert_eq!(stats.constant_materializations_eliminated, 1);
    assert_eq!(stats.rejected_unprofitable, 1);
    assert_eq!(function.blocks.get(preheader).unwrap().insts[0], load_left);
    assert!([left, right].into_iter().all(|block| {
        function
            .blocks
            .get(block)
            .unwrap()
            .insts
            .iter()
            .all(|inst| inst != &load_left && inst != &load_right)
    }));
    assert!(
        function
            .blocks
            .get(left)
            .unwrap()
            .insts
            .contains(&load_singleton)
    );
    assert!(matches!(
        function.blocks.get(right).unwrap().insts[0].operands.get(2),
        Some(MachineOperand::Reg(MachineReg::Virt(actual))) if *actual == left_constant
    ));
}

#[test]
fn machine_natural_loop_constant_hoist_rejects_path_use_before_definition() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let preheader = function.entry;
    let header = function.append_block(Some("loop.header".to_string()));
    let definition = function.append_block(Some("loop.definition".to_string()));
    let exit = function.append_block(Some("exit".to_string()));
    let constant = function.add_vreg(RegClass::Int, None, Some("constant".to_string()));
    let other_constant = function.add_vreg(RegClass::Int, None, Some("other.constant".to_string()));
    let result = function.add_vreg(RegClass::Int, None, Some("result".to_string()));
    let other_result = function.add_vreg(RegClass::Int, None, Some("other.result".to_string()));
    let induction = function.add_vreg(RegClass::Int, None, Some("induction".to_string()));
    let load_constant = MachineInst::new(
        MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
        vec![
            MachineOperand::reg(MachineReg::virt(constant)),
            MachineOperand::imm(4096),
        ],
    );
    let load_other_constant = MachineInst::new(
        MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
        vec![
            MachineOperand::reg(MachineReg::virt(other_constant)),
            MachineOperand::imm(4096),
        ],
    );

    function.append_inst(preheader, jump_to(header));
    function.append_inst(
        header,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Add),
            vec![
                MachineOperand::reg(MachineReg::virt(result)),
                MachineOperand::reg(MachineReg::virt(induction)),
                MachineOperand::reg(MachineReg::virt(constant)),
            ],
        ),
    );
    function.append_inst(header, jump_to(definition));
    function.append_inst(definition, load_constant.clone());
    function.append_inst(definition, load_other_constant.clone());
    function.append_inst(
        definition,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Add),
            vec![
                MachineOperand::reg(MachineReg::virt(other_result)),
                MachineOperand::reg(MachineReg::virt(induction)),
                MachineOperand::reg(MachineReg::virt(other_constant)),
            ],
        ),
    );
    function.append_inst(
        definition,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Bne),
            vec![
                MachineOperand::reg(MachineReg::virt(induction)),
                MachineOperand::reg(MachineReg::phys(ZERO)),
                MachineOperand::block(header),
            ],
        ),
    );
    function.append_inst(definition, jump_to(exit));

    let stats = hoist_machine_loop_constants(&mut function);

    assert_eq!(stats.constants_hoisted, 0);
    assert_eq!(stats.rejected_use_order, 1);
    assert_eq!(stats.rejected_unprofitable, 1);
    assert_eq!(
        function.blocks.get(definition).unwrap().insts[0],
        load_constant
    );
    assert_eq!(
        function.blocks.get(definition).unwrap().insts[1],
        load_other_constant
    );
}

#[test]
fn machine_loop_constant_hoist_crosses_split_copy_latch() {
    let mut fixture = machine_split_copy_latch_fixture();
    let stride = fixture
        .function
        .add_vreg(RegClass::Int, None, Some("stride".to_string()));
    let offset = fixture
        .function
        .add_vreg(RegClass::Int, None, Some("offset".to_string()));
    let address = fixture
        .function
        .add_vreg(RegClass::Int, None, Some("address".to_string()));
    let advanced = fixture
        .function
        .add_vreg(RegClass::Int, None, Some("advanced".to_string()));
    let displaced = fixture
        .function
        .add_vreg(RegClass::Int, None, Some("displaced".to_string()));
    let load_stride = MachineInst::new(
        MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
        vec![
            MachineOperand::reg(MachineReg::virt(stride)),
            MachineOperand::imm(4096),
        ],
    );
    let load_offset = MachineInst::new(
        MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
        vec![
            MachineOperand::reg(MachineReg::virt(offset)),
            MachineOperand::imm(32000),
        ],
    );
    let body = fixture.function.blocks.get_mut(fixture.body).unwrap();
    body.insts.splice(
        0..0,
        [
            load_stride.clone(),
            load_offset.clone(),
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Add),
                vec![
                    MachineOperand::reg(MachineReg::virt(advanced)),
                    MachineOperand::reg(MachineReg::virt(address)),
                    MachineOperand::reg(MachineReg::virt(stride)),
                ],
            ),
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Add),
                vec![
                    MachineOperand::reg(MachineReg::virt(displaced)),
                    MachineOperand::reg(MachineReg::virt(advanced)),
                    MachineOperand::reg(MachineReg::virt(offset)),
                ],
            ),
        ],
    );
    let latch_before = fixture
        .function
        .blocks
        .get(fixture.latch)
        .unwrap()
        .insts
        .clone();

    let stats = hoist_machine_loop_constants(&mut fixture.function);

    assert_eq!(stats.loops_seen, 1);
    assert_eq!(stats.constants_hoisted, 2);
    let preheader = &fixture
        .function
        .blocks
        .get(fixture.preheader)
        .unwrap()
        .insts;
    let guard_index = preheader.iter().position(MachineInst::is_branch).unwrap();
    assert_eq!(
        &preheader[guard_index - 2..guard_index],
        &[load_stride, load_offset]
    );
    assert!(
        fixture
            .function
            .blocks
            .get(fixture.body)
            .unwrap()
            .insts
            .iter()
            .all(|inst| inst.opcode != MachineOpcode::Pseudo(PseudoOpcode::LoadImm))
    );
    assert_eq!(
        fixture.function.blocks.get(fixture.latch).unwrap().insts,
        latch_before
    );
}

#[test]
fn machine_loop_constant_hoist_rejects_split_latch_with_second_entry() {
    let mut fixture = machine_split_copy_latch_fixture();
    let constant = fixture
        .function
        .add_vreg(RegClass::Int, None, Some("constant".to_string()));
    let sink = fixture
        .function
        .add_vreg(RegClass::Int, None, Some("sink".to_string()));
    let load_constant = MachineInst::new(
        MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
        vec![
            MachineOperand::reg(MachineReg::virt(constant)),
            MachineOperand::imm(4096),
        ],
    );
    let body = fixture.function.blocks.get_mut(fixture.body).unwrap();
    body.insts.insert(0, load_constant.clone());
    body.insts.insert(
        1,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Add),
            vec![
                MachineOperand::reg(MachineReg::virt(sink)),
                MachineOperand::reg(MachineReg::virt(fixture.carrier)),
                MachineOperand::reg(MachineReg::virt(constant)),
            ],
        ),
    );
    let bypass = fixture
        .function
        .append_block(Some("latch.bypass".to_string()));
    fixture.function.append_inst(bypass, jump_to(fixture.latch));

    let stats = hoist_machine_loop_constants(&mut fixture.function);

    assert_eq!(stats.constants_hoisted, 0);
    assert!(
        fixture
            .function
            .blocks
            .get(fixture.body)
            .unwrap()
            .insts
            .contains(&load_constant)
    );
}

#[test]
fn machine_loop_invariant_rejects_split_latch_variant_scale_input() {
    let mut fixture = machine_split_copy_latch_fixture();
    let byte_stride =
        fixture
            .function
            .add_vreg(RegClass::Int, None, Some("byte_stride".to_string()));
    let address = fixture
        .function
        .add_vreg(RegClass::Int, None, Some("address".to_string()));
    let next_address =
        fixture
            .function
            .add_vreg(RegClass::Int, None, Some("next_address".to_string()));
    let scale = MachineInst::new(
        MachineOpcode::Rv(RvOpcode::Slli),
        vec![
            MachineOperand::reg(MachineReg::virt(byte_stride)),
            MachineOperand::reg(MachineReg::virt(fixture.carrier)),
            MachineOperand::imm(2),
        ],
    );
    let body = fixture.function.blocks.get_mut(fixture.body).unwrap();
    body.insts.insert(0, scale.clone());
    body.insts.insert(
        1,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Add),
            vec![
                MachineOperand::reg(MachineReg::virt(next_address)),
                MachineOperand::reg(MachineReg::virt(address)),
                MachineOperand::reg(MachineReg::virt(byte_stride)),
            ],
        ),
    );

    let stats = hoist_machine_loop_constants(&mut fixture.function);

    assert_eq!(stats.invariant_scales_hoisted, 0);
    assert_eq!(stats.rejected_variant_input, 1);
    assert!(
        fixture
            .function
            .blocks
            .get(fixture.body)
            .unwrap()
            .insts
            .contains(&scale)
    );
}

#[test]
fn machine_loop_invariant_hoists_dynamic_address_scale() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let preheader = function.entry;
    let loop_block = function.append_block(Some("loop".to_string()));
    let exit = function.append_block(Some("exit".to_string()));
    let element_stride = function.add_vreg(RegClass::Int, None, Some("element_stride".to_string()));
    let byte_stride = function.add_vreg(RegClass::Int, None, Some("byte_stride".to_string()));
    let address = function.add_vreg(RegClass::Int, None, Some("address".to_string()));
    let next_address = function.add_vreg(RegClass::Int, None, Some("next_address".to_string()));
    let induction = function.add_vreg(RegClass::Int, None, Some("induction".to_string()));
    let limit = function.add_vreg(RegClass::Int, None, Some("limit".to_string()));
    let load_element_stride = MachineInst::new(
        MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
        vec![
            MachineOperand::reg(MachineReg::virt(element_stride)),
            MachineOperand::imm(7),
        ],
    );
    let scale_stride = MachineInst::new(
        MachineOpcode::Rv(RvOpcode::Slli),
        vec![
            MachineOperand::reg(MachineReg::virt(byte_stride)),
            MachineOperand::reg(MachineReg::virt(element_stride)),
            MachineOperand::imm(2),
        ],
    );

    function.append_inst(preheader, load_element_stride.clone());
    function.append_inst(
        preheader,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Bge),
            vec![
                MachineOperand::reg(MachineReg::virt(induction)),
                MachineOperand::reg(MachineReg::virt(limit)),
                MachineOperand::block(exit),
            ],
        ),
    );
    function.append_inst(preheader, jump_to(loop_block));
    function.append_inst(loop_block, scale_stride.clone());
    function.append_inst(
        loop_block,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Add),
            vec![
                MachineOperand::reg(MachineReg::virt(next_address)),
                MachineOperand::reg(MachineReg::virt(address)),
                MachineOperand::reg(MachineReg::virt(byte_stride)),
            ],
        ),
    );
    function.append_inst(
        loop_block,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Blt),
            vec![
                MachineOperand::reg(MachineReg::virt(induction)),
                MachineOperand::reg(MachineReg::virt(limit)),
                MachineOperand::block(loop_block),
            ],
        ),
    );
    function.append_inst(loop_block, jump_to(exit));

    let stats = hoist_machine_loop_constants(&mut function);
    assert_eq!(stats.invariant_scales_hoisted, 1);
    assert_eq!(stats.constants_hoisted, 0);
    assert_eq!(
        function.blocks.get(preheader).unwrap().insts,
        vec![
            load_element_stride,
            scale_stride,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Bge),
                vec![
                    MachineOperand::reg(MachineReg::virt(induction)),
                    MachineOperand::reg(MachineReg::virt(limit)),
                    MachineOperand::block(exit),
                ],
            ),
            jump_to(loop_block),
        ]
    );
    assert!(
        function
            .blocks
            .get(loop_block)
            .unwrap()
            .insts
            .iter()
            .all(|inst| inst.opcode != MachineOpcode::Rv(RvOpcode::Slli))
    );
}

#[test]
fn machine_loop_invariant_rejects_scale_with_loop_variant_input() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let loop_block = function.append_block(Some("loop".to_string()));
    let element_stride = function.add_vreg(RegClass::Int, None, Some("element_stride".to_string()));
    let byte_stride = function.add_vreg(RegClass::Int, None, Some("byte_stride".to_string()));
    let address = function.add_vreg(RegClass::Int, None, Some("address".to_string()));
    let next_address = function.add_vreg(RegClass::Int, None, Some("next_address".to_string()));
    let scale_stride = MachineInst::new(
        MachineOpcode::Rv(RvOpcode::Slli),
        vec![
            MachineOperand::reg(MachineReg::virt(byte_stride)),
            MachineOperand::reg(MachineReg::virt(element_stride)),
            MachineOperand::imm(2),
        ],
    );

    function.append_inst(
        function.entry,
        MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
            vec![
                MachineOperand::reg(MachineReg::virt(element_stride)),
                MachineOperand::imm(1),
            ],
        ),
    );
    function.append_inst(function.entry, jump_to(loop_block));
    function.append_inst(
        loop_block,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Addiw),
            vec![
                MachineOperand::reg(MachineReg::virt(element_stride)),
                MachineOperand::reg(MachineReg::virt(element_stride)),
                MachineOperand::imm(1),
            ],
        ),
    );
    function.append_inst(loop_block, scale_stride.clone());
    function.append_inst(
        loop_block,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Add),
            vec![
                MachineOperand::reg(MachineReg::virt(next_address)),
                MachineOperand::reg(MachineReg::virt(address)),
                MachineOperand::reg(MachineReg::virt(byte_stride)),
            ],
        ),
    );
    function.append_inst(loop_block, jump_to(loop_block));

    let stats = hoist_machine_loop_constants(&mut function);
    assert_eq!(stats.invariant_scales_hoisted, 0);
    assert_eq!(stats.rejected_variant_input, 1);
    assert!(
        function
            .blocks
            .get(loop_block)
            .unwrap()
            .insts
            .contains(&scale_stride)
    );
}

#[test]
fn machine_loop_constant_hoist_rejects_value_used_after_loop() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let loop_block = function.append_block(Some("loop".to_string()));
    let exit = function.append_block(Some("exit".to_string()));
    let stride = function.add_vreg(RegClass::Int, None, Some("stride".to_string()));
    let sink = function.add_vreg(RegClass::Int, None, Some("sink".to_string()));
    let predicate = function.add_vreg(RegClass::Int, None, Some("predicate".to_string()));
    let load_stride = MachineInst::new(
        MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
        vec![
            MachineOperand::reg(MachineReg::virt(stride)),
            MachineOperand::imm(4096),
        ],
    );

    function.append_inst(function.entry, jump_to(loop_block));
    function.append_inst(loop_block, load_stride.clone());
    function.append_inst(
        loop_block,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Add),
            vec![
                MachineOperand::reg(MachineReg::virt(sink)),
                MachineOperand::reg(MachineReg::phys(ZERO)),
                MachineOperand::reg(MachineReg::virt(stride)),
            ],
        ),
    );
    function.append_inst(
        loop_block,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Beq),
            vec![
                MachineOperand::reg(MachineReg::virt(predicate)),
                MachineOperand::reg(MachineReg::phys(ZERO)),
                MachineOperand::block(loop_block),
            ],
        ),
    );
    function.append_inst(loop_block, jump_to(exit));
    function.append_inst(
        exit,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Add),
            vec![
                MachineOperand::reg(MachineReg::virt(sink)),
                MachineOperand::reg(MachineReg::phys(ZERO)),
                MachineOperand::reg(MachineReg::virt(stride)),
            ],
        ),
    );

    let stats = hoist_machine_loop_constants(&mut function);
    assert_eq!(stats.constants_hoisted, 0);
    assert_eq!(stats.rejected_external_use, 1);
    assert_eq!(
        function.blocks.get(loop_block).unwrap().insts[0],
        load_stride
    );
}

#[test]
fn machine_loop_constant_hoist_rejects_use_before_definition() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let loop_block = function.append_block(Some("loop".to_string()));
    let stride = function.add_vreg(RegClass::Int, None, Some("stride".to_string()));
    let sink = function.add_vreg(RegClass::Int, None, Some("sink".to_string()));
    let load_stride = MachineInst::new(
        MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
        vec![
            MachineOperand::reg(MachineReg::virt(stride)),
            MachineOperand::imm(4096),
        ],
    );

    function.append_inst(function.entry, jump_to(loop_block));
    function.append_inst(
        loop_block,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Add),
            vec![
                MachineOperand::reg(MachineReg::virt(sink)),
                MachineOperand::reg(MachineReg::phys(ZERO)),
                MachineOperand::reg(MachineReg::virt(stride)),
            ],
        ),
    );
    function.append_inst(loop_block, load_stride.clone());
    function.append_inst(loop_block, jump_to(loop_block));

    // Reading the old loop-carried value before redefining it is not invariant
    // materialization, even when the defining instruction itself is constant.
    let stats = hoist_machine_loop_constants(&mut function);
    assert_eq!(stats.constants_hoisted, 0);
    assert_eq!(stats.rejected_use_order, 1);
    assert_eq!(
        function.blocks.get(loop_block).unwrap().insts[1],
        load_stride
    );
}

#[test]
fn machine_loop_constant_hoist_rejects_multiple_definitions() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let loop_block = function.append_block(Some("loop".to_string()));
    let stride = function.add_vreg(RegClass::Int, None, Some("stride".to_string()));
    let sink = function.add_vreg(RegClass::Int, None, Some("sink".to_string()));
    let load_stride = MachineInst::new(
        MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
        vec![
            MachineOperand::reg(MachineReg::virt(stride)),
            MachineOperand::imm(4096),
        ],
    );

    function.append_inst(function.entry, jump_to(loop_block));
    function.append_inst(loop_block, load_stride.clone());
    function.append_inst(loop_block, load_stride.clone());
    function.append_inst(
        loop_block,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Add),
            vec![
                MachineOperand::reg(MachineReg::virt(sink)),
                MachineOperand::reg(MachineReg::phys(ZERO)),
                MachineOperand::reg(MachineReg::virt(stride)),
            ],
        ),
    );
    function.append_inst(loop_block, jump_to(loop_block));

    let stats = hoist_machine_loop_constants(&mut function);
    assert_eq!(stats.constants_hoisted, 0);
    assert_eq!(stats.rejected_non_unique_def, 2);
    assert_eq!(
        function
            .blocks
            .get(loop_block)
            .unwrap()
            .insts
            .iter()
            .filter(|inst| **inst == load_stride)
            .count(),
        2
    );
}

#[test]
fn machine_loop_constant_hoist_rejects_loop_with_call() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let loop_block = function.append_block(Some("loop".to_string()));
    let stride = function.add_vreg(RegClass::Int, None, Some("stride".to_string()));
    let sink = function.add_vreg(RegClass::Int, None, Some("sink".to_string()));
    let load_stride = MachineInst::new(
        MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
        vec![
            MachineOperand::reg(MachineReg::virt(stride)),
            MachineOperand::imm(4096),
        ],
    );

    function.append_inst(function.entry, jump_to(loop_block));
    function.append_inst(loop_block, load_stride.clone());
    function.append_inst(
        loop_block,
        MachineInst::new(MachineOpcode::Pseudo(PseudoOpcode::Call), Vec::new()),
    );
    function.append_inst(
        loop_block,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Add),
            vec![
                MachineOperand::reg(MachineReg::virt(sink)),
                MachineOperand::reg(MachineReg::phys(ZERO)),
                MachineOperand::reg(MachineReg::virt(stride)),
            ],
        ),
    );
    function.append_inst(loop_block, jump_to(loop_block));

    let stats = hoist_machine_loop_constants(&mut function);
    assert_eq!(stats.constants_hoisted, 0);
    assert_eq!(stats.rejected_call, 1);
    assert_eq!(
        function.blocks.get(loop_block).unwrap().insts[0],
        load_stride
    );
}

#[test]
fn machine_loop_constant_hoist_rejects_multiple_outside_predecessors() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let loop_block = function.append_block(Some("loop".to_string()));
    let bypass = function.append_block(Some("bypass".to_string()));
    let stride = function.add_vreg(RegClass::Int, None, Some("stride".to_string()));
    let sink = function.add_vreg(RegClass::Int, None, Some("sink".to_string()));
    let predicate = function.add_vreg(RegClass::Int, None, Some("predicate".to_string()));
    let load_stride = MachineInst::new(
        MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
        vec![
            MachineOperand::reg(MachineReg::virt(stride)),
            MachineOperand::imm(4096),
        ],
    );

    function.append_inst(
        function.entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Beq),
            vec![
                MachineOperand::reg(MachineReg::virt(predicate)),
                MachineOperand::reg(MachineReg::phys(ZERO)),
                MachineOperand::block(loop_block),
            ],
        ),
    );
    function.append_inst(function.entry, jump_to(bypass));
    function.append_inst(bypass, jump_to(loop_block));
    function.append_inst(loop_block, load_stride.clone());
    function.append_inst(
        loop_block,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Add),
            vec![
                MachineOperand::reg(MachineReg::virt(sink)),
                MachineOperand::reg(MachineReg::phys(ZERO)),
                MachineOperand::reg(MachineReg::virt(stride)),
            ],
        ),
    );
    function.append_inst(loop_block, jump_to(loop_block));

    let stats = hoist_machine_loop_constants(&mut function);
    assert_eq!(stats.constants_hoisted, 0);
    assert_eq!(stats.rejected_preheader, 1);
    assert_eq!(
        function.blocks.get(loop_block).unwrap().insts[0],
        load_stride
    );
}

#[test]
fn machine_loop_constant_hoist_rejects_incomplete_cfg_outside_candidate_blocks() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let loop_block = function.append_block(Some("loop".to_string()));
    let alternate = function.append_block(Some("alternate".to_string()));
    let sparse_target = function.append_block(Some("sparse_target".to_string()));
    let exit = function.append_block(Some("exit".to_string()));
    let stride = function.add_vreg(RegClass::Int, None, Some("stride".to_string()));
    let sink = function.add_vreg(RegClass::Int, None, Some("sink".to_string()));
    let predicate = function.add_vreg(RegClass::Int, None, Some("predicate".to_string()));
    let case_value = function.add_vreg(RegClass::Int, None, Some("case_value".to_string()));
    let forwarded = function.add_vreg(RegClass::Int, None, Some("forwarded".to_string()));
    let load_stride = MachineInst::new(
        MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
        vec![
            MachineOperand::reg(MachineReg::virt(stride)),
            MachineOperand::imm(4096),
        ],
    );

    function.append_inst(
        function.entry,
        MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
            vec![
                MachineOperand::reg(MachineReg::virt(forwarded)),
                MachineOperand::imm(7),
            ],
        ),
    );
    function.append_inst(
        function.entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Beq),
            vec![
                MachineOperand::reg(MachineReg::virt(predicate)),
                MachineOperand::reg(MachineReg::phys(ZERO)),
                MachineOperand::block(alternate),
            ],
        ),
    );
    function.append_inst(function.entry, jump_to(loop_block));
    function.append_inst(
        alternate,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Beq),
            vec![
                MachineOperand::reg(MachineReg::virt(predicate)),
                MachineOperand::reg(MachineReg::phys(ZERO)),
                MachineOperand::block(sparse_target),
            ],
        ),
    );
    function.append_inst(
        alternate,
        MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
            vec![
                MachineOperand::reg(MachineReg::virt(case_value)),
                MachineOperand::imm(1),
            ],
        ),
    );
    function.append_inst(alternate, jump_to(exit));
    function.append_inst(
        sparse_target,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Add),
            vec![
                MachineOperand::reg(MachineReg::virt(sink)),
                MachineOperand::reg(MachineReg::phys(ZERO)),
                MachineOperand::reg(MachineReg::virt(forwarded)),
            ],
        ),
    );
    function.append_inst(sparse_target, jump_to(exit));
    function.append_inst(loop_block, load_stride.clone());
    function.append_inst(
        loop_block,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Add),
            vec![
                MachineOperand::reg(MachineReg::virt(sink)),
                MachineOperand::reg(MachineReg::phys(ZERO)),
                MachineOperand::reg(MachineReg::virt(stride)),
            ],
        ),
    );
    function.append_inst(loop_block, jump_to(loop_block));

    // The candidate preheader and loop have complete successor sets, but the
    // alternate block hides a path on which `forwarded` remains live. Extending
    // `stride` in the preheader would let incomplete RA liveness assign both
    // values the same register, so any function-level mismatch disables motion.
    let stats = hoist_machine_loop_constants(&mut function);
    assert_eq!(stats.constants_hoisted, 0);
    assert_eq!(stats.rejected_cfg, 1);
    assert_eq!(
        function.blocks.get(loop_block).unwrap().insts[0],
        load_stride
    );
}

#[test]
fn machine_loop_constant_hoist_rejects_sparse_self_edge_missing_from_liveness() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let loop_block = function.append_block(Some("loop".to_string()));
    let exit = function.append_block(Some("exit".to_string()));
    let stride = function.add_vreg(RegClass::Int, None, Some("stride".to_string()));
    let sink = function.add_vreg(RegClass::Int, None, Some("sink".to_string()));
    let predicate = function.add_vreg(RegClass::Int, None, Some("predicate".to_string()));
    let case_value = function.add_vreg(RegClass::Int, None, Some("case_value".to_string()));
    let load_stride = MachineInst::new(
        MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
        vec![
            MachineOperand::reg(MachineReg::virt(stride)),
            MachineOperand::imm(4096),
        ],
    );

    function.append_inst(function.entry, jump_to(loop_block));
    function.append_inst(loop_block, load_stride.clone());
    function.append_inst(
        loop_block,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Add),
            vec![
                MachineOperand::reg(MachineReg::virt(sink)),
                MachineOperand::reg(MachineReg::phys(ZERO)),
                MachineOperand::reg(MachineReg::virt(stride)),
            ],
        ),
    );
    function.append_inst(
        loop_block,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Beq),
            vec![
                MachineOperand::reg(MachineReg::virt(predicate)),
                MachineOperand::reg(MachineReg::phys(ZERO)),
                MachineOperand::block(exit),
            ],
        ),
    );
    function.append_inst(
        loop_block,
        MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
            vec![
                MachineOperand::reg(MachineReg::virt(case_value)),
                MachineOperand::imm(1),
            ],
        ),
    );
    function.append_inst(loop_block, jump_to(loop_block));

    // Canonical liveness sees the tail self edge, but stops at the intervening
    // LoadImm and misses the alternate exit. A contains-only gate would pass
    // even though values live on that exit can interfere at the insertion.
    let stats = hoist_machine_loop_constants(&mut function);
    assert_eq!(stats.constants_hoisted, 0);
    assert_eq!(stats.rejected_cfg, 1);
    assert_eq!(
        function.blocks.get(loop_block).unwrap().insts[0],
        load_stride
    );
}

#[test]
fn machine_loop_constant_hoist_rolls_back_only_the_pressure_exceeding_candidate() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let loop_block = function.append_block(Some("loop".to_string()));
    let first_stride = function.add_vreg(RegClass::Int, None, Some("first_stride".to_string()));
    let second_stride = function.add_vreg(RegClass::Int, None, Some("second_stride".to_string()));
    let sink = function.add_vreg(RegClass::Int, None, Some("sink".to_string()));
    let mut copies = Vec::new();
    let mut temporary_defs = Vec::new();
    for index in 0..22 {
        let destination =
            function.add_vreg(RegClass::Int, None, Some(format!("destination_{index}")));
        let source = function.add_vreg(RegClass::Int, None, Some(format!("source_{index}")));
        temporary_defs.push(MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
            vec![
                MachineOperand::reg(MachineReg::virt(source)),
                MachineOperand::imm(index),
            ],
        ));
        copies.push(MachineOperand::reg(MachineReg::virt(destination)));
        copies.push(MachineOperand::reg(MachineReg::virt(source)));
    }
    let load_first_stride = MachineInst::new(
        MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
        vec![
            MachineOperand::reg(MachineReg::virt(first_stride)),
            MachineOperand::imm(4096),
        ],
    );
    let load_second_stride = MachineInst::new(
        MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
        vec![
            MachineOperand::reg(MachineReg::virt(second_stride)),
            MachineOperand::imm(8192),
        ],
    );

    function.append_inst(function.entry, jump_to(loop_block));
    for inst in temporary_defs {
        function.append_inst(loop_block, inst);
    }
    function.append_inst(
        loop_block,
        MachineInst::new(MachineOpcode::Pseudo(PseudoOpcode::ParallelCopy), copies),
    );
    function.append_inst(loop_block, load_first_stride.clone());
    function.append_inst(
        loop_block,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Add),
            vec![
                MachineOperand::reg(MachineReg::virt(sink)),
                MachineOperand::reg(MachineReg::phys(ZERO)),
                MachineOperand::reg(MachineReg::virt(first_stride)),
            ],
        ),
    );
    function.append_inst(loop_block, load_second_stride.clone());
    function.append_inst(
        loop_block,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Add),
            vec![
                MachineOperand::reg(MachineReg::virt(sink)),
                MachineOperand::reg(MachineReg::phys(ZERO)),
                MachineOperand::reg(MachineReg::virt(second_stride)),
            ],
        ),
    );
    function.append_inst(loop_block, jump_to(loop_block));

    let stats = hoist_machine_loop_constants(&mut function);
    assert_eq!(stats.constants_hoisted, 1);
    assert_eq!(stats.rejected_pressure, 1);
    let preheader_insts = &function.blocks.get(function.entry).unwrap().insts;
    assert!(preheader_insts.contains(&load_first_stride));
    assert!(!preheader_insts.contains(&load_second_stride));
    let loop_insts = &function.blocks.get(loop_block).unwrap().insts;
    assert!(!loop_insts.contains(&load_first_stride));
    assert!(
        loop_insts.contains(&load_second_stride),
        "the rejected candidate must be restored at its original loop position"
    );
}

#[test]
fn spill_rewrite_keeps_memory_for_cross_block_use() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let entry = function.entry;
    let use_block = function.append_block(Some("use".to_string()));
    let exit = function.append_block(Some("exit".to_string()));
    let value = function.add_vreg(RegClass::Int, None, Some("value".to_string()));
    let predicate = function.add_vreg(RegClass::Int, None, Some("predicate".to_string()));
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Slt),
            vec![
                MachineOperand::reg(MachineReg::virt(predicate)),
                MachineOperand::reg(MachineReg::virt(value)),
                MachineOperand::reg(MachineReg::phys(ZERO)),
            ],
        ),
    );
    function.append_inst(entry, jump_to(use_block));
    function.append_inst(
        use_block,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Beq),
            vec![
                MachineOperand::reg(MachineReg::virt(predicate)),
                MachineOperand::reg(MachineReg::phys(ZERO)),
                MachineOperand::block(exit),
            ],
        ),
    );

    let rewrite = rewrite_machine_spills(&mut function, &[predicate]);
    assert_eq!(rewrite.loads_inserted, 1);
    assert_eq!(rewrite.stores_inserted, 1);
    assert_eq!(rewrite.frame_slots.len(), 1);
}

#[test]
fn greedy_allocator_prefers_compact_caller_saved_registers() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let entry = function.entry;
    let value = function.add_vreg(RegClass::Int, None, Some("value".to_string()));
    let result = function.add_vreg(RegClass::Int, None, Some("result".to_string()));
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
            vec![
                MachineOperand::reg(MachineReg::virt(value)),
                MachineOperand::imm(7),
            ],
        ),
    );
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Addiw),
            vec![
                MachineOperand::reg(MachineReg::virt(result)),
                MachineOperand::reg(MachineReg::virt(value)),
                MachineOperand::imm(1),
            ],
        ),
    );

    let allocation = GreedyMachineAllocator::new(
        Rv64GcTarget::default(),
        GreedyMachineAllocatorConfig::default(),
    )
    .allocate_in_place(&mut function);
    assert_eq!(allocation.assignments.get(&value.raw()), Some(&A0));
    assert_eq!(allocation.stats.spilled, 0);
}

fn callee_saved_compaction_graph(pin_s1: bool) -> (MachineFunction, Vec<MachineVRegId>) {
    // This graph has a K4 clique, so four colors are necessary. The normal
    // greedy order nevertheless opens s5; reaching four colors requires a
    // coordinated recoloring rather than moving a single interval.
    const EDGES: [(usize, usize); 14] = [
        (0, 1),
        (0, 2),
        (0, 3),
        (0, 4),
        (0, 5),
        (1, 2),
        (1, 3),
        (1, 4),
        (1, 5),
        (2, 5),
        (2, 6),
        (3, 4),
        (3, 6),
        (4, 5),
    ];

    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let entry = function.entry;
    let vertices = (0..7)
        .map(|index| function.add_vreg(RegClass::Int, None, Some(format!("v{index}"))))
        .collect::<Vec<_>>();
    for (lhs, rhs) in EDGES {
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::ParallelCopy),
                vec![
                    MachineOperand::reg(MachineReg::virt(vertices[lhs])),
                    MachineOperand::reg(MachineReg::phys(A0)),
                    MachineOperand::reg(MachineReg::virt(vertices[rhs])),
                    MachineOperand::reg(MachineReg::phys(A1)),
                ],
            ),
        );
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::Call),
                vec![MachineOperand::Symbol(SymbolId::from_raw(1))],
            ),
        );
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Addw),
                vec![
                    MachineOperand::reg(MachineReg::phys(A0)),
                    MachineOperand::reg(MachineReg::virt(vertices[lhs])),
                    MachineOperand::reg(MachineReg::virt(vertices[rhs])),
                ],
            ),
        );
    }
    if pin_s1 {
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                vec![
                    MachineOperand::reg(MachineReg::phys(S1)),
                    MachineOperand::imm(0),
                ],
            ),
        );
    }
    function.append_inst(
        entry,
        MachineInst::new(MachineOpcode::Pseudo(PseudoOpcode::Return), Vec::new()),
    );
    (function, vertices)
}

#[test]
fn greedy_allocator_compacts_callee_saved_interference_graph() {
    let (mut function, vertices) = callee_saved_compaction_graph(false);
    let liveness = analyze_machine_liveness(&function);
    let explicit_four_coloring = [S1, S2, S3, S4, S3, S4, S1];
    let mut matrix = MachineAllocationMatrix::new(Rv64GcTarget::default(), &liveness);
    for (vreg, reg) in vertices.iter().zip(explicit_four_coloring) {
        if let Err(err) = matrix.assign(*vreg, reg) {
            panic!("explicit four-color upper bound is illegal: {err:?}");
        }
    }

    let allocation = GreedyMachineAllocator::new(
        Rv64GcTarget::default(),
        GreedyMachineAllocatorConfig::default(),
    )
    .allocate_in_place(&mut function);
    let mut used = vertices
        .iter()
        .filter_map(|vreg| allocation.assignments.get(&vreg.raw()).copied())
        .filter(|reg| is_callee_saved(*reg))
        .map(|reg| reg.name())
        .collect::<Vec<_>>();
    used.sort_unstable();
    used.dedup();

    assert_eq!(allocation.stats.spilled, 0);
    assert_eq!(used.len(), 4, "unexpected save-set: {used:?}");
    assert_eq!(allocation.stats.callee_saved_regs_removed, 1);
    assert!(allocation.stats.callee_saved_vregs_recolored >= 2);
    assert!(allocation.stats.callee_saved_color_search_nodes > 0);
    assert!(allocation.stats.callee_saved_color_search_nodes <= 8_192);

    // Rebuild the matrix from scratch so the test does not trust the coloring
    // search's own adjacency graph as its legality oracle.
    let final_liveness = analyze_machine_liveness(&function);
    let mut final_matrix = MachineAllocationMatrix::new(Rv64GcTarget::default(), &final_liveness);
    for (raw, reg) in &allocation.assignments {
        if let Err(err) = final_matrix.assign(MachineVRegId::from_raw(*raw), *reg) {
            panic!("compacted assignment failed independent validation: {err:?}");
        }
    }
}

#[test]
fn greedy_allocator_skips_compaction_with_fixed_callee_saved_register() {
    let (mut function, vertices) = callee_saved_compaction_graph(true);
    let allocation = GreedyMachineAllocator::new(
        Rv64GcTarget::default(),
        GreedyMachineAllocatorConfig::default(),
    )
    .allocate_in_place(&mut function);
    let mut used = vertices
        .iter()
        .filter_map(|vreg| allocation.assignments.get(&vreg.raw()).copied())
        .filter(|reg| is_callee_saved(*reg))
        .map(|reg| reg.name())
        .collect::<Vec<_>>();
    used.sort_unstable();
    used.dedup();

    assert_eq!(allocation.stats.spilled, 0);
    assert_eq!(used.len(), 5, "fixed-register gate unexpectedly recolored");
    assert_eq!(allocation.stats.callee_saved_regs_removed, 0);
    assert_eq!(allocation.stats.callee_saved_vregs_recolored, 0);
}

#[test]
fn greedy_allocator_reserves_overlapping_abi_affinity() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let entry = function.entry;
    let returned = function.add_vreg(RegClass::Int, None, Some("returned".to_string()));
    let temporary = function.add_vreg(RegClass::Int, None, Some("temporary".to_string()));
    let sink = function.add_vreg(RegClass::Int, None, Some("sink".to_string()));
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::Copy),
            vec![
                MachineOperand::reg(MachineReg::virt(returned)),
                MachineOperand::reg(MachineReg::phys(A0)),
            ],
        ),
    );
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
            vec![
                MachineOperand::reg(MachineReg::virt(temporary)),
                MachineOperand::imm(1),
            ],
        ),
    );
    for immediate in 1..=4 {
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Addiw),
                vec![
                    MachineOperand::reg(MachineReg::virt(sink)),
                    MachineOperand::reg(MachineReg::virt(temporary)),
                    MachineOperand::imm(immediate),
                ],
            ),
        );
    }
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Addw),
            vec![
                MachineOperand::reg(MachineReg::virt(sink)),
                MachineOperand::reg(MachineReg::virt(returned)),
                MachineOperand::reg(MachineReg::virt(temporary)),
            ],
        ),
    );

    let allocation = GreedyMachineAllocator::new(
        Rv64GcTarget::default(),
        GreedyMachineAllocatorConfig::default(),
    )
    .allocate_in_place(&mut function);
    assert_eq!(allocation.assignments.get(&returned.raw()), Some(&A0));
    assert_ne!(allocation.assignments.get(&temporary.raw()), Some(&A0));
}

#[test]
fn greedy_allocator_propagates_abi_affinity_through_loop_carriers() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let entry = function.entry;
    let parameter = function.add_vreg(RegClass::Int, None, Some("parameter".to_string()));
    let carrier = function.add_vreg(RegClass::Int, None, Some("carrier".to_string()));
    let temporary = function.add_vreg(RegClass::Int, None, Some("temporary".to_string()));
    let sink = function.add_vreg(RegClass::Int, None, Some("sink".to_string()));
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::Copy),
            vec![
                MachineOperand::reg(MachineReg::virt(parameter)),
                MachineOperand::reg(MachineReg::phys(A0)),
            ],
        ),
    );
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::Copy),
            vec![
                MachineOperand::reg(MachineReg::virt(carrier)),
                MachineOperand::reg(MachineReg::virt(parameter)),
            ],
        ),
    );
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
            vec![
                MachineOperand::reg(MachineReg::virt(temporary)),
                MachineOperand::imm(1),
            ],
        ),
    );
    for immediate in 1..=4 {
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Addiw),
                vec![
                    MachineOperand::reg(MachineReg::virt(temporary)),
                    MachineOperand::reg(MachineReg::virt(temporary)),
                    MachineOperand::imm(immediate),
                ],
            ),
        );
    }
    // Model a loop-carried value with multiple definitions. The conservative
    // coalescer deliberately leaves this copy edge for register allocation.
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Addiw),
            vec![
                MachineOperand::reg(MachineReg::virt(carrier)),
                MachineOperand::reg(MachineReg::virt(carrier)),
                MachineOperand::imm(1),
            ],
        ),
    );
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Addw),
            vec![
                MachineOperand::reg(MachineReg::virt(sink)),
                MachineOperand::reg(MachineReg::virt(carrier)),
                MachineOperand::reg(MachineReg::virt(temporary)),
            ],
        ),
    );

    let allocation = GreedyMachineAllocator::new(
        Rv64GcTarget::default(),
        GreedyMachineAllocatorConfig::default(),
    )
    .allocate_in_place(&mut function);
    assert_eq!(allocation.assignments.get(&parameter.raw()), Some(&A0));
    assert_eq!(allocation.assignments.get(&carrier.raw()), Some(&A0));
    assert_ne!(allocation.assignments.get(&temporary.raw()), Some(&A0));
}

#[test]
fn machine_coalescer_merges_exact_split_backedge_phi_copy() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "backedge_phi");
    let entry = function.entry;
    let body = function.append_block(Some("body".to_string()));
    let split = function.append_block(Some("split".to_string()));
    let exit = function.append_block(Some("exit".to_string()));
    let seed = function.add_vreg(RegClass::Int, None, Some("seed".to_string()));
    let limit = function.add_vreg(RegClass::Int, None, Some("limit".to_string()));
    let carrier = function.add_vreg(RegClass::Int, None, Some("carrier".to_string()));
    let next = function.add_vreg(RegClass::Int, None, Some("next".to_string()));

    for (vreg, value) in [(seed, 0), (limit, 8)] {
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                vec![
                    MachineOperand::reg(MachineReg::virt(vreg)),
                    MachineOperand::imm(value),
                ],
            ),
        );
    }
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::Copy),
            vec![
                MachineOperand::reg(MachineReg::virt(carrier)),
                MachineOperand::reg(MachineReg::virt(seed)),
            ],
        ),
    );
    function.append_inst(entry, jump_to(body));

    function.append_inst(
        body,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Addiw),
            vec![
                MachineOperand::reg(MachineReg::virt(next)),
                MachineOperand::reg(MachineReg::virt(carrier)),
                MachineOperand::imm(1),
            ],
        ),
    );
    function.append_inst(
        body,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Bge),
            vec![
                MachineOperand::reg(MachineReg::virt(next)),
                MachineOperand::reg(MachineReg::virt(limit)),
                MachineOperand::block(exit),
            ],
        ),
    );
    function.append_inst(body, jump_to(split));

    function.append_inst(
        split,
        MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::Copy),
            vec![
                MachineOperand::reg(MachineReg::virt(carrier)),
                MachineOperand::reg(MachineReg::virt(next)),
            ],
        ),
    );
    function.append_inst(split, jump_to(body));
    function.append_inst(
        exit,
        MachineInst::new(MachineOpcode::Pseudo(PseudoOpcode::Return), Vec::new()),
    );

    let stats = coalesce_machine_copies(&mut function);

    assert_eq!(stats.merged_pairs, 1);
    assert_eq!(stats.removed_copies, 1);
    let body_block = function
        .blocks
        .get(body)
        .unwrap_or_else(|| panic!("missing loop body"));
    assert_eq!(function.block_successors(body_block), vec![body, exit]);
    assert!(matches!(
        body_block.insts.first().map(|inst| inst.operands.as_slice()),
        Some([
            MachineOperand::Reg(MachineReg::Virt(dst)),
            MachineOperand::Reg(MachineReg::Virt(src)),
            MachineOperand::Imm(1),
        ]) if dst == src
    ));
}

#[derive(Clone, Copy)]
enum MultiBlockCarrierShape {
    Valid,
    SideEntry,
    BypassNextDefinition,
    NestedRecurrence,
    CarrierUsedAfterNext,
    CarrierLiveOut,
}

struct MultiBlockCarrierFixture {
    function: MachineFunction,
    header: MachineBlockId,
    left: MachineBlockId,
    update: MachineBlockId,
    exit: MachineBlockId,
    carrier: MachineVRegId,
    next: MachineVRegId,
}

fn multi_block_carrier_fixture(shape: MultiBlockCarrierShape) -> MultiBlockCarrierFixture {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "multi_block_carrier");
    let entry = function.entry;
    let header = function.append_block(Some("header".to_string()));
    let left = function.append_block(Some("left".to_string()));
    let right = function.append_block(Some("right".to_string()));
    let update = function.append_block(Some("update".to_string()));
    let split = function.append_block(Some("split".to_string()));
    let exit = function.append_block(Some("exit".to_string()));
    let seed = function.add_vreg(RegClass::Int, None, Some("seed".to_string()));
    let limit = function.add_vreg(RegClass::Int, None, Some("limit".to_string()));
    let predicate = function.add_vreg(RegClass::Int, None, Some("predicate".to_string()));
    let carrier = function.add_vreg(RegClass::Int, None, Some("carrier".to_string()));
    let next = function.add_vreg(RegClass::Int, None, Some("next".to_string()));
    let sink = function.add_vreg(RegClass::Int, None, Some("sink".to_string()));

    for (vreg, value) in [(seed, 0), (limit, 8), (predicate, 1)] {
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                vec![
                    MachineOperand::reg(MachineReg::virt(vreg)),
                    MachineOperand::imm(value),
                ],
            ),
        );
    }
    function.append_inst(entry, machine_copy(carrier, seed));
    if matches!(shape, MultiBlockCarrierShape::SideEntry) {
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Beq),
                vec![
                    MachineOperand::reg(MachineReg::virt(predicate)),
                    MachineOperand::reg(MachineReg::virt(seed)),
                    MachineOperand::block(left),
                ],
            ),
        );
    }
    function.append_inst(entry, jump_to(header));

    function.append_inst(
        header,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Addw),
            vec![
                MachineOperand::reg(MachineReg::virt(sink)),
                MachineOperand::reg(MachineReg::virt(carrier)),
                MachineOperand::reg(MachineReg::virt(predicate)),
            ],
        ),
    );
    function.append_inst(
        header,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Beq),
            vec![
                MachineOperand::reg(MachineReg::virt(predicate)),
                MachineOperand::reg(MachineReg::virt(seed)),
                MachineOperand::block(left),
            ],
        ),
    );
    function.append_inst(header, jump_to(right));
    function.append_inst(left, jump_to(update));
    if matches!(shape, MultiBlockCarrierShape::NestedRecurrence) {
        function.append_inst(
            right,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Bne),
                vec![
                    MachineOperand::reg(MachineReg::virt(predicate)),
                    MachineOperand::reg(MachineReg::virt(seed)),
                    MachineOperand::block(right),
                ],
            ),
        );
    }
    function.append_inst(
        right,
        jump_to(
            if matches!(shape, MultiBlockCarrierShape::BypassNextDefinition) {
                split
            } else {
                update
            },
        ),
    );

    function.append_inst(
        update,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Addiw),
            vec![
                MachineOperand::reg(MachineReg::virt(next)),
                MachineOperand::reg(MachineReg::virt(carrier)),
                MachineOperand::imm(1),
            ],
        ),
    );
    if matches!(shape, MultiBlockCarrierShape::CarrierUsedAfterNext) {
        function.append_inst(
            update,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Addw),
                vec![
                    MachineOperand::reg(MachineReg::virt(sink)),
                    MachineOperand::reg(MachineReg::virt(carrier)),
                    MachineOperand::reg(MachineReg::virt(predicate)),
                ],
            ),
        );
    }
    function.append_inst(
        update,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Bge),
            vec![
                MachineOperand::reg(MachineReg::virt(next)),
                MachineOperand::reg(MachineReg::virt(limit)),
                MachineOperand::block(exit),
            ],
        ),
    );
    function.append_inst(update, jump_to(split));
    function.append_inst(split, machine_copy(carrier, next));
    function.append_inst(split, jump_to(header));
    if matches!(shape, MultiBlockCarrierShape::CarrierLiveOut) {
        function.append_inst(
            exit,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Addw),
                vec![
                    MachineOperand::reg(MachineReg::virt(sink)),
                    MachineOperand::reg(MachineReg::virt(carrier)),
                    MachineOperand::reg(MachineReg::virt(predicate)),
                ],
            ),
        );
    }
    function.append_inst(
        exit,
        MachineInst::new(MachineOpcode::Pseudo(PseudoOpcode::Return), Vec::new()),
    );

    MultiBlockCarrierFixture {
        function,
        header,
        left,
        update,
        exit,
        carrier,
        next,
    }
}

#[test]
fn machine_coalescer_merges_dominated_multi_block_backedge_carrier() {
    let mut fixture = multi_block_carrier_fixture(MultiBlockCarrierShape::Valid);

    let stats = coalesce_machine_copies(&mut fixture.function);

    assert_eq!(stats.merged_pairs, 1);
    assert_eq!(stats.removed_copies, 1);
    let update = fixture
        .function
        .blocks
        .get(fixture.update)
        .unwrap_or_else(|| panic!("missing update block"));
    assert_eq!(
        fixture.function.block_successors(update),
        vec![fixture.header, fixture.exit]
    );
    assert!(matches!(
        update.insts.first().map(|inst| inst.operands.as_slice()),
        Some([
            MachineOperand::Reg(MachineReg::Virt(dst)),
            MachineOperand::Reg(MachineReg::Virt(src)),
            MachineOperand::Imm(1),
        ]) if dst == src && *dst == fixture.carrier
    ));
    verify_machine_function(&fixture.function).unwrap_or_else(|err| panic!("{err}"));
}

#[test]
fn machine_coalescer_rejects_multi_block_carrier_with_side_entry() {
    let mut fixture = multi_block_carrier_fixture(MultiBlockCarrierShape::SideEntry);

    let stats = coalesce_machine_copies(&mut fixture.function);

    assert_eq!(stats, Default::default());
}

#[test]
fn machine_coalescer_rejects_multi_block_carrier_without_dominating_next_definition() {
    let mut fixture = multi_block_carrier_fixture(MultiBlockCarrierShape::BypassNextDefinition);

    let stats = coalesce_machine_copies(&mut fixture.function);

    assert_eq!(stats, Default::default());
}

#[test]
fn machine_coalescer_rejects_nested_recurrence() {
    let mut fixture = multi_block_carrier_fixture(MultiBlockCarrierShape::NestedRecurrence);

    let stats = coalesce_machine_copies(&mut fixture.function);

    assert_eq!(stats, Default::default());
}

#[test]
fn machine_coalescer_rejects_loop_carrier_used_after_exit() {
    let mut fixture = multi_block_carrier_fixture(MultiBlockCarrierShape::CarrierLiveOut);

    let stats = coalesce_machine_copies(&mut fixture.function);

    assert_eq!(stats, Default::default());
}

#[test]
fn machine_coalescer_rejects_old_carrier_use_after_next_definition() {
    let mut fixture = multi_block_carrier_fixture(MultiBlockCarrierShape::CarrierUsedAfterNext);

    let stats = coalesce_machine_copies(&mut fixture.function);

    assert_eq!(stats, Default::default());
}

#[test]
fn machine_coalescer_rejects_mixed_width_loop_carriers() {
    let mut fixture = multi_block_carrier_fixture(MultiBlockCarrierShape::Valid);
    let next = fixture
        .function
        .vregs
        .get_mut(fixture.next)
        .unwrap_or_else(|| panic!("missing next-value declaration"));
    next.ty = Some(MirType::Pointer {
        pointee: ScalarType::I32,
    });
    let carrier = fixture
        .function
        .vregs
        .get_mut(fixture.carrier)
        .unwrap_or_else(|| panic!("missing carrier declaration"));
    carrier.ty = Some(MirType::I32);

    let stats = coalesce_machine_copies(&mut fixture.function);

    assert_eq!(stats, Default::default());
}

#[test]
fn machine_coalescer_rejects_multi_defined_next_value() {
    let mut fixture = multi_block_carrier_fixture(MultiBlockCarrierShape::Valid);
    let left = fixture
        .function
        .blocks
        .get_mut(fixture.left)
        .unwrap_or_else(|| panic!("missing left block"));
    left.insts.insert(
        0,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Addiw),
            vec![
                MachineOperand::reg(MachineReg::virt(fixture.next)),
                MachineOperand::reg(MachineReg::virt(fixture.carrier)),
                MachineOperand::imm(2),
            ],
        ),
    );

    let stats = coalesce_machine_copies(&mut fixture.function);

    assert_eq!(stats, Default::default());
}

#[derive(Clone, Copy)]
enum PathCompleteCarrierShape {
    Valid,
    MissingPathDefinition,
    SecondDefinition,
    CarrierUseAfterDefinition,
    DelayedExitUse,
}

struct PathCompleteCarrierFixture {
    function: MachineFunction,
    left: MachineBlockId,
    latch: MachineBlockId,
    exit: MachineBlockId,
    carrier: MachineVRegId,
    next: MachineVRegId,
}

fn path_complete_carrier_fixture(shape: PathCompleteCarrierShape) -> PathCompleteCarrierFixture {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "path_complete_carrier");
    let entry = function.entry;
    let header = function.append_block(Some("header".to_string()));
    let left = function.append_block(Some("left".to_string()));
    let right = function.append_block(Some("right".to_string()));
    let right_define = function.append_block(Some("right.define".to_string()));
    let join = function.append_block(Some("join".to_string()));
    let latch = function.append_block(Some("latch".to_string()));
    let exit = function.append_block(Some("exit".to_string()));
    let post_exit = function.append_block(Some("post.exit".to_string()));
    let seed = function.add_vreg(RegClass::Int, Some(MirType::I32), Some("seed".to_string()));
    let predicate = function.add_vreg(
        RegClass::Int,
        Some(MirType::I32),
        Some("predicate".to_string()),
    );
    let limit = function.add_vreg(RegClass::Int, Some(MirType::I32), Some("limit".to_string()));
    let carrier = function.add_vreg(
        RegClass::Int,
        Some(MirType::I32),
        Some("carrier".to_string()),
    );
    let next = function.add_vreg(RegClass::Int, Some(MirType::I32), Some("next".to_string()));
    let sink = function.add_vreg(RegClass::Int, Some(MirType::I32), Some("sink".to_string()));

    for (vreg, value) in [(seed, 0), (predicate, 1), (limit, 8)] {
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                vec![
                    MachineOperand::reg(MachineReg::virt(vreg)),
                    MachineOperand::imm(value),
                ],
            ),
        );
    }
    function.append_inst(entry, machine_copy(carrier, seed));
    function.append_inst(entry, jump_to(header));

    function.append_inst(
        header,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Addw),
            vec![
                MachineOperand::reg(MachineReg::virt(sink)),
                MachineOperand::reg(MachineReg::virt(carrier)),
                MachineOperand::reg(MachineReg::virt(predicate)),
            ],
        ),
    );
    function.append_inst(
        header,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Beq),
            vec![
                MachineOperand::reg(MachineReg::virt(predicate)),
                MachineOperand::reg(MachineReg::virt(seed)),
                MachineOperand::block(left),
            ],
        ),
    );
    function.append_inst(header, jump_to(right));

    function.append_inst(
        left,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Addiw),
            vec![
                MachineOperand::reg(MachineReg::virt(next)),
                MachineOperand::reg(MachineReg::virt(carrier)),
                MachineOperand::imm(1),
            ],
        ),
    );
    if matches!(shape, PathCompleteCarrierShape::SecondDefinition) {
        function.append_inst(
            left,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Addiw),
                vec![
                    MachineOperand::reg(MachineReg::virt(next)),
                    MachineOperand::reg(MachineReg::virt(next)),
                    MachineOperand::imm(1),
                ],
            ),
        );
    }
    if matches!(shape, PathCompleteCarrierShape::CarrierUseAfterDefinition) {
        function.append_inst(
            left,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Addw),
                vec![
                    MachineOperand::reg(MachineReg::virt(sink)),
                    MachineOperand::reg(MachineReg::virt(carrier)),
                    MachineOperand::reg(MachineReg::virt(predicate)),
                ],
            ),
        );
    }
    function.append_inst(left, jump_to(join));

    if matches!(shape, PathCompleteCarrierShape::MissingPathDefinition) {
        function.append_inst(
            right,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Beq),
                vec![
                    MachineOperand::reg(MachineReg::virt(predicate)),
                    MachineOperand::reg(MachineReg::virt(seed)),
                    MachineOperand::block(right_define),
                ],
            ),
        );
        function.append_inst(right, jump_to(join));
        function.append_inst(right_define, machine_copy(next, carrier));
        function.append_inst(right_define, jump_to(join));
    } else {
        function.append_inst(right, machine_copy(next, carrier));
        function.append_inst(right, jump_to(join));
        function.append_inst(
            right_define,
            MachineInst::new(MachineOpcode::Pseudo(PseudoOpcode::Return), Vec::new()),
        );
    }

    function.append_inst(
        join,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Bge),
            vec![
                MachineOperand::reg(MachineReg::virt(predicate)),
                MachineOperand::reg(MachineReg::virt(limit)),
                MachineOperand::block(exit),
            ],
        ),
    );
    function.append_inst(join, jump_to(latch));
    function.append_inst(latch, machine_copy(carrier, next));
    function.append_inst(latch, jump_to(header));

    if matches!(shape, PathCompleteCarrierShape::DelayedExitUse) {
        function.append_inst(exit, jump_to(post_exit));
        function.append_inst(
            post_exit,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Addw),
                vec![
                    MachineOperand::reg(MachineReg::virt(sink)),
                    MachineOperand::reg(MachineReg::virt(next)),
                    MachineOperand::reg(MachineReg::virt(predicate)),
                ],
            ),
        );
        function.append_inst(
            post_exit,
            MachineInst::new(MachineOpcode::Pseudo(PseudoOpcode::Return), Vec::new()),
        );
    } else {
        function.append_inst(
            exit,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Addw),
                vec![
                    MachineOperand::reg(MachineReg::virt(sink)),
                    MachineOperand::reg(MachineReg::virt(next)),
                    MachineOperand::reg(MachineReg::virt(predicate)),
                ],
            ),
        );
        function.append_inst(
            exit,
            MachineInst::new(MachineOpcode::Pseudo(PseudoOpcode::Return), Vec::new()),
        );
        function.append_inst(
            post_exit,
            MachineInst::new(MachineOpcode::Pseudo(PseudoOpcode::Return), Vec::new()),
        );
    }

    PathCompleteCarrierFixture {
        function,
        left,
        latch,
        exit,
        carrier,
        next,
    }
}

#[test]
fn machine_coalescer_merges_path_complete_multi_definition_carrier() {
    let mut fixture = path_complete_carrier_fixture(PathCompleteCarrierShape::Valid);

    let stats = coalesce_machine_copies(&mut fixture.function);

    assert_eq!(stats.merged_pairs, 1);
    assert_eq!(stats.removed_copies, 2);
    let left = fixture
        .function
        .blocks
        .get(fixture.left)
        .unwrap_or_else(|| panic!("missing left update block"));
    assert!(matches!(
        left.insts.first().map(|inst| inst.operands.as_slice()),
        Some([
            MachineOperand::Reg(MachineReg::Virt(dst)),
            MachineOperand::Reg(MachineReg::Virt(src)),
            MachineOperand::Imm(1),
        ]) if dst == src && *dst == fixture.carrier
    ));
    let latch = fixture
        .function
        .blocks
        .get(fixture.latch)
        .unwrap_or_else(|| panic!("missing copy latch"));
    assert!(
        latch
            .insts
            .iter()
            .all(|inst| inst.opcode != MachineOpcode::Pseudo(PseudoOpcode::Copy))
    );
    let exit = fixture
        .function
        .blocks
        .get(fixture.exit)
        .unwrap_or_else(|| panic!("missing exit block"));
    assert!(exit.insts.iter().any(|inst| {
        inst.operands
            .iter()
            .any(|operand| *operand == MachineOperand::reg(MachineReg::virt(fixture.carrier)))
    }));
    assert!(exit.insts.iter().all(|inst| {
        inst.operands
            .iter()
            .all(|operand| *operand != MachineOperand::reg(MachineReg::virt(fixture.next)))
    }));
    verify_machine_function(&fixture.function).unwrap_or_else(|err| panic!("{err}"));
}

#[test]
fn machine_coalescer_rejects_multi_definition_web_with_missing_path_definition() {
    let mut fixture =
        path_complete_carrier_fixture(PathCompleteCarrierShape::MissingPathDefinition);

    let stats = coalesce_machine_copies(&mut fixture.function);

    assert_eq!(stats, Default::default());
}

#[test]
fn machine_coalescer_rejects_second_source_definition_on_one_path() {
    let mut fixture = path_complete_carrier_fixture(PathCompleteCarrierShape::SecondDefinition);

    let stats = coalesce_machine_copies(&mut fixture.function);

    assert_eq!(stats, Default::default());
}

#[test]
fn machine_coalescer_rejects_carrier_use_after_path_source_definition() {
    let mut fixture =
        path_complete_carrier_fixture(PathCompleteCarrierShape::CarrierUseAfterDefinition);

    let stats = coalesce_machine_copies(&mut fixture.function);

    assert_eq!(stats, Default::default());
}

#[test]
fn machine_coalescer_rejects_source_use_beyond_immediate_loop_exit() {
    let mut fixture = path_complete_carrier_fixture(PathCompleteCarrierShape::DelayedExitUse);

    let stats = coalesce_machine_copies(&mut fixture.function);

    assert_eq!(stats, Default::default());
}

#[test]
fn machine_coalescer_rejects_path_complete_carrier_across_call() {
    let mut fixture = path_complete_carrier_fixture(PathCompleteCarrierShape::Valid);
    let left = fixture
        .function
        .blocks
        .get_mut(fixture.left)
        .unwrap_or_else(|| panic!("missing left update block"));
    left.insts.insert(
        0,
        MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::Call),
            vec![MachineOperand::Symbol(SymbolId::from_raw(1))],
        ),
    );

    verify_machine_function(&fixture.function).unwrap_or_else(|err| panic!("{err}"));
    let stats = coalesce_machine_copies(&mut fixture.function);

    assert_eq!(stats, Default::default());
}

#[test]
fn machine_coalescer_rejects_path_complete_carrier_with_shared_exit() {
    let mut fixture = path_complete_carrier_fixture(PathCompleteCarrierShape::Valid);
    let entry = fixture.function.entry;
    let (seed_copy, header_jump) = {
        let entry_block = fixture
            .function
            .blocks
            .get_mut(entry)
            .unwrap_or_else(|| panic!("missing entry block"));
        let header_jump = entry_block
            .insts
            .pop()
            .unwrap_or_else(|| panic!("missing header jump"));
        let seed_copy = entry_block
            .insts
            .pop()
            .unwrap_or_else(|| panic!("missing carrier seed copy"));
        (seed_copy, header_jump)
    };
    let preheader = fixture
        .function
        .append_block(Some("dedicated.preheader".to_string()));
    // The loop still has a dedicated preheader, but its immediate exit is
    // also reachable directly from entry. Coalescing would otherwise expose
    // the loop-carried register value to an unrelated predecessor.
    fixture.function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Beq),
            vec![
                MachineOperand::reg(MachineReg::phys(ZERO)),
                MachineOperand::reg(MachineReg::phys(ZERO)),
                MachineOperand::block(fixture.exit),
            ],
        ),
    );
    fixture.function.append_inst(entry, jump_to(preheader));
    fixture.function.append_inst(preheader, seed_copy);
    fixture.function.append_inst(preheader, header_jump);

    verify_machine_function(&fixture.function).unwrap_or_else(|err| panic!("{err}"));
    let stats = coalesce_machine_copies(&mut fixture.function);

    assert_eq!(stats, Default::default());
}

#[test]
fn machine_coalescer_preserves_copy_with_implicit_register_effects() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "implicit_copy");
    let entry = function.entry;
    let source = function.add_vreg(RegClass::Int, None, Some("source".to_string()));
    let destination = function.add_vreg(RegClass::Int, None, Some("destination".to_string()));

    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
            vec![
                MachineOperand::reg(MachineReg::virt(source)),
                MachineOperand::imm(7),
            ],
        ),
    );
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::Copy),
            vec![
                MachineOperand::reg(MachineReg::virt(destination)),
                MachineOperand::reg(MachineReg::virt(source)),
            ],
        )
        .with_implicits(vec![A0], Vec::new()),
    );
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::Return),
            vec![MachineOperand::reg(MachineReg::virt(destination))],
        ),
    );

    let stats = coalesce_machine_copies(&mut function);

    assert_eq!(stats, Default::default());
    assert!(function.blocks.get(entry).is_some_and(|block| {
        block.insts.iter().any(|inst| {
            inst.opcode == MachineOpcode::Pseudo(PseudoOpcode::Copy) && inst.implicit_uses == [A0]
        })
    }));
}

fn jump_to(target: starlight_compiler::codegen::riscv::machine::MachineBlockId) -> MachineInst {
    MachineInst::new(
        MachineOpcode::Rv(RvOpcode::Jal),
        vec![
            MachineOperand::reg(MachineReg::phys(ZERO)),
            MachineOperand::block(target),
        ],
    )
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

fn has_nonzero_normalization_sltu(asm: &str) -> bool {
    asm.lines().any(|line| {
        let line = line.trim_start();
        line.starts_with("sltu ") && line.contains(", zero, ")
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
fn passes_overflow_float_args_through_remaining_integer_arg_regs() {
    let source = r#"
        float sum9(
            int seed,
            float f0, float f1, float f2, float f3, float f4,
            float f5, float f6, float f7, float f8, int values[]
        ) {
            return seed + f8 + values[0];
        }

        int main() {
            int values[1] = {7};
            return sum9(3, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, values);
        }
    "#;
    let program = match build_lir(source, CompileOptions::default()) {
        Ok(program) => program,
        Err(err) => panic!("{err}"),
    };
    let lower_named = |name: &str| {
        let function = program
            .functions
            .iter()
            .find(|function| {
                program
                    .symbols
                    .get(function.symbol)
                    .is_some_and(|symbol| symbol.name == name)
            })
            .unwrap_or_else(|| panic!("missing {name}"));
        lower_lir_function_to_machine(&program.symbols, function)
            .unwrap_or_else(|err| panic!("{err}"))
    };

    let caller = lower_named("main");
    let call = caller
        .blocks
        .iter()
        .flat_map(|(_, block)| &block.insts)
        .find(|inst| inst.is_call())
        .unwrap_or_else(|| panic!("missing call to sum9"));
    // Once fa0-fa7 are full, the psABI routes the ninth named float through
    // the integer convention. The leading integer owns a0, so the float and
    // following pointer consume a1 and a2 instead of restarting at a0.
    assert_eq!(caller.max_outgoing_arg_bytes, 0);
    assert!(call.implicit_uses.contains(&A0));
    assert!(call.implicit_uses.contains(&A1));
    assert!(call.implicit_uses.contains(&A2));
    let float_bits = caller
        .blocks
        .iter()
        .flat_map(|(_, block)| &block.insts)
        .find_map(|inst| {
            if inst.opcode != MachineOpcode::Rv(RvOpcode::FmvXW) {
                return None;
            }
            match inst.operands.first() {
                Some(MachineOperand::Reg(reg)) => Some(*reg),
                _ => None,
            }
        })
        .unwrap_or_else(|| panic!("missing float-to-integer bit move"));
    assert!(
        caller
            .blocks
            .iter()
            .any(|(_, block)| block.insts.iter().any(|inst| {
                inst.opcode == MachineOpcode::Pseudo(PseudoOpcode::ParallelCopy)
                    && inst.operands.chunks_exact(2).any(|pair| {
                        pair == [
                            MachineOperand::reg(MachineReg::phys(A1)),
                            MachineOperand::reg(float_bits),
                        ]
                    })
            }))
    );

    let callee = lower_named("sum9");
    let captured_float_bits = callee.blocks.iter().find_map(|(_, block)| {
        block.insts.iter().find_map(|inst| {
            if inst.opcode != MachineOpcode::Pseudo(PseudoOpcode::ParallelCopy) {
                return None;
            }
            inst.operands.chunks_exact(2).find_map(|pair| match pair {
                [MachineOperand::Reg(dst), MachineOperand::Reg(src)]
                    if *src == MachineReg::phys(A1) =>
                {
                    Some(*dst)
                }
                _ => None,
            })
        })
    });
    let Some(captured_float_bits) = captured_float_bits else {
        panic!("missing integer-register float parameter capture");
    };
    assert!(
        callee
            .blocks
            .iter()
            .any(|(_, block)| block.insts.iter().any(|inst| {
                inst.opcode == MachineOpcode::Rv(RvOpcode::FmvWX)
                    && inst.operands.get(1) == Some(&MachineOperand::reg(captured_float_bits))
            }))
    );
}

#[test]
fn shares_stack_slots_after_both_abi_arg_register_banks_are_full() {
    let source = r#"
        float exhausted(
            int i0, int i1, int i2, int i3, int i4, int i5, int i6, int i7,
            float f0, float f1, float f2, float f3, float f4,
            float f5, float f6, float f7, float f8, int tail
        ) {
            return f8 + tail;
        }

        int main() {
            return exhausted(
                0, 1, 2, 3, 4, 5, 6, 7,
                0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9
            );
        }
    "#;
    let program = match build_lir(source, CompileOptions::default()) {
        Ok(program) => program,
        Err(err) => panic!("{err}"),
    };
    let function = program
        .functions
        .iter()
        .find(|function| {
            program
                .symbols
                .get(function.symbol)
                .is_some_and(|symbol| symbol.name == "main")
        })
        .unwrap_or_else(|| panic!("missing main"));
    let caller = lower_lir_function_to_machine(&program.symbols, function)
        .unwrap_or_else(|err| panic!("{err}"));

    let stack_stores = caller
        .blocks
        .iter()
        .flat_map(|(_, block)| &block.insts)
        .filter(|inst| {
            matches!(inst.opcode, MachineOpcode::Rv(RvOpcode::Fsw | RvOpcode::Sd))
                && inst.operands.get(1)
                    == Some(&MachineOperand::reg(MachineReg::phys(
                        starlight_compiler::codegen::riscv::machine::target::SP,
                    )))
        })
        .collect::<Vec<_>>();
    // The ninth float and trailing integer share the psABI stack sequence at
    // 0(sp) and 8(sp); two XLEN slots already satisfy the 16-byte call alignment.
    assert_eq!(caller.max_outgoing_arg_bytes, 16);
    assert_eq!(stack_stores.len(), 2);
    assert_eq!(stack_stores[0].opcode, MachineOpcode::Rv(RvOpcode::Fsw));
    assert_eq!(
        stack_stores[0].operands.get(2),
        Some(&MachineOperand::imm(0))
    );
    assert_eq!(stack_stores[1].opcode, MachineOpcode::Rv(RvOpcode::Sd));
    assert_eq!(
        stack_stores[1].operands.get(2),
        Some(&MachineOperand::imm(8))
    );

    let callee_function = program
        .functions
        .iter()
        .find(|function| {
            program
                .symbols
                .get(function.symbol)
                .is_some_and(|symbol| symbol.name == "exhausted")
        })
        .unwrap_or_else(|| panic!("missing exhausted"));
    let callee = lower_lir_function_to_machine(&program.symbols, callee_function)
        .unwrap_or_else(|err| panic!("{err}"));
    let stack_loads = callee
        .blocks
        .iter()
        .flat_map(|(_, block)| &block.insts)
        .filter(|inst| {
            matches!(inst.opcode, MachineOpcode::Rv(RvOpcode::Flw | RvOpcode::Ld))
                && inst.operands.get(1) == Some(&MachineOperand::reg(MachineReg::phys(S0)))
        })
        .collect::<Vec<_>>();
    // Callee classification must mirror the caller's shared stack cursor.
    assert_eq!(stack_loads.len(), 2);
    assert_eq!(stack_loads[0].opcode, MachineOpcode::Rv(RvOpcode::Flw));
    assert_eq!(
        stack_loads[0].operands.get(2),
        Some(&MachineOperand::imm(0))
    );
    assert_eq!(stack_loads[1].opcode, MachineOpcode::Rv(RvOpcode::Ld));
    assert_eq!(
        stack_loads[1].operands.get(2),
        Some(&MachineOperand::imm(8))
    );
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
fn lowers_i32_zero_minus_value_with_zero_register() {
    let asm = optimized_lir_asm(
        r#"
        int main() {
            int value = getint();
            return 0 - value;
        }
        "#,
    );
    let has_zero_lhs = asm.lines().map(str::trim).any(|line| {
        line.starts_with("subw ")
            && line
                .split(',')
                .nth(1)
                .is_some_and(|operand| operand.trim() == "zero")
    });
    assert!(has_zero_lhs, "expected subw to read x0 directly:\n{asm}");
}

#[test]
fn lowers_positive_float_zero_without_integer_materialization() {
    let asm = optimized_lir_asm(
        r#"
        int main() {
            putfloat(0.0);
            return 0;
        }
        "#,
    );
    assert!(asm.contains("\tfmv.w.x fa0, zero"), "{asm}");
}

#[test]
fn preserves_negative_float_zero_bits() {
    let asm = optimized_lir_asm(
        r#"
        int main() {
            putfloat(-0.0);
            return 0;
        }
        "#,
    );
    assert!(asm.contains(", -2147483648"), "{asm}");
    assert!(!asm.contains("\tfmv.w.x fa0, zero"), "{asm}");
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
fn machine_frame_plan_rejects_framed_unframed_reconvergence() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let entry = function.entry;
    let early = function.append_block(Some("early".to_string()));
    let framed = function.append_block(Some("framed".to_string()));
    let join = function.append_block(Some("join".to_string()));

    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Beq),
            vec![
                MachineOperand::reg(MachineReg::phys(A0)),
                MachineOperand::reg(MachineReg::phys(ZERO)),
                MachineOperand::block(early),
            ],
        ),
    );
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Jal),
            vec![
                MachineOperand::reg(MachineReg::phys(ZERO)),
                MachineOperand::block(framed),
            ],
        ),
    );
    for block in [early, framed] {
        if block == framed {
            function.append_inst(
                block,
                MachineInst::new(
                    MachineOpcode::Pseudo(PseudoOpcode::Call),
                    vec![MachineOperand::Symbol(SymbolId::from_raw(1))],
                ),
            );
        }
        function.append_inst(
            block,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Jal),
                vec![
                    MachineOperand::reg(MachineReg::phys(ZERO)),
                    MachineOperand::block(join),
                ],
            ),
        );
    }
    function.append_inst(
        join,
        MachineInst::new(MachineOpcode::Pseudo(PseudoOpcode::Return), vec![]),
    );

    // The shared return can be reached both with and without a frame. A single
    // epilogue classification is therefore impossible, so entry framing is
    // the only legal plan.
    assert_eq!(plan_machine_frame(&function), MachineFramePlan::Entry);
}

#[test]
fn machine_frame_plan_rejects_sparse_switch_edge_bypassing_gate() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let entry = function.entry;
    let early = function.append_block(Some("early".to_string()));
    let gate = function.append_block(Some("gate".to_string()));
    let framed_return = function.append_block(Some("framed_return".to_string()));

    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
            vec![
                MachineOperand::reg(MachineReg::phys(T0)),
                MachineOperand::imm(0),
            ],
        ),
    );
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Beq),
            vec![
                MachineOperand::reg(MachineReg::phys(A0)),
                MachineOperand::reg(MachineReg::phys(T0)),
                MachineOperand::block(framed_return),
            ],
        ),
    );
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
            vec![
                MachineOperand::reg(MachineReg::phys(T1)),
                MachineOperand::imm(1),
            ],
        ),
    );
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Beq),
            vec![
                MachineOperand::reg(MachineReg::phys(A0)),
                MachineOperand::reg(MachineReg::phys(T1)),
                MachineOperand::block(early),
            ],
        ),
    );
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Jal),
            vec![
                MachineOperand::reg(MachineReg::phys(ZERO)),
                MachineOperand::block(gate),
            ],
        ),
    );
    function.append_inst(
        early,
        MachineInst::new(MachineOpcode::Pseudo(PseudoOpcode::Return), vec![]),
    );
    function.append_inst(
        gate,
        MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::Call),
            vec![MachineOperand::Symbol(SymbolId::from_raw(1))],
        ),
    );
    function.append_inst(
        gate,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Jal),
            vec![
                MachineOperand::reg(MachineReg::phys(ZERO)),
                MachineOperand::block(framed_return),
            ],
        ),
    );
    function.append_inst(
        framed_return,
        MachineInst::new(MachineOpcode::Pseudo(PseudoOpcode::Return), vec![]),
    );

    // The first switch edge jumps directly to the return that the trailing-edge
    // CFG would classify as framed, bypassing `gate` and its prologue. Reject
    // shrink wrapping until liveness, RA, and frame planning share all edges.
    assert_eq!(plan_machine_frame(&function), MachineFramePlan::Entry);
}

#[test]
fn machine_frame_plan_rejects_callee_saved_guard_state() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let entry = function.entry;
    let early = function.append_block(Some("early".to_string()));
    let framed = function.append_block(Some("framed".to_string()));

    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::Copy),
            vec![
                MachineOperand::reg(MachineReg::phys(S1)),
                MachineOperand::reg(MachineReg::phys(A0)),
            ],
        ),
    );
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Beq),
            vec![
                MachineOperand::reg(MachineReg::phys(A0)),
                MachineOperand::reg(MachineReg::phys(ZERO)),
                MachineOperand::block(early),
            ],
        ),
    );
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Jal),
            vec![
                MachineOperand::reg(MachineReg::phys(ZERO)),
                MachineOperand::block(framed),
            ],
        ),
    );
    function.append_inst(
        early,
        MachineInst::new(MachineOpcode::Pseudo(PseudoOpcode::Return), vec![]),
    );
    function.append_inst(
        framed,
        MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::Call),
            vec![MachineOperand::Symbol(SymbolId::from_raw(1))],
        ),
    );
    function.append_inst(
        framed,
        MachineInst::new(MachineOpcode::Pseudo(PseudoOpcode::Return), vec![]),
    );

    // Modifying s1 before the guard already requires a save on the early path.
    assert_eq!(plan_machine_frame(&function), MachineFramePlan::Entry);
}

#[test]
fn machine_frame_plan_rejects_indirect_exit_from_framed_region() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let entry = function.entry;
    let early = function.append_block(Some("early".to_string()));
    let framed = function.append_block(Some("framed".to_string()));

    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Beq),
            vec![
                MachineOperand::reg(MachineReg::phys(A0)),
                MachineOperand::reg(MachineReg::phys(ZERO)),
                MachineOperand::block(early),
            ],
        ),
    );
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Jal),
            vec![
                MachineOperand::reg(MachineReg::phys(ZERO)),
                MachineOperand::block(framed),
            ],
        ),
    );
    function.append_inst(
        early,
        MachineInst::new(MachineOpcode::Pseudo(PseudoOpcode::Return), vec![]),
    );
    function.append_inst(
        framed,
        MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::Call),
            vec![MachineOperand::Symbol(SymbolId::from_raw(1))],
        ),
    );
    function.append_inst(
        framed,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Jalr),
            vec![
                MachineOperand::reg(MachineReg::phys(ZERO)),
                MachineOperand::reg(MachineReg::phys(A0)),
                MachineOperand::imm(0),
            ],
        ),
    );

    // Machine CFG has no explicit successor for JALR, and the emitter cannot
    // insert an epilogue on an unknown target. Entry framing is the only plan
    // that preserves stack restoration for this exit.
    assert_eq!(plan_machine_frame(&function), MachineFramePlan::Entry);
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
    assert!(asm.contains("srliw"));
    assert!(asm.contains("andi"));
    assert!(asm.contains("subw"));
    assert!(!asm.contains("slliw"));
    assert!(!asm.contains("divw"));
    assert!(!asm.contains("remw"));
}

#[test]
fn strength_reduces_signed_div_rem_by_positive_constants() {
    let asm = lir_asm(
        r#"
        int main() {
            int x = getint();
            return x / 5 + x % 7 + x % 50 + x % 100;
        }
        "#,
    );
    assert!(asm.contains("\tmul ") || asm.contains("\tmulw "), "{asm}");
    assert!(!asm.contains("\tdivw "), "{asm}");
    assert!(!asm.contains("\tremw "), "{asm}");
}

#[test]
fn sign_extends_negative_i32_magic_multiplier() {
    let asm = lir_asm(
        r#"
        int main() {
            int x = getint();
            return x % 3724;
        }
        "#,
    );
    assert!(
        asm.lines().any(|line| line.trim_start().starts_with("li ")
            && line.trim_end().ends_with(", -1932965947")),
        "{asm}"
    );
    assert!(!asm.contains(", 2362001349"), "{asm}");
}

#[test]
fn keeps_uncovered_signed_divisors_on_the_hardware_path() {
    let asm = lir_asm(
        r#"
        int main() {
            int x = getint();
            int divisor = getint();
            return x / divisor + x / -1 + x % -5;
        }
        "#,
    );
    assert!(asm.contains("\tdivw "), "{asm}");
    assert!(asm.contains("\tremw "), "{asm}");
}

#[test]
fn keeps_negative_power_of_two_divisors_on_the_hardware_path() {
    let asm = lir_asm(
        r#"
        int main() {
            int x = getint();
            return x / -8 + x % -8;
        }
        "#,
    );
    assert_eq!(asm.matches("\tdivw ").count(), 1, "{asm}");
    assert_eq!(asm.matches("\tremw ").count(), 1, "{asm}");
    assert!(!asm.contains("srliw"), "{asm}");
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
fn h1_exact_even_edge_emits_one_shift_without_word_spills() {
    let asm = optimized_lir_asm(include_str!("../Test_Cases/performance/h-1-01.sy"));
    let lines = asm.lines().map(str::trim).collect::<Vec<_>>();
    let exact_div_shifts = lines
        .iter()
        .filter(|line| line.starts_with("sraiw ") && line.ends_with(", 1"))
        .count();

    // The even edge proves n % 2 == 0. Its signed n/2 therefore needs only
    // the final arithmetic shift, not sign extraction, bias, add, and shift.
    assert_eq!(exact_div_shifts, 1, "{asm}");
    assert!(
        !lines
            .iter()
            .any(|line| line.starts_with("sraiw ") && line.ends_with(", 31")),
        "legacy signed-division bias sequence remains:\n{asm}"
    );
    assert!(
        !lines.iter().any(|line| {
            (line.starts_with("lw ") || line.starts_with("sw "))
                && (line.contains("(sp)") || line.contains("(s0)"))
        }),
        "the shorter recurrence must not introduce an i32 frame spill:\n{asm}"
    );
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
fn uses_shift_bias_without_large_power_of_two_masks() {
    let asm = lir_asm(
        r#"
        int main() {
            int x = getint();
            return x / 131072 + x % 1073741824;
        }
        "#,
    );
    let lines = asm.lines().map(str::trim).collect::<Vec<_>>();
    assert!(
        lines
            .iter()
            .any(|line| line.starts_with("srliw ") && line.ends_with(", 15")),
        "{asm}"
    );
    assert!(
        lines
            .iter()
            .any(|line| line.starts_with("srliw ") && line.ends_with(", 2")),
        "{asm}"
    );
    assert!(!asm.contains("131071"), "{asm}");
    assert!(!asm.contains("1073741823"), "{asm}");
    assert!(!asm.contains("\tand "), "{asm}");
}

#[test]
fn strength_reduces_small_signed_remainder_mask_without_quotient_shift() {
    let asm = lir_asm(
        r#"
        int main() {
            int x = getint();
            return x % 256;
        }
        "#,
    );
    let lines = asm.lines().map(str::trim).collect::<Vec<_>>();
    assert!(
        lines
            .iter()
            .any(|line| line.starts_with("srliw ") && line.ends_with(", 24")),
        "{asm}"
    );
    assert!(
        lines
            .iter()
            .any(|line| line.starts_with("andi ") && line.ends_with(", 255")),
        "{asm}"
    );
    assert!(asm.contains("\tsubw "), "{asm}");
    assert!(!asm.contains("slliw"), "{asm}");
    assert!(!asm.contains("remw"), "{asm}");
}

#[test]
fn signed_remainder_power_of_two_respects_andi_mask_boundary() {
    let asm = lir_asm(
        r#"
        int main() {
            int x = getint();
            return x % 2048 + x % 4096;
        }
        "#,
    );
    let lines = asm.lines().map(str::trim).collect::<Vec<_>>();
    assert!(
        lines
            .iter()
            .any(|line| line.starts_with("andi ") && line.ends_with(", 2047")),
        "{asm}"
    );
    assert_eq!(
        lines
            .iter()
            .filter(|line| line.starts_with("slliw ") && line.ends_with(", 12"))
            .count(),
        1,
        "{asm}"
    );
    assert!(!asm.contains("4095"), "{asm}");
    assert!(!asm.contains("remw"), "{asm}");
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
fn folds_post_schedule_frame_address_and_zero_store() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let entry = function.entry;
    let slot = function.add_frame_object(4, 4, Some("local".to_string()));
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
            vec![
                MachineOperand::reg(MachineReg::phys(A0)),
                MachineOperand::imm(0),
            ],
        ),
    );
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::FrameAddress),
            vec![
                MachineOperand::reg(MachineReg::phys(T0)),
                MachineOperand::FrameIndex(slot),
            ],
        ),
    );
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Sw),
            vec![
                MachineOperand::reg(MachineReg::phys(A0)),
                MachineOperand::reg(MachineReg::phys(T0)),
                MachineOperand::imm(0),
            ],
        ),
    );

    assert_eq!(finalize_machine_frame_operands(&mut function), 1);
    let stats = fold_post_schedule_physical_identities(&mut function);
    let block = function.blocks.get(entry).unwrap();
    assert_eq!(stats.physical_address_offsets_folded, 1);
    assert_eq!(stats.physical_zero_stores_folded, 1);
    assert_eq!(block.insts.len(), 1);
    assert_eq!(block.insts[0].opcode, MachineOpcode::Rv(RvOpcode::Sw));
    assert_eq!(
        block.insts[0].operands,
        vec![
            MachineOperand::reg(MachineReg::phys(ZERO)),
            MachineOperand::reg(MachineReg::phys(S0)),
            MachineOperand::imm(-20),
        ]
    );
}

#[test]
fn folds_post_schedule_producers_across_independent_instructions() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let entry = function.entry;
    for inst in [
        MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
            vec![
                MachineOperand::reg(MachineReg::phys(A0)),
                MachineOperand::imm(0),
            ],
        ),
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Addiw),
            vec![
                MachineOperand::reg(MachineReg::phys(A1)),
                MachineOperand::reg(MachineReg::phys(A1)),
                MachineOperand::imm(1),
            ],
        ),
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Sw),
            vec![
                MachineOperand::reg(MachineReg::phys(A0)),
                MachineOperand::reg(MachineReg::phys(T0)),
                MachineOperand::imm(0),
            ],
        ),
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Addi),
            vec![
                MachineOperand::reg(MachineReg::phys(T1)),
                MachineOperand::reg(MachineReg::phys(S0)),
                MachineOperand::imm(-168),
            ],
        ),
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Addw),
            vec![
                MachineOperand::reg(MachineReg::phys(A2)),
                MachineOperand::reg(MachineReg::phys(A3)),
                MachineOperand::reg(MachineReg::phys(A4)),
            ],
        ),
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Sw),
            vec![
                MachineOperand::reg(MachineReg::phys(A2)),
                MachineOperand::reg(MachineReg::phys(T1)),
                MachineOperand::imm(4),
            ],
        ),
    ] {
        function.append_inst(entry, inst);
    }

    let stats = fold_post_schedule_physical_identities(&mut function);
    let block = function.blocks.get(entry).unwrap();
    assert_eq!(stats.physical_zero_stores_folded, 1);
    assert_eq!(stats.physical_address_offsets_folded, 1);
    assert_eq!(block.insts.len(), 4);
    assert_eq!(
        block.insts[1].operands,
        vec![
            MachineOperand::reg(MachineReg::phys(ZERO)),
            MachineOperand::reg(MachineReg::phys(T0)),
            MachineOperand::imm(0),
        ]
    );
    assert_eq!(
        block.insts[3].operands,
        vec![
            MachineOperand::reg(MachineReg::phys(A2)),
            MachineOperand::reg(MachineReg::phys(S0)),
            MachineOperand::imm(-164),
        ]
    );
}

#[test]
fn delayed_post_schedule_folds_track_intervening_defs_uses_and_calls() {
    let mut base_redefined = MachineFunction::new(SymbolId::from_raw(0), "base_redefined");
    let entry = base_redefined.entry;
    for inst in [
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Addi),
            vec![
                MachineOperand::reg(MachineReg::phys(T0)),
                MachineOperand::reg(MachineReg::phys(A0)),
                MachineOperand::imm(4),
            ],
        ),
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Addiw),
            vec![
                MachineOperand::reg(MachineReg::phys(A0)),
                MachineOperand::reg(MachineReg::phys(A1)),
                MachineOperand::imm(1),
            ],
        ),
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Lw),
            vec![
                MachineOperand::reg(MachineReg::phys(A2)),
                MachineOperand::reg(MachineReg::phys(T0)),
                MachineOperand::imm(0),
            ],
        ),
    ] {
        base_redefined.append_inst(entry, inst);
    }
    let stats = fold_post_schedule_physical_identities(&mut base_redefined);
    assert_eq!(stats.physical_address_offsets_folded, 0);
    assert_eq!(base_redefined.blocks.get(entry).unwrap().insts.len(), 3);

    let mut zero_used = MachineFunction::new(SymbolId::from_raw(0), "zero_used");
    let entry = zero_used.entry;
    for inst in [
        MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
            vec![
                MachineOperand::reg(MachineReg::phys(A0)),
                MachineOperand::imm(0),
            ],
        ),
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Addiw),
            vec![
                MachineOperand::reg(MachineReg::phys(A1)),
                MachineOperand::reg(MachineReg::phys(A0)),
                MachineOperand::imm(1),
            ],
        ),
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Sw),
            vec![
                MachineOperand::reg(MachineReg::phys(A0)),
                MachineOperand::reg(MachineReg::phys(T0)),
                MachineOperand::imm(0),
            ],
        ),
    ] {
        zero_used.append_inst(entry, inst);
    }
    let stats = fold_post_schedule_physical_identities(&mut zero_used);
    assert_eq!(stats.physical_zero_stores_folded, 0);
    assert_eq!(zero_used.blocks.get(entry).unwrap().insts.len(), 3);

    let mut call_boundary = MachineFunction::new(SymbolId::from_raw(0), "call_boundary");
    let entry = call_boundary.entry;
    for inst in [
        MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
            vec![
                MachineOperand::reg(MachineReg::phys(A0)),
                MachineOperand::imm(0),
            ],
        ),
        MachineInst::new(MachineOpcode::Pseudo(PseudoOpcode::Call), Vec::new()),
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Sw),
            vec![
                MachineOperand::reg(MachineReg::phys(A0)),
                MachineOperand::reg(MachineReg::phys(T0)),
                MachineOperand::imm(0),
            ],
        ),
    ] {
        call_boundary.append_inst(entry, inst);
    }
    let stats = fold_post_schedule_physical_identities(&mut call_boundary);
    assert_eq!(stats.physical_zero_stores_folded, 0);
    assert_eq!(call_boundary.blocks.get(entry).unwrap().insts.len(), 3);
}

#[test]
fn post_schedule_effect_barriers_stop_zero_store_scan() {
    let barriers = [
        MachineInst::new(MachineOpcode::Rv(RvOpcode::Fence), Vec::new()),
        MachineInst::new(MachineOpcode::Rv(RvOpcode::FenceI), Vec::new()),
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Csrrw),
            vec![
                MachineOperand::reg(MachineReg::phys(A2)),
                MachineOperand::imm(0x300),
                MachineOperand::reg(MachineReg::phys(A3)),
            ],
        ),
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::AmoAddW),
            vec![
                MachineOperand::reg(MachineReg::phys(A2)),
                MachineOperand::reg(MachineReg::phys(A3)),
                MachineOperand::reg(MachineReg::phys(A4)),
            ],
        ),
    ];

    for barrier in barriers {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "effect_barrier");
        let entry = function.entry;
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
                vec![
                    MachineOperand::reg(MachineReg::phys(A0)),
                    MachineOperand::imm(0),
                ],
            ),
        );
        function.append_inst(entry, barrier.clone());
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Sw),
                vec![
                    MachineOperand::reg(MachineReg::phys(A0)),
                    MachineOperand::reg(MachineReg::phys(T0)),
                    MachineOperand::imm(0),
                ],
            ),
        );

        let stats = fold_post_schedule_physical_identities(&mut function);
        assert_eq!(
            stats.physical_zero_stores_folded, 0,
            "scan crossed {:?}",
            barrier.opcode
        );
        assert_eq!(function.blocks.get(entry).unwrap().insts.len(), 3);
    }
}

#[test]
fn post_schedule_fence_stops_address_offset_scan() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "fence_address");
    let entry = function.entry;
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Addi),
            vec![
                MachineOperand::reg(MachineReg::phys(T0)),
                MachineOperand::reg(MachineReg::phys(A0)),
                MachineOperand::imm(4),
            ],
        ),
    );
    function.append_inst(
        entry,
        MachineInst::new(MachineOpcode::Rv(RvOpcode::Fence), Vec::new()),
    );
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Lw),
            vec![
                MachineOperand::reg(MachineReg::phys(A1)),
                MachineOperand::reg(MachineReg::phys(T0)),
                MachineOperand::imm(0),
            ],
        ),
    );

    let stats = fold_post_schedule_physical_identities(&mut function);
    assert_eq!(stats.physical_address_offsets_folded, 0);
    assert_eq!(function.blocks.get(entry).unwrap().insts.len(), 3);
}

#[test]
fn physical_copy_fold_does_not_scan_across_fence() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "fence_copy");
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
        MachineInst::new(MachineOpcode::Rv(RvOpcode::Fence), Vec::new()),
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

    let stats = fold_physical_producer_copies(&mut function);
    assert_eq!(stats.physical_producer_copies_folded, 0);
    assert_eq!(function.blocks.get(entry).unwrap().insts.len(), 3);
}

#[test]
fn post_schedule_fence_invalidates_redundant_expression_facts() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "fence_expression");
    let entry = function.entry;
    let expression = MachineInst::new(
        MachineOpcode::Rv(RvOpcode::Addiw),
        vec![
            MachineOperand::reg(MachineReg::phys(T0)),
            MachineOperand::reg(MachineReg::phys(A0)),
            MachineOperand::imm(1),
        ],
    );
    function.append_inst(entry, expression.clone());
    function.append_inst(
        entry,
        MachineInst::new(MachineOpcode::Rv(RvOpcode::Fence), Vec::new()),
    );
    function.append_inst(entry, expression);

    let stats = fold_post_schedule_physical_identities(&mut function);
    assert_eq!(stats.physical_redundant_expressions_folded, 0);
    assert_eq!(function.blocks.get(entry).unwrap().insts.len(), 3);
}

#[test]
fn delayed_post_schedule_address_fold_rejects_architectural_and_encoding_hazards() {
    let cases = [
        (
            ZERO,
            A0,
            4,
            A1,
            ZERO,
            0,
            "x0 destination does not retain the computed address",
        ),
        (
            T0,
            A0,
            2047,
            A1,
            T0,
            4,
            "combined displacement does not fit an I-type immediate",
        ),
        (
            T0,
            A0,
            4,
            T0,
            T0,
            0,
            "store value aliases the address temporary",
        ),
        (
            S1,
            A0,
            4,
            A1,
            S1,
            0,
            "callee-saved destinations preserve the finalized frame contract",
        ),
    ];
    for (address, base, displacement, value, memory_base, offset, reason) in cases {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), reason);
        let entry = function.entry;
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Addi),
                vec![
                    MachineOperand::reg(MachineReg::phys(address)),
                    MachineOperand::reg(MachineReg::phys(base)),
                    MachineOperand::imm(displacement),
                ],
            ),
        );
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Addiw),
                vec![
                    MachineOperand::reg(MachineReg::phys(A3)),
                    MachineOperand::reg(MachineReg::phys(A3)),
                    MachineOperand::imm(1),
                ],
            ),
        );
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Sw),
                vec![
                    MachineOperand::reg(MachineReg::phys(value)),
                    MachineOperand::reg(MachineReg::phys(memory_base)),
                    MachineOperand::imm(offset),
                ],
            ),
        );

        let stats = fold_post_schedule_physical_identities(&mut function);
        assert_eq!(stats.physical_address_offsets_folded, 0, "{reason}");
        assert_eq!(
            function.blocks.get(entry).unwrap().insts.len(),
            3,
            "{reason}"
        );
    }
}

#[test]
fn folds_repeated_post_schedule_integer_expression() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let entry = function.entry;
    for opcode in [RvOpcode::Slliw, RvOpcode::Addiw, RvOpcode::Slliw] {
        let operands = if opcode == RvOpcode::Slliw {
            vec![
                MachineOperand::reg(MachineReg::phys(A1)),
                MachineOperand::reg(MachineReg::phys(A0)),
                MachineOperand::imm(12),
            ]
        } else {
            vec![
                MachineOperand::reg(MachineReg::phys(A2)),
                MachineOperand::reg(MachineReg::phys(A2)),
                MachineOperand::imm(1),
            ]
        };
        function.append_inst(entry, MachineInst::new(MachineOpcode::Rv(opcode), operands));
    }

    let stats = fold_post_schedule_physical_identities(&mut function);
    let block = function.blocks.get(entry).unwrap();
    assert_eq!(stats.physical_redundant_expressions_folded, 1);
    assert_eq!(block.insts.len(), 2);
    assert_eq!(block.insts[0].opcode, MachineOpcode::Rv(RvOpcode::Slliw));
    assert_eq!(block.insts[1].opcode, MachineOpcode::Rv(RvOpcode::Addiw));
}

#[test]
fn post_schedule_expression_fold_tracks_source_and_destination_redefinitions() {
    let mut source_redefined = MachineFunction::new(SymbolId::from_raw(0), "source_redefined");
    let entry = source_redefined.entry;
    for (opcode, destination, source, immediate) in [
        (RvOpcode::Slliw, A1, A0, 12),
        (RvOpcode::Addiw, A0, A2, 1),
        (RvOpcode::Slliw, A1, A0, 12),
    ] {
        source_redefined.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Rv(opcode),
                vec![
                    MachineOperand::reg(MachineReg::phys(destination)),
                    MachineOperand::reg(MachineReg::phys(source)),
                    MachineOperand::imm(immediate),
                ],
            ),
        );
    }
    let stats = fold_post_schedule_physical_identities(&mut source_redefined);
    assert_eq!(stats.physical_redundant_expressions_folded, 0);
    assert_eq!(source_redefined.blocks.get(entry).unwrap().insts.len(), 3);

    let mut destination_redefined =
        MachineFunction::new(SymbolId::from_raw(0), "destination_redefined");
    let entry = destination_redefined.entry;
    for (opcode, destination, source, immediate) in [
        (RvOpcode::Slliw, A1, A0, 12),
        (RvOpcode::Addiw, A1, A2, 1),
        (RvOpcode::Slliw, A1, A0, 12),
    ] {
        destination_redefined.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Rv(opcode),
                vec![
                    MachineOperand::reg(MachineReg::phys(destination)),
                    MachineOperand::reg(MachineReg::phys(source)),
                    MachineOperand::imm(immediate),
                ],
            ),
        );
    }
    let stats = fold_post_schedule_physical_identities(&mut destination_redefined);
    assert_eq!(stats.physical_redundant_expressions_folded, 0);
    assert_eq!(
        destination_redefined.blocks.get(entry).unwrap().insts.len(),
        3
    );
}

#[test]
fn post_schedule_expression_fold_rejects_rmw_memory_fp_and_implicit_effects() {
    let cases = [
        (
            RvOpcode::Addiw,
            vec![
                MachineOperand::reg(MachineReg::phys(A0)),
                MachineOperand::reg(MachineReg::phys(A0)),
                MachineOperand::imm(1),
            ],
        ),
        (
            RvOpcode::Lw,
            vec![
                MachineOperand::reg(MachineReg::phys(A1)),
                MachineOperand::reg(MachineReg::phys(A0)),
                MachineOperand::imm(0),
            ],
        ),
        (
            RvOpcode::FaddS,
            vec![
                MachineOperand::reg(MachineReg::phys(FA0)),
                MachineOperand::reg(MachineReg::phys(FA1)),
                MachineOperand::reg(MachineReg::phys(FA2)),
            ],
        ),
    ];
    for (opcode, operands) in cases {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), opcode.mnemonic());
        let entry = function.entry;
        function.append_inst(
            entry,
            MachineInst::new(MachineOpcode::Rv(opcode), operands.clone()),
        );
        function.append_inst(entry, MachineInst::new(MachineOpcode::Rv(opcode), operands));
        let stats = fold_post_schedule_physical_identities(&mut function);
        assert_eq!(stats.physical_redundant_expressions_folded, 0);
        assert_eq!(
            function.blocks.get(entry).unwrap().insts.len(),
            2,
            "{} must not be folded",
            opcode.mnemonic()
        );
    }

    let mut implicit = MachineFunction::new(SymbolId::from_raw(0), "implicit");
    let entry = implicit.entry;
    let operands = vec![
        MachineOperand::reg(MachineReg::phys(A1)),
        MachineOperand::reg(MachineReg::phys(A0)),
        MachineOperand::imm(12),
    ];
    implicit.append_inst(
        entry,
        MachineInst::new(MachineOpcode::Rv(RvOpcode::Slliw), operands.clone()),
    );
    implicit.append_inst(
        entry,
        MachineInst::new(MachineOpcode::Rv(RvOpcode::Slliw), operands)
            .with_implicits(vec![T0], Vec::new()),
    );
    let stats = fold_post_schedule_physical_identities(&mut implicit);
    assert_eq!(stats.physical_redundant_expressions_folded, 0);
    assert_eq!(implicit.blocks.get(entry).unwrap().insts.len(), 2);

    let mut call = MachineFunction::new(SymbolId::from_raw(0), "call");
    let entry = call.entry;
    let operands = vec![
        MachineOperand::reg(MachineReg::phys(A1)),
        MachineOperand::reg(MachineReg::phys(A0)),
        MachineOperand::imm(12),
    ];
    call.append_inst(
        entry,
        MachineInst::new(MachineOpcode::Rv(RvOpcode::Slliw), operands.clone()),
    );
    call.append_inst(
        entry,
        MachineInst::new(MachineOpcode::Pseudo(PseudoOpcode::Call), Vec::new()),
    );
    call.append_inst(
        entry,
        MachineInst::new(MachineOpcode::Rv(RvOpcode::Slliw), operands),
    );
    let stats = fold_post_schedule_physical_identities(&mut call);
    assert_eq!(stats.physical_redundant_expressions_folded, 0);
    assert_eq!(call.blocks.get(entry).unwrap().insts.len(), 3);
}

#[test]
fn post_schedule_address_fold_keeps_live_address_register() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let entry = function.entry;
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Addi),
            vec![
                MachineOperand::reg(MachineReg::phys(T0)),
                MachineOperand::reg(MachineReg::phys(A0)),
                MachineOperand::imm(4),
            ],
        ),
    );
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Lw),
            vec![
                MachineOperand::reg(MachineReg::phys(A1)),
                MachineOperand::reg(MachineReg::phys(T0)),
                MachineOperand::imm(8),
            ],
        ),
    );
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Addiw),
            vec![
                MachineOperand::reg(MachineReg::phys(A2)),
                MachineOperand::reg(MachineReg::phys(T0)),
                MachineOperand::imm(1),
            ],
        ),
    );

    let stats = fold_post_schedule_physical_identities(&mut function);
    let block = function.blocks.get(entry).unwrap();
    assert_eq!(stats.physical_address_offsets_folded, 0);
    assert_eq!(block.insts.len(), 3);
    assert_eq!(block.insts[0].opcode, MachineOpcode::Rv(RvOpcode::Addi));
}

#[test]
fn post_schedule_fold_preserves_callee_saved_frame_layout() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let entry = function.entry;
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
            vec![
                MachineOperand::reg(MachineReg::phys(S1)),
                MachineOperand::imm(0),
            ],
        ),
    );
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Sw),
            vec![
                MachineOperand::reg(MachineReg::phys(S1)),
                MachineOperand::reg(MachineReg::phys(A0)),
                MachineOperand::imm(0),
            ],
        ),
    );

    let stats = fold_post_schedule_physical_identities(&mut function);
    let block = function.blocks.get(entry).unwrap();
    assert_eq!(stats.physical_zero_stores_folded, 0);
    assert_eq!(block.insts.len(), 2);
    assert_eq!(
        block.insts[1].operands[0],
        MachineOperand::reg(MachineReg::phys(S1))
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
fn physical_copy_fold_rejects_cfg_missing_a_sparse_live_out_edge() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let entry = function.entry;
    let sparse_target = function.append_block(Some("sparse_target".to_string()));
    let fallthrough = function.append_block(Some("fallthrough".to_string()));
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
            MachineOpcode::Rv(RvOpcode::Bne),
            vec![
                MachineOperand::reg(MachineReg::phys(A2)),
                MachineOperand::reg(MachineReg::phys(ZERO)),
                MachineOperand::block(sparse_target),
            ],
        ),
    );
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::LoadImm),
            vec![
                MachineOperand::reg(MachineReg::phys(T1)),
                MachineOperand::imm(1),
            ],
        ),
    );
    function.append_inst(entry, jump_to(fallthrough));
    function.append_inst(
        sparse_target,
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
    assert_eq!(block.insts.len(), 5);
    assert_eq!(
        block.insts[0].operands[0],
        MachineOperand::reg(MachineReg::phys(T0))
    );
}

#[test]
fn machine_verifier_rejects_jump_table_without_emitter_clobbers() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let entry = function.entry;
    let target = function.append_block(Some("target".to_string()));
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::JumpTable),
            vec![
                MachineOperand::reg(MachineReg::phys(A0)),
                MachineOperand::imm(0),
                MachineOperand::imm(1),
                MachineOperand::block(target),
                MachineOperand::Label(".L_main_jt0".to_string()),
                MachineOperand::block(target),
            ],
        ),
    );

    let error = verify_machine_function(&function)
        .expect_err("jump table must declare the registers clobbered by emission");
    assert!(
        error.to_string().contains("implicit definitions"),
        "{error}"
    );

    let jump_table = &mut function.blocks.get_mut(entry).unwrap().insts[0];
    jump_table.implicit_defs = vec![T4, T5];
    if let Err(err) = verify_machine_function(&function) {
        panic!("valid jump-table clobbers were rejected: {err}");
    }

    let jump_table = &mut function.blocks.get_mut(entry).unwrap().insts[0];
    jump_table.implicit_uses = vec![T4];
    let error = verify_machine_function(&function)
        .expect_err("jump table must not claim an emitter scratch input");
    assert!(error.to_string().contains("no implicit uses"), "{error}");
}

#[test]
fn emits_signed_jump_table_boundaries_without_overflow() {
    for min in [i32::MIN, i32::MAX - 3] {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
        let entry = function.entry;
        let target = function.append_block(Some("target".to_string()));
        function.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Pseudo(PseudoOpcode::JumpTable),
                vec![
                    MachineOperand::reg(MachineReg::phys(A0)),
                    MachineOperand::imm(i64::from(min)),
                    MachineOperand::imm(4),
                    MachineOperand::block(target),
                    MachineOperand::Label(format!(".L_main_jt{min}")),
                    MachineOperand::block(target),
                    MachineOperand::block(target),
                    MachineOperand::block(target),
                    MachineOperand::block(target),
                ],
            )
            .with_implicits(Vec::new(), vec![T4, T5]),
        );
        function.append_inst(
            target,
            MachineInst::new(MachineOpcode::Pseudo(PseudoOpcode::Return), Vec::new()),
        );

        if let Err(err) = verify_machine_function(&function) {
            panic!("invalid signed-boundary jump table: {err}");
        }
        let asm = match emit_machine_function(&function, &SymbolTable::new()) {
            Ok(lines) => lines.join("\n"),
            Err(err) => panic!("{err}"),
        };
        let delta = -i64::from(min);
        assert!(asm.contains(&format!("\tli t4, {delta}")), "{asm}");
        assert!(asm.contains("\taddw t4, a0, t4"), "{asm}");
        assert!(asm.contains("\tli t5, 4"), "{asm}");
        assert!(asm.contains("\tbgeu t4, t5, .L_main_bb1"), "{asm}");
    }
}

#[test]
fn emits_long_default_branch_for_far_jump_table_target() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let entry = function.entry;
    let filler = function.append_block(Some("filler".to_string()));
    let target = function.append_block(Some("target".to_string()));

    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Pseudo(PseudoOpcode::JumpTable),
            vec![
                MachineOperand::reg(MachineReg::phys(A0)),
                MachineOperand::imm(0),
                MachineOperand::imm(4),
                MachineOperand::block(target),
                MachineOperand::Label(".L_main_jt0".to_string()),
                MachineOperand::block(target),
                MachineOperand::block(target),
                MachineOperand::block(target),
                MachineOperand::block(target),
            ],
        )
        .with_implicits(Vec::new(), vec![T4, T5]),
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
    function.append_inst(
        target,
        MachineInst::new(MachineOpcode::Pseudo(PseudoOpcode::Return), vec![]),
    );

    let asm = emit_machine_function(&function, &SymbolTable::new())
        .expect("machine emission should succeed")
        .join("\n");

    // The jump-table range check is a conditional branch too. It must use the
    // same trampoline as ordinary B-type branches when its default is far.
    assert!(asm.contains("\tbltu t4, t5, .L_main_longbr0"), "{asm}");
    assert!(asm.contains("\tlla t6, .L_main_bb2"), "{asm}");
    assert!(asm.contains("\tjalr zero, t6, 0"), "{asm}");
}

#[test]
fn accounts_for_large_offset_memory_expansion_in_branch_ranges() {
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
    for _ in 0..100 {
        function.append_inst(
            filler,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Ld),
                vec![
                    MachineOperand::reg(MachineReg::phys(T0)),
                    MachineOperand::reg(MachineReg::phys(T1)),
                    MachineOperand::imm(0x0123_4567_89ab_cdef),
                ],
            ),
        );
    }

    let asm = emit_machine_function(&function, &SymbolTable::new())
        .expect("machine emission should succeed")
        .join("\n");

    // A large offset expands to `li + add + load`; the full-width immediate
    // can consume eight instructions before the final two operations.
    assert!(asm.contains("\tbne a0, zero, .L_main_longbr0"), "{asm}");
    assert!(asm.contains("\tlla t6, .L_main_bb2"), "{asm}");
}

#[test]
fn accounts_for_relocated_prologue_in_branch_ranges() {
    let mut function = MachineFunction::new(SymbolId::from_raw(0), "main");
    let entry = function.entry;
    let framed = function.append_block(Some("framed".to_string()));
    let filler = function.append_block(Some("filler".to_string()));
    let direct_return = function.append_block(Some("direct_return".to_string()));

    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Beq),
            vec![
                MachineOperand::reg(MachineReg::phys(A0)),
                MachineOperand::reg(MachineReg::phys(ZERO)),
                MachineOperand::block(direct_return),
            ],
        ),
    );
    function.append_inst(
        entry,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Jal),
            vec![
                MachineOperand::reg(MachineReg::phys(ZERO)),
                MachineOperand::block(framed),
            ],
        ),
    );
    function.append_inst(
        framed,
        MachineInst::new(
            MachineOpcode::Rv(RvOpcode::Addi),
            vec![
                MachineOperand::reg(MachineReg::phys(S1)),
                MachineOperand::reg(MachineReg::phys(S1)),
                MachineOperand::imm(0),
            ],
        ),
    );
    function.append_inst(
        framed,
        MachineInst::new(MachineOpcode::Pseudo(PseudoOpcode::Return), vec![]),
    );
    for _ in 0..829 {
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
    function.append_inst(
        direct_return,
        MachineInst::new(MachineOpcode::Pseudo(PseudoOpcode::Return), vec![]),
    );

    let asm = emit_machine_function(&function, &SymbolTable::new())
        .expect("machine emission should succeed")
        .join("\n");

    // The entry-to-direct-return edge crosses the delayed prologue in text,
    // even though it does not execute it. Range planning must count the worst
    // full-width save sequence inserted at the framed block label.
    assert!(asm.contains("\tbne a0, zero, .L_main_longbr0"), "{asm}");
    assert!(asm.contains("\tlla t6, .L_main_bb3"), "{asm}");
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
    let address_tail = asm.split("\tla ").last().unwrap_or(&asm);
    assert!(!address_tail.contains("\tmulw"), "{asm}");
}

#[test]
fn materializes_large_constant_cursor_steps_as_byte_offsets() {
    let asm = optimized_lir_asm(
        r#"
        int a[8][1024];
        int main() {
            int limit = getint() % 8;
            int sum = 0;
            int i = 0;
            while (i < limit) {
                sum = sum + a[i][0];
                i = i + 1;
            }
            return sum;
        }
        "#,
    );
    let lines = asm.lines().map(str::trim).collect::<Vec<_>>();
    let rescales_unit_index = lines.windows(2).any(|window| {
        window[0].starts_with("li ")
            && window[0].ends_with(", 1")
            && window[1].starts_with("slli ")
            && window[1].ends_with(", 12")
    });

    // The strength-reduced cursor advances by one 1024-element row. Lowering
    // the already-constant step as bytes avoids rebuilding 4096 from 1 in the
    // loop on every iteration.
    assert!(
        lines
            .iter()
            .any(|line| line.starts_with("li ") && line.ends_with(", 4096")),
        "expected direct 4096-byte cursor step:\n{asm}"
    );
    assert!(
        !rescales_unit_index,
        "constant cursor step should not be rescaled at runtime:\n{asm}"
    );
}

#[test]
fn preserves_scaled_fallback_for_cursor_steps_larger_than_i32() {
    let asm = optimized_lir_asm(
        r#"
        int a[2][536870912];
        int main() {
            int limit = getint() % 2;
            int sum = 0;
            int i = 0;
            while (i < limit) {
                sum = sum + a[i][0];
                i = i + 1;
            }
            return sum;
        }
        "#,
    );

    // 536870912 * sizeof(i32) is 2^31 and cannot be represented by the i32
    // constant materializer. Keep the existing 64-bit scale path instead of
    // truncating the byte displacement to a negative constant.
    assert!(asm.contains(", 31"), "{asm}");
    assert!(!asm.contains(", -2147483648"), "{asm}");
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
fn default_pipeline_removes_unused_dynamic_division_when_branch_proves_positive_divisor() {
    let asm = optimized_verified_lir_asm(
        r#"
        int main() {
            int value = getint();
            int divisor = getint();
            int result = 0;
            if (divisor > 0) {
                result = value / divisor;
                result = 1;
            }
            return result;
        }
        "#,
    );

    assert!(
        !asm.contains("\tdivw "),
        "a dead division with a branch-proven positive divisor reached final asm:\n{asm}"
    );
}

#[test]
fn default_pipeline_keeps_unused_dynamic_division_when_divisor_may_be_zero() {
    let asm = optimized_verified_lir_asm(
        r#"
        int main() {
            int value = getint();
            int divisor = getint();
            int result = 0;
            if (divisor >= 0) {
                result = value / divisor;
                result = 1;
            }
            return result;
        }
        "#,
    );

    assert!(
        asm.contains("\tdivw "),
        "a potentially trapping dead division was removed from final asm:\n{asm}"
    );
}

#[test]
fn default_pipeline_removes_redundant_boolean_normalization_after_cfg_join() {
    let asm = optimized_verified_lir_asm(
        r#"
        int main() {
            int lhs = getint();
            int rhs = getint();
            int flag;
            if (lhs < rhs) {
                flag = 1;
            } else {
                flag = 0;
            }
            return flag != 0;
        }
        "#,
    );

    assert!(
        !has_nonzero_normalization_sltu(&asm),
        "a {{0,1}} value was normalized again after the CFG join:\n{asm}"
    );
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
    assert!(asm.contains("srliw"));
    assert!(asm.contains("andi"));
    assert!(asm.contains("subw"));
    assert!(!asm.contains("divw"));
    assert!(!asm.contains("remw"));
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

#[test]
fn optimized_codegen_does_not_share_an_anchor_across_data_and_bss() {
    let asm = optimized_lir_asm(
        r#"
        int initialized = 7;
        int zero_first;
        int zero_second;

        int main() {
            return initialized + zero_first + zero_second;
        }
        "#,
    );

    // All three objects have layout offset zero or four within their own
    // section, but PC-relative deltas are meaningful only inside one section.
    // With one use per object neither the singleton .data cohort nor the two
    // .bss objects reaches the four-instruction profitability floor.
    assert_eq!(asm.matches("\tlla ").count(), 3, "{asm}");
    assert!(!asm.contains("\tla "), "{asm}");
}

#[test]
fn optimized_codegen_does_not_share_an_anchor_across_far_arrays() {
    let asm = optimized_lir_asm(
        r#"
        int first[1024];
        int second[1024];
        int third[1024];

        int main() {
            return first[0] + second[0] + third[0];
        }
        "#,
    );

    // Each array starts 4096 bytes after the previous one, outside a RISC-V
    // signed 12-bit load/store displacement. They may use local `lla`
    // aliases, but must not be forced behind one shared base as matmul-like
    // arrays would then need extra large-offset arithmetic.
    assert_eq!(asm.matches("\tlla ").count(), 3, "{asm}");
    assert!(!asm.contains("\tla "), "{asm}");
}
