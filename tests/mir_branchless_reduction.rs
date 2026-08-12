#![allow(clippy::panic)]

use std::collections::BTreeSet;

use starlight_compiler::build_mir;
use starlight_compiler::hir::ScalarType;
use starlight_compiler::mir::analysis::{Cfg, DominatorTree, LoopInfo};
use starlight_compiler::mir::pass_manager::MirPassContext;
use starlight_compiler::mir::passes::cfg::SimplifyCfg;
use starlight_compiler::mir::passes::copy_prop::CopyProp;
use starlight_compiler::mir::passes::dead_temp::DeadTempElim;
use starlight_compiler::mir::passes::loop_branchless_reduction::LoopBranchlessReduction;
use starlight_compiler::mir::passes::loop_simplify::LoopSimplify;
use starlight_compiler::mir::passes::scalar_canonicalization::ScalarCanonicalization;
use starlight_compiler::mir::{
    BasicBlock, BasicBlockId, LocalDecl, LocalId, LocalKind, MirBinaryOp, MirFunction, MirPass,
    MirProgram, MirType, MirUnaryOp, Operand, Place, Rvalue, Statement, Terminator, dump_mir,
    verify_mir_program,
};

const PASS_NAME: &str = "loop-branchless-reduction";
const PREDICATE_NAME: &str = ".branchless.predicate";
const MASK_NAME: &str = ".branchless.mask";
const VALUE_NAME: &str = ".branchless.value";

#[test]
fn converts_and_reduction_to_masked_add() {
    assert_positive_rewrite("i > lo && i < hi", MirBinaryOp::BitAnd);
}

#[test]
fn converts_or_reduction_to_masked_add() {
    assert_positive_rewrite("i < lo || i > hi", MirBinaryOp::BitOr);
}

#[test]
fn rejects_rhs_load_without_mutating_mir() {
    let source = reduction_source("int data[64];", "i > lo && data[i] < hi", "kernel(8, 1, 7)");
    let mut program = prepare_program(&source);
    assert_strict_candidate_loop(&program);
    let before = dump_mir(&program);

    let context = run_branchless_reduction(&mut program);

    // The exact prefilter rejects this before requesting dominator/loop
    // analyses, so absence of a rewrite is the stable contract; a capability
    // counter is intentionally not emitted on this cheap path.
    assert_no_rewrite(&context);
    assert_eq!(dump_mir(&program), before);
    assert_eq!(
        branchless_marker_count(function_named(&program, "kernel")),
        0
    );
    verify(&program, "load rejection");
}

#[test]
fn rejects_rhs_division_without_mutating_mir() {
    // `hi` is zero at the call site while the first comparison is false. A
    // legal short-circuit transform must therefore never speculate the divide.
    let source = reduction_source("", "i > lo && 100 / hi > 0", "kernel(8, 100, 0)");
    let mut program = prepare_program(&source);
    assert_strict_candidate_loop(&program);
    let before = dump_mir(&program);

    let context = run_branchless_reduction(&mut program);

    // Division makes the second predicate non-speculatable and fails the
    // exact prefilter before expensive loop analyses are constructed.
    assert_no_rewrite(&context);
    assert_eq!(dump_mir(&program), before);
    assert_eq!(
        branchless_marker_count(function_named(&program, "kernel")),
        0
    );
    verify(&program, "division rejection");
}

#[test]
fn rejects_address_taken_accumulator_without_mutating_mir() {
    let source = reduction_source("", "i > lo && i < hi", "kernel(8, 1, 7)");
    let mut program = prepare_program(&source);
    assert_strict_candidate_loop(&program);

    // SysY source has no general scalar address-of expression, so inject the
    // valid MIR boundary directly. Even an otherwise unused address exposes
    // `sum` to later aliasing and must block scalar if-conversion.
    let kernel_symbol = function_named(&program, "kernel").symbol;
    let Some(kernel) = program
        .functions
        .iter_mut()
        .find(|function| function.symbol == kernel_symbol)
    else {
        panic!("missing mutable MIR function kernel");
    };
    let accumulator = local_named(kernel, "sum");
    let address = kernel.locals.push(LocalDecl {
        name: Some("sum.address".to_string()),
        ty: MirType::Pointer {
            pointee: ScalarType::I32,
        },
        object: None,
        kind: LocalKind::Temp,
    });
    let Some(entry) = kernel.blocks.get_mut(kernel.entry) else {
        panic!("kernel entry block is missing");
    };
    entry.statements.insert(
        0,
        Statement::Assign {
            place: Place::Local(address),
            rvalue: Rvalue::AddressOf(Place::Local(accumulator)),
        },
    );
    verify(&program, "address-taken fixture");
    let before = dump_mir(&program);

    let context = run_branchless_reduction(&mut program);

    assert_no_rewrite(&context);
    assert_eq!(dump_mir(&program), before);
    assert_eq!(
        branchless_marker_count(function_named(&program, "kernel")),
        0
    );
    verify(&program, "address-taken rejection");
}

#[test]
fn rejects_non_temp_predicate_destination_without_mutating_mir() {
    let source = reduction_source("", "i > lo && i < hi", "kernel(8, 1, 7)");
    let mut program = prepare_program(&source);
    assert_strict_candidate_loop(&program);
    mark_second_predicate_as_source(&mut program);
    verify(&program, "non-temp predicate fixture");
    let before = dump_mir(&program);

    let context = run_branchless_reduction(&mut program);

    // Predicate results must be compiler-owned one-use temporaries. A source
    // local could have observable identity or later definitions outside the
    // strict comparison block, so the cheap structural prefilter rejects it.
    assert_no_rewrite(&context);
    assert_eq!(dump_mir(&program), before);
    assert_eq!(
        branchless_marker_count(function_named(&program, "kernel")),
        0
    );
    verify(&program, "non-temp predicate rejection");
}

#[test]
fn converts_single_diamond_to_masked_add() {
    let source = reduction_source("", "i > lo", "kernel(8, 1, 7)");
    let mut program = prepare_program(&source);
    let function = function_named(&program, "kernel");
    let update = reduction_update_block(function);
    let before_locals = function.locals.len();
    let before_switches = switch_bool_count(function);

    let context = run_branchless_reduction(&mut program);

    assert_eq!(context.stats.counter(PASS_NAME, "rewrites"), 1);
    assert_eq!(context.stats.counter(PASS_NAME, "branches_removed"), 1);
    let rewritten = function_named(&program, "kernel");
    assert_eq!(rewritten.locals.len(), before_locals + 2);
    assert_eq!(branchless_marker_count(rewritten), 2);
    assert_cleared_unreachable_block(rewritten, update);
    verify(&program, "single-diamond rewrite");

    run_post_rewrite_cleanup(&mut program);
    verify(&program, "single-diamond rewrite cleanup");
    assert_eq!(
        switch_bool_count(function_named(&program, "kernel")) + 1,
        before_switches
    );
}

#[test]
fn rejects_region_with_non_accumulator_output_without_mutating_mir() {
    let source = r#"
int kernel() {
    int i = 0;
    int sum = 0;
    int last = 0;
    while (i < 4) {
        if (i > 1) {
            last = i;
            sum = sum + 1;
        }
        i = i + 1;
    }
    return sum + last;
}

int main() {
    return kernel();
}
"#;
    let mut program = prepare_program(source);
    let before = dump_mir(&program);

    let context = run_branchless_reduction(&mut program);

    assert_no_rewrite(&context);
    assert!(
        context
            .stats
            .counter(PASS_NAME, "rejected_additional_outputs")
            >= 1,
        "branchless reduction must not delete a region that defines a non-accumulator output: {}",
        rejection_summary(&context)
    );
    assert_eq!(dump_mir(&program), before);
    assert_eq!(
        branchless_marker_count(function_named(&program, "kernel")),
        0
    );
    verify(&program, "additional-output rejection");
}

#[test]
fn converts_reduction_through_arbitrary_scalar_copy_chain() {
    let source = reduction_source("", "i > lo", "kernel(8, 1, 7)");
    let mut program = prepare_program(&source);
    let kernel_symbol = function_named(&program, "kernel").symbol;
    let Some(kernel) = program
        .functions
        .iter_mut()
        .find(|function| function.symbol == kernel_symbol)
    else {
        panic!("missing mutable MIR function kernel");
    };
    let update = reduction_update_block(kernel);
    let accumulator = local_named(kernel, "sum");
    let Some(update_block) = kernel.blocks.get_mut(update) else {
        panic!("missing reduction update block");
    };
    let Some(addition) = update_block.statements.iter().find_map(|statement| {
        let Statement::Assign {
            rvalue:
                rvalue @ Rvalue::Binary {
                    op: MirBinaryOp::Add,
                    ..
                },
            ..
        } = statement
        else {
            return None;
        };
        Some(rvalue.clone())
    }) else {
        panic!("missing reduction addition");
    };
    let copies = (0..3)
        .map(|index| {
            kernel.locals.push(LocalDecl {
                name: Some(format!("copy{index}")),
                ty: MirType::I32,
                object: None,
                kind: LocalKind::Temp,
            })
        })
        .collect::<Vec<_>>();
    let Some(update_block) = kernel.blocks.get_mut(update) else {
        panic!("missing mutable reduction update block");
    };
    update_block.statements = vec![
        Statement::Assign {
            place: Place::Local(copies[0]),
            rvalue: addition,
        },
        Statement::Assign {
            place: Place::Local(copies[1]),
            rvalue: Rvalue::Use(Operand::Copy(Box::new(Place::Local(copies[0])))),
        },
        Statement::Assign {
            place: Place::Local(copies[2]),
            rvalue: Rvalue::Use(Operand::Copy(Box::new(Place::Local(copies[1])))),
        },
        Statement::Assign {
            place: Place::Local(accumulator),
            rvalue: Rvalue::Use(Operand::Copy(Box::new(Place::Local(copies[2])))),
        },
    ];
    verify(&program, "copy-chain fixture");

    let context = run_branchless_reduction(&mut program);

    assert_eq!(
        context.stats.counter(PASS_NAME, "rewrites"),
        1,
        "scalar equation was not recognized: {}",
        rejection_summary(&context)
    );
    verify(&program, "copy-chain rewrite");
}

#[test]
fn canonicalizes_monotone_count_reduction_without_range_iteration_growth() {
    let mut program = prepare_program(
        r#"
int kernel(int n, int gate) {
    int i = 0;
    int count = 0;
    while (i < n) {
        if (i != gate) {
            count = count + 1;
        }
        i = i + 1;
    }
    return count;
}

int main() {
    return kernel(100, 50);
}
"#,
    );

    let context = run_branchless_reduction(&mut program);

    assert_eq!(context.stats.counter(PASS_NAME, "rewrites"), 1);
    assert_eq!(context.stats.counter(PASS_NAME, "branches_removed"), 1);
    // ScalarCanonicalization requests RangeFacts. The loop-carried count
    // expands by [0, 1] per iteration and therefore exercises backedge
    // widening instead of iteration-proportional interval growth.
    run_post_rewrite_cleanup(&mut program);
    verify(&program, "monotone count reduction cleanup");
}

#[test]
fn rejects_cold_side_candidate_that_is_not_must_execute() {
    let mut program = prepare_program(COLD_SIDE_SOURCE);
    verify(&program, "cold-side fixture");
    let before = dump_mir(&program);

    let context = run_branchless_reduction(&mut program);

    assert_no_rewrite(&context);
    assert!(
        context
            .stats
            .counter(PASS_NAME, "rejected_not_must_execute")
            >= 1,
        "cold candidate should not be promoted into the steady-state path: {}",
        rejection_summary(&context)
    );
    assert_eq!(dump_mir(&program), before);
    assert_eq!(
        branchless_marker_count(function_named(&program, "kernel")),
        0
    );
    verify(&program, "cold-side rejection");
}

#[test]
fn rejects_candidate_in_multi_latch_loop() {
    let source = reduction_source("", "i > lo && i < hi", "kernel(8, 1, 7)");
    let mut program = prepare_program(&source);
    assert_strict_candidate_loop(&program);
    add_second_latch_before_candidate(&mut program);
    verify(&program, "multi-latch fixture");
    let before = dump_mir(&program);

    let context = run_branchless_reduction(&mut program);

    assert_no_rewrite(&context);
    assert!(
        context
            .stats
            .counter(PASS_NAME, "loops_rejected_multiple_latches")
            >= 1,
        "continue edge should preserve a second latch: {}",
        rejection_summary(&context)
    );
    assert_eq!(dump_mir(&program), before);
    assert_eq!(
        branchless_marker_count(function_named(&program, "kernel")),
        0
    );
    verify(&program, "multi-latch rejection");
}

#[test]
fn rejects_high_integer_pressure_without_mutating_mir() {
    let mut program = prepare_program(&high_pressure_source());
    assert_strict_candidate_loop(&program);
    let before = dump_mir(&program);

    let context = run_branchless_reduction(&mut program);

    assert_no_rewrite(&context);
    assert!(
        context.stats.counter(PASS_NAME, "rejected_pressure") >= 1,
        "live parameters should exhaust the mask chain's register headroom: {}",
        rejection_summary(&context)
    );
    assert_eq!(dump_mir(&program), before);
    assert_eq!(
        branchless_marker_count(function_named(&program, "kernel")),
        0
    );
    verify(&program, "high-pressure rejection");
}

#[test]
fn reuses_one_pressure_solve_for_two_independent_loops() {
    let mut program = prepare_program(TWO_LOOP_SOURCE);
    verify(&program, "two-loop fixture");
    let before_switches = switch_bool_count(function_named(&program, "kernel"));

    let context = run_branchless_reduction(&mut program);

    assert_eq!(
        context.stats.counter(PASS_NAME, "rewrites"),
        2,
        "independent candidates were rejected: {}",
        rejection_summary(&context)
    );
    assert_eq!(context.stats.counter(PASS_NAME, "branches_removed"), 4);
    assert_eq!(context.stats.counter(PASS_NAME, "pressure_checks"), 2);
    // Whole-function liveness is the expensive part. Both loop-local peak
    // queries must share the one immutable solve built before either rewrite.
    assert_eq!(context.stats.counter(PASS_NAME, "pressure_solves"), 1);
    assert_eq!(
        branchless_marker_count(function_named(&program, "kernel")),
        6
    );
    verify(&program, "two branchless rewrites");

    run_post_rewrite_cleanup(&mut program);
    verify(&program, "two branchless rewrites and cleanup");
    let after_switches = switch_bool_count(function_named(&program, "kernel"));
    assert_eq!(after_switches + 4, before_switches);
}

#[test]
fn is_idempotent_after_cfg_and_scalar_cleanup() {
    let source = reduction_source("", "i > lo && i < hi", "kernel(8, 1, 7)");
    let mut program = prepare_program(&source);
    assert_strict_candidate_loop(&program);

    let first = run_branchless_reduction(&mut program);
    assert_eq!(first.stats.counter(PASS_NAME, "rewrites"), 1);
    assert_eq!(first.stats.counter(PASS_NAME, "branches_removed"), 2);
    run_post_rewrite_cleanup(&mut program);
    verify(&program, "first rewrite and cleanup");
    let after_first = dump_mir(&program);
    assert_eq!(
        branchless_marker_count(function_named(&program, "kernel")),
        3
    );

    let second = run_branchless_reduction(&mut program);

    assert_no_rewrite(&second);
    assert_eq!(dump_mir(&program), after_first);
    assert_eq!(
        branchless_marker_count(function_named(&program, "kernel")),
        3
    );
    verify(&program, "idempotent second run");
}

fn assert_positive_rewrite(condition: &str, expected_combine: MirBinaryOp) {
    let source = reduction_source("", condition, "kernel(8, 1, 7)");
    let mut program = prepare_program(&source);
    assert_strict_candidate_loop(&program);
    verify(&program, "prepared positive fixture");
    let before_function = function_named(&program, "kernel");
    let (_, original_second, original_update, _) = short_circuit_shape(before_function);
    let before_locals = before_function.locals.len();
    let before_switches = switch_bool_count(before_function);

    let context = run_branchless_reduction(&mut program);

    assert_eq!(
        context.stats.counter(PASS_NAME, "rewrites"),
        1,
        "candidate was rejected: {}",
        rejection_summary(&context)
    );
    assert_eq!(context.stats.counter(PASS_NAME, "branches_removed"), 2);
    verify(&program, "branchless rewrite");
    let rewritten = function_named(&program, "kernel");
    assert_eq!(rewritten.locals.len(), before_locals + 3);
    assert_eq!(branchless_marker_count(rewritten), 3);
    assert_mask_chain(rewritten, expected_combine);
    // The comparison was cloned into the straight-line head. Clearing both
    // old blocks immediately prevents later loop analyses from observing a
    // duplicate definition before SimplifyCfg deletes unreachable arena slots.
    assert_cleared_unreachable_block(rewritten, original_second);
    assert_cleared_unreachable_block(rewritten, original_update);

    run_post_rewrite_cleanup(&mut program);
    verify(&program, "branchless rewrite cleanup");
    let after_switches = switch_bool_count(function_named(&program, "kernel"));
    // The pass reports two removed branches only after replacing the complete
    // short-circuit diamond. Cleanup must make that claimed CFG benefit real.
    assert_eq!(after_switches + 2, before_switches);
}

fn reduction_source(globals: &str, condition: &str, call: &str) -> String {
    format!(
        r#"
{globals}

int kernel(int n, int lo, int hi) {{
    int i = 0;
    int sum = 0;
    while (i < n) {{
        if ({condition}) {{
            sum = sum + i;
        }}
        i = i + 1;
    }}
    return sum;
}}

int main() {{
    return {call};
}}
"#
    )
}

const COLD_SIDE_SOURCE: &str = r#"
int kernel(int n, int gate, int lo, int hi) {
    int i = 0;
    int sum = 0;
    while (i < n) {
        if (gate != 0) {
            if (i > lo && i < hi) {
                sum = sum + i;
            }
        }
        i = i + 1;
    }
    return sum;
}

int main() {
    return kernel(8, 0, 1, 7);
}
"#;

const TWO_LOOP_SOURCE: &str = r#"
int kernel(int n, int lo, int hi) {
    int i = 0;
    int sum = 0;
    while (i < n) {
        if (i > lo && i < hi) {
            sum = sum + i;
        }
        i = i + 1;
    }

    int j = 0;
    while (j < n) {
        if (j < lo || j > hi) {
            sum = sum + j;
        }
        j = j + 1;
    }
    return sum;
}

int main() {
    return kernel(8, 1, 7);
}
"#;

fn high_pressure_source() -> String {
    let parameters = (0..24)
        .map(|index| format!("int p{index}"))
        .collect::<Vec<_>>()
        .join(", ");
    let live_sum = (0..24)
        .map(|index| format!("p{index}"))
        .collect::<Vec<_>>()
        .join(" + ");
    let arguments = (0..24)
        .map(|index| index.to_string())
        .collect::<Vec<_>>()
        .join(", ");

    // Every parameter is consumed only after the loop, keeping ample pressure
    // live across its backedge instead of manufacturing dead statements.
    format!(
        r#"
int kernel(int n, int lo, int hi, {parameters}) {{
    int i = 0;
    int sum = 0;
    while (i < n) {{
        if (i > lo && i < hi) {{
            sum = sum + i;
        }}
        i = i + 1;
    }}
    return sum + {live_sum};
}}

int main() {{
    return kernel(8, 1, 7, {arguments});
}}
"#
    )
}

fn prepare_program(source: &str) -> MirProgram {
    let mut program = match build_mir(source) {
        Ok(program) => program,
        Err(error) => panic!("failed to build MIR: {error}"),
    };
    run_pass(&mut SimplifyCfg, &mut program, "simplify-cfg");
    run_pass(
        &mut ScalarCanonicalization,
        &mut program,
        "scalar-canonicalization",
    );
    run_pass(&mut CopyProp, &mut program, "copy-propagation");
    run_pass(&mut DeadTempElim, &mut program, "dead-temp-elimination");
    run_pass(&mut LoopSimplify, &mut program, "loop-simplify");
    program
}

fn run_post_rewrite_cleanup(program: &mut MirProgram) {
    run_pass(&mut SimplifyCfg, program, "post-rewrite simplify-cfg");
    run_pass(
        &mut ScalarCanonicalization,
        program,
        "post-rewrite scalar-canonicalization",
    );
    run_pass(&mut CopyProp, program, "post-rewrite copy-propagation");
    run_pass(
        &mut DeadTempElim,
        program,
        "post-rewrite dead-temp-elimination",
    );
}

fn run_pass(pass: &mut dyn MirPass, program: &mut MirProgram, name: &str) {
    if let Err(error) = pass.run(program) {
        panic!("{name} failed: {error}");
    }
}

fn run_branchless_reduction(program: &mut MirProgram) -> MirPassContext {
    let mut pass = LoopBranchlessReduction;
    let mut context = MirPassContext::default();
    if let Err(error) = pass.run_with_context(program, &mut context) {
        panic!("loop branchless reduction failed: {error}");
    }
    context
}

fn assert_no_rewrite(context: &MirPassContext) {
    assert_eq!(context.stats.counter(PASS_NAME, "rewrites"), 0);
    assert_eq!(context.stats.counter(PASS_NAME, "branches_removed"), 0);
}

fn verify(program: &MirProgram, stage: &str) {
    if let Err(error) = verify_mir_program(program) {
        panic!("MIR verification failed after {stage}: {error}");
    }
}

fn function_named<'a>(program: &'a MirProgram, name: &str) -> &'a MirFunction {
    program
        .functions
        .iter()
        .find(|function| {
            program
                .symbols
                .get(function.symbol)
                .is_some_and(|symbol| symbol.name == name)
        })
        .unwrap_or_else(|| panic!("missing MIR function {name}"))
}

fn branchless_marker_count(function: &MirFunction) -> usize {
    function
        .locals
        .iter()
        .filter(|(_, declaration)| {
            declaration
                .name
                .as_deref()
                .is_some_and(|name| name.starts_with(".branchless."))
        })
        .count()
}

fn local_named(function: &MirFunction, name: &str) -> LocalId {
    let matches = function
        .locals
        .iter()
        .filter_map(|(local, declaration)| {
            (declaration.name.as_deref() == Some(name)).then_some(local)
        })
        .collect::<Vec<_>>();
    let [local] = matches.as_slice() else {
        panic!(
            "expected exactly one local named {name}, found {}",
            matches.len()
        );
    };
    *local
}

fn local_definition(function: &MirFunction, local: LocalId) -> (BasicBlockId, &Rvalue) {
    let mut found = None;
    for (block_id, block) in function.blocks.iter() {
        for statement in &block.statements {
            let Statement::Assign {
                place: Place::Local(destination),
                rvalue,
            } = statement
            else {
                continue;
            };
            if *destination != local {
                continue;
            }
            assert!(found.is_none(), "local {local:?} has multiple definitions");
            found = Some((block_id, rvalue));
        }
    }
    found.unwrap_or_else(|| panic!("missing definition for local {local:?}"))
}

fn reduction_update_block(function: &MirFunction) -> BasicBlockId {
    let accumulator = local_named(function, "sum");
    function
        .blocks
        .iter()
        .find_map(|(block_id, block)| {
            block
                .statements
                .iter()
                .any(|statement| {
                    matches!(
                        statement,
                        Statement::Assign {
                            rvalue: Rvalue::Binary {
                                op: MirBinaryOp::Add,
                                lhs,
                                rhs,
                                ..
                            },
                            ..
                        } if operand_local(lhs) == Some(accumulator)
                            || operand_local(rhs) == Some(accumulator)
                    )
                })
                .then_some(block_id)
        })
        .unwrap_or_else(|| panic!("missing conditional reduction update"))
}

fn mark_second_predicate_as_source(program: &mut MirProgram) {
    let kernel_symbol = function_named(program, "kernel").symbol;
    let (_, second, _, _) = short_circuit_shape(function_named(program, "kernel"));
    let Some(kernel) = program
        .functions
        .iter_mut()
        .find(|function| function.symbol == kernel_symbol)
    else {
        panic!("missing mutable MIR function kernel");
    };
    let Some(Statement::Assign {
        place: Place::Local(predicate),
        ..
    }) = kernel
        .blocks
        .get(second)
        .and_then(|block| block.statements.first())
    else {
        panic!("second predicate block does not define a local");
    };
    let predicate = *predicate;
    let Some(declaration) = kernel.locals.get_mut(predicate) else {
        panic!("second predicate local is missing");
    };
    declaration.name = Some("source.predicate".to_string());
    declaration.kind = LocalKind::Source;
}

fn add_second_latch_before_candidate(program: &mut MirProgram) {
    let kernel_symbol = function_named(program, "kernel").symbol;
    let (first, _, _, _) = short_circuit_shape(function_named(program, "kernel"));
    let function = function_named(program, "kernel");
    let cfg = Cfg::new(function);
    let dominators = DominatorTree::new(function, &cfg);
    let loops = LoopInfo::new(function, &cfg, &dominators);
    let [natural_loop] = loops.loops.as_slice() else {
        panic!("expected one loop before adding a second latch");
    };
    let header = natural_loop.header;
    let guard = local_named(function, "lo");

    let Some(kernel) = program
        .functions
        .iter_mut()
        .find(|function| function.symbol == kernel_symbol)
    else {
        panic!("missing mutable MIR function kernel");
    };
    let second_latch = kernel.blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::SwitchBool {
            discr: Operand::Copy(Box::new(Place::Local(guard))),
            false_target: header,
            true_target: first,
        },
    });
    let Some(header_block) = kernel.blocks.get_mut(header) else {
        panic!("loop header is missing");
    };
    let Terminator::SwitchBool {
        false_target,
        true_target,
        ..
    } = &mut header_block.terminator
    else {
        panic!("loop header is not conditional");
    };
    if *false_target == first {
        *false_target = second_latch;
    } else if *true_target == first {
        *true_target = second_latch;
    } else {
        panic!("candidate is not reached directly from the loop header");
    }
}

fn assert_cleared_unreachable_block(function: &MirFunction, block: BasicBlockId) {
    let Some(block) = function.blocks.get(block) else {
        panic!("rewritten dead block is missing");
    };
    assert!(block.statements.is_empty());
    assert!(matches!(block.terminator, Terminator::Unreachable));
}

fn assert_mask_chain(function: &MirFunction, expected_combine: MirBinaryOp) {
    let predicate = local_named(function, PREDICATE_NAME);
    let mask = local_named(function, MASK_NAME);
    let selected = local_named(function, VALUE_NAME);

    let (chain_block, predicate_value) = local_definition(function, predicate);
    let Rvalue::Binary {
        op: combine,
        lhs: first_condition,
        rhs: second_condition,
        ty: ScalarType::I32,
    } = predicate_value
    else {
        panic!("branchless predicate is not an i32 binary expression");
    };
    assert_eq!(*combine, expected_combine);
    assert!(operand_local(first_condition).is_some());
    assert!(operand_local(second_condition).is_some());

    let (mask_block, mask_value) = local_definition(function, mask);
    let Rvalue::Unary {
        op: MirUnaryOp::Neg,
        arg,
        ty: ScalarType::I32,
    } = mask_value
    else {
        panic!("branchless mask is not an i32 negation");
    };
    assert_eq!(operand_local(arg), Some(predicate));

    let (selected_block, selected_value) = local_definition(function, selected);
    let Rvalue::Binary {
        op: MirBinaryOp::BitAnd,
        lhs,
        rhs,
        ty: ScalarType::I32,
    } = selected_value
    else {
        panic!("branchless selected value is not an i32 bit-and");
    };
    assert_eq!(
        usize::from(operand_local(lhs) == Some(mask))
            + usize::from(operand_local(rhs) == Some(mask)),
        1,
        "selected value must mask exactly one plain contribution"
    );

    let mut accumulator_add = None;
    for (block_id, block) in function.blocks.iter() {
        for statement in &block.statements {
            let Statement::Assign {
                place: Place::Local(accumulator),
                rvalue:
                    Rvalue::Binary {
                        op: MirBinaryOp::Add,
                        lhs,
                        rhs,
                        ty: ScalarType::I32,
                    },
            } = statement
            else {
                continue;
            };
            if binary_mentions_locals(lhs, rhs, *accumulator, selected) {
                assert!(
                    accumulator_add.is_none(),
                    "selected value participates in multiple accumulator adds"
                );
                accumulator_add = Some(block_id);
            }
        }
    }
    let Some(add_block) = accumulator_add else {
        panic!("missing masked accumulator add");
    };

    // All mask values stay in one straight-line block, so the transformation
    // removes control dependence without extending their live ranges globally.
    assert_eq!(mask_block, chain_block);
    assert_eq!(selected_block, chain_block);
    assert_eq!(add_block, chain_block);
    assert!(matches!(
        function
            .blocks
            .get(chain_block)
            .map(|block| &block.terminator),
        Some(Terminator::Goto(_))
    ));
}

fn binary_mentions_locals(lhs: &Operand, rhs: &Operand, first: LocalId, second: LocalId) -> bool {
    matches!(
        (operand_local(lhs), operand_local(rhs)),
        (Some(lhs), Some(rhs))
            if (lhs == first && rhs == second) || (lhs == second && rhs == first)
    )
}

fn operand_local(operand: &Operand) -> Option<LocalId> {
    let Operand::Copy(place) = operand else {
        return None;
    };
    let Place::Local(local) = place.as_ref() else {
        return None;
    };
    Some(*local)
}

fn switch_bool_count(function: &MirFunction) -> usize {
    function
        .blocks
        .iter()
        .filter(|(_, block)| matches!(block.terminator, Terminator::SwitchBool { .. }))
        .count()
}

fn assert_strict_candidate_loop(program: &MirProgram) {
    let function = function_named(program, "kernel");
    let (first, second, update, join) = short_circuit_shape(function);
    let cfg = Cfg::new(function);
    let dominators = DominatorTree::new(function, &cfg);
    let loops = LoopInfo::new(function, &cfg, &dominators);
    let [natural_loop] = loops.loops.as_slice() else {
        panic!(
            "strict fixture must contain exactly one natural loop, found {}",
            loops.loops.len()
        );
    };

    assert!(
        [first, second, update, join]
            .into_iter()
            .all(|block| natural_loop.blocks.contains(&block)),
        "short-circuit reduction escaped its natural loop"
    );
    assert_eq!(
        natural_loop.unique_latch(),
        Some(join),
        "the branch join must be the loop's sole latch"
    );
    assert_eq!(cfg.successors(join), &[natural_loop.header]);
    // The candidate head dominates the sole latch, while every condition path
    // converges on that latch. Thus the candidate is reached on every completed
    // iteration and the join is must-execute before the next iteration.
    assert!(dominators.dominates(first, join));
}

fn short_circuit_shape(
    function: &MirFunction,
) -> (BasicBlockId, BasicBlockId, BasicBlockId, BasicBlockId) {
    let mut matches = Vec::new();
    for (first, block) in function.blocks.iter() {
        let Terminator::SwitchBool {
            false_target: first_false,
            true_target: first_true,
            ..
        } = &block.terminator
        else {
            continue;
        };

        if let Some((second_false, second_true)) = bool_targets(function, *first_true) {
            if second_false == *first_false {
                record_shape(
                    function,
                    &mut matches,
                    first,
                    *first_true,
                    second_true,
                    *first_false,
                );
            }
        }
        if let Some((second_false, second_true)) = bool_targets(function, *first_false) {
            if second_true == *first_true {
                record_shape(
                    function,
                    &mut matches,
                    first,
                    *first_false,
                    *first_true,
                    second_false,
                );
            }
        }
    }

    let [shape] = matches.as_slice() else {
        panic!(
            "expected exactly one strict short-circuit shape, found {}",
            matches.len()
        );
    };
    *shape
}

fn record_shape(
    function: &MirFunction,
    matches: &mut Vec<(BasicBlockId, BasicBlockId, BasicBlockId, BasicBlockId)>,
    first: BasicBlockId,
    second: BasicBlockId,
    update: BasicBlockId,
    join: BasicBlockId,
) {
    let distinct = [first, second, update, join]
        .into_iter()
        .collect::<BTreeSet<_>>();
    if distinct.len() != 4
        || !matches!(
            function.blocks.get(update).map(|block| &block.terminator),
            Some(Terminator::Goto(target)) if *target == join
        )
    {
        return;
    }
    matches.push((first, second, update, join));
}

fn bool_targets(
    function: &MirFunction,
    block: BasicBlockId,
) -> Option<(BasicBlockId, BasicBlockId)> {
    let Terminator::SwitchBool {
        false_target,
        true_target,
        ..
    } = &function.blocks.get(block)?.terminator
    else {
        return None;
    };
    Some((*false_target, *true_target))
}

fn rejection_summary(context: &MirPassContext) -> String {
    [
        "rejected_control_shape",
        "rejected_not_must_execute",
        "rejected_predicate_shape",
        "rejected_reduction_shape",
        "rejected_additional_outputs",
        "rejected_address_taken",
        "rejected_pressure",
        "rejected_overlap",
        "loops_rejected_non_innermost",
        "loops_rejected_multiple_latches",
    ]
    .into_iter()
    .filter_map(|counter| {
        let value = context.stats.counter(PASS_NAME, counter);
        (value != 0).then(|| format!("{counter}={value}"))
    })
    .collect::<Vec<_>>()
    .join(", ")
}
