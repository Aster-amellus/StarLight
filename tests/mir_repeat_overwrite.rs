#![allow(clippy::panic)]

use starlight_compiler::build_mir;
use starlight_compiler::hir::ConstValue;
use starlight_compiler::mir::pass_manager::MirPassContext;
use starlight_compiler::mir::passes::cfg::SimplifyCfg;
use starlight_compiler::mir::passes::const_fold::ConstFold;
use starlight_compiler::mir::passes::copy_prop::CopyProp;
use starlight_compiler::mir::passes::cse_local::CseLocal;
use starlight_compiler::mir::passes::loop_repeat_overwrite::LoopRepeatOverwriteElim;
use starlight_compiler::mir::passes::scalar_canonicalization::ScalarCanonicalization;
use starlight_compiler::mir::{
    LocalDecl, LocalId, LocalKind, MirBinaryOp, MirFunction, MirPass, MirProgram, MirType, Operand,
    Place, Rvalue, Statement, dump_mir, verify_mir_program,
};

const PASS_NAME: &str = "loop-repeat-overwrite-elimination";
const MARKER_COUNTS: [(&str, usize); 3] = [
    (".repeat.overwrite.bound", 2),
    (".repeat.overwrite.guard", 1),
    (".repeat.overwrite.seed", 1),
];

#[test]
fn collapses_complete_dynamic_2d_reset_before_update() {
    let mut program = prepare_program(COMPLETE_DYNAMIC_2D_SOURCE);
    let before = dump_mir(&program);
    let before_blocks = function_named(&program, "repeat_update").blocks.len();

    let context = run_repeat_overwrite(&mut program);

    for (counter, expected) in [
        ("exact_repeat_candidates", 1),
        ("rect_resets_found", 1),
        ("runtime_bounds_guarded", 2),
    ] {
        assert_eq!(
            context.stats.counter(PASS_NAME, counter),
            expected,
            "unexpected successful-candidate diagnostic {counter}"
        );
    }
    assert_eq!(
        context.stats.counter(PASS_NAME, "loops_rewritten"),
        1,
        "a complete reset should make every non-final repeat dead"
    );
    assert_ne!(dump_mir(&program), before);
    let rewritten = function_named(&program, "repeat_update");
    // The guarded seed changes only the number of executed outer iterations;
    // it must reuse the existing header/latch instead of cloning the region.
    assert_eq!(rewritten.blocks.len(), before_blocks);
    assert_repeat_overwrite_markers(rewritten);
    assert_repeat_control_shape(rewritten);
    assert_runtime_bound_guard(rewritten);
    verify(&program, "complete dynamic 2D rewrite");
}

#[test]
fn collapses_repeat_with_copy_chain_induction_update() {
    let mut program = prepare_program(COMPLETE_DYNAMIC_2D_SOURCE);
    add_repeat_update_passthrough(&mut program);

    let context = run_repeat_overwrite(&mut program);

    assert_eq!(context.stats.counter(PASS_NAME, "loops_rewritten"), 1);
    assert_repeat_overwrite_markers(function_named(&program, "repeat_update"));
    verify(&program, "copy-chain induction rewrite");
}

#[test]
fn is_idempotent_after_collapsing_the_repeat_loop() {
    let mut program = prepare_program(COMPLETE_DYNAMIC_2D_SOURCE);

    let first = run_repeat_overwrite(&mut program);
    assert_eq!(first.stats.counter(PASS_NAME, "loops_rewritten"), 1);
    verify(&program, "first repeat-overwrite rewrite");
    let after_first = dump_mir(&program);
    let rewritten = function_named(&program, "repeat_update");
    assert_repeat_overwrite_markers(rewritten);
    assert_repeat_control_shape(rewritten);

    let second = run_repeat_overwrite(&mut program);

    assert_eq!(second.stats.counter(PASS_NAME, "loops_rewritten"), 0);
    assert_eq!(dump_mir(&program), after_first);
    verify(&program, "idempotent second run");
}

#[test]
fn collapses_complete_static_3d_reset_before_update() {
    let mut program = prepare_program(COMPLETE_STATIC_3D_SOURCE);

    let context = run_repeat_overwrite(&mut program);

    assert_eq!(context.stats.counter(PASS_NAME, "rect_resets_found"), 1);
    assert_eq!(context.stats.counter(PASS_NAME, "loops_rewritten"), 1);
    assert_repeat_control_shape(function_named(&program, "repeat_update"));
    verify(&program, "complete static 3D rewrite");
}

#[test]
fn rejects_partial_3d_reset_without_mutating_mir() {
    let context = assert_rejected(PARTIAL_STATIC_3D_SOURCE, "partial 3D reset", None);
    assert_effect_rejection_after_rect_reset(&context);
}

#[test]
fn rejects_partial_2d_reset_without_mutating_mir() {
    // The update reads the last column even though the preceding reset stops
    // one column early. That cell therefore carries state between repeats.
    assert_rejected(PARTIAL_DYNAMIC_2D_RESET_SOURCE, "partial 2D reset", None);
}

#[test]
fn rejects_target_read_before_reset_without_mutating_mir() {
    // `carry` observes the target before the full overwrite. Later repeats
    // must see the value produced by the preceding repeat, so only executing
    // the final iteration would change the program result.
    let context = assert_rejected(READ_BEFORE_RESET_SOURCE, "target read before reset", None);
    assert_effect_rejection_after_rect_reset(&context);
}

#[test]
fn rejects_outer_induction_use_without_mutating_mir() {
    // Even though some particular IV expressions could be substituted, this
    // pass deliberately requires the reset/update region to be repeat-
    // invariant. It must not grow into an induction-substitution transform.
    assert_rejected(
        OUTER_INDUCTION_SOURCE,
        "outer induction use",
        Some("rejected_outer_iv"),
    );
}

#[test]
fn rejects_body_call_without_mutating_mir() {
    // A direct helper call is kept as a hard region boundary. The overwrite
    // proof is intraprocedural and must not infer call effects from its name or
    // from the current helper body.
    let context = assert_rejected(BODY_CALL_SOURCE, "call in repeated body", None);
    assert_effect_rejection_after_rect_reset(&context);
}

#[test]
fn rejects_additional_object_write_without_mutating_mir() {
    // `audit` is observable after the loop and accumulates once per repeat.
    // A complete overwrite of `state` cannot make this second object's writes
    // dead, so collapsing the outer loop would be illegal.
    let context = assert_rejected(EXTRA_OBJECT_WRITE_SOURCE, "additional object write", None);
    assert_effect_rejection_after_rect_reset(&context);
}

#[test]
fn rejects_loop_carried_scalar_without_mutating_mir() {
    // `carry` is updated from its previous repeat value. Even though the
    // target matrix is rebuilt, the scalar state makes the iterations differ.
    let context = assert_rejected(
        LOOP_CARRIED_SCALAR_SOURCE,
        "loop-carried scalar",
        Some("rejected_scalar"),
    );
    assert_eq!(context.stats.counter(PASS_NAME, "rect_resets_found"), 1);
}

#[test]
fn rejects_scalar_live_out_without_mutating_mir() {
    // The final value is assigned freshly in every repeat, but this pass does
    // not rewrite scalar live-outs. Preserve that deliberately strict gate.
    let context = assert_rejected(
        SCALAR_LIVE_OUT_SOURCE,
        "scalar live-out",
        Some("rejected_scalar"),
    );
    assert_eq!(context.stats.counter(PASS_NAME, "rect_resets_found"), 1);
}

#[test]
fn rejects_more_than_two_runtime_bounds_without_mutating_mir() {
    // The reset uses rows/cols and the readonly update adds an independent
    // depth bound. The fixed guard budget prevents preheader pressure growth.
    let context = assert_rejected(
        THREE_RUNTIME_BOUNDS_SOURCE,
        "three runtime bounds",
        Some("rejected_guard_budget"),
    );
    assert_eq!(context.stats.counter(PASS_NAME, "rect_resets_found"), 1);
    assert_eq!(
        context.stats.counter(PASS_NAME, "runtime_bounds_guarded"),
        0
    );
}

#[test]
fn exposes_stable_pass_identity() {
    let pass = LoopRepeatOverwriteElim;
    let info = pass.info();
    assert_eq!(info.name, PASS_NAME);
    assert_eq!(
        info.disable_env,
        Some("STARLIGHT_DISABLE_LOOP_REPEAT_OVERWRITE")
    );
}

const COMPLETE_DYNAMIC_2D_SOURCE: &str = r#"
int seed[11][13];
int state[11][13];

int repeat_update(int rows, int cols) {
    int repeat = 0;
    while (repeat < 4) {
        int row = 0;
        while (row < rows) {
            int col = 0;
            while (col < cols) {
                state[row][col] = seed[row][col];
                col = col + 1;
            }
            row = row + 1;
        }

        row = 0;
        while (row < rows) {
            int col = 0;
            while (col < cols) {
                state[row][col] = state[row][col] + seed[row][col];
                col = col + 1;
            }
            row = row + 1;
        }
        repeat = repeat + 1;
    }
    return state[rows - 1][cols - 1];
}

int main() {
    return repeat_update(7, 9);
}
"#;

const COMPLETE_STATIC_3D_SOURCE: &str = r#"
int seed[3][4][5];
int state[3][4][5];

int repeat_update() {
    int repeat = 0;
    while (repeat < 4) {
        int plane = 0;
        while (plane < 3) {
            int row = 0;
            while (row < 4) {
                int col = 0;
                while (col < 5) {
                    state[plane][row][col] = seed[plane][row][col];
                    col = col + 1;
                }
                row = row + 1;
            }
            plane = plane + 1;
        }

        plane = 0;
        while (plane < 3) {
            int row = 0;
            while (row < 4) {
                int col = 0;
                while (col < 5) {
                    state[plane][row][col] =
                        state[plane][row][col] + seed[plane][row][col];
                    col = col + 1;
                }
                row = row + 1;
            }
            plane = plane + 1;
        }
        repeat = repeat + 1;
    }
    return state[2][3][4];
}

int main() {
    return repeat_update();
}
"#;

const PARTIAL_STATIC_3D_SOURCE: &str = r#"
int seed[3][4][5];
int state[3][4][5];

int repeat_update() {
    int repeat = 0;
    while (repeat < 4) {
        int plane = 0;
        while (plane < 3) {
            int row = 0;
            while (row < 4) {
                int col = 0;
                while (col < 4) {
                    state[plane][row][col] = seed[plane][row][col];
                    col = col + 1;
                }
                row = row + 1;
            }
            plane = plane + 1;
        }

        plane = 0;
        while (plane < 3) {
            int row = 0;
            while (row < 4) {
                int col = 0;
                while (col < 5) {
                    state[plane][row][col] =
                        state[plane][row][col] + seed[plane][row][col];
                    col = col + 1;
                }
                row = row + 1;
            }
            plane = plane + 1;
        }
        repeat = repeat + 1;
    }
    return state[2][3][4];
}

int main() {
    return repeat_update();
}
"#;

const PARTIAL_DYNAMIC_2D_RESET_SOURCE: &str = r#"
int seed[11][13];
int state[11][13];

int repeat_update(int rows, int cols) {
    int repeat = 0;
    while (repeat < 4) {
        int row = 0;
        while (row < rows) {
            int col = 0;
            while (col < cols - 1) {
                state[row][col] = seed[row][col];
                col = col + 1;
            }
            row = row + 1;
        }

        row = 0;
        while (row < rows) {
            int col = 0;
            while (col < cols) {
                state[row][col] = state[row][col] + seed[row][col];
                col = col + 1;
            }
            row = row + 1;
        }
        repeat = repeat + 1;
    }
    return state[rows - 1][cols - 1];
}

int main() {
    return repeat_update(7, 9);
}
"#;

const READ_BEFORE_RESET_SOURCE: &str = r#"
int seed[11][13];
int state[11][13];

int repeat_update(int rows, int cols) {
    int repeat = 0;
    while (repeat < 3) {
        int carry = state[0][0];
        int row = 0;
        while (row < rows) {
            int col = 0;
            while (col < cols) {
                state[row][col] = seed[row][col];
                col = col + 1;
            }
            row = row + 1;
        }

        row = 0;
        while (row < rows) {
            int col = 0;
            while (col < cols) {
                state[row][col] = state[row][col] + carry;
                col = col + 1;
            }
            row = row + 1;
        }
        repeat = repeat + 1;
    }
    return state[rows - 1][cols - 1];
}

int main() {
    return repeat_update(7, 9);
}
"#;

const OUTER_INDUCTION_SOURCE: &str = r#"
int seed[67];
int state[67];

int repeat_update(int count) {
    int repeat = 0;
    while (repeat < 3) {
        int index = 0;
        while (index < count) {
            state[index] = seed[index];
            index = index + 1;
        }

        index = 0;
        while (index < count) {
            state[index] = state[index] + repeat;
            index = index + 1;
        }
        repeat = repeat + 1;
    }
    return state[count - 1];
}

int main() {
    return repeat_update(31);
}
"#;

const BODY_CALL_SOURCE: &str = r#"
int seed[11][13];
int state[11][13];

int add_bias(int value) {
    return value + 3;
}

int repeat_update(int rows, int cols) {
    int repeat = 0;
    while (repeat < 3) {
        int row = 0;
        while (row < rows) {
            int col = 0;
            while (col < cols) {
                state[row][col] = seed[row][col];
                col = col + 1;
            }
            row = row + 1;
        }

        row = 0;
        while (row < rows) {
            int col = 0;
            while (col < cols) {
                int biased = add_bias(seed[row][col]);
                state[row][col] = state[row][col] + biased;
                col = col + 1;
            }
            row = row + 1;
        }
        repeat = repeat + 1;
    }
    return state[rows - 1][cols - 1];
}

int main() {
    return repeat_update(7, 9);
}
"#;

const EXTRA_OBJECT_WRITE_SOURCE: &str = r#"
int seed[11][13];
int state[11][13];
int audit;

int repeat_update(int rows, int cols) {
    int repeat = 0;
    while (repeat < 3) {
        int row = 0;
        while (row < rows) {
            int col = 0;
            while (col < cols) {
                state[row][col] = seed[row][col];
                col = col + 1;
            }
            row = row + 1;
        }

        row = 0;
        while (row < rows) {
            int col = 0;
            while (col < cols) {
                state[row][col] = state[row][col] + seed[row][col];
                col = col + 1;
            }
            row = row + 1;
        }
        audit = audit + 1;
        repeat = repeat + 1;
    }
    return state[rows - 1][cols - 1] + audit;
}

int main() {
    return repeat_update(7, 9);
}
"#;

const LOOP_CARRIED_SCALAR_SOURCE: &str = r#"
int seed[11][13];
int state[11][13];

int repeat_update(int rows, int cols) {
    int carry = 1;
    int repeat = 0;
    while (repeat < 3) {
        int row = 0;
        while (row < rows) {
            int col = 0;
            while (col < cols) {
                state[row][col] = seed[row][col];
                col = col + 1;
            }
            row = row + 1;
        }

        carry = carry + 1;
        row = 0;
        while (row < rows) {
            int col = 0;
            while (col < cols) {
                state[row][col] = state[row][col] + carry;
                col = col + 1;
            }
            row = row + 1;
        }
        repeat = repeat + 1;
    }
    return state[rows - 1][cols - 1];
}

int main() {
    return repeat_update(7, 9);
}
"#;

const SCALAR_LIVE_OUT_SOURCE: &str = r#"
int seed[11][13];
int state[11][13];

int repeat_update(int rows, int cols) {
    int result = 0;
    int repeat = 0;
    while (repeat < 3) {
        int row = 0;
        while (row < rows) {
            int col = 0;
            while (col < cols) {
                state[row][col] = seed[row][col];
                col = col + 1;
            }
            row = row + 1;
        }

        row = 0;
        while (row < rows) {
            int col = 0;
            while (col < cols) {
                state[row][col] = state[row][col] + seed[row][col];
                col = col + 1;
            }
            row = row + 1;
        }
        result = 7;
        repeat = repeat + 1;
    }
    return state[rows - 1][cols - 1] + result;
}

int main() {
    return repeat_update(7, 9);
}
"#;

const THREE_RUNTIME_BOUNDS_SOURCE: &str = r#"
int seed[11][13];
int delta[11][13][17];
int state[11][13];

int repeat_update(int rows, int cols, int depth) {
    int repeat = 0;
    while (repeat < 3) {
        int row = 0;
        while (row < rows) {
            int col = 0;
            while (col < cols) {
                state[row][col] = seed[row][col];
                col = col + 1;
            }
            row = row + 1;
        }

        row = 0;
        while (row < rows) {
            int col = 0;
            while (col < cols) {
                int layer = 0;
                while (layer < depth) {
                    state[row][col] = state[row][col] + delta[row][col][layer];
                    layer = layer + 1;
                }
                col = col + 1;
            }
            row = row + 1;
        }
        repeat = repeat + 1;
    }
    return state[rows - 1][cols - 1];
}

int main() {
    return repeat_update(7, 9, 5);
}
"#;

fn prepare_program(source: &str) -> MirProgram {
    let mut program = match build_mir(source) {
        Ok(program) => program,
        Err(error) => panic!("failed to build repeat-overwrite MIR: {error}"),
    };
    run_pass(&mut SimplifyCfg, &mut program, "simplify-cfg");
    run_pass(
        &mut ScalarCanonicalization,
        &mut program,
        "scalar-canonicalization",
    );
    run_pass(&mut CopyProp, &mut program, "copy-propagation");
    run_pass(&mut SimplifyCfg, &mut program, "post-scalar simplify-cfg");
    run_pass(&mut ConstFold, &mut program, "constant-folding");
    run_pass(&mut CseLocal, &mut program, "local-cse");
    verify(&program, "fixture preparation");
    program
}

fn run_pass(pass: &mut dyn MirPass, program: &mut MirProgram, name: &str) {
    if let Err(error) = pass.run(program) {
        panic!("{name} failed: {error}");
    }
}

fn run_repeat_overwrite(program: &mut MirProgram) -> MirPassContext {
    let mut pass = LoopRepeatOverwriteElim;
    let mut context = MirPassContext::default();
    if let Err(error) = pass.run_with_context(program, &mut context) {
        panic!("repeat-overwrite elimination failed: {error}");
    }
    context
}

fn assert_rejected(source: &str, reason: &str, expected_rejection: Option<&str>) -> MirPassContext {
    let mut program = prepare_program(source);
    let before = dump_mir(&program);

    let context = run_repeat_overwrite(&mut program);

    assert_eq!(
        context.stats.counter(PASS_NAME, "loops_rewritten"),
        0,
        "unexpected rewrite for {reason}"
    );
    assert_eq!(dump_mir(&program), before, "MIR mutated for {reason}");
    if let Some(counter) = expected_rejection {
        assert_eq!(
            context.stats.counter(PASS_NAME, counter),
            1,
            "unexpected rejection diagnostic for {reason}"
        );
    }
    verify(&program, reason);
    context
}

fn assert_effect_rejection_after_rect_reset(context: &MirPassContext) {
    // These fixtures intentionally pass exact repeat and complete-reset
    // discovery. Their one additional effect must be the rejecting boundary.
    assert_eq!(context.stats.counter(PASS_NAME, "rect_resets_found"), 1);
    assert_eq!(context.stats.counter(PASS_NAME, "rejected_effects"), 1);
}

fn verify(program: &MirProgram, stage: &str) {
    if let Err(error) = verify_mir_program(program) {
        panic!("MIR verification failed after {stage}: {error}");
    }
}

fn function_named<'a>(program: &'a MirProgram, name: &str) -> &'a MirFunction {
    for function in &program.functions {
        if program
            .symbols
            .get(function.symbol)
            .is_some_and(|symbol| symbol.name == name)
        {
            return function;
        }
    }
    panic!("missing MIR function {name}");
}

fn add_repeat_update_passthrough(program: &mut MirProgram) {
    let function_index = program
        .functions
        .iter()
        .position(|function| {
            program
                .symbols
                .get(function.symbol)
                .is_some_and(|symbol| symbol.name == "repeat_update")
        })
        .unwrap_or_else(|| panic!("missing repeat_update"));
    let function = &mut program.functions[function_index];
    let repeat = function
        .locals
        .iter()
        .find_map(|(local, declaration)| {
            (declaration.name.as_deref() == Some("repeat")).then_some(local)
        })
        .unwrap_or_else(|| panic!("missing repeat induction"));
    let update = function
        .blocks
        .iter()
        .find_map(|(block_id, block)| {
            block
                .statements
                .iter()
                .enumerate()
                .rev()
                .find_map(|(index, statement)| {
                    matches!(
                        statement,
                        Statement::Assign {
                            place: Place::Local(destination),
                            rvalue: Rvalue::Binary { .. } | Rvalue::Use(Operand::Copy(_)),
                        } if *destination == repeat
                    )
                    .then_some((block_id, index))
                })
        })
        .unwrap_or_else(|| panic!("missing repeat induction update"));
    let passthrough = function.locals.push(LocalDecl {
        name: Some("repeat_passthrough".to_string()),
        ty: MirType::I32,
        object: None,
        kind: LocalKind::Temp,
    });
    let block = function
        .blocks
        .get_mut(update.0)
        .unwrap_or_else(|| panic!("missing repeat latch"));
    let Statement::Assign { rvalue, .. } = &mut block.statements[update.1] else {
        panic!("repeat update is not an assignment");
    };
    let incoming = rvalue.clone();
    *rvalue = Rvalue::Use(Operand::Copy(Box::new(Place::Local(passthrough))));
    block.statements.insert(
        update.1,
        Statement::Assign {
            place: Place::Local(passthrough),
            rvalue: incoming,
        },
    );
}

fn assert_repeat_overwrite_markers(function: &MirFunction) {
    for (expected, expected_count) in MARKER_COUNTS {
        let count = function
            .locals
            .iter()
            .filter(|(_, declaration)| declaration.name.as_deref() == Some(expected))
            .count();
        assert_eq!(
            count, expected_count,
            "unexpected number of locals named {expected}"
        );
    }
}

fn assert_repeat_control_shape(function: &MirFunction) {
    let repeat = local_named(function, "repeat");
    let seed = local_named(function, ".repeat.overwrite.seed");
    let mut seed_is_last_iteration = false;
    let mut repeat_uses_guarded_seed = false;
    let mut header_keeps_original_end = false;
    let mut latch_keeps_unit_step = false;

    for (_, block) in function.blocks.iter() {
        for statement in &block.statements {
            let Statement::Assign {
                place: Place::Local(destination),
                rvalue,
            } = statement
            else {
                continue;
            };
            match rvalue {
                Rvalue::Use(operand) if *destination == repeat => {
                    repeat_uses_guarded_seed |= operand_local(operand) == Some(seed);
                }
                Rvalue::Binary {
                    op: MirBinaryOp::Mul,
                    lhs,
                    rhs,
                    ..
                } if *destination == seed => {
                    // Four original trips starting at zero make three the
                    // first and only fast-path iteration.
                    seed_is_last_iteration =
                        operand_i32(lhs) == Some(3) || operand_i32(rhs) == Some(3);
                }
                Rvalue::Binary {
                    op: MirBinaryOp::Lt,
                    lhs,
                    rhs,
                    ..
                } => {
                    header_keeps_original_end |=
                        operand_local(lhs) == Some(repeat) && operand_i32(rhs) == Some(4);
                }
                Rvalue::Binary {
                    op: MirBinaryOp::Add,
                    lhs,
                    rhs,
                    ..
                } => {
                    latch_keeps_unit_step |=
                        operand_local(lhs) == Some(repeat) && operand_i32(rhs) == Some(1);
                }
                Rvalue::Use(_)
                | Rvalue::Binary { .. }
                | Rvalue::Unary { .. }
                | Rvalue::Cast { .. }
                | Rvalue::AddressOf(_)
                | Rvalue::Load(_)
                | Rvalue::LoadPointer { .. } => {}
            }
        }
    }

    assert!(
        seed_is_last_iteration,
        "guarded seed must select iteration 3"
    );
    assert!(
        repeat_uses_guarded_seed,
        "outer induction must start from the guarded seed"
    );
    assert!(
        header_keeps_original_end,
        "outer header must retain repeat < 4"
    );
    assert!(latch_keeps_unit_step, "outer latch must retain repeat + 1");
}

fn assert_runtime_bound_guard(function: &MirFunction) {
    let rows = local_named(function, "rows");
    let cols = local_named(function, "cols");
    let guard = local_named(function, ".repeat.overwrite.guard");
    let bound_locals = function
        .locals
        .iter()
        .filter_map(|(local, declaration)| {
            (declaration.name.as_deref() == Some(".repeat.overwrite.bound")).then_some(local)
        })
        .collect::<Vec<_>>();
    let mut comparisons = Vec::new();
    let mut guard_inputs = Vec::new();

    for (_, block) in function.blocks.iter() {
        for statement in &block.statements {
            let Statement::Assign {
                place: Place::Local(destination),
                rvalue,
            } = statement
            else {
                continue;
            };
            if bound_locals.contains(destination) {
                if let Rvalue::Binary {
                    op: MirBinaryOp::Le,
                    lhs,
                    rhs,
                    ..
                } = rvalue
                {
                    if let (Some(source), Some(extent)) = (operand_local(lhs), operand_i32(rhs)) {
                        comparisons.push((source, extent));
                    }
                }
            }
            if *destination != guard {
                continue;
            }
            match rvalue {
                Rvalue::Use(operand) => {
                    if let Some(local) = operand_local(operand) {
                        guard_inputs.push(local);
                    }
                }
                Rvalue::Binary {
                    op: MirBinaryOp::BitAnd,
                    lhs,
                    rhs,
                    ..
                } => {
                    for operand in [lhs, rhs] {
                        if let Some(local) = operand_local(operand) {
                            if local != guard {
                                guard_inputs.push(local);
                            }
                        }
                    }
                }
                Rvalue::Binary { .. }
                | Rvalue::Unary { .. }
                | Rvalue::Cast { .. }
                | Rvalue::AddressOf(_)
                | Rvalue::Load(_)
                | Rvalue::LoadPointer { .. } => {}
            }
        }
    }

    assert!(
        comparisons.contains(&(rows, 11)),
        "rows must be guarded by the target's first dimension"
    );
    assert!(
        comparisons.contains(&(cols, 13)),
        "cols must be guarded by the target's second dimension"
    );
    for bound in bound_locals {
        assert!(
            guard_inputs.contains(&bound),
            "every extent comparison must feed the conjunction"
        );
    }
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
        panic!("expected one local named {name}, found {}", matches.len());
    };
    *local
}

fn operand_local(operand: &Operand) -> Option<LocalId> {
    match operand {
        Operand::Copy(place) | Operand::Move(place) => match place.as_ref() {
            Place::Local(local) => Some(*local),
            Place::Global(_)
            | Place::Deref(_)
            | Place::Index { .. }
            | Place::PointerIndex { .. } => None,
        },
        Operand::Const(_) => None,
    }
}

fn operand_i32(operand: &Operand) -> Option<i32> {
    match operand {
        Operand::Const(ConstValue::I32(value)) => Some(*value),
        Operand::Copy(_) | Operand::Move(_) | Operand::Const(_) => None,
    }
}
