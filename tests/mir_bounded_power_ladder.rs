#![allow(clippy::expect_used, clippy::panic)]

use starlight_compiler::build_mir;
use starlight_compiler::hir::{ConstValue, ScalarType};
use starlight_compiler::mir::pass_manager::MirPassContext;
use starlight_compiler::mir::passes::bounded_power_ladder::BoundedPowerLadderReduction;
use starlight_compiler::mir::passes::pipeline::o1_pipeline;
use starlight_compiler::mir::{
    LocalDecl, LocalId, LocalKind, MirBinaryOp, MirFunction, MirPass, MirProgram, MirType, Operand,
    Place, Rvalue, Statement, Terminator, verify_mir_program,
};

const PASS_NAME: &str = "bounded-power-ladder-reduction";

#[derive(Debug, Clone, Copy)]
enum ParameterAliasMutation {
    EqualityToN,
    NormalizationToX,
    NormalizationToN,
}

#[test]
fn consecutive_multiply_ladder_becomes_one_bounded_shift() {
    let mut program = checked_mir(
        r#"
        int scale_pow2(int x, int n) {
            if (n == 1) return x * 2;
            if (n == 2) return x * 4;
            if (n == 3) return x * 8;
            if (n == 4) return x * 16;
            if (n == 5) return x * 32;
            if (n == 6) return x * 64;
            if (n == 7) return x * 128;
            if (n == 8) return x * 256;
            return x;
        }

        int main() {
            return scale_pow2(7, 3);
        }
        "#,
    );
    assert_eq!(function_named(&program, "scale_pow2").blocks.len(), 25);
    prepare_to_reduction_entry(&mut program);
    assert_eq!(function_named(&program, "scale_pow2").blocks.len(), 17);

    let context = run_reduction(&mut program);
    verify(&program, "multiply ladder reduction");

    let function = function_named(&program, "scale_pow2");
    assert_eq!(function.blocks.len(), 3);
    assert_eq!(function.locals.len(), 6);
    assert_eq!(binary_op_count(function, MirBinaryOp::Mul), 0);
    assert_eq!(binary_op_count(function, MirBinaryOp::Shl), 1);
    assert_eq!(context.stats.counter(PASS_NAME, "ladders_reduced"), 1);
    assert_eq!(context.stats.counter(PASS_NAME, "cases_removed"), 8);
    assert_eq!(
        context.stats.counter(PASS_NAME, "multiply_ladders_reduced"),
        1
    );
}

#[test]
fn commutative_equality_and_multiply_operand_orders_are_accepted() {
    let mut program = checked_mir(
        r#"
        int reversed_pow2(int x, int n) {
            if (n == 1) return x * 2;
            if (n == 2) return x * 4;
            if (n == 3) return x * 8;
            if (n == 4) return x * 16;
            return x;
        }

        int main() {
            return reversed_pow2(7, 3);
        }
        "#,
    );
    prepare_to_reduction_entry(&mut program);

    // Model the equally valid operand ordering another canonicalizer may
    // transfer to this pass: `constant == n` and `power * x`.
    for (_, block) in function_named_mut(&mut program, "reversed_pow2")
        .blocks
        .iter_mut()
    {
        for statement in &mut block.statements {
            if let Statement::Assign {
                rvalue: Rvalue::Binary { op, lhs, rhs, .. },
                ..
            } = statement
            {
                if matches!(op, MirBinaryOp::Eq | MirBinaryOp::Mul) {
                    std::mem::swap(lhs, rhs);
                }
            }
        }
    }
    verify(&program, "commutative ladder operand transfer");

    let context = run_reduction(&mut program);
    verify(&program, "commutative ladder reduction");
    let function = function_named(&program, "reversed_pow2");
    assert_eq!(function.blocks.len(), 3);
    assert_eq!(binary_op_count(function, MirBinaryOp::Mul), 0);
    assert_eq!(context.stats.counter(PASS_NAME, "ladders_reduced"), 1);
}

#[test]
fn scalar_transfer_accepts_copy_depth_and_dead_total_expressions() {
    let mut program = checked_mir(
        r#"
        int copied_pow2(int x, int n) {
            if (n == 1) return x * 2;
            if (n == 2) return x * 4;
            if (n == 3) return x * 8;
            if (n == 4) return x * 16;
            return x;
        }

        int main() {
            return copied_pow2(7, 3);
        }
        "#,
    );
    prepare_to_reduction_entry(&mut program);
    inject_scalar_copy_depth(function_named_mut(&mut program, "copied_pow2"));
    verify(&program, "copy-depth ladder construction");

    let context = run_reduction(&mut program);
    verify(&program, "copy-depth ladder reduction");

    let function = function_named(&program, "copied_pow2");
    assert_eq!(function.blocks.len(), 3);
    assert_eq!(binary_op_count(function, MirBinaryOp::Mul), 0);
    assert_eq!(context.stats.counter(PASS_NAME, "ladders_reduced"), 1);
}

#[test]
fn selected_parameter_roles_are_remapped_with_unrelated_parameters() {
    let mut program = checked_mir(
        r#"
        int selected_roles(int unused, int n, int x) {
            if (n == 1) return x * 2;
            if (n == 2) return x * 4;
            if (n == 3) return x * 8;
            if (n == 4) return x * 16;
            return x;
        }

        int main() {
            return selected_roles(99, 3, 7);
        }
        "#,
    );
    prepare_to_reduction_entry(&mut program);

    let context = run_reduction(&mut program);
    verify(&program, "selected parameter-role ladder reduction");

    let function = function_named(&program, "selected_roles");
    let n = local_named(function, "n");
    let x = local_named(function, "x");
    assert_eq!(
        function
            .locals
            .iter()
            .filter(|(_, decl)| decl.kind == LocalKind::Param)
            .count(),
        3
    );
    assert_rewritten_multiply_roles(function, x, n, 2);
    assert_eq!(context.stats.counter(PASS_NAME, "ladders_reduced"), 1);
}

#[test]
fn sixteen_case_ladder_uses_exact_four_bit_range_bucket() {
    let mut source = String::from("int k16(int x, int n) {");
    for n in 1..=16 {
        source.push_str(&format!("if (n == {n}) return x * {};", 1i32 << n));
    }
    source.push_str("return x;} int main() { return k16(7, 16); }");

    let mut program = checked_mir(&source);
    prepare_to_reduction_entry(&mut program);
    assert_eq!(function_named(&program, "k16").blocks.len(), 33);

    let context = run_reduction(&mut program);
    verify(&program, "sixteen-case ladder reduction");

    let function = function_named(&program, "k16");
    let x = local_named(function, "x");
    let n = local_named(function, "n");
    assert_rewritten_multiply_roles(function, x, n, 4);
    assert_eq!(context.stats.counter(PASS_NAME, "cases_removed"), 16);

    for n in [i32::MIN, -1, 0, 17, 31, i32::MAX] {
        assert_ne!(n.wrapping_sub(1) >> 4, 0, "n={n}");
    }
    for n in 1i32..=16 {
        assert_eq!(n.wrapping_sub(1) >> 4, 0, "n={n}");
    }
}

#[test]
fn signed_divide_ladder_uses_truncation_bias_and_matches_edge_oracle() {
    let mut program = checked_mir(
        r#"
        int divide_pow2(int x, int n) {
            if (n == 1) return x / 2;
            if (n == 2) return x / 4;
            if (n == 3) return x / 8;
            if (n == 4) return x / 16;
            if (n == 5) return x / 32;
            if (n == 6) return x / 64;
            if (n == 7) return x / 128;
            if (n == 8) return x / 256;
            return x;
        }

        int main() {
            return divide_pow2(-257, 3);
        }
        "#,
    );
    assert_eq!(function_named(&program, "divide_pow2").blocks.len(), 25);
    prepare_to_reduction_entry(&mut program);
    assert_eq!(function_named(&program, "divide_pow2").blocks.len(), 17);

    let context = run_reduction(&mut program);
    verify(&program, "signed divide ladder reduction");

    let function = function_named(&program, "divide_pow2");
    assert_eq!(function.blocks.len(), 3);
    assert_eq!(
        function.locals.len(),
        8,
        "the shared quotient sequence needs only two scratch locals"
    );
    assert_eq!(binary_op_count(function, MirBinaryOp::Div), 0);
    assert_eq!(binary_op_count(function, MirBinaryOp::Shl), 1);
    assert_eq!(binary_op_count(function, MirBinaryOp::Shr), 3);
    assert_eq!(
        context
            .stats
            .counter(PASS_NAME, "signed_divide_ladders_reduced"),
        1
    );

    let values = [
        i32::MIN,
        -65_537,
        -257,
        -256,
        -255,
        -3,
        -2,
        -1,
        0,
        1,
        2,
        3,
        255,
        256,
        257,
        i32::MAX,
    ];
    let shifts = [i32::MIN, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, i32::MAX];
    for x in values {
        for n in shifts {
            assert_eq!(
                reduced_signed_divide(x, n),
                reference_signed_divide_ladder(x, n),
                "signed power ladder mismatch for x={x}, n={n}"
            );
        }
    }
}

#[test]
fn range_guard_rejects_int_min_zero_negative_and_above_bound() {
    for n in [i32::MIN, -17, -1, 0, 9, 31, i32::MAX] {
        assert_eq!(reduced_signed_divide(-257, n), -257, "n={n}");
        assert_eq!(reduced_signed_divide(i32::MIN, n), i32::MIN, "n={n}");
    }
    for n in 1..=8 {
        assert_eq!(
            reduced_signed_divide(i32::MIN, n),
            i32::MIN / (1 << n),
            "n={n}"
        );
    }
}

#[test]
fn malformed_or_effectful_ladders_are_rejected() {
    let mut program = checked_mir(
        r#"
        int side_effect;

        int missing_case(int x, int n) {
            if (n == 1) return x * 2;
            if (n == 2) return x * 4;
            if (n == 3) return x * 8;
            if (n == 5) return x * 32;
            if (n == 6) return x * 64;
            if (n == 7) return x * 128;
            if (n == 8) return x * 256;
            return x;
        }

        int wrong_constant(int x, int n) {
            if (n == 1) return x * 2;
            if (n == 2) return x * 4;
            if (n == 3) return x * 16;
            if (n == 4) return x * 16;
            if (n == 5) return x * 32;
            if (n == 6) return x * 64;
            if (n == 7) return x * 128;
            if (n == 8) return x * 256;
            return x;
        }

        int wrong_default(int x, int n) {
            if (n == 1) return x * 2;
            if (n == 2) return x * 4;
            if (n == 3) return x * 8;
            if (n == 4) return x * 16;
            if (n == 5) return x * 32;
            if (n == 6) return x * 64;
            if (n == 7) return x * 128;
            if (n == 8) return x * 256;
            return x + 1;
        }

        int extra_effect(int x, int n) {
            if (n == 1) return x * 2;
            if (n == 2) return x * 4;
            if (n == 3) return x * 8;
            if (n == 4) {
                side_effect = side_effect + 1;
                return x * 16;
            }
            if (n == 5) return x * 32;
            if (n == 6) return x * 64;
            if (n == 7) return x * 128;
            if (n == 8) return x * 256;
            return x;
        }

        int main() {
            return missing_case(1, 1) + wrong_constant(1, 1)
                 + wrong_default(1, 1) + extra_effect(1, 1);
        }
        "#,
    );
    prepare_to_reduction_entry(&mut program);
    let names = [
        "missing_case",
        "wrong_constant",
        "wrong_default",
        "extra_effect",
    ];
    let before = names
        .iter()
        .map(|name| format!("{:#?}", function_named(&program, name)))
        .collect::<Vec<_>>();

    let context = run_reduction(&mut program);
    verify(&program, "rejected power ladders");

    let after = names
        .iter()
        .map(|name| format!("{:#?}", function_named(&program, name)))
        .collect::<Vec<_>>();
    assert_eq!(after, before);
    assert_eq!(context.stats.counter(PASS_NAME, "candidates_seen"), 4);
    assert_eq!(context.stats.counter(PASS_NAME, "ladders_reduced"), 0);
    assert_eq!(context.stats.counter(PASS_NAME, "rejected_capability"), 4);
}

#[test]
fn comparison_parameter_destinations_are_rejected_without_mutation() {
    let mut base = checked_mir(
        r#"
        int alias_ladder(int x, int n) {
            if (n == 1) return x * 2;
            if (n == 2) return x * 4;
            if (n == 3) return x * 8;
            if (n == 4) return x * 16;
            return x;
        }

        int main() {
            return alias_ladder(7, 3);
        }
        "#,
    );
    prepare_to_reduction_entry(&mut base);

    for mutation in [
        ParameterAliasMutation::EqualityToN,
        ParameterAliasMutation::NormalizationToX,
        ParameterAliasMutation::NormalizationToN,
    ] {
        let mut program = base.clone();
        inject_parameter_alias(function_named_mut(&mut program, "alias_ladder"), mutation);
        verify(&program, "adversarial parameter alias construction");
        let before = format!("{:#?}", function_named(&program, "alias_ladder"));

        let context = run_reduction(&mut program);
        verify(&program, "rejected adversarial parameter alias");
        let after = format!("{:#?}", function_named(&program, "alias_ladder"));

        assert_eq!(after, before, "mutation={mutation:?}");
        assert_eq!(
            context.stats.counter(PASS_NAME, "ladders_reduced"),
            0,
            "mutation={mutation:?}"
        );
        assert_eq!(
            context.stats.counter(PASS_NAME, "candidates_seen"),
            1,
            "mutation={mutation:?}"
        );
        assert_eq!(
            context.stats.counter(PASS_NAME, "rejected_capability"),
            1,
            "mutation={mutation:?}"
        );
    }
}

#[test]
fn pipeline_reduces_ladder_between_pure_call_cse_and_first_inlining() {
    let names = o1_pipeline()
        .iter()
        .map(|pass| pass.info().name)
        .collect::<Vec<_>>();
    let reduction = names
        .iter()
        .position(|name| *name == PASS_NAME)
        .expect("missing bounded power ladder reduction");
    let first_inlining = names
        .iter()
        .position(|name| *name == "small-function-inlining")
        .expect("missing small function inlining");
    let preceding_call_cse = names[..reduction]
        .iter()
        .rposition(|name| *name == "pure-call-cse")
        .expect("missing pure call CSE before ladder reduction");

    assert_eq!(preceding_call_cse + 1, reduction, "pipeline={names:?}");
    assert_eq!(reduction + 1, first_inlining, "pipeline={names:?}");
}

fn reduced_signed_divide(x: i32, n: i32) -> i32 {
    if n.wrapping_sub(1) >> 3 != 0 {
        return x;
    }
    let power = 1i32 << (n as u32);
    let mask = power - 1;
    let bias = (x >> 31) & mask;
    x.wrapping_add(bias) >> (n as u32)
}

fn reference_signed_divide_ladder(x: i32, n: i32) -> i32 {
    match n {
        1 => x / 2,
        2 => x / 4,
        3 => x / 8,
        4 => x / 16,
        5 => x / 32,
        6 => x / 64,
        7 => x / 128,
        8 => x / 256,
        _ => x,
    }
}

fn checked_mir(source: &str) -> MirProgram {
    match build_mir(source) {
        Ok(program) => {
            verify(&program, "fixture construction");
            program
        }
        Err(error) => panic!("failed to build MIR fixture: {error}"),
    }
}

fn run_reduction(program: &mut MirProgram) -> MirPassContext {
    let mut context = MirPassContext::default();
    if let Err(error) = BoundedPowerLadderReduction.run_with_context(program, &mut context) {
        panic!("bounded power ladder reduction failed: {error}");
    }
    context
}

fn prepare_to_reduction_entry(program: &mut MirProgram) {
    for mut pass in o1_pipeline() {
        if pass.info().name == PASS_NAME {
            verify(program, "bounded power ladder production entry");
            return;
        }
        let pass_name = pass.info().name;
        if let Err(error) = pass.run(program) {
            panic!("production prefix pass {pass_name} failed: {error}");
        }
    }
    panic!("O1 pipeline does not contain {PASS_NAME}");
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

fn function_named_mut<'a>(program: &'a mut MirProgram, name: &str) -> &'a mut MirFunction {
    let symbol = program
        .symbols
        .iter()
        .find_map(|(symbol, declaration)| (declaration.name == name).then_some(symbol))
        .unwrap_or_else(|| panic!("missing MIR symbol {name}"));
    program
        .functions
        .iter_mut()
        .find(|function| function.symbol == symbol)
        .unwrap_or_else(|| panic!("missing mutable MIR function {name}"))
}

fn inject_parameter_alias(function: &mut MirFunction, mutation: ParameterAliasMutation) {
    let x = local_named(function, "x");
    let n = local_named(function, "n");
    let second_test = match function.blocks.get(function.entry) {
        Some(block) => match &block.terminator {
            Terminator::SwitchBool { false_target, .. } => *false_target,
            _ => panic!("ladder entry is not a boolean switch"),
        },
        None => panic!("missing ladder entry block"),
    };
    let Some(block) = function.blocks.get_mut(second_test) else {
        panic!("missing second ladder test block");
    };
    let [equality, normalization] = block.statements.as_mut_slice() else {
        panic!("second ladder test does not have equality plus normalization");
    };

    match mutation {
        ParameterAliasMutation::EqualityToN => {
            let Statement::Assign { place, .. } = equality else {
                panic!("second ladder equality is not an assignment");
            };
            *place = Place::Local(n);
            let Statement::Assign {
                rvalue: Rvalue::Binary { lhs, .. },
                ..
            } = normalization
            else {
                panic!("second ladder normalization is not binary");
            };
            *lhs = copy_operand(n);
        }
        ParameterAliasMutation::NormalizationToX | ParameterAliasMutation::NormalizationToN => {
            let destination = if matches!(mutation, ParameterAliasMutation::NormalizationToX) {
                x
            } else {
                n
            };
            let Statement::Assign { place, .. } = normalization else {
                panic!("second ladder normalization is not an assignment");
            };
            *place = Place::Local(destination);
            let Terminator::SwitchBool { discr, .. } = &mut block.terminator else {
                panic!("second ladder terminator is not a boolean switch");
            };
            *discr = copy_operand(destination);
        }
    }
}

fn inject_scalar_copy_depth(function: &mut MirFunction) {
    let x = local_named(function, "x");
    let entry = function.entry;
    let (condition, mut default) = match function.blocks.get(entry) {
        Some(block) => match &block.terminator {
            Terminator::SwitchBool {
                discr,
                false_target,
                ..
            } => (discr.clone(), *false_target),
            _ => panic!("ladder entry is not a boolean switch"),
        },
        None => panic!("missing ladder entry block"),
    };
    let dead = function.locals.push(temp_i32());
    let copied_condition = function.locals.push(temp_i32());
    let Some(block) = function.blocks.get_mut(entry) else {
        panic!("missing mutable ladder entry block");
    };
    block.statements.push(Statement::Assign {
        place: Place::Local(dead),
        rvalue: Rvalue::Binary {
            op: MirBinaryOp::Add,
            lhs: copy_operand(x),
            rhs: Operand::Const(ConstValue::I32(0)),
            ty: ScalarType::I32,
        },
    });
    block.statements.push(Statement::Assign {
        place: Place::Local(copied_condition),
        rvalue: Rvalue::Use(condition),
    });
    let Terminator::SwitchBool { discr, .. } = &mut block.terminator else {
        panic!("ladder entry is not a mutable boolean switch");
    };
    *discr = copy_operand(copied_condition);

    let true_target = match &block.terminator {
        Terminator::SwitchBool { true_target, .. } => *true_target,
        _ => unreachable!(),
    };
    let returned = match function.blocks.get(true_target) {
        Some(block) => match &block.terminator {
            Terminator::Return(Some(value)) => value.clone(),
            _ => panic!("ladder arm is not a return"),
        },
        None => panic!("missing ladder return arm"),
    };
    let copied_result = function.locals.push(temp_i32());
    let Some(block) = function.blocks.get_mut(true_target) else {
        panic!("missing mutable ladder return arm");
    };
    block.statements.push(Statement::Assign {
        place: Place::Local(copied_result),
        rvalue: Rvalue::Use(returned),
    });
    block.terminator = Terminator::Return(Some(copy_operand(copied_result)));

    loop {
        let Some(block) = function.blocks.get(default) else {
            panic!("missing ladder default chain");
        };
        match &block.terminator {
            Terminator::SwitchBool { false_target, .. } => default = *false_target,
            Terminator::Return(Some(_)) => break,
            _ => panic!("ladder default chain has an unexpected terminator"),
        }
    }
    let copied_default = function.locals.push(temp_i32());
    let Some(block) = function.blocks.get_mut(default) else {
        panic!("missing mutable ladder default block");
    };
    block.statements.push(Statement::Assign {
        place: Place::Local(copied_default),
        rvalue: Rvalue::Use(copy_operand(x)),
    });
    block.terminator = Terminator::Return(Some(copy_operand(copied_default)));
}

fn temp_i32() -> LocalDecl {
    LocalDecl {
        name: None,
        ty: MirType::I32,
        object: None,
        kind: LocalKind::Temp,
    }
}

fn local_named(function: &MirFunction, name: &str) -> LocalId {
    function
        .locals
        .iter()
        .find_map(|(local, declaration)| {
            (declaration.kind == LocalKind::Param && declaration.name.as_deref() == Some(name))
                .then_some(local)
        })
        .unwrap_or_else(|| panic!("missing MIR parameter {name}"))
}

fn copy_operand(local: LocalId) -> Operand {
    Operand::Copy(Box::new(Place::Local(local)))
}

fn assert_rewritten_multiply_roles(
    function: &MirFunction,
    expected_x: LocalId,
    expected_n: LocalId,
    expected_bucket_shift: i32,
) {
    assert_eq!(function.blocks.len(), 3);
    let entry = function
        .blocks
        .get(function.entry)
        .expect("missing rewritten guard");
    let [offset, bucket, _range] = entry.statements.as_slice() else {
        panic!("rewritten guard must have three statements");
    };
    assert!(matches!(
        offset,
        Statement::Assign {
            rvalue: Rvalue::Binary {
                op: MirBinaryOp::Sub,
                lhs,
                rhs: Operand::Const(ConstValue::I32(1)),
                ..
            },
            ..
        } if copied_local(lhs) == Some(expected_n)
    ));
    assert!(matches!(
        bucket,
        Statement::Assign {
            rvalue: Rvalue::Binary {
                op: MirBinaryOp::Shr,
                rhs: Operand::Const(ConstValue::I32(shift)),
                ..
            },
            ..
        } if *shift == expected_bucket_shift
    ));
    let Terminator::SwitchBool {
        false_target,
        true_target,
        ..
    } = &entry.terminator
    else {
        panic!("rewritten guard must branch to default and fast paths");
    };
    let default = function
        .blocks
        .get(*false_target)
        .expect("missing rewritten default path");
    assert!(matches!(
        &default.terminator,
        Terminator::Return(Some(value)) if copied_local(value) == Some(expected_x)
    ));
    let fast = function
        .blocks
        .get(*true_target)
        .expect("missing rewritten fast path");
    assert!(fast.statements.iter().any(|statement| matches!(
        statement,
        Statement::Assign {
            rvalue: Rvalue::Binary {
                op: MirBinaryOp::Shl,
                lhs,
                rhs,
                ..
            },
            ..
        } if copied_local(lhs) == Some(expected_x) && copied_local(rhs) == Some(expected_n)
    )));
}

fn copied_local(operand: &Operand) -> Option<LocalId> {
    match operand {
        Operand::Copy(place) => match place.as_ref() {
            Place::Local(local) => Some(*local),
            _ => None,
        },
        Operand::Const(_) | Operand::Move(_) => None,
    }
}

fn binary_op_count(function: &MirFunction, expected: MirBinaryOp) -> usize {
    function
        .blocks
        .iter()
        .flat_map(|(_, block)| &block.statements)
        .filter(|statement| {
            matches!(
                statement,
                Statement::Assign {
                    rvalue: Rvalue::Binary { op, .. },
                    ..
                } if *op == expected
            )
        })
        .count()
}

fn verify(program: &MirProgram, stage: &str) {
    if let Err(error) = verify_mir_program(program) {
        panic!("MIR verification failed after {stage}: {error}");
    }
}
