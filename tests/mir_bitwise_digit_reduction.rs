#![allow(clippy::panic)]

use starlight_compiler::build_mir;
use starlight_compiler::hir::{ConstValue, ScalarType};
use starlight_compiler::mir::analysis::{Cfg, DominatorTree, LoopInfo};
use starlight_compiler::mir::pass_manager::MirPassContext;
use starlight_compiler::mir::passes::loop_bitwise_digit_reduction::LoopBitwiseDigitReduction;
use starlight_compiler::mir::passes::loop_group::{LoopOptimizerPipeline, ScalarCleanupPipeline};
use starlight_compiler::mir::{
    BasicBlock, LocalDecl, LocalKind, MirBinaryOp, MirFunction, MirPass, MirProgram, MirType,
    Operand, Place, Rvalue, Statement, Terminator, verify_mir_program,
};

const PASS_NAME: &str = "loop-bitwise-digit-reduction";

#[derive(Clone, Copy)]
enum DigitOp {
    And,
    Or,
    Xor,
}

#[test]
fn signed_power_of_two_quotient_summary_matches_i32_edge_oracle() {
    let values = [i32::MIN, -257, -17, -1, 0, 1, 17, 257, i32::MAX];
    for divisor in [2i32, 4, 8, 16, 1 << 30] {
        let shift = divisor.ilog2() as i32;
        let zero_limit = (32 + shift - 1) / shift;
        for rounds in [
            i32::MIN,
            -1,
            0,
            1,
            zero_limit - 1,
            zero_limit,
            zero_limit + 1,
            i32::MAX,
        ] {
            for value in values {
                assert_eq!(
                    quotient_reference(value, divisor, rounds),
                    quotient_summary(value, divisor, rounds),
                    "summary disagrees for value={value}, divisor={divisor}, rounds={rounds}"
                );
            }
        }
    }
}

#[test]
fn collapses_two_nested_dynamic_power_of_two_quotient_loops() {
    let mut program = prepare_program(TWO_DYNAMIC_QUOTIENTS_SOURCE);
    let function = function_named(&program, "quotient_pair");
    assert_eq!(natural_loop_count(function), 3);
    let before_locals = function.locals.len();

    let context = run_digit_reduction(&mut program);

    assert_eq!(
        context.stats.counter(PASS_NAME, "quotient_loops_collapsed"),
        2
    );
    assert_eq!(context.stats.counter(PASS_NAME, "collapsed_loops"), 2);
    let function = function_named(&program, "quotient_pair");
    assert_eq!(natural_loop_count(function), 1);
    assert_eq!(binary_op_count(function, MirBinaryOp::Div), 0);
    assert_eq!(
        function.locals.len(),
        before_locals,
        "the summary must reuse loop-private temporaries"
    );
    verify(&program, "two dynamic quotient summaries");
}

#[test]
fn rejects_standalone_dynamic_quotient_loop_as_unprofitable() {
    let mut program = prepare_program(STANDALONE_DYNAMIC_QUOTIENT_SOURCE);
    let before = format!("{program:#?}");

    let context = run_digit_reduction(&mut program);

    assert_eq!(context.stats.counter(PASS_NAME, "collapsed_loops"), 0);
    assert!(context.stats.counter(PASS_NAME, "rejected_profitability") >= 1);
    assert_eq!(format!("{program:#?}"), before);
    verify(&program, "standalone dynamic quotient rejection");
}

#[test]
fn rejects_dynamic_divisor_and_additional_live_state() {
    let mut program = prepare_program(UNSAFE_DYNAMIC_QUOTIENTS_SOURCE);
    let before = format!("{program:#?}");

    let context = run_digit_reduction(&mut program);

    assert_eq!(context.stats.counter(PASS_NAME, "collapsed_loops"), 0);
    assert!(context.stats.counter(PASS_NAME, "rejected_divisor") >= 1);
    assert!(context.stats.counter(PASS_NAME, "rejected_live_out") >= 1);
    assert_eq!(format!("{program:#?}"), before);
    verify(&program, "unsafe dynamic quotient rejection");
}

#[test]
fn rejects_address_exposed_dynamic_quotient_state() {
    let mut program = prepare_program(TWO_DYNAMIC_QUOTIENTS_SOURCE);
    let states = natural_loop_info(function_named(&program, "quotient_pair"))
        .loops
        .iter()
        .filter_map(|natural_loop| {
            let latch = natural_loop.unique_latch()?;
            function_named(&program, "quotient_pair")
                .blocks
                .get(latch)?
                .statements
                .iter()
                .find_map(|statement| {
                    let Statement::Assign {
                        rvalue:
                            Rvalue::Binary {
                                op: MirBinaryOp::Div,
                                lhs: Operand::Copy(place),
                                ..
                            },
                        ..
                    } = statement
                    else {
                        return None;
                    };
                    let Place::Local(state) = place.as_ref() else {
                        return None;
                    };
                    Some(*state)
                })
        })
        .collect::<Vec<_>>();
    assert_eq!(states.len(), 2);

    let function = function_named_mut(&mut program, "quotient_pair");
    let mut address_takes = Vec::with_capacity(states.len());
    for state in states {
        let pointer = function.locals.push(LocalDecl {
            name: Some(".quotient.address".to_string()),
            ty: MirType::Pointer {
                pointee: ScalarType::I32,
            },
            object: None,
            kind: LocalKind::Temp,
        });
        address_takes.push(Statement::Assign {
            place: Place::Local(pointer),
            rvalue: Rvalue::AddressOf(Place::Local(state)),
        });
    }
    function
        .blocks
        .get_mut(function.entry)
        .unwrap_or_else(|| panic!("missing quotient entry"))
        .statements
        .splice(0..0, address_takes);
    verify(&program, "address-exposed dynamic quotient fixture");
    let before = format!("{program:#?}");

    let context = run_digit_reduction(&mut program);

    assert_eq!(context.stats.counter(PASS_NAME, "collapsed_loops"), 0);
    assert_eq!(
        context.stats.counter(PASS_NAME, "rejected_address_taken"),
        2
    );
    assert_eq!(format!("{program:#?}"), before);
    verify(&program, "address-exposed dynamic quotient rejection");
}

#[test]
fn collapses_fixed_trip_and_or_reductions() {
    // The edge grid is also the semantic oracle for the rewrite. In
    // particular, negative signed remainders never compare equal to +1, so a
    // negative input contributes no bits, including `i32::MIN`.
    let edges = [i32::MIN, -3, -2, -1, 0, 1, 2, 3, 17, i32::MAX];
    for rounds in [1, 7, 16, 31, 32, 33, 64] {
        for lhs in edges {
            for rhs in edges {
                for op in [DigitOp::And, DigitOp::Or] {
                    assert_eq!(
                        digit_reference(lhs, rhs, rounds, op),
                        digit_closed_form(lhs, rhs, rounds, op),
                        "closed form disagrees for lhs={lhs}, rhs={rhs}, rounds={rounds}"
                    );
                }
            }
        }
    }

    let mut program = prepare_program(&digit_source(32, false));
    assert_eq!(natural_loop_count(function_named(&program, "digit_and")), 1);
    assert_eq!(natural_loop_count(function_named(&program, "digit_or")), 1);
    let before_locals = program
        .functions
        .iter()
        .map(|function| function.locals.len())
        .collect::<Vec<_>>();

    let context = run_digit_reduction(&mut program);

    assert_eq!(context.stats.counter(PASS_NAME, "collapsed_loops"), 2);
    assert_eq!(context.stats.counter(PASS_NAME, "eliminated_backedges"), 2);
    assert_eq!(
        program
            .functions
            .iter()
            .map(|function| function.locals.len())
            .collect::<Vec<_>>(),
        before_locals,
        "the summary should reuse dead loop temporaries instead of increasing register pressure"
    );
    for name in ["digit_and", "digit_or"] {
        let function = function_named(&program, name);
        assert_eq!(natural_loop_count(function), 0, "{name} kept a backedge");
        assert_eq!(binary_op_count(function, MirBinaryOp::Div), 0);
        assert_eq!(binary_op_count(function, MirBinaryOp::Rem), 0);
    }
    verify(&program, "exact 32-round rewrite");
}

#[test]
fn collapses_branchy_signed_digit_xor_reduction() {
    let edges = [i32::MIN, -3, -2, -1, 0, 1, 2, 3, 17, i32::MAX];
    for rounds in [1, 7, 16, 31, 32, 33, 64] {
        for lhs in edges {
            for rhs in edges {
                assert_eq!(
                    digit_reference(lhs, rhs, rounds, DigitOp::Xor),
                    digit_closed_form(lhs, rhs, rounds, DigitOp::Xor),
                    "closed form disagrees for lhs={lhs}, rhs={rhs}, rounds={rounds}"
                );
            }
        }
    }

    let mut program = prepare_program(&digit_xor_source(32));
    assert_eq!(natural_loop_count(function_named(&program, "digit_xor")), 1);
    let before_locals = function_named(&program, "digit_xor").locals.len();

    let context = run_digit_reduction(&mut program);

    assert_eq!(context.stats.counter(PASS_NAME, "collapsed_loops"), 1);
    let function = function_named(&program, "digit_xor");
    assert_eq!(natural_loop_count(function), 0);
    assert_eq!(binary_op_count(function, MirBinaryOp::Div), 0);
    assert_eq!(binary_op_count(function, MirBinaryOp::Rem), 0);
    assert_eq!(
        function.locals.len(),
        before_locals,
        "the summary should reuse dead loop temporaries"
    );
    verify(&program, "branchy signed digit xor rewrite");
}

#[test]
fn collapses_16_round_reduction_with_low_bit_mask() {
    assert_eq!(
        digit_reference(0x1234_5678, 0x7fff_ffff, 16, DigitOp::And),
        digit_closed_form(0x1234_5678, 0x7fff_ffff, 16, DigitOp::And)
    );
    let mut program = prepare_program(&digit_source(16, false));

    let context = run_digit_reduction(&mut program);

    assert_eq!(context.stats.counter(PASS_NAME, "collapsed_loops"), 2);
    for name in ["digit_and", "digit_or"] {
        let function = function_named(&program, name);
        assert_eq!(natural_loop_count(function), 0);
        assert_eq!(binary_op_count(function, MirBinaryOp::Div), 0);
        assert_eq!(binary_op_count(function, MirBinaryOp::Rem), 0);
    }
    verify(&program, "16-round masked rewrite");
}

#[test]
fn collapses_equivalent_reordered_digit_dataflow() {
    let mut program = prepare_program(&digit_source(32, false));
    for name in ["digit_and", "digit_or"] {
        let latch = natural_loop_info(function_named(&program, name)).loops[0]
            .unique_latch()
            .unwrap_or_else(|| panic!("expected canonical digit loop"));
        let body = function_named_mut(&mut program, name)
            .blocks
            .get_mut(latch)
            .unwrap_or_else(|| panic!("missing digit loop body"));
        let remainder_indices = body
            .statements
            .iter()
            .enumerate()
            .filter_map(|(index, statement)| {
                matches!(
                    statement,
                    Statement::Assign {
                        rvalue: Rvalue::Binary {
                            op: MirBinaryOp::Rem,
                            ..
                        },
                        ..
                    }
                )
                .then_some(index)
            })
            .collect::<Vec<_>>();
        let [first, second] = remainder_indices.as_slice() else {
            panic!("expected two digit remainders");
        };
        body.statements.swap(*first, *second);
    }
    verify(&program, "reordered digit dataflow fixture");

    let context = run_digit_reduction(&mut program);

    assert_eq!(context.stats.counter(PASS_NAME, "collapsed_loops"), 2);
    for name in ["digit_and", "digit_or"] {
        assert_eq!(natural_loop_count(function_named(&program, name)), 0);
    }
    verify(&program, "reordered digit dataflow rewrite");
}

#[test]
fn collapses_digit_reduction_with_dead_scalar_noise() {
    let mut program = prepare_program(&digit_source(32, false));
    for name in ["digit_and", "digit_or"] {
        insert_dead_binary(&mut program, name, MirBinaryOp::Add, 25);
    }
    verify(&program, "digit reduction with dead scalar noise fixture");

    let context = run_digit_reduction(&mut program);

    assert_eq!(context.stats.counter(PASS_NAME, "collapsed_loops"), 2);
    for name in ["digit_and", "digit_or"] {
        assert_eq!(natural_loop_count(function_named(&program, name)), 0);
    }
    verify(&program, "digit reduction with dead scalar noise rewrite");
}

#[test]
fn rejects_digit_reduction_with_potentially_trapping_noise() {
    let mut program = prepare_program(&digit_source(32, false));
    for name in ["digit_and", "digit_or"] {
        insert_dead_binary(&mut program, name, MirBinaryOp::Div, 0);
    }
    let before = format!("{program:#?}");

    let context = run_digit_reduction(&mut program);

    assert_eq!(context.stats.counter(PASS_NAME, "collapsed_loops"), 0);
    assert_eq!(format!("{program:#?}"), before);
    verify(&program, "potentially trapping scalar noise rejection");
}

#[test]
fn rejects_negative_round_count_without_mutation() {
    let mut program = prepare_program(&digit_source(-1, false));
    let before = format!("{program:#?}");

    let context = run_digit_reduction(&mut program);

    assert_eq!(context.stats.counter(PASS_NAME, "collapsed_loops"), 0);
    assert!(context.stats.counter(PASS_NAME, "rejected_trip_count") >= 2);
    assert_eq!(format!("{program:#?}"), before);
    verify(&program, "negative round rejection");
}

#[test]
fn rejects_loop_carried_input_live_on_exit() {
    // The original loop leaves `a == 0`. The first implementation deliberately
    // rejects this live-out instead of silently exposing the entry value used
    // by the closed form.
    let mut program = prepare_program(&digit_source(32, true));
    let before = format!("{program:#?}");

    let context = run_digit_reduction(&mut program);

    assert_eq!(context.stats.counter(PASS_NAME, "collapsed_loops"), 0);
    assert!(context.stats.counter(PASS_NAME, "rejected_live_out") >= 2);
    assert_eq!(format!("{program:#?}"), before);
    verify(&program, "live-out rejection");
}

#[test]
fn rejects_non_dominating_unreachable_preheader() {
    let mut program = prepare_program(&digit_source(32, false));
    let header = natural_loop_info(function_named(&program, "digit_and")).loops[0].header;
    let function = function_named_mut(&mut program, "digit_and");
    // Make the loop header the real entry while leaving the old initialized
    // preheader as an unreachable CFG predecessor. A predecessor-only check
    // would incorrectly consume constants from that dead block.
    function.entry = header;
    verify(&program, "non-dominating preheader fixture");
    let before = format!("{:#?}", function_named(&program, "digit_and"));

    let context = run_digit_reduction(&mut program);

    assert_eq!(context.stats.counter(PASS_NAME, "collapsed_loops"), 1);
    assert!(context.stats.counter(PASS_NAME, "rejected_preheader") >= 1);
    assert_eq!(
        format!("{:#?}", function_named(&program, "digit_and")),
        before
    );
    verify(&program, "non-dominating preheader rejection");
}

#[test]
fn collapses_two_candidates_in_one_function() {
    let mut program = prepare_program(TWO_REDUCTIONS_ONE_FUNCTION_SOURCE);
    assert_eq!(
        natural_loop_count(function_named(&program, "digit_both")),
        2
    );

    let context = run_digit_reduction(&mut program);

    assert_eq!(context.stats.counter(PASS_NAME, "collapsed_loops"), 2);
    let function = function_named(&program, "digit_both");
    assert_eq!(natural_loop_count(function), 0);
    assert_eq!(binary_op_count(function, MirBinaryOp::Div), 0);
    assert_eq!(binary_op_count(function, MirBinaryOp::Rem), 0);
    verify(&program, "two same-function rewrites");
}

#[test]
fn rejects_unreachable_body_side_entry() {
    let mut program = prepare_program(&digit_source(32, false));
    let body = natural_loop_info(function_named(&program, "digit_and")).loops[0]
        .unique_latch()
        .unwrap_or_else(|| panic!("expected canonical digit loop"));
    let function = function_named_mut(&mut program, "digit_and");
    // This block is deliberately unreachable, but it is still a CFG
    // predecessor of the body. The rewrite must not rely on an earlier pass
    // having deleted every such side entry before it clears the old loop.
    let _side_entry = function.blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Goto(body),
    });
    verify(&program, "body side-entry fixture");
    let before = format!("{:#?}", function_named(&program, "digit_and"));

    let context = run_digit_reduction(&mut program);

    assert_eq!(context.stats.counter(PASS_NAME, "collapsed_loops"), 1);
    assert_eq!(
        format!("{:#?}", function_named(&program, "digit_and")),
        before
    );
    verify(&program, "body side-entry rejection");
}

fn digit_reference(mut lhs: i32, mut rhs: i32, rounds: usize, op: DigitOp) -> i32 {
    let mut result = 0i32;
    let mut power = 1i32;
    for _ in 0..rounds {
        let lhs_digit = lhs % 2;
        let rhs_digit = rhs % 2;
        let selected = match op {
            DigitOp::And => lhs_digit == 1 && rhs_digit == 1,
            DigitOp::Or => lhs_digit == 1 || rhs_digit == 1,
            DigitOp::Xor => lhs_digit != rhs_digit,
        };
        if selected {
            result = result.wrapping_add(power);
        }
        lhs /= 2;
        rhs /= 2;
        power = power.wrapping_shl(1);
    }
    result
}

fn digit_closed_form(lhs: i32, rhs: i32, rounds: usize, op: DigitOp) -> i32 {
    let result = match op {
        DigitOp::And => lhs.max(0) & rhs.max(0),
        DigitOp::Or => lhs.max(0) | rhs.max(0),
        DigitOp::Xor => {
            let lhs_sign = lhs >> 31;
            let rhs_sign = rhs >> 31;
            let lhs_magnitude = (lhs ^ lhs_sign).wrapping_sub(lhs_sign);
            let rhs_magnitude = (rhs ^ rhs_sign).wrapping_sub(rhs_sign);
            if lhs_sign == rhs_sign {
                lhs_magnitude ^ rhs_magnitude
            } else {
                lhs_magnitude | rhs_magnitude
            }
        }
    };
    if rounds >= 32 {
        result
    } else {
        result & ((1u32 << rounds as u32) - 1) as i32
    }
}

fn quotient_reference(mut value: i32, divisor: i32, rounds: i32) -> i32 {
    let mut iteration = 0;
    while iteration < rounds && value != 0 {
        value /= divisor;
        iteration += 1;
    }
    value
}

fn quotient_summary(value: i32, divisor: i32, rounds: i32) -> i32 {
    if rounds <= 0 {
        return value;
    }
    let radix_shift = divisor.ilog2() as i32;
    let zero_limit = (32 + radix_shift - 1) / radix_shift;
    if rounds >= zero_limit {
        return 0;
    }
    let shift = (radix_shift * rounds) as u32;
    let mask = ((1u32 << shift) - 1) as i32;
    value.wrapping_add((value >> 31) & mask) >> shift
}

fn digit_xor_source(rounds: i32) -> String {
    format!(
        r#"
int digit_xor(int a, int b) {{
    int bit_a;
    int bit_b;
    int len = {rounds};
    int result = 0;
    int power = 1;
    while (len) {{
        bit_a = a % 2;
        bit_b = b % 2;
        a = a / 2;
        b = b / 2;
        if (bit_a != bit_b) {{
            result = result + power;
        }}
        power = power * 2;
        len = len - 1;
    }}
    return result;
}}

int main() {{
    return digit_xor(-17, 9);
}}
"#
    )
}

fn digit_source(rounds: i32, expose_lhs: bool) -> String {
    let return_suffix = if expose_lhs { " + a" } else { "" };
    format!(
        r#"
int digit_and(int a, int b) {{
    int bit_a;
    int bit_b;
    int len = {rounds};
    int result = 0;
    int power = 1;
    while (len) {{
        bit_a = a % 2;
        bit_b = b % 2;
        a = a / 2;
        b = b / 2;
        if (bit_a == 1 && bit_b == 1) {{
            result = result + power;
        }}
        power = power * 2;
        len = len - 1;
    }}
    return result{return_suffix};
}}

int digit_or(int a, int b) {{
    int bit_a;
    int bit_b;
    int len = {rounds};
    int result = 0;
    int power = 1;
    while (len) {{
        bit_a = a % 2;
        bit_b = b % 2;
        a = a / 2;
        b = b / 2;
        if (bit_a == 1 || bit_b == 1) {{
            result = result + power;
        }}
        power = power * 2;
        len = len - 1;
    }}
    return result{return_suffix};
}}

int main() {{
    return digit_and(17, 9) + digit_or(17, 9);
}}
"#
    )
}

const TWO_REDUCTIONS_ONE_FUNCTION_SOURCE: &str = r#"
int digit_both(int a, int b) {
    int original_a = a;
    int original_b = b;
    int bit_a;
    int bit_b;
    int len = 32;
    int and_result = 0;
    int or_result;
    int power = 1;
    while (len) {
        bit_a = a % 2;
        bit_b = b % 2;
        a = a / 2;
        b = b / 2;
        if (bit_a == 1 && bit_b == 1) {
            and_result = and_result + power;
        }
        power = power * 2;
        len = len - 1;
    }

    a = original_a;
    b = original_b;
    len = 32;
    or_result = 0;
    power = 1;
    while (len) {
        bit_a = a % 2;
        bit_b = b % 2;
        a = a / 2;
        b = b / 2;
        if (bit_a == 1 || bit_b == 1) {
            or_result = or_result + power;
        }
        power = power * 2;
        len = len - 1;
    }
    return and_result + or_result;
}

int main() {
    return digit_both(17, 9);
}
"#;

const TWO_DYNAMIC_QUOTIENTS_SOURCE: &str = r#"
int quotient_pair(int seed, int rounds, int count) {
    int total = 0;
    int outer = 0;
    while (outer < count) {
        int first = seed + outer;
        int first_round = 0;
        while (first_round < rounds) {
            first = first / 16;
            first_round = first_round + 1;
        }
        int second = seed - outer;
        int second_round = 0;
        while (second_round < rounds) {
            second = second / 4;
            second_round = second_round + 1;
        }
        total = total + first + second;
        outer = outer + 1;
    }
    return total;
}

int main() {
    return quotient_pair(-257, 3, 5);
}
"#;

const STANDALONE_DYNAMIC_QUOTIENT_SOURCE: &str = r#"
int quotient_once(int value, int rounds) {
    int iteration = 0;
    while (iteration < rounds) {
        value = value / 16;
        iteration = iteration + 1;
    }
    return value;
}

int main() {
    return quotient_once(-257, 3);
}
"#;

const UNSAFE_DYNAMIC_QUOTIENTS_SOURCE: &str = r#"
int unsafe_quotients(int value, int rounds, int divisor, int count) {
    int total = 0;
    int outer = 0;
    while (outer < count) {
        int dynamic_value = value;
        int dynamic_round = 0;
        while (dynamic_round < rounds) {
            dynamic_value = dynamic_value / divisor;
            dynamic_round = dynamic_round + 1;
        }

        int observed_value = value;
        int checksum = 0;
        int observed_round = 0;
        while (observed_round < rounds) {
            observed_value = observed_value / 16;
            checksum = checksum + observed_round;
            observed_round = observed_round + 1;
        }
        total = total + dynamic_value + observed_value + checksum;
        outer = outer + 1;
    }
    return total;
}

int main() {
    return unsafe_quotients(-257, 3, 16, 2);
}
"#;

fn prepare_program(source: &str) -> MirProgram {
    let mut program = match build_mir(source) {
        Ok(program) => program,
        Err(error) => panic!("failed to build MIR fixture: {error}"),
    };
    run_pass(
        &mut ScalarCleanupPipeline,
        &mut program,
        "scalar cleanup preparation",
    );
    run_pass(
        &mut LoopOptimizerPipeline,
        &mut program,
        "loop optimizer preparation",
    );
    verify(&program, "loop optimizer preparation");
    program
}

fn run_digit_reduction(program: &mut MirProgram) -> MirPassContext {
    let mut context = MirPassContext::default();
    if let Err(error) = LoopBitwiseDigitReduction.run_with_context(program, &mut context) {
        panic!("bitwise digit reduction failed: {error}");
    }
    context
}

fn run_pass(pass: &mut dyn MirPass, program: &mut MirProgram, stage: &str) {
    if let Err(error) = pass.run(program) {
        panic!("{stage} failed: {error}");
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

fn natural_loop_count(function: &MirFunction) -> usize {
    natural_loop_info(function).loops.len()
}

fn natural_loop_info(function: &MirFunction) -> LoopInfo {
    let cfg = Cfg::new(function);
    let dominators = DominatorTree::new(function, &cfg);
    LoopInfo::new(function, &cfg, &dominators)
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
                    rvalue: Rvalue::Binary {
                        op,
                        ty: ScalarType::I32,
                        ..
                    },
                    ..
                } if *op == expected
            )
        })
        .count()
}

fn insert_dead_binary(program: &mut MirProgram, name: &str, op: MirBinaryOp, rhs: i32) {
    let latch = natural_loop_info(function_named(program, name)).loops[0]
        .unique_latch()
        .unwrap_or_else(|| panic!("expected canonical digit loop"));
    let function = function_named_mut(program, name);
    let noise = function.locals.push(LocalDecl {
        name: Some(".digit.noise".to_string()),
        ty: MirType::I32,
        object: None,
        kind: LocalKind::Temp,
    });
    function
        .blocks
        .get_mut(latch)
        .unwrap_or_else(|| panic!("missing digit loop body"))
        .statements
        .insert(
            0,
            Statement::Assign {
                place: Place::Local(noise),
                rvalue: Rvalue::Binary {
                    op,
                    lhs: Operand::Const(ConstValue::I32(17)),
                    rhs: Operand::Const(ConstValue::I32(rhs)),
                    ty: ScalarType::I32,
                },
            },
        );
}

fn verify(program: &MirProgram, stage: &str) {
    if let Err(error) = verify_mir_program(program) {
        panic!("MIR verification failed after {stage}: {error}");
    }
}
