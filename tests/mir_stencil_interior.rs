#![allow(clippy::panic)]

use starlight_compiler::build_mir;
use starlight_compiler::hir::{ConstValue, ScalarType};
use starlight_compiler::mir::analysis::Cfg;
use starlight_compiler::mir::pass_manager::MirPassContext;
use starlight_compiler::mir::passes::cfg::SimplifyCfg;
use starlight_compiler::mir::passes::licm::LoopInvariantCodeMotion;
use starlight_compiler::mir::passes::loop_global::LoopGlobalValueHoist;
use starlight_compiler::mir::passes::loop_simplify::LoopSimplify;
use starlight_compiler::mir::passes::loop_stencil_interior_versioning::LoopStencilInteriorVersioning;
use starlight_compiler::mir::{
    BasicBlock, BasicBlockId, LocalDecl, LocalId, LocalKind, MirBinaryOp, MirFunction, MirPass,
    MirProgram, MirType, Operand, Place, Rvalue, Statement, Terminator, dump_mir,
    verify_mir_program,
};

const PASS_NAME: &str = "loop-stencil-interior-versioning";
const MARKER_PREFIX: &str = ".stencil.interior.condition";
const UPPER_NAME: &str = ".stencil.interior.upper";

#[test]
fn versions_symmetric_affine_windows_and_builds_a_bounds_free_fast_loop() {
    for (extent, pad) in [(3, 1), (5, 2)] {
        let mut program = prepare_program(&stencil_source(extent, pad, FULL_GUARD, ""));
        let before_blocks = function_named(&program, "stencil").blocks.len();
        let before_locals = function_named(&program, "stencil").locals.len();

        let context = run_stencil_versioning(&mut program);
        assert_eq!(
            context.stats.counter(PASS_NAME, "rewrites"),
            1,
            "{extent}x{extent} rejection counters: {}",
            rejection_summary(&context)
        );
        if let Err(error) = verify_mir_program(&program) {
            panic!("versioned {extent}x{extent} stencil failed verification: {error}");
        }

        let function = function_named(&program, "stencil");
        assert_eq!(function.blocks.len(), before_blocks + 9);
        assert_eq!(function.locals.len(), before_locals + 3);
        assert_extent_dominates_upper_bound(function, extent, pad);
        assert_fast_loop_has_only_trip_count_comparisons(function, before_blocks);

        let second_context = run_stencil_versioning(&mut program);
        assert_eq!(second_context.stats.counter(PASS_NAME, "rewrites"), 0);
        assert_eq!(
            second_context
                .stats
                .counter(PASS_NAME, "rejected_already_versioned"),
            1
        );
        assert_eq!(
            function_named(&program, "stencil").blocks.len(),
            before_blocks + 9
        );
    }
}

#[test]
fn versions_coordinates_whose_intermediate_add_may_wrap() {
    // `n` is an unconstrained i32 parameter. For the 5x5 interior domain,
    // `r + kr` may overflow before subtracting two even though the final
    // coordinate is mathematically in [0, n). The fast path retains those
    // original wrapping MIR operations, so affine classification must not
    // require every intermediate node to be non-wrapping.
    let mut program = prepare_program(&stencil_source(5, 2, FULL_GUARD, ""));

    let context = run_stencil_versioning(&mut program);

    assert_eq!(
        context.stats.counter(PASS_NAME, "rewrites"),
        1,
        "wrapping-intermediate rejection counters: {}",
        rejection_summary(&context)
    );
    if let Err(error) = verify_mir_program(&program) {
        panic!("wrapping-intermediate stencil failed verification: {error}");
    }
}

#[test]
fn versions_affine_guarded_body_without_mac_or_zero_accumulator_idioms() {
    let source = stencil_source(5, 2, FULL_GUARD, "")
        .replace("int sum = 0;", "int sum = 7;")
        .replace(
            "Input[rr * n + cc] * Kernel[kr * 5 + kc]",
            "Input[rr * n + cc] + Kernel[kr * 5 + kc]",
        );
    assert!(
        source.contains("int sum = 7;")
            && source.contains("Input[rr * n + cc] + Kernel[kr * 5 + kc]")
    );
    let mut program = prepare_program(&source);

    let context = run_stencil_versioning(&mut program);

    assert_eq!(
        context.stats.counter(PASS_NAME, "rewrites"),
        1,
        "generic guarded body rejection counters: {}",
        rejection_summary(&context)
    );
    if let Err(error) = verify_mir_program(&program) {
        panic!("generic guarded body failed verification: {error}");
    }
}

#[test]
fn versions_even_and_asymmetric_affine_windows() {
    let cases = [(4, 1), (5, 1)];
    for (extent, pad) in cases {
        let mut program = prepare_program(&stencil_source(extent, pad, FULL_GUARD, ""));
        let context = run_stencil_versioning(&mut program);
        assert_eq!(
            context.stats.counter(PASS_NAME, "rewrites"),
            1,
            "{extent}x{extent} offset {pad} rejection counters: {}",
            rejection_summary(&context)
        );
    }

    let mut outside = prepare_program(&stencil_source(5, 5, FULL_GUARD, ""));
    let outside_context = run_stencil_versioning(&mut outside);
    assert_eq!(outside_context.stats.counter(PASS_NAME, "rewrites"), 0);
    assert_eq!(
        outside_context.stats.counter(PASS_NAME, "rejected_affine"),
        1
    );
}

#[test]
fn versions_affine_window_guards_independent_of_condition_order() {
    let mut program = prepare_program(&stencil_source(
        5,
        2,
        "cc < n && rr >= 0 && cc >= 0 && rr < n",
        "",
    ));

    let context = run_stencil_versioning(&mut program);

    assert_eq!(
        context.stats.counter(PASS_NAME, "rewrites"),
        1,
        "reordered guard rejection counters: {}",
        rejection_summary(&context)
    );
    if let Err(error) = verify_mir_program(&program) {
        panic!("reordered affine guard failed verification: {error}");
    }
}

#[test]
fn rejects_incomplete_guard_and_bound_clobber() {
    let mut missing_guard =
        prepare_program(&stencil_source(5, 2, "rr >= 0 && rr < n && cc >= 0", ""));
    let missing_context = run_stencil_versioning(&mut missing_guard);
    assert_eq!(missing_context.stats.counter(PASS_NAME, "rewrites"), 0);

    let mut clobbered = prepare_program(&stencil_source(5, 2, FULL_GUARD, "n = n - 1;"));
    let clobbered_context = run_stencil_versioning(&mut clobbered);
    assert_eq!(clobbered_context.stats.counter(PASS_NAME, "rewrites"), 0);
}

#[test]
fn versions_address_exposed_bound_when_loop_does_not_clobber_it() {
    let mut program = prepare_program(&stencil_source(5, 2, FULL_GUARD, ""));
    expose_bound_address(&mut program);

    let context = run_stencil_versioning(&mut program);

    assert_eq!(
        context.stats.counter(PASS_NAME, "rewrites"),
        1,
        "address-exposed bound rejection counters: {}",
        rejection_summary(&context)
    );
    if let Err(error) = verify_mir_program(&program) {
        panic!("address-exposed bound versioning failed verification: {error}");
    }
}

#[test]
fn rejects_alias_store_to_bound_inside_loop_without_mutating_mir() {
    let mut program = prepare_program(&stencil_source(5, 2, FULL_GUARD, ""));
    let bound_address = expose_bound_address(&mut program);
    store_to_address_before_mac(&mut program, bound_address);
    let before = dump_mir(&program);

    let context = run_stencil_versioning(&mut program);

    assert_eq!(context.stats.counter(PASS_NAME, "rewrites"), 0);
    assert_eq!(context.stats.counter(PASS_NAME, "rejected_side_effect"), 1);
    assert_eq!(dump_mir(&program), before);
}

#[test]
fn rejects_mir_bound_assignment_without_mutating_mir() {
    let mut program = prepare_program(&stencil_source(5, 2, FULL_GUARD, ""));
    let bound = local_named(function_named(&program, "stencil"), "n");
    clobber_local_before_mac(&mut program, bound);
    let before = dump_mir(&program);

    let context = run_stencil_versioning(&mut program);

    assert_eq!(context.stats.counter(PASS_NAME, "rewrites"), 0);
    assert_eq!(dump_mir(&program), before);
}

#[test]
fn rejects_memory_backed_bound_base_assignment_without_mutating_mir() {
    let source = stencil_source(5, 2, FULL_GUARD, "").replace(
        "int pad = 2;",
        "int Limit[1];\n    Limit[0] = n;\n    int pad = 2;",
    );
    let mut program = prepare_program(&source);
    rewrite_n_bound_comparisons_to_limit_element(&mut program);
    clobber_limit_element_before_mac(&mut program);
    let before = dump_mir(&program);

    let context = run_stencil_versioning(&mut program);

    assert_eq!(context.stats.counter(PASS_NAME, "rewrites"), 0);
    assert_eq!(dump_mir(&program), before);
}

#[test]
fn rejects_affine_dependency_defined_after_its_use_without_mutating_mir() {
    let mut program = prepare_program(&stencil_source(5, 2, FULL_GUARD, ""));
    move_rr_dependency_after_rr_assignment(&mut program);
    let before = dump_mir(&program);

    let context = run_stencil_versioning(&mut program);

    assert_eq!(context.stats.counter(PASS_NAME, "rewrites"), 0);
    assert_eq!(context.stats.counter(PASS_NAME, "rejected_affine"), 1);
    assert_eq!(dump_mir(&program), before);
}

#[test]
fn rejects_same_block_coordinate_redefinition_without_mutating_mir() {
    let mut program = prepare_program(&stencil_source(5, 2, FULL_GUARD, ""));
    redefine_rr_before_its_guard(&mut program);
    let before = dump_mir(&program);

    let context = run_stencil_versioning(&mut program);

    assert_eq!(context.stats.counter(PASS_NAME, "rewrites"), 0);
    assert_eq!(context.stats.counter(PASS_NAME, "rejected_affine"), 1);
    assert_eq!(dump_mir(&program), before);
}

#[test]
fn rejects_fast_path_statement_growth_without_mutating_mir() {
    let mut program = prepare_program(&stencil_source(5, 2, FULL_GUARD, ""));
    inflate_mac_with_scalar_assignments(&mut program, 33);
    let before = dump_mir(&program);

    let context = run_stencil_versioning(&mut program);

    assert_eq!(context.stats.counter(PASS_NAME, "rewrites"), 0);
    assert_eq!(context.stats.counter(PASS_NAME, "rejected_growth"), 1);
    assert_eq!(dump_mir(&program), before);
}

#[test]
fn rejects_only_statically_empty_fast_domains() {
    let empty_guard = "rr >= 0 && rr < 4 && cc >= 0 && cc < 4";
    let mut empty = prepare_program(&stencil_source_with_domain(5, 2, empty_guard, "", "4"));
    let before = dump_mir(&empty);
    let empty_context = run_stencil_versioning(&mut empty);
    assert_eq!(empty_context.stats.counter(PASS_NAME, "rewrites"), 0);
    assert_eq!(
        empty_context
            .stats
            .counter(PASS_NAME, "rejected_empty_fast_domain"),
        1
    );
    assert_eq!(dump_mir(&empty), before);

    // N == K still has the single interior coordinate (pad, pad), so the
    // strict N < K profitability gate must not reject it.
    let edge_guard = "rr >= 0 && rr < 5 && cc >= 0 && cc < 5";
    let mut edge = prepare_program(&stencil_source_with_domain(5, 2, edge_guard, "", "5"));
    let edge_context = run_stencil_versioning(&mut edge);
    assert_eq!(
        edge_context.stats.counter(PASS_NAME, "rewrites"),
        1,
        "N == K rejection counters: {}",
        rejection_summary(&edge_context)
    );
}

#[test]
fn versions_two_independent_stencil_nests_in_one_function() {
    let mut program = prepare_program(&paired_stencil_source());
    let before_blocks = function_named(&program, "stencil").blocks.len();

    let first = run_stencil_versioning(&mut program);
    let second = run_stencil_versioning(&mut program);

    assert_eq!(first.stats.counter(PASS_NAME, "rewrites"), 1);
    assert_eq!(second.stats.counter(PASS_NAME, "rewrites"), 1);
    if let Err(error) = verify_mir_program(&program) {
        panic!("twice-versioned stencil function failed verification: {error}");
    }
    let function = function_named(&program, "stencil");
    assert_eq!(function.blocks.len(), before_blocks + 18);
    assert_eq!(
        function
            .locals
            .iter()
            .filter(|(_, local)| {
                local
                    .name
                    .as_deref()
                    .is_some_and(|name| name.starts_with(MARKER_PREFIX))
            })
            .count(),
        2
    );

    let third = run_stencil_versioning(&mut program);
    assert_eq!(third.stats.counter(PASS_NAME, "rewrites"), 0);
}

#[test]
fn exposes_stable_pass_identity_and_disable_switch() {
    let pass = LoopStencilInteriorVersioning;
    assert_eq!(pass.info().name, PASS_NAME);
    assert_eq!(
        pass.info().disable_env,
        Some("STARLIGHT_DISABLE_LOOP_STENCIL_INTERIOR_VERSIONING")
    );
}

const FULL_GUARD: &str = "rr >= 0 && rr < n && cc >= 0 && cc < n";

fn stencil_source(extent: i32, pad: i32, guard: &str, body_prefix: &str) -> String {
    stencil_source_with_domain(extent, pad, guard, body_prefix, "n")
}

fn stencil_source_with_domain(
    extent: i32,
    pad: i32,
    guard: &str,
    body_prefix: &str,
    domain: &str,
) -> String {
    format!(
        r#"
int Input[1024];
int Output[1024];
int Kernel[1024];

int stencil(int n) {{
    int pad = {pad};
    int r = 0;
    while (r < {domain}) {{
        int c = 0;
        while (c < {domain}) {{
            int sum = 0;
            int kr = 0;
            while (kr < {extent}) {{
                int kc = 0;
                int rr = r + kr - pad;
                while (kc < {extent}) {{
                    int cc = c + kc - pad;
                    if ({guard}) {{
                        {body_prefix}
                        sum = sum
                            + Input[rr * {domain} + cc] * Kernel[kr * {extent} + kc];
                    }}
                    kc = kc + 1;
                }}
                kr = kr + 1;
            }}
            Output[r * {domain} + c] = sum;
            c = c + 1;
        }}
        r = r + 1;
    }}
    return Output[0];
}}

int main() {{
    return stencil(9);
}}
"#
    )
}

fn paired_stencil_source() -> String {
    let first = stencil_nest("0");
    let second = stencil_nest("1");
    format!(
        r#"
int Input[1024];
int Output[1024];
int Kernel[1024];

int stencil(int n) {{
    {first}
    {second}
    return Output[0];
}}

int main() {{
    return stencil(9);
}}
"#
    )
}

fn stencil_nest(suffix: &str) -> String {
    format!(
        r#"
    int pad{suffix} = 1;
    int r{suffix} = 0;
    while (r{suffix} < n) {{
        int c{suffix} = 0;
        while (c{suffix} < n) {{
            int sum{suffix} = 0;
            int kr{suffix} = 0;
            while (kr{suffix} < 3) {{
                int kc{suffix} = 0;
                int rr{suffix} = r{suffix} + kr{suffix} - pad{suffix};
                while (kc{suffix} < 3) {{
                    int cc{suffix} = c{suffix} + kc{suffix} - pad{suffix};
                    if (rr{suffix} >= 0 && rr{suffix} < n
                            && cc{suffix} >= 0 && cc{suffix} < n) {{
                        sum{suffix} = sum{suffix}
                            + Input[rr{suffix} * n + cc{suffix}]
                                * Kernel[kr{suffix} * 3 + kc{suffix}];
                    }}
                    kc{suffix} = kc{suffix} + 1;
                }}
                kr{suffix} = kr{suffix} + 1;
            }}
            Output[r{suffix} * n + c{suffix}] = sum{suffix};
            c{suffix} = c{suffix} + 1;
        }}
        r{suffix} = r{suffix} + 1;
    }}
"#
    )
}

fn prepare_program(source: &str) -> MirProgram {
    let mut program = match build_mir(source) {
        Ok(program) => program,
        Err(error) => panic!("failed to build stencil MIR: {error}"),
    };
    run_pass(&mut SimplifyCfg, &mut program, "simplify-cfg");
    run_pass(&mut LoopSimplify, &mut program, "loop-simplify");
    run_pass(
        &mut LoopGlobalValueHoist,
        &mut program,
        "global-load-hoisting",
    );
    run_pass(&mut LoopInvariantCodeMotion, &mut program, "licm");
    program
}

fn run_pass(pass: &mut dyn MirPass, program: &mut MirProgram, name: &str) {
    if let Err(error) = pass.run(program) {
        panic!("{name} failed: {error}");
    }
}

fn run_stencil_versioning(program: &mut MirProgram) -> MirPassContext {
    let mut pass = LoopStencilInteriorVersioning;
    let mut context = MirPassContext::default();
    if let Err(error) = pass.run_with_context(program, &mut context) {
        panic!("stencil interior versioning failed: {error}");
    }
    context
}

fn rejection_summary(context: &MirPassContext) -> String {
    [
        "rejected_control_shape",
        "rejected_nest_shape",
        "rejected_induction",
        "rejected_domain",
        "rejected_empty_fast_domain",
        "rejected_guard_shape",
        "rejected_affine",
        "rejected_side_effect",
        "rejected_observable_guard",
        "rejected_body_shape",
        "rejected_growth",
        "rejected_pressure",
    ]
    .into_iter()
    .filter_map(|counter| {
        let value = context.stats.counter(PASS_NAME, counter);
        (value != 0).then(|| format!("{counter}={value}"))
    })
    .collect::<Vec<_>>()
    .join(", ")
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

fn function_named_mut<'a>(program: &'a mut MirProgram, name: &str) -> &'a mut MirFunction {
    let index = program.functions.iter().position(|function| {
        program
            .symbols
            .get(function.symbol)
            .is_some_and(|symbol| symbol.name == name)
    });
    let Some(index) = index else {
        panic!("missing MIR function {name}");
    };
    &mut program.functions[index]
}

fn local_named(function: &MirFunction, name: &str) -> LocalId {
    for (local, declaration) in function.locals.iter() {
        if declaration.name.as_deref() == Some(name) {
            return local;
        }
    }
    panic!("missing MIR local {name}");
}

fn local_named_with_prefix(function: &MirFunction, prefix: &str) -> LocalId {
    for (local, declaration) in function.locals.iter() {
        if declaration
            .name
            .as_deref()
            .is_some_and(|name| name.starts_with(prefix))
        {
            return local;
        }
    }
    panic!("missing MIR local with prefix {prefix}");
}

fn limit_element_place(function: &MirFunction) -> Place {
    Place::Index {
        base: Box::new(Place::Local(local_named(function, "Limit"))),
        index: Operand::Const(ConstValue::I32(0)),
        stride: 1,
        element: ScalarType::I32,
    }
}

fn rewrite_n_bound_comparisons_to_limit_element(program: &mut MirProgram) {
    let n = local_named(function_named(program, "stencil"), "n");
    let limit_element = limit_element_place(function_named(program, "stencil"));
    let function = function_named_mut(program, "stencil");
    for (_, block) in function.blocks.iter_mut() {
        for statement in &mut block.statements {
            let Statement::Assign {
                rvalue:
                    Rvalue::Binary {
                        op: MirBinaryOp::Lt,
                        rhs,
                        ..
                    },
                ..
            } = statement
            else {
                continue;
            };
            if matches!(rhs, Operand::Copy(place) if matches!(place.as_ref(), Place::Local(local) if *local == n))
            {
                *rhs = Operand::Copy(Box::new(limit_element.clone()));
            }
        }
    }
}

fn stencil_mac_block(function: &MirFunction) -> BasicBlockId {
    for (block_id, block) in function.blocks.iter() {
        if block.statements.iter().any(|statement| {
            matches!(
                statement,
                Statement::Assign {
                    rvalue: Rvalue::Binary {
                        op: MirBinaryOp::Mul,
                        lhs: Operand::Copy(lhs),
                        rhs: Operand::Copy(rhs),
                        ..
                    },
                    ..
                } if matches!(lhs.as_ref(), Place::Index { .. })
                    && matches!(rhs.as_ref(), Place::Index { .. })
            )
        }) {
            return block_id;
        }
    }
    panic!("missing stencil MAC block");
}

fn insert_before_mac(function: &mut MirFunction, statement: Statement) {
    let mac = stencil_mac_block(function);
    let Some(block) = function.blocks.get_mut(mac) else {
        panic!("missing stencil MAC block {}", mac.raw());
    };
    let insertion = block.statements.len().saturating_sub(2);
    block.statements.insert(insertion, statement);
}

fn clobber_local_before_mac(program: &mut MirProgram, local: LocalId) {
    let function = function_named_mut(program, "stencil");
    insert_before_mac(
        function,
        Statement::Assign {
            place: Place::Local(local),
            rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(0))),
        },
    );
}

fn clobber_limit_element_before_mac(program: &mut MirProgram) {
    let limit_element = limit_element_place(function_named(program, "stencil"));
    let function = function_named_mut(program, "stencil");
    insert_before_mac(
        function,
        Statement::Assign {
            place: limit_element,
            rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(9))),
        },
    );
}

fn expose_bound_address(program: &mut MirProgram) -> LocalId {
    let bound = local_named(function_named(program, "stencil"), "n");
    let function = function_named_mut(program, "stencil");
    let pointer = function.locals.push(LocalDecl {
        name: Some("n_addr".to_string()),
        ty: MirType::Pointer {
            pointee: ScalarType::I32,
        },
        object: None,
        kind: LocalKind::Temp,
    });
    let old_entry = function.entry;
    let setup = function.blocks.push(BasicBlock::goto(
        vec![Statement::Assign {
            place: Place::Local(pointer),
            rvalue: Rvalue::AddressOf(Place::Local(bound)),
        }],
        old_entry,
    ));
    function.entry = setup;
    pointer
}

fn store_to_address_before_mac(program: &mut MirProgram, address: LocalId) {
    let function = function_named_mut(program, "stencil");
    insert_before_mac(
        function,
        Statement::Store {
            address: Operand::Copy(Box::new(Place::Local(address))),
            value: Operand::Const(ConstValue::I32(4)),
            ty: ScalarType::I32,
        },
    );
}

fn move_rr_dependency_after_rr_assignment(program: &mut MirProgram) {
    let rr = local_named(function_named(program, "stencil"), "rr");
    let function = function_named_mut(program, "stencil");
    for (_, block) in function.blocks.iter_mut() {
        let Some(rr_index) = block.statements.iter().position(|statement| {
            matches!(
                statement,
                Statement::Assign {
                    place: Place::Local(destination),
                    ..
                } if *destination == rr
            )
        }) else {
            continue;
        };
        let source = match &block.statements[rr_index] {
            Statement::Assign {
                rvalue: Rvalue::Use(Operand::Copy(place)),
                ..
            } => match place.as_ref() {
                Place::Local(local) => *local,
                Place::Global(_)
                | Place::Deref(_)
                | Place::Index { .. }
                | Place::PointerIndex { .. } => continue,
            },
            Statement::Assign { .. }
            | Statement::Store { .. }
            | Statement::StorePointer { .. }
            | Statement::ZeroInit { .. } => continue,
        };
        let Some(source_index) = block.statements[..rr_index].iter().position(|statement| {
            matches!(
                statement,
                Statement::Assign {
                    place: Place::Local(destination),
                    ..
                } if *destination == source
            )
        }) else {
            continue;
        };
        let definition = block.statements.remove(source_index);
        let shifted_rr_index = rr_index - 1;
        block.statements.insert(shifted_rr_index + 1, definition);
        return;
    }
    panic!("missing same-block rr dependency");
}

fn redefine_rr_before_its_guard(program: &mut MirProgram) {
    let rr = local_named(function_named(program, "stencil"), "rr");
    let function = function_named_mut(program, "stencil");
    for (_, block) in function.blocks.iter_mut() {
        let Some(rr_index) = block.statements.iter().position(|statement| {
            matches!(
                statement,
                Statement::Assign {
                    place: Place::Local(destination),
                    ..
                } if *destination == rr
            )
        }) else {
            continue;
        };
        block.statements.insert(
            rr_index + 1,
            Statement::Assign {
                place: Place::Local(rr),
                rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(0))),
            },
        );
        return;
    }
    panic!("missing rr definition");
}

fn inflate_mac_with_scalar_assignments(program: &mut MirProgram, count: usize) {
    let function = function_named_mut(program, "stencil");
    let mac = stencil_mac_block(function);

    let assignments = (0..count)
        .map(|index| {
            let local = function.locals.push(LocalDecl {
                name: Some(format!("growth_edge_{index}")),
                ty: MirType::I32,
                object: None,
                kind: LocalKind::Temp,
            });
            Statement::Assign {
                place: Place::Local(local),
                rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(index as i32))),
            }
        })
        .collect::<Vec<_>>();
    let Some(block) = function.blocks.get_mut(mac) else {
        panic!("missing stencil MAC block {}", mac.raw());
    };
    let insertion = block.statements.len().saturating_sub(2);
    block.statements.splice(insertion..insertion, assignments);
}

fn assert_extent_dominates_upper_bound(function: &MirFunction, extent: i32, pad: i32) {
    let condition = local_named_with_prefix(function, MARKER_PREFIX);
    let upper = local_named(function, UPPER_NAME);
    let mut extent_block = None;
    for (block_id, block) in function.blocks.iter() {
        if block.statements.iter().any(|statement| {
            matches!(
                statement,
                Statement::Assign {
                    place: Place::Local(destination),
                    rvalue: Rvalue::Binary {
                        op: MirBinaryOp::Ge,
                        rhs: Operand::Const(ConstValue::I32(value)),
                        ty: ScalarType::I32,
                        ..
                    },
                } if *destination == condition && *value == extent
            )
        }) {
            extent_block = Some(block_id);
        }
    }
    let Some(extent_block) = extent_block else {
        panic!("missing N >= extent guard");
    };
    let extent_guard = block(function, extent_block);
    assert!(!extent_guard.statements.iter().any(|statement| {
        matches!(
            statement,
            Statement::Assign {
                place: Place::Local(destination),
                ..
            } if *destination == upper
        )
    }));
    let Terminator::SwitchBool { true_target, .. } = &extent_guard.terminator else {
        panic!("extent guard did not branch");
    };
    assert!(
        block(function, *true_target)
            .statements
            .iter()
            .any(|statement| {
                matches!(
                    statement,
                    Statement::Assign {
                        place: Place::Local(destination),
                        rvalue: Rvalue::Binary {
                            op: MirBinaryOp::Sub,
                            rhs: Operand::Const(ConstValue::I32(value)),
                            ty: ScalarType::I32,
                            ..
                        },
                    } if destination == &upper && value == &pad
                )
            })
    );
}

fn assert_fast_loop_has_only_trip_count_comparisons(
    function: &MirFunction,
    old_block_count: usize,
) {
    let fast_blocks = (0..7)
        .map(|offset| BasicBlockId::from_raw((old_block_count + offset) as u32))
        .collect::<Vec<_>>();
    let mut less_than = 0;
    let mut greater_equal = 0;
    for block_id in &fast_blocks {
        for statement in &block(function, *block_id).statements {
            let Statement::Assign {
                rvalue: Rvalue::Binary { op, .. },
                ..
            } = statement
            else {
                continue;
            };
            less_than += usize::from(*op == MirBinaryOp::Lt);
            greater_equal += usize::from(*op == MirBinaryOp::Ge);
        }
    }
    assert_eq!(less_than, 2, "fast path should retain only kr/kc bounds");
    assert_eq!(greater_equal, 0, "fast path retained a lower bound check");

    let cfg = Cfg::new(function);
    let fast_mac = fast_blocks[4];
    let predecessors = cfg.predecessors(fast_mac);
    assert_eq!(predecessors.len(), 1);
    let coordinate = block(function, predecessors[0]);
    assert!(matches!(coordinate.terminator, Terminator::Goto(target) if target == fast_mac));
    assert!(!coordinate.statements.iter().any(|statement| {
        matches!(
            statement,
            Statement::Assign {
                rvalue: Rvalue::Binary {
                    op: MirBinaryOp::Lt | MirBinaryOp::Ge,
                    ..
                },
                ..
            }
        )
    }));
}

fn block(function: &MirFunction, id: BasicBlockId) -> &starlight_compiler::mir::BasicBlock {
    match function.blocks.get(id) {
        Some(block) => block,
        None => panic!("missing MIR block {}", id.raw()),
    }
}
