#![allow(clippy::expect_used, clippy::unwrap_used)]

use starlight_compiler::build_mir;
use starlight_compiler::mir::analysis::alias::{AliasFacts, MemoryBase};
use starlight_compiler::mir::core::expr::{copied_local, copy_local, operand_const_i32};
use starlight_compiler::mir::core::visit::visit_statement_read_places;
use starlight_compiler::mir::pass_manager::MirPassContext;
use starlight_compiler::mir::passes::copy_prop::CopyProp;
use starlight_compiler::mir::passes::dead_temp::DeadTempElim;
use starlight_compiler::mir::passes::inline_small::InlineSmall;
use starlight_compiler::mir::passes::loop_domain_partition::LoopDomainPartition;
use starlight_compiler::mir::passes::loop_group::ScalarCleanupPipeline;
use starlight_compiler::mir::passes::loop_simple_unroll::SimpleLoopUnroll;
use starlight_compiler::mir::passes::loop_simplify::LoopSimplify;
use starlight_compiler::mir::passes::loop_tail_exit::LoopTailExit;
use starlight_compiler::mir::passes::pipeline::o1_pipeline;
use starlight_compiler::mir::passes::scalar_canonicalization::ScalarCanonicalization;
use starlight_compiler::mir::{
    LocalId, MirBinaryOp, MirFunction, MirPass, MirProgram, Place, Rvalue, Statement, Terminator,
    run_mir_pipeline, run_o1_passes, verify_mir_program,
};

fn main_function(program: &MirProgram) -> &MirFunction {
    program
        .functions
        .iter()
        .find(|function| {
            program
                .symbols
                .get(function.symbol)
                .is_some_and(|symbol| symbol.name == "main")
        })
        .expect("missing main function")
}

fn local_named(function: &MirFunction, name: &str) -> LocalId {
    function
        .locals
        .iter()
        .find_map(|(local, declaration)| {
            (declaration.name.as_deref() == Some(name)).then_some(local)
        })
        .unwrap_or_else(|| panic!("missing local {name}"))
}

fn global_named(program: &MirProgram, name: &str) -> MemoryBase {
    program
        .globals
        .iter()
        .find_map(|global| {
            program
                .symbols
                .get(global.symbol)
                .is_some_and(|symbol| symbol.name == name)
                .then_some(MemoryBase::Global(global.symbol.raw()))
        })
        .unwrap_or_else(|| panic!("missing global {name}"))
}

fn object_read_count(function: &MirFunction, base: MemoryBase) -> usize {
    let alias = AliasFacts::new(function);
    function
        .blocks
        .iter()
        .map(|(_, block)| {
            block
                .statements
                .iter()
                .map(|statement| {
                    let mut reads = 0usize;
                    visit_statement_read_places(statement, &mut |place| {
                        reads += (alias.place_base(place) == base) as usize;
                    });
                    reads
                })
                .sum::<usize>()
        })
        .sum()
}

fn active_const_phase_guard_count(
    function: &MirFunction,
    induction: LocalId,
    thresholds: &[i32],
) -> usize {
    function
        .blocks
        .iter()
        .filter(|(_, block)| {
            matches!(block.terminator, Terminator::SwitchBool { .. })
                && block.statements.iter().any(|statement| {
                    matches!(
                        statement,
                        Statement::Assign {
                            rvalue:
                                Rvalue::Binary {
                                    op: MirBinaryOp::Lt,
                                    lhs,
                                    rhs,
                                    ..
                                },
                            ..
                        } if copied_local(lhs) == Some(induction)
                            && operand_const_i32(rhs)
                                .is_some_and(|value| thresholds.contains(&value))
                    )
                })
        })
        .count()
}

#[test]
fn domain_partition_materializes_piecewise_small_object_values_on_edges() {
    let mut program = build_mir(
        r#"
        int main() {
            int table[4];
            int i = 0;
            while (i < 4) {
                if (i < 2) {
                    table[i] = 7;
                } else {
                    table[i] = 9;
                }
                i = i + 1;
            }
            int sum = 0;
            i = 0;
            while (i < 4) {
                if (i < 2) {
                    sum = sum + table[i];
                } else {
                    sum = sum - table[i];
                }
                i = i + 1;
            }
            return sum;
        }
        "#,
    )
    .expect("failed to build piecewise object fixture");
    LoopSimplify
        .run(&mut program)
        .expect("failed to canonicalize fixture loops");

    let table = local_named(main_function(&program), "table");
    let before = object_read_count(main_function(&program), MemoryBase::Local(table.raw()));
    assert_eq!(before, 2);

    let mut context = MirPassContext::default();
    LoopDomainPartition
        .run_with_context(&mut program, &mut context)
        .expect("domain partition failed");

    assert_eq!(
        object_read_count(main_function(&program), MemoryBase::Local(table.raw())),
        0
    );
    assert_eq!(
        context
            .stats
            .counter("loop-domain-partition", "loads_materialized"),
        2
    );
    verify_mir_program(&program).expect("invalid MIR after domain partition");
}

#[test]
fn domain_partition_reuses_direct_load_destination_at_phase_join() {
    let mut program = build_mir(
        r#"
        int main() {
            int table[4];
            int i = 0;
            while (i < 4) {
                if (i < 2) {
                    table[i] = 7;
                } else {
                    table[i] = 9;
                }
                i = i + 1;
            }
            int sum = 0;
            i = 0;
            while (i < 4) {
                int phase;
                if (i < 2) {
                    phase = 1;
                } else {
                    phase = 2;
                }
                int value = table[i];
                sum = sum + value + phase;
                i = i + 1;
            }
            return sum;
        }
        "#,
    )
    .expect("failed to build direct-destination fixture");
    LoopSimplify
        .run(&mut program)
        .expect("failed to canonicalize fixture loops");

    let function = main_function(&program);
    let table = local_named(function, "table");
    let locals_before = function.locals.len();
    assert_eq!(
        object_read_count(function, MemoryBase::Local(table.raw())),
        1
    );

    let mut context = MirPassContext::default();
    LoopDomainPartition
        .run_with_context(&mut program, &mut context)
        .expect("domain partition failed");

    let function = main_function(&program);
    assert_eq!(
        object_read_count(function, MemoryBase::Local(table.raw())),
        0
    );
    assert_eq!(function.locals.len(), locals_before);
    assert_eq!(
        context
            .stats
            .counter("loop-domain-partition", "direct_destinations_reused"),
        1
    );
    verify_mir_program(&program).expect("invalid MIR after direct destination reuse");
}

#[test]
fn domain_partition_rejects_nonconstant_phase_incoming_ranges() {
    let mut program = build_mir(
        r#"
        int main() {
            int table[4];
            int i = 0;
            while (i < 4) {
                table[i] = i + 7;
                i = i + 1;
            }
            int sum = 0;
            i = 0;
            while (i < 4) {
                int phase;
                if (i < 2) {
                    phase = 1;
                } else {
                    phase = 2;
                }
                int value = table[i];
                sum = sum + value + phase;
                i = i + 1;
            }
            return sum;
        }
        "#,
    )
    .expect("failed to build nonconstant-phase fixture");
    LoopSimplify
        .run(&mut program)
        .expect("failed to canonicalize fixture loops");

    let table = local_named(main_function(&program), "table");
    let before = object_read_count(main_function(&program), MemoryBase::Local(table.raw()));
    let mut context = MirPassContext::default();
    LoopDomainPartition
        .run_with_context(&mut program, &mut context)
        .expect("domain partition failed");

    assert_eq!(
        object_read_count(main_function(&program), MemoryBase::Local(table.raw())),
        before
    );
    assert_eq!(
        context
            .stats
            .counter("loop-domain-partition", "loads_materialized"),
        0
    );
    verify_mir_program(&program).expect("invalid MIR after nonconstant phase rejection");
}

#[test]
fn domain_partition_rejects_small_object_after_unknown_call_clobber() {
    let mut program = build_mir(
        r#"
        void touch(int values[]) {
            values[0] = values[0] + 1;
        }
        int main() {
            int table[4];
            int i = 0;
            while (i < 4) {
                table[i] = i;
                i = i + 1;
            }
            touch(table);
            i = 0;
            int sum = 0;
            while (i < 4) {
                sum = sum + table[i];
                i = i + 1;
            }
            return sum;
        }
        "#,
    )
    .expect("failed to build clobber fixture");
    LoopSimplify
        .run(&mut program)
        .expect("failed to canonicalize fixture loops");

    let table = local_named(main_function(&program), "table");
    let before = object_read_count(main_function(&program), MemoryBase::Local(table.raw()));
    let mut context = MirPassContext::default();
    LoopDomainPartition
        .run_with_context(&mut program, &mut context)
        .expect("domain partition failed");

    assert_eq!(
        object_read_count(main_function(&program), MemoryBase::Local(table.raw())),
        before
    );
    assert_eq!(
        context
            .stats
            .counter("loop-domain-partition", "rejected_clobber"),
        1
    );
    verify_mir_program(&program).expect("invalid MIR after clobber rejection");
}

#[test]
fn domain_partition_rejects_incompletely_initialized_small_object() {
    let mut program = build_mir(
        r#"
        int main() {
            int table[4];
            int i = 0;
            while (i < 3) {
                table[i] = 7;
                i = i + 1;
            }
            i = 0;
            int sum = 0;
            while (i < 4) {
                sum = sum + table[i];
                i = i + 1;
            }
            return sum;
        }
        "#,
    )
    .expect("failed to build incomplete-initialization fixture");
    LoopSimplify
        .run(&mut program)
        .expect("failed to canonicalize fixture loops");

    let table = local_named(main_function(&program), "table");
    let before = object_read_count(main_function(&program), MemoryBase::Local(table.raw()));
    let mut context = MirPassContext::default();
    LoopDomainPartition
        .run_with_context(&mut program, &mut context)
        .expect("domain partition failed");

    assert_eq!(
        object_read_count(main_function(&program), MemoryBase::Local(table.raw())),
        before
    );
    assert_eq!(
        context
            .stats
            .counter("loop-domain-partition", "objects_analyzed"),
        0
    );
    verify_mir_program(&program).expect("invalid MIR after incomplete initialization rejection");
}

#[test]
fn domain_partition_rejects_small_object_initializer_with_mutable_bound() {
    let mut program = build_mir(
        r#"
        int main() {
            int table[4] = { 1, 2, 3, 4 };
            int bound = 4;
            int i = 0;
            while (i < bound) {
                table[i] = 7;
                bound = 1;
                i = i + 1;
            }
            int sum = 0;
            i = 0;
            while (i < 4) {
                sum = sum + table[i];
                i = i + 1;
            }
            return sum;
        }
        "#,
    )
    .expect("failed to build mutable-bound initializer fixture");
    LoopSimplify
        .run(&mut program)
        .expect("failed to canonicalize mutable-bound initializer loops");

    let table = local_named(main_function(&program), "table");
    let before = object_read_count(main_function(&program), MemoryBase::Local(table.raw()));
    let mut context = MirPassContext::default();
    LoopDomainPartition
        .run_with_context(&mut program, &mut context)
        .expect("domain partition failed");

    assert_eq!(
        object_read_count(main_function(&program), MemoryBase::Local(table.raw())),
        before,
        "a loop-mutated trip bound must not prove complete initialization"
    );
    assert_eq!(
        context
            .stats
            .counter("loop-domain-partition", "objects_analyzed"),
        0
    );
    verify_mir_program(&program).expect("invalid MIR after mutable-bound rejection");
}

#[test]
fn domain_partition_tracks_table_initialized_through_inlined_array_parameter() {
    let mut program = build_mir(
        r#"
        int coefficients[25];

        void initialize(int coefficients[]) {
            int i = 0;
            while (i < 25) {
                coefficients[i] = i % 3 - 1;
                i = i + 1;
            }
        }

        int main() {
            initialize(coefficients);
            int sum = 0;
            int i = 0;
            while (i < 8) {
                sum = sum + coefficients[0];
                i = i + 1;
            }
            return sum;
        }
        "#,
    )
    .expect("failed to build inlined-array-parameter fixture");
    let coefficients = global_named(&program, "coefficients");
    assert_eq!(object_read_count(main_function(&program), coefficients), 1);

    let mut passes = o1_pipeline();
    let mut context = MirPassContext::default();
    run_mir_pipeline(&mut program, &mut passes, &mut context)
        .expect("O1 failed for inlined array parameter");

    assert_eq!(
        context
            .stats
            .counter("loop-domain-partition", "objects_analyzed"),
        1
    );
    assert_eq!(
        context
            .stats
            .counter("loop-domain-partition", "loads_materialized"),
        1
    );
    assert_eq!(object_read_count(main_function(&program), coefficients), 0);
    verify_mir_program(&program).expect("invalid MIR after inlined array materialization");
}

#[test]
fn o1_rejects_inlined_array_parameter_table_after_runtime_clobber() {
    let mut program = build_mir(
        r#"
        int coefficients[25];

        void initialize(int coefficients[]) {
            int i = 0;
            while (i < 25) {
                coefficients[i] = i % 3 - 1;
                i = i + 1;
            }
        }

        int main() {
            initialize(coefficients);
            getarray(coefficients);
            int sum = 0;
            int i = 0;
            while (i < 8) {
                sum = sum + coefficients[0];
                i = i + 1;
            }
            return sum;
        }
        "#,
    )
    .expect("failed to build inlined-array clobber fixture");
    let coefficients = global_named(&program, "coefficients");

    let mut passes = o1_pipeline();
    let mut context = MirPassContext::default();
    run_mir_pipeline(&mut program, &mut passes, &mut context)
        .expect("O1 failed for inlined array clobber");

    assert!(object_read_count(main_function(&program), coefficients) > 0);
    assert_eq!(
        context
            .stats
            .counter("loop-domain-partition", "loads_materialized"),
        0
    );
    verify_mir_program(&program).expect("invalid MIR after inlined array clobber rejection");
}

#[test]
fn o1_tracks_bounded_phase_table_initialized_through_array_parameter() {
    let mut program = build_mir(
        r#"
        int table[64];

        void initialize(int table[]) {
            int i = 0;
            while (i < 64) {
                if (i < 16) {
                    table[i] = 7;
                } else {
                    table[i] = 9;
                }
                i = i + 1;
            }
        }

        int main() {
            initialize(table);
            int sum = 0;
            int i = 0;
            while (i < 64) {
                if (i < 16) {
                    sum = sum + table[i];
                } else {
                    sum = sum - table[i];
                }
                i = i + 1;
            }
            return sum;
        }
        "#,
    )
    .expect("failed to build inlined bounded-phase fixture");
    let table = global_named(&program, "table");

    let mut passes = o1_pipeline();
    let mut context = MirPassContext::default();
    run_mir_pipeline(&mut program, &mut passes, &mut context)
        .expect("O1 failed for inlined bounded-phase table");

    assert!(
        context
            .stats
            .counter("loop-domain-partition", "phases_split")
            >= 1
    );
    assert!(
        context
            .stats
            .counter("loop-domain-partition", "loads_materialized")
            >= 1
    );
    assert_eq!(object_read_count(main_function(&program), table), 0);
    verify_mir_program(&program).expect("invalid MIR after inlined bounded-phase specialization");
}

#[test]
fn exact_unroll_accepts_profitable_large_table_specialization() {
    let mut program = build_mir(
        r#"
        int input[25];
        int coefficients[25];

        void initialize(int values[]) {
            int i = 0;
            while (i < 25) {
                values[i] = i % 3 - 1;
                i = i + 1;
            }
        }

        int main() {
            getarray(input);
            initialize(coefficients);
            int sum = 0;
            int row = 0;
            while (row < 5) {
                int base = row * 5;
                sum = sum + input[base] * coefficients[base];
                sum = sum + input[base + 1] * coefficients[base + 1];
                sum = sum + input[base + 2] * coefficients[base + 2];
                sum = sum + input[base + 3] * coefficients[base + 3];
                sum = sum + input[base + 4] * coefficients[base + 4];
                sum = sum + input[base];
                sum = sum + input[base + 1];
                sum = sum + input[base + 2];
                sum = sum + input[base + 3];
                sum = sum + input[base + 4];
                sum = sum + input[base];
                sum = sum + input[base + 1];
                sum = sum + input[base + 2];
                sum = sum + input[base + 3];
                sum = sum + input[base + 4];
                sum = sum + input[base];
                row = row + 1;
            }
            return sum;
        }
        "#,
    )
    .expect("failed to build large specialized-unroll fixture");
    let coefficients = global_named(&program, "coefficients");
    LoopSimplify
        .run(&mut program)
        .expect("failed to canonicalize specialized-unroll fixture");
    InlineSmall
        .run(&mut program)
        .expect("failed to inline specialized-unroll initializer");
    ScalarCleanupPipeline
        .run(&mut program)
        .expect("failed to clean inlined specialized-unroll fixture");
    LoopSimplify
        .run(&mut program)
        .expect("failed to canonicalize inlined specialized-unroll fixture");

    let mut context = MirPassContext::default();
    SimpleLoopUnroll
        .run_with_context(&mut program, &mut context)
        .expect("value-specialized unroll failed");

    assert_eq!(
        context
            .stats
            .counter("simple-loop-unroll", "value_specialized_unrolls"),
        1,
        "unexpected unroll counters: {:#?}",
        context.stats
    );
    assert_eq!(
        context
            .stats
            .counter("simple-loop-unroll", "specialized_loads_folded"),
        25
    );
    assert!(
        context
            .stats
            .counter("simple-loop-unroll", "specialized_muls_removed")
            >= 16
    );
    assert_eq!(object_read_count(main_function(&program), coefficients), 0);
    verify_mir_program(&program).expect("invalid MIR after large table specialization");
}

#[test]
fn domain_partition_tightens_stable_monotone_tail_bound() {
    let mut program = build_mir(
        r#"
        int main() {
            int bound = getint();
            int limit = getint();
            int sum = 0;
            int i = 0;
            while (i < bound) {
                if (limit < i) {
                    i = i + 1;
                    continue;
                }
                sum = sum + i;
                i = i + 1;
            }
            return sum;
        }
        "#,
    )
    .expect("failed to build monotone-tail fixture");
    LoopSimplify
        .run(&mut program)
        .expect("failed to canonicalize monotone-tail fixture");
    ScalarCanonicalization
        .run(&mut program)
        .expect("failed to canonicalize monotone-tail conditions");
    CopyProp
        .run(&mut program)
        .expect("failed to propagate monotone-tail conditions");
    DeadTempElim
        .run(&mut program)
        .expect("failed to remove monotone-tail temporaries");
    LoopTailExit
        .run(&mut program)
        .expect("failed to expose monotone tail exit");

    let mut context = MirPassContext::default();
    LoopDomainPartition
        .run_with_context(&mut program, &mut context)
        .expect("domain partition failed");

    assert_eq!(
        context
            .stats
            .counter("loop-domain-partition", "bounds_tightened"),
        1
    );
    verify_mir_program(&program).expect("invalid MIR after monotone bound tightening");
}

#[test]
fn domain_partition_rejects_tail_bound_changed_in_loop() {
    let mut program = build_mir(
        r#"
        int main() {
            int bound = getint();
            int limit = getint();
            int sum = 0;
            int i = 0;
            while (i < bound) {
                if (limit < i) {
                    i = i + 1;
                    continue;
                }
                sum = sum + i;
                limit = limit + 1;
                i = i + 1;
            }
            return sum;
        }
        "#,
    )
    .expect("failed to build changing-tail fixture");
    LoopSimplify
        .run(&mut program)
        .expect("failed to canonicalize changing-tail fixture");
    ScalarCanonicalization
        .run(&mut program)
        .expect("failed to canonicalize changing-tail conditions");
    CopyProp
        .run(&mut program)
        .expect("failed to propagate changing-tail conditions");
    DeadTempElim
        .run(&mut program)
        .expect("failed to remove changing-tail temporaries");
    LoopTailExit
        .run(&mut program)
        .expect("failed to expose changing tail exit");

    let mut context = MirPassContext::default();
    LoopDomainPartition
        .run_with_context(&mut program, &mut context)
        .expect("domain partition failed");

    assert_eq!(
        context
            .stats
            .counter("loop-domain-partition", "bounds_tightened"),
        0
    );
    verify_mir_program(&program).expect("invalid MIR after changing bound rejection");
}

#[test]
fn domain_partition_preserves_observable_tail_predicate() {
    let mut program = build_mir(
        r#"
        int main() {
            int bound = getint();
            int limit = getint();
            int sum = 0;
            int i = 0;
            while (i < bound) {
                if (limit < i) {
                    i = i + 1;
                    continue;
                }
                sum = sum + i;
                i = i + 1;
            }
            return sum;
        }
        "#,
    )
    .expect("failed to build observable-tail fixture");
    LoopSimplify
        .run(&mut program)
        .expect("failed to canonicalize observable-tail fixture");
    ScalarCanonicalization
        .run(&mut program)
        .expect("failed to canonicalize observable-tail conditions");
    CopyProp
        .run(&mut program)
        .expect("failed to propagate observable-tail conditions");
    DeadTempElim
        .run(&mut program)
        .expect("failed to remove observable-tail temporaries");
    let mut tail_context = MirPassContext::default();
    LoopTailExit
        .run_with_context(&mut program, &mut tail_context)
        .expect("failed to expose observable tail exit");
    assert_eq!(
        tail_context.stats.counter("loop-tail-exit", "rewrites"),
        1,
        "fixture must reach domain-partition's observable-output gate"
    );

    let (guard_condition, exit) = {
        let function = main_function(&program);
        let limit = local_named(function, "limit");
        let induction = local_named(function, "i");
        function
            .blocks
            .iter()
            .find_map(|(_, block)| {
                let Terminator::SwitchBool {
                    discr,
                    false_target,
                    true_target,
                } = &block.terminator
                else {
                    return None;
                };
                let condition = block.statements.iter().find_map(|statement| {
                    let Statement::Assign {
                        place: Place::Local(destination),
                        rvalue:
                            Rvalue::Binary {
                                op: MirBinaryOp::Lt,
                                lhs,
                                rhs,
                                ..
                            },
                    } = statement
                    else {
                        return None;
                    };
                    (copied_local(lhs) == Some(limit)
                        && copied_local(rhs) == Some(induction)
                        && copied_local(discr) == Some(*destination))
                    .then_some(*destination)
                })?;
                [*false_target, *true_target]
                    .into_iter()
                    .find(|target| {
                        matches!(
                            function.blocks.get(*target).map(|block| &block.terminator),
                            Some(Terminator::Return(_))
                        )
                    })
                    .map(|exit| (condition, exit))
            })
            .expect("missing rewritten observable tail guard")
    };
    let main_symbol = main_function(&program).symbol;
    let function = program
        .functions
        .iter_mut()
        .find(|function| function.symbol == main_symbol)
        .expect("missing mutable main function");
    function
        .blocks
        .get_mut(exit)
        .expect("missing observable tail exit")
        .terminator = Terminator::Return(Some(copy_local(guard_condition)));

    let mut context = MirPassContext::default();
    LoopDomainPartition
        .run_with_context(&mut program, &mut context)
        .expect("domain partition failed");

    assert_eq!(
        context
            .stats
            .counter("loop-domain-partition", "bounds_tightened"),
        0
    );
    assert_eq!(
        context
            .stats
            .counter("loop-domain-partition", "rejected_observable_control"),
        1
    );
    verify_mir_program(&program).expect("invalid MIR after observable tail rejection");
}

#[test]
fn domain_partition_peels_exact_first_iteration_phase() {
    let mut program = build_mir(
        r#"
        int consume(int x) {
            putint(x);
            return x;
        }
        int main() {
            int sum = 0;
            int i = 0;
            while (i < 16) {
                if (i > 0) {
                    sum = sum + i;
                }
                sum = sum + consume(i);
                i = i + 1;
            }
            return sum;
        }
        "#,
    )
    .expect("failed to build first-phase fixture");
    LoopSimplify
        .run(&mut program)
        .expect("failed to canonicalize first-phase fixture");

    let mut context = MirPassContext::default();
    LoopDomainPartition
        .run_with_context(&mut program, &mut context)
        .expect("domain partition failed");

    assert_eq!(
        context
            .stats
            .counter("loop-domain-partition", "first_iterations_peeled"),
        1
    );
    verify_mir_program(&program).expect("invalid MIR after first-phase peeling");
}

#[test]
fn domain_partition_replays_first_iteration_control_values() {
    let mut program = build_mir(
        r#"
        int consume(int x) {
            putint(x);
            return x;
        }
        int main() {
            int sum = 0;
            int i = 0;
            while (i < 16) {
                int phase_value = i + 41;
                if (i > 0) {
                    sum = sum + i;
                }
                sum = sum + consume(phase_value);
                i = i + 1;
            }
            return sum;
        }
        "#,
    )
    .expect("failed to build first-phase replay fixture");
    LoopSimplify
        .run(&mut program)
        .expect("failed to canonicalize first-phase replay fixture");

    let phase_value = local_named(main_function(&program), "phase_value");
    let assignments_before = main_function(&program)
        .blocks
        .iter()
        .flat_map(|(_, block)| &block.statements)
        .filter(|statement| {
            matches!(
                statement,
                Statement::Assign {
                    place: Place::Local(local),
                    ..
                } if *local == phase_value
            )
        })
        .count();
    assert_eq!(assignments_before, 1);

    let mut context = MirPassContext::default();
    LoopDomainPartition
        .run_with_context(&mut program, &mut context)
        .expect("domain partition failed");

    assert_eq!(
        context
            .stats
            .counter("loop-domain-partition", "first_iterations_peeled"),
        1
    );
    let assignments_after = main_function(&program)
        .blocks
        .iter()
        .flat_map(|(_, block)| &block.statements)
        .filter(|statement| {
            matches!(
                statement,
                Statement::Assign {
                    place: Place::Local(local),
                    ..
                } if *local == phase_value
            )
        })
        .count();
    assert_eq!(assignments_after, 2);
    verify_mir_program(&program).expect("invalid MIR after first-phase value replay");
}

#[test]
fn domain_partition_preserves_recursive_guard_inlining_when_peeling() {
    let mut program = build_mir(
        r#"
        void recurse(int depth) {
            int state[16] = {};
            if (depth == -1) {
                return;
            }
            int i = 0;
            while (i < 16) {
                if (i > 0) {
                    state[i] = state[i - 1] + 1;
                }
                recurse(depth - 1);
                i = i + 1;
            }
            putint(state[15]);
        }
        int main() {
            recurse(1);
            return 0;
        }
        "#,
    )
    .expect("failed to build recursive first-phase fixture");
    let mut passes = o1_pipeline();
    let mut context = MirPassContext::default();
    run_mir_pipeline(&mut program, &mut passes, &mut context)
        .expect("O1 failed for recursive first-phase fixture");

    assert_eq!(
        context
            .stats
            .counter("recursive-guard-partial-inlining", "inlined_guards"),
        1
    );
    assert_eq!(
        context
            .stats
            .counter("loop-domain-partition", "first_iterations_peeled"),
        1
    );

    let function = program
        .functions
        .iter()
        .find(|function| {
            program
                .symbols
                .get(function.symbol)
                .is_some_and(|symbol| symbol.name == "recurse")
        })
        .expect("missing recursive first-phase function");
    let self_calls = function
        .blocks
        .iter()
        .filter(|(_, block)| {
            matches!(
                block.terminator,
                Terminator::Call { callee, .. } if callee == function.symbol
            )
        })
        .count();
    assert_eq!(self_calls, 2);
    verify_mir_program(&program).expect("invalid MIR after recursive first-phase peeling");
}

#[test]
fn domain_partition_rejects_nonfirst_phase_threshold() {
    let mut program = build_mir(
        r#"
        int consume(int x) {
            putint(x);
            return x;
        }
        int main() {
            int sum = 0;
            int i = 0;
            while (i < 16) {
                if (i > 1) {
                    sum = sum + i;
                }
                sum = sum + consume(i);
                i = i + 1;
            }
            return sum;
        }
        "#,
    )
    .expect("failed to build nonfirst-phase fixture");
    LoopSimplify
        .run(&mut program)
        .expect("failed to canonicalize nonfirst-phase fixture");

    let mut context = MirPassContext::default();
    LoopDomainPartition
        .run_with_context(&mut program, &mut context)
        .expect("domain partition failed");

    assert_eq!(
        context
            .stats
            .counter("loop-domain-partition", "first_iterations_peeled"),
        0
    );
    verify_mir_program(&program).expect("invalid MIR after nonfirst phase rejection");
}

#[test]
fn domain_partition_rejects_dynamic_first_phase_threshold() {
    let mut program = build_mir(
        r#"
        int consume(int x) {
            putint(x);
            return x;
        }
        int main() {
            int threshold = getint();
            int sum = 0;
            int i = 0;
            while (i < 16) {
                if (i > threshold) {
                    sum = sum + i;
                }
                sum = sum + consume(i);
                i = i + 1;
            }
            return sum;
        }
        "#,
    )
    .expect("failed to build dynamic-phase fixture");
    LoopSimplify
        .run(&mut program)
        .expect("failed to canonicalize dynamic-phase fixture");

    let mut context = MirPassContext::default();
    LoopDomainPartition
        .run_with_context(&mut program, &mut context)
        .expect("domain partition failed");

    assert_eq!(
        context
            .stats
            .counter("loop-domain-partition", "first_iterations_peeled"),
        0
    );
    verify_mir_program(&program).expect("invalid MIR after dynamic phase rejection");
}

#[test]
fn domain_partition_rejects_nonunit_first_phase_loop() {
    let mut program = build_mir(
        r#"
        int consume(int x) {
            putint(x);
            return x;
        }
        int main() {
            int sum = 0;
            int i = 0;
            while (i < 16) {
                if (i > 0) {
                    sum = sum + i;
                }
                sum = sum + consume(i);
                i = i + 2;
            }
            return sum;
        }
        "#,
    )
    .expect("failed to build nonunit-phase fixture");
    LoopSimplify
        .run(&mut program)
        .expect("failed to canonicalize nonunit-phase fixture");

    let mut context = MirPassContext::default();
    LoopDomainPartition
        .run_with_context(&mut program, &mut context)
        .expect("domain partition failed");

    assert_eq!(
        context
            .stats
            .counter("loop-domain-partition", "first_iterations_peeled"),
        0
    );
    verify_mir_program(&program).expect("invalid MIR after nonunit phase rejection");
}

#[test]
fn domain_partition_splits_loop_at_invariant_monotone_guard() {
    let mut program = build_mir(
        r#"
        int main() {
            int threshold = getint();
            int sum = 0;
            int i = 0;
            while (i < 64) {
                if (i < threshold) {
                    sum = sum + i * 3;
                } else {
                    sum = sum - i * 5;
                }
                i = i + 1;
            }
            return sum;
        }
        "#,
    )
    .expect("failed to build monotone phase-split fixture");
    LoopSimplify
        .run(&mut program)
        .expect("failed to canonicalize monotone phase-split fixture");

    let mut context = MirPassContext::default();
    LoopDomainPartition
        .run_with_context(&mut program, &mut context)
        .expect("domain partition failed");

    assert_eq!(
        context
            .stats
            .counter("loop-domain-partition", "phases_split"),
        1
    );
    let function = main_function(&program);
    let induction = local_named(function, "i");
    let threshold = local_named(function, "threshold");
    let phase_guards = function
        .blocks
        .iter()
        .filter(|(_, block)| {
            block.statements.iter().any(|statement| {
                matches!(
                    statement,
                    Statement::Assign {
                        rvalue:
                            Rvalue::Binary {
                                op: MirBinaryOp::Lt,
                                lhs,
                                rhs,
                                ..
                            },
                        ..
                    } if copied_local(lhs) == Some(induction)
                        && copied_local(rhs) == Some(threshold)
                )
            })
        })
        .collect::<Vec<_>>();
    assert_eq!(phase_guards.len(), 2);
    assert!(
        phase_guards
            .iter()
            .all(|(_, block)| { matches!(block.terminator, Terminator::Goto(_)) })
    );
    verify_mir_program(&program).expect("invalid MIR after monotone phase splitting");
}

#[test]
fn o1_domain_partition_cleans_one_phase_without_recloning() {
    let mut program = build_mir(
        r#"
        int main() {
            int sum = 0;
            int i = 0;
            while (i < 64) {
                if (i < 16) {
                    sum = sum + i;
                } else if (i < 32) {
                    sum = sum + i * 2;
                } else if (i < 48) {
                    sum = sum + i * 3;
                } else {
                    sum = sum + i * 4;
                }
                i = i + 1;
            }
            return sum;
        }
        "#,
    )
    .expect("failed to build phase-cleanup fixture");
    let induction = local_named(main_function(&program), "i");

    let mut passes = o1_pipeline();
    let mut context = MirPassContext::default();
    run_mir_pipeline(&mut program, &mut passes, &mut context)
        .expect("O1 failed for phase-cleanup fixture");

    assert_eq!(
        context
            .stats
            .counter("loop-domain-partition", "phases_split"),
        1
    );
    assert_eq!(
        context
            .stats
            .counter("loop-domain-partition", "phase_cleanup_runs"),
        1
    );
    assert_eq!(
        active_const_phase_guard_count(main_function(&program), induction, &[16]),
        0
    );
    assert!(
        active_const_phase_guard_count(main_function(&program), induction, &[32, 48]) > 0,
        "later phase guards must remain for a future separately admitted transform"
    );
    verify_mir_program(&program).expect("invalid MIR after one phase split and cleanup");
}

#[test]
fn domain_partition_splits_negated_monotone_guard() {
    let mut program = build_mir(
        r#"
        int main() {
            int threshold = getint();
            int sum = 0;
            int i = 0;
            while (i < 64) {
                if (threshold <= i) {
                    sum = sum - i * 5;
                } else {
                    sum = sum + i * 3;
                }
                i = i + 1;
            }
            return sum;
        }
        "#,
    )
    .expect("failed to build negated phase-split fixture");
    LoopSimplify
        .run(&mut program)
        .expect("failed to canonicalize negated phase-split fixture");

    let mut context = MirPassContext::default();
    LoopDomainPartition
        .run_with_context(&mut program, &mut context)
        .expect("domain partition failed");

    assert_eq!(
        context
            .stats
            .counter("loop-domain-partition", "phases_split"),
        1
    );
    verify_mir_program(&program).expect("invalid MIR after negated phase splitting");
}

#[test]
fn domain_partition_rejects_phase_loop_with_early_exit() {
    let mut program = build_mir(
        r#"
        int main() {
            int threshold = getint();
            int sum = 0;
            int i = 0;
            while (i < 64) {
                if (i < threshold) {
                    sum = sum + i;
                } else {
                    sum = sum - i;
                }
                if (sum == 12345) {
                    break;
                }
                i = i + 1;
            }
            return sum;
        }
        "#,
    )
    .expect("failed to build early-exit phase fixture");
    LoopSimplify
        .run(&mut program)
        .expect("failed to canonicalize early-exit phase fixture");

    let mut context = MirPassContext::default();
    LoopDomainPartition
        .run_with_context(&mut program, &mut context)
        .expect("domain partition failed");

    assert_eq!(
        context
            .stats
            .counter("loop-domain-partition", "phases_split"),
        0
    );
    verify_mir_program(&program).expect("invalid MIR after early-exit phase rejection");
}

#[test]
fn domain_partition_materializes_small_object_after_phase_split() {
    let mut program = build_mir(
        r#"
        int main() {
            int table[64];
            int i = 0;
            while (i < 64) {
                table[i] = 7;
                i = i + 1;
            }
            int sum = 0;
            i = 0;
            while (i < 64) {
                if (i < 16) {
                    sum = sum + table[i];
                } else {
                    sum = sum - table[i];
                }
                i = i + 1;
            }
            return sum;
        }
        "#,
    )
    .expect("failed to build phase-split object fixture");
    let table = local_named(main_function(&program), "table");
    assert_eq!(
        object_read_count(main_function(&program), MemoryBase::Local(table.raw())),
        2
    );

    let mut passes = o1_pipeline();
    let mut context = MirPassContext::default();
    run_mir_pipeline(&mut program, &mut passes, &mut context)
        .expect("O1 failed for phase-split object fixture");

    assert_eq!(
        context
            .stats
            .counter("loop-domain-partition", "phases_split"),
        1
    );
    assert!(
        context
            .stats
            .counter("loop-domain-partition", "loads_materialized")
            >= 1
    );
    assert_eq!(
        object_read_count(main_function(&program), MemoryBase::Local(table.raw())),
        0
    );
    verify_mir_program(&program)
        .expect("invalid MIR after phase splitting and object materialization");
}

#[test]
fn domain_partition_rejects_phase_threshold_changed_in_loop() {
    let mut program = build_mir(
        r#"
        int main() {
            int threshold = getint();
            int sum = 0;
            int i = 0;
            while (i < 64) {
                if (i < threshold) {
                    sum = sum + i;
                } else {
                    sum = sum - i;
                }
                threshold = threshold + 1;
                i = i + 1;
            }
            return sum;
        }
        "#,
    )
    .expect("failed to build changing phase-threshold fixture");
    LoopSimplify
        .run(&mut program)
        .expect("failed to canonicalize changing phase-threshold fixture");

    let mut context = MirPassContext::default();
    LoopDomainPartition
        .run_with_context(&mut program, &mut context)
        .expect("domain partition failed");

    assert_eq!(
        context
            .stats
            .counter("loop-domain-partition", "phases_split"),
        0
    );
    assert_eq!(
        context
            .stats
            .counter("loop-domain-partition", "rejected_changing_phase_boundary"),
        1
    );
    verify_mir_program(&program).expect("invalid MIR after changing phase-threshold rejection");
}

#[test]
fn domain_partition_rejects_nonlocal_phase_boundary_with_counter() {
    let mut program = build_mir(
        r#"
        int Threshold[1];

        int main() {
            int sum = 0;
            int i = 0;
            while (i < 64) {
                if (i < Threshold[0]) {
                    sum = sum + i;
                } else {
                    sum = sum - i;
                }
                i = i + 1;
            }
            return sum;
        }
        "#,
    )
    .expect("failed to build nonlocal phase-boundary fixture");
    LoopSimplify
        .run(&mut program)
        .expect("failed to canonicalize nonlocal phase-boundary fixture");

    let mut context = MirPassContext::default();
    LoopDomainPartition
        .run_with_context(&mut program, &mut context)
        .expect("domain partition failed");

    assert_eq!(
        context
            .stats
            .counter("loop-domain-partition", "phases_split"),
        0
    );
    assert_eq!(
        context
            .stats
            .counter("loop-domain-partition", "rejected_unknown_phase_boundary"),
        1
    );
    verify_mir_program(&program).expect("invalid MIR after nonlocal phase-boundary rejection");
}

#[test]
fn domain_partition_rejects_nonunit_monotone_phase_loop() {
    let mut program = build_mir(
        r#"
        int main() {
            int threshold = getint();
            int sum = 0;
            int i = 0;
            while (i < 64) {
                if (i < threshold) {
                    sum = sum + i;
                } else {
                    sum = sum - i;
                }
                i = i + 2;
            }
            return sum;
        }
        "#,
    )
    .expect("failed to build nonunit monotone phase fixture");
    LoopSimplify
        .run(&mut program)
        .expect("failed to canonicalize nonunit monotone phase fixture");

    let mut context = MirPassContext::default();
    LoopDomainPartition
        .run_with_context(&mut program, &mut context)
        .expect("domain partition failed");

    assert_eq!(
        context
            .stats
            .counter("loop-domain-partition", "phases_split"),
        0
    );
    verify_mir_program(&program).expect("invalid MIR after nonunit monotone phase rejection");
}

#[test]
fn exact_unroll_uses_small_object_values_to_remove_kernel_loads() {
    let mut program = build_mir(
        r#"
        int main() {
            int input[6] = { 3, 5, 7, 11, 13, 17 };
            int kernel[6];
            int i = 0;
            while (i < 6) {
                kernel[i] = (i % 3) - 1;
                i = i + 1;
            }
            int sum = 0;
            int row = 0;
            while (row < 2) {
                int col = 0;
                while (col < 3) {
                    sum = sum + input[row * 3 + col] * kernel[row * 3 + col];
                    col = col + 1;
                }
                row = row + 1;
            }
            return sum;
        }
        "#,
    )
    .expect("failed to build value-enabled unroll fixture");
    run_o1_passes(&mut program).expect("O1 failed for value-enabled unroll fixture");

    let function = main_function(&program);
    let kernel = local_named(function, "kernel");
    assert_eq!(
        object_read_count(function, MemoryBase::Local(kernel.raw())),
        0,
        "all exact kernel values must become constants"
    );
    verify_mir_program(&program).expect("invalid MIR after value-enabled exact unroll");
}
