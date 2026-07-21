use starlight_compiler::error::CompileError;
use starlight_compiler::mir::pass_manager::{MirAnalysisKind, PreservedAnalyses};
use starlight_compiler::mir::passes::counters::{PassCounters, RejectClass, RejectReason};
use starlight_compiler::mir::passes::framework::{
    AnalysisUsage, ChangeSet, FunctionPassDriver, PassInfo,
};
use starlight_compiler::mir::passes::loop_group::{LoopOptimizerPipeline, MAX_LOOP_OPT_ROUNDS};
use starlight_compiler::mir::passes::pipeline::o1_pipeline;
use starlight_compiler::mir::{
    BasicBlockId, MirPass, MirPassContext, MirPassDebugOptions, MirProgram, Terminator, dump_mir,
    run_mir_pipeline, verify_mir_program,
};
use starlight_compiler::{build_mir, compile_to_mir_dump};

fn mir_dump(source: &str) -> String {
    match compile_to_mir_dump(source) {
        Ok(dump) => dump,
        Err(err) => panic!("{err}"),
    }
}

#[test]
fn dumps_minimal_main_mir() {
    let dump = mir_dump("int main(){ return 0; }");
    assert!(dump.contains("mir module"));
    assert!(dump.contains("mir fn main() -> i32"));
    assert!(dump.contains("return i32:0"));
}

#[test]
fn lowers_control_flow_to_blocks() {
    let dump = mir_dump(
        r#"
        int main() {
            int i = 0;
            int acc = 0;
            while (i < 4) {
                if (i % 2) {
                    acc = acc + i;
                }
                i = i + 1;
            }
            return acc;
        }
        "#,
    );
    assert!(dump.contains("bb0:"));
    assert!(dump.contains("switch copy"));
    assert!(dump.contains("goto bb"));
    assert!(dump.contains("rem.i32"));
}

#[test]
fn lowers_short_circuit_without_eager_binary_and_or() {
    let dump = mir_dump(
        r#"
        int main() {
            int a = 1;
            int b = 0;
            return a && (b || a);
        }
        "#,
    );
    assert!(dump.contains("switch copy"));
    assert!(dump.contains("i32:1"));
    assert!(dump.contains("i32:0"));
}

#[test]
fn lowers_calls_and_array_initializers() {
    let dump = mir_dump(
        r#"
        int main() {
            int a[4] = {1, 2};
            putarray(4, a);
            return a[1];
        }
        "#,
    );
    assert!(dump.contains("zero_init.i32"));
    assert!(dump.contains("call putarray"));
    assert!(dump.contains("addr_of"));
    assert!(dump.contains("[i32:1 * 1].i32"));
}

#[test]
fn builds_mir_for_all_functional_cases() {
    let handle = match std::thread::Builder::new()
        .name("mir-functional-cases".to_string())
        .stack_size(64 * 1024 * 1024)
        .spawn(builds_mir_for_all_functional_cases_inner)
    {
        Ok(handle) => handle,
        Err(err) => panic!("failed to spawn MIR functional test thread: {err}"),
    };
    match handle.join() {
        Ok(()) => {}
        Err(_) => panic!("MIR functional test thread panicked"),
    }
}

fn builds_mir_for_all_functional_cases_inner() {
    let cases_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("Test_Cases/functional");
    let entries = match std::fs::read_dir(&cases_dir) {
        Ok(entries) => entries,
        Err(err) => panic!("failed to read '{}': {err}", cases_dir.display()),
    };
    let mut checked = 0usize;
    for entry in entries {
        let entry = match entry {
            Ok(entry) => entry,
            Err(err) => panic!("failed to read case entry: {err}"),
        };
        let path = entry.path();
        if path.extension().and_then(|ext| ext.to_str()) != Some("sy") {
            continue;
        }
        let source = match std::fs::read_to_string(&path) {
            Ok(source) => source,
            Err(err) => panic!("failed to read '{}': {err}", path.display()),
        };
        if let Err(err) = build_mir(&source) {
            panic!("MIR build failed for '{}': {err}", path.display());
        }
        checked += 1;
    }
    assert!(checked > 0);
}

#[test]
fn mir_verifier_rejects_invalid_block_target() {
    let mut program = checked_mir("int main(){ return 0; }");
    let function = &mut program.functions[0];
    let entry = function.entry;
    let block = match function.blocks.get_mut(entry) {
        Some(block) => block,
        None => panic!("missing entry block"),
    };
    block.terminator = Terminator::Goto(BasicBlockId::from_raw(999));

    let err = match verify_mir_program(&program) {
        Ok(()) => panic!("expected verifier to reject invalid target"),
        Err(err) => err.to_string(),
    };
    assert!(err.contains("target bb999 is invalid"));
}

#[test]
fn mir_verifier_rejects_return_type_mismatch() {
    let mut program = checked_mir("int main(){ return 0; }");
    let function = &mut program.functions[0];
    let entry = function.entry;
    let block = match function.blocks.get_mut(entry) {
        Some(block) => block,
        None => panic!("missing entry block"),
    };
    block.terminator = Terminator::Return(None);

    let err = match verify_mir_program(&program) {
        Ok(()) => panic!("expected verifier to reject missing return value"),
        Err(err) => err.to_string(),
    };
    assert!(err.contains("non-void function returns without a value"));
}

#[test]
fn mir_verifier_rejects_call_argument_mismatch() {
    let mut program = checked_mir(
        r#"
        int id(int x) { return x; }
        int main() { return id(1); }
        "#,
    );
    let mut changed = false;
    for function in &mut program.functions {
        for (_, block) in function.blocks.iter_mut() {
            if let Terminator::Call { args, .. } = &mut block.terminator {
                args.clear();
                changed = true;
                break;
            }
        }
        if changed {
            break;
        }
    }
    assert!(changed);

    let err = match verify_mir_program(&program) {
        Ok(()) => panic!("expected verifier to reject bad call args"),
        Err(err) => err.to_string(),
    };
    assert!(err.contains("call argument count mismatch"));
}

#[test]
fn pass_manager_records_stats_and_verifies_each_pass() {
    let mut program = checked_mir("int main(){ return 0; }");
    let mut passes: Vec<Box<dyn MirPass>> = vec![Box::new(NoopPass)];
    let mut ctx = MirPassContext::new(MirPassDebugOptions {
        verify_each: true,
        time_passes: true,
        ..MirPassDebugOptions::default()
    });

    if let Err(err) = run_mir_pipeline(&mut program, &mut passes, &mut ctx) {
        panic!("{err}");
    }

    assert_eq!(ctx.stats.pass_count("noop"), 1);
    assert_eq!(ctx.stats.runs().len(), 1);
}

#[test]
fn mir_pass_default_info_is_backward_compatible() {
    let pass = NoopPass;
    let info = pass.info();

    assert_eq!(info.name, "noop");
    assert_eq!(info.disable_env, None);
}

#[test]
fn mir_debug_pass_matching_uses_canonical_names() {
    let pass = AliasPass;
    let debug = MirPassDebugOptions {
        dump_before: vec!["canonical".to_string()],
        dump_after: vec!["canonical".to_string()],
        ..MirPassDebugOptions::default()
    };

    assert!(debug.should_dump_before(pass.info()));
    assert!(debug.should_dump_after(pass.info()));
}

#[test]
fn pass_manager_skips_disabled_passes() {
    let mut program = checked_mir("int main(){ return 0; }");
    let mut passes: Vec<Box<dyn MirPass>> = vec![Box::new(DisabledPass)];
    let mut ctx = MirPassContext::default();

    if let Err(err) = run_mir_pipeline(&mut program, &mut passes, &mut ctx) {
        panic!("{err}");
    }

    assert_eq!(ctx.stats.pass_count("disabled"), 0);
    assert_eq!(ctx.stats.counter("disabled", "skipped_disabled"), 1);
}

#[test]
fn pass_counters_record_named_rejects() {
    let mut counters = PassCounters::default();
    let mut other = PassCounters::default();
    let mut ctx = MirPassContext::default();

    counters.inc("candidates");
    counters.add("applied", 2);
    counters.reject(CounterReject::Shape);
    counters.reject(CounterReject::Profitability);
    other.add("applied", 3);
    counters.merge(other);
    counters.record("counter-test", &mut ctx);

    assert_eq!(ctx.stats.counter("counter-test", "candidates"), 1);
    assert_eq!(ctx.stats.counter("counter-test", "applied"), 5);
    assert_eq!(ctx.stats.counter("counter-test", "rejected_shape"), 1);
    assert_eq!(
        ctx.stats.counter("counter-test", "rejected_profitability"),
        1
    );
    assert_eq!(ctx.stats.counter("counter-test", "rejected_capability"), 1);
    assert_eq!(
        ctx.stats.counter("counter-test", "rejected_profitability"),
        1
    );
}

#[test]
fn changeset_scalar_values_preserves_structural_analyses() {
    let preserved = ChangeSet::scalar_values().preserved();

    let PreservedAnalyses::Some(set) = preserved else {
        panic!("expected scalar value changes to preserve structural analyses");
    };
    assert!(set.contains(MirAnalysisKind::Cfg));
    assert!(set.contains(MirAnalysisKind::DominatorTree));
    assert!(set.contains(MirAnalysisKind::LoopInfo));
    assert!(set.contains(MirAnalysisKind::AliasFacts));
    assert!(!set.contains(MirAnalysisKind::RangeFacts));
}

#[test]
fn changeset_address_and_module_changes_invalidate_all() {
    assert_eq!(
        ChangeSet::address_values().preserved(),
        PreservedAnalyses::None
    );
    assert_eq!(
        ChangeSet::function_list().preserved(),
        PreservedAnalyses::None
    );
    assert_eq!(ChangeSet::none().preserved(), PreservedAnalyses::All);
}

#[test]
fn function_pass_driver_records_counters_and_preservation() {
    let mut program = checked_mir(
        r#"
        int id(int x) { return x; }
        int main() { return id(1); }
        "#,
    );
    let mut passes: Vec<Box<dyn MirPass>> = vec![Box::new(DriverPass)];
    let mut ctx = MirPassContext::default();

    if let Err(err) = run_mir_pipeline(&mut program, &mut passes, &mut ctx) {
        panic!("{err}");
    }

    assert_eq!(ctx.stats.pass_count("driver"), 1);
    assert_eq!(ctx.stats.counter("driver", "functions_seen"), 2);
    assert_eq!(ctx.analyses.epoch(MirAnalysisKind::Cfg), 0);
}

#[test]
fn analysis_manager_records_builds_and_cache_hits() {
    let program = checked_mir("int main(){ return 0; }");
    let function = &program.functions[0];
    let mut ctx = MirPassContext::default();

    ctx.analyses.cfg(function);
    ctx.analyses.cfg(function);

    let stats = ctx.analyses.stats();
    assert_eq!(stats.build_count(MirAnalysisKind::Cfg), 1);
    assert_eq!(stats.miss_count(MirAnalysisKind::Cfg), 1);
    assert_eq!(stats.hit_count(MirAnalysisKind::Cfg), 1);
}

#[test]
fn scalar_only_changes_reuse_structural_analysis_cache() {
    let program = checked_mir(
        r#"
        int main() {
            int x = 0;
            if (x) {
                return 1;
            }
            return 0;
        }
        "#,
    );
    let function = &program.functions[0];
    let mut ctx = MirPassContext::default();

    ctx.analyses.loop_info(function);
    ctx.analyses
        .invalidate(&ChangeSet::scalar_values().preserved());
    ctx.analyses.loop_info(function);

    let stats = ctx.analyses.stats();
    assert_eq!(stats.build_count(MirAnalysisKind::Cfg), 1);
    assert_eq!(stats.build_count(MirAnalysisKind::DominatorTree), 1);
    assert_eq!(stats.build_count(MirAnalysisKind::LoopInfo), 1);
    assert_eq!(stats.hit_count(MirAnalysisKind::LoopInfo), 1);
}

#[test]
fn scalar_only_changes_reuse_loop_nest_cache() {
    let program = checked_mir(
        r#"
        int main() {
            int i = 0;
            while (i < 4) {
                i = i + 1;
            }
            return i;
        }
        "#,
    );
    let function = &program.functions[0];
    let mut ctx = MirPassContext::default();

    ctx.analyses.loop_nest(function);
    ctx.analyses
        .invalidate(&ChangeSet::scalar_values().preserved());
    ctx.analyses.loop_nest(function);

    let stats = ctx.analyses.stats();
    assert_eq!(stats.build_count(MirAnalysisKind::LoopNest), 1);
    assert_eq!(stats.hit_count(MirAnalysisKind::LoopNest), 1);
}

#[test]
fn scalar_only_changes_rebuild_loop_access_cache() {
    let program = checked_mir(
        r#"
        int main() {
            int a[4];
            int i = 0;
            while (i < 4) {
                a[i] = i;
                i = i + 1;
            }
            return a[0];
        }
        "#,
    );
    let function = &program.functions[0];
    let mut ctx = MirPassContext::default();

    ctx.analyses.loop_access(function);
    ctx.analyses
        .invalidate(&ChangeSet::scalar_values().preserved());
    ctx.analyses.loop_access(function);

    let stats = ctx.analyses.stats();
    assert_eq!(stats.build_count(MirAnalysisKind::LoopAccess), 2);
    assert_eq!(stats.build_count(MirAnalysisKind::LoopInfo), 1);
}

#[test]
fn stable_pipeline_has_no_removed_research_passes() {
    let stable = pass_names(o1_pipeline());

    assert!(!stable.contains(&"scalar-eqsat"));
    assert!(!stable.contains(&"kernel-eqsat"));
    assert!(!stable.contains(&"schedule-search"));
}

#[test]
fn stable_pipeline_uses_loop_group() {
    let stable = pass_names(o1_pipeline());

    assert_eq!(MAX_LOOP_OPT_ROUNDS, 2);
    assert!(stable.contains(&"loop-optimizer"));
    assert!(!stable.contains(&"loop-simplify"));
    assert!(!stable.contains(&"global-load-hoisting"));
    assert!(!stable.contains(&"loop-invariant-code-motion"));
    assert!(!stable.contains(&"licm"));
    assert!(!stable.contains(&"loop-reduce"));
    assert!(!stable.contains(&"indvars"));
    assert!(!stable.contains(&"loop-address-strength-reduction"));
    assert!(!stable.contains(&"loop-scalar-strength-reduction"));
}

#[test]
fn o1_pipeline_keeps_loop_optimizer_between_memory_and_late_cleanup() {
    let stable = pass_names(o1_pipeline());
    let dead_store_pos = stable
        .iter()
        .position(|name| *name == "dead-store-elimination")
        .expect("missing memory cleanup DSE");
    let loop_optimizer_pos = stable
        .iter()
        .position(|name| *name == "loop-optimizer")
        .expect("missing loop optimizer phase");
    let const_return_pos = stable
        .iter()
        .position(|name| *name == "constant-return-inlining")
        .expect("missing late cleanup const-return inlining");

    assert!(dead_store_pos < loop_optimizer_pos);
    assert!(loop_optimizer_pos < const_return_pos);
}

#[test]
fn loop_group_records_round_and_child_stats() {
    let mut program = checked_mir(
        r#"
        int main() {
            int i = 0;
            int acc = 0;
            int n = getint();
            if (n) {
                while (i < 4) {
                    acc = acc + i;
                    i = i + 1;
                }
            }
            return acc;
        }
        "#,
    );
    let mut passes: Vec<Box<dyn MirPass>> = vec![Box::new(LoopOptimizerPipeline)];
    let mut ctx = MirPassContext::new(MirPassDebugOptions {
        verify_each: true,
        ..MirPassDebugOptions::default()
    });

    if let Err(err) = run_mir_pipeline(&mut program, &mut passes, &mut ctx) {
        panic!("{err}");
    }

    assert_eq!(ctx.stats.pass_count("loop-optimizer"), 1);
    assert_eq!(ctx.stats.counter("loop-optimizer", "rounds"), 2);
    assert_eq!(ctx.stats.counter("loop-optimizer", "round0.changed"), 1);
    assert_eq!(ctx.stats.pass_count("polyhedral-interchange"), 2);
    assert_eq!(ctx.stats.pass_count("polyhedral-fusion"), 2);
    assert_eq!(
        ctx.stats
            .counter("loop-optimizer", "child.polyhedral-interchange.changed"),
        0
    );
    let child_names = ctx
        .stats
        .runs()
        .iter()
        .map(|run| run.name.as_str())
        .collect::<Vec<_>>();
    let stencil = child_names
        .iter()
        .position(|name| *name == "loop-stencil-interior-versioning")
        .expect("missing stencil child pass");
    let polyhedral = child_names
        .iter()
        .position(|name| *name == "polyhedral-interchange")
        .expect("missing polyhedral interchange child pass");
    let fusion = child_names
        .iter()
        .position(|name| *name == "polyhedral-fusion")
        .expect("missing polyhedral fusion child pass");
    let branch_jam = child_names
        .iter()
        .position(|name| *name == "loop-branch-reduction-jam")
        .expect("missing branch jam child pass");
    let loop_reduce = child_names
        .iter()
        .position(|name| *name == "loop-reduce")
        .expect("missing address lowering child pass");
    let carried_forwarding = child_names
        .iter()
        .position(|name| *name == "loop-carried-store-forwarding")
        .expect("missing distance-one store forwarding child pass");
    let indvars = child_names
        .iter()
        .position(|name| *name == "indvars")
        .expect("missing induction simplification child pass");
    assert!(stencil < polyhedral);
    assert!(stencil < fusion);
    assert!(fusion < polyhedral);
    assert!(polyhedral < branch_jam);
    assert!(polyhedral < loop_reduce);
    assert!(loop_reduce < carried_forwarding);
    assert!(carried_forwarding < indvars);
    assert!(
        ctx.stats
            .counter("loop-optimizer", "child.loop-simplify.changed")
            >= 1
    );
}

#[test]
fn o1_polyhedral_interchange_rewrites_all_disjoint_scops_in_one_snapshot() {
    let mut program = checked_mir(
        r#"
        int A0[32][32];
        int B0[32][32];
        int A1[32][32];
        int B1[32][32];
        int A2[32][32];
        int B2[32][32];

        int main() {
            int i0 = 0;
            while (i0 < 32) {
                int j0 = 0;
                while (j0 < 32) {
                    B0[j0][i0] = A0[j0][i0] + 1;
                    j0 = j0 + 1;
                }
                i0 = i0 + 1;
            }

            int i1 = 0;
            while (i1 < 32) {
                int j1 = 0;
                while (j1 < 32) {
                    B1[j1][i1] = A1[j1][i1] + 2;
                    j1 = j1 + 1;
                }
                i1 = i1 + 1;
            }

            int i2 = 0;
            while (i2 < 32) {
                int j2 = 0;
                while (j2 < 32) {
                    B2[j2][i2] = A2[j2][i2] + 3;
                    j2 = j2 + 1;
                }
                i2 = i2 + 1;
            }
            return B0[31][31] + B1[31][31] + B2[31][31];
        }
        "#,
    );
    let mut passes = o1_pipeline();
    let mut ctx = MirPassContext::new(MirPassDebugOptions {
        verify_each: true,
        ..MirPassDebugOptions::default()
    });

    if let Err(error) = run_mir_pipeline(&mut program, &mut passes, &mut ctx) {
        panic!("full O1 pipeline rejected multi-SCoP fixture: {error}");
    }

    assert_eq!(ctx.stats.counter("polyhedral-interchange", "rewrites"), 3);
    assert_eq!(ctx.stats.pass_count("polyhedral-interchange"), 2);
    let dump = dump_mir(&program);
    let pointer_steps = dump
        .lines()
        .filter(|line| line.contains("= addr_of *%"))
        .collect::<Vec<_>>();
    assert_eq!(pointer_steps.len(), 6, "unexpected final MIR:\n{dump}");
    assert!(
        pointer_steps
            .iter()
            .all(|line| line.contains("[i32:1 * 1].i32")),
        "a profitable SCoP retained a strided inner recurrence:\n{dump}"
    );
    if let Err(error) = verify_mir_program(&program) {
        panic!("multi-SCoP O1 result failed MIR verification: {error}");
    }
}

#[test]
fn o1_polyhedral_fusion_removes_equal_domain_memory_round_trip() {
    let (program, ctx) = run_o1_fixture(
        r#"
        int A[32][32];

        int main() {
            int seed = getint();
            int i = 0;
            while (i < 32) {
                int j = 0;
                while (j < 32) {
                    A[i][j] = i + j + seed;
                    j = j + 1;
                }
                i = i + 1;
            }

            i = 0;
            while (i < 32) {
                int j = 0;
                while (j < 32) {
                    A[i][j] = A[i][j] * A[i][j] + seed;
                    j = j + 1;
                }
                i = i + 1;
            }
            return A[31][31];
        }
        "#,
    );

    assert_eq!(ctx.stats.counter("polyhedral-fusion", "rewrites"), 1);
    assert!(
        ctx.stats
            .counter("polyhedral-fusion", "forwardable_raw_pairs")
            >= 1
    );
    assert!(
        ctx.stats
            .counter("dead-store-elimination", "stores_removed")
            >= 1
    );
    let dump = dump_mir(&program);
    assert_eq!(
        dump.matches("@A[copy %2 * 32]").count(),
        1,
        "fused kernel retained a producer load/store round trip:\n{dump}"
    );
}

#[test]
fn o1_polyhedral_fusion_rejects_future_iteration_raw() {
    let (_program, ctx) = run_o1_fixture(
        r#"
        int A[32][32];

        int main() {
            int seed = getint();
            int i = 0;
            while (i < 32) {
                int j = 0;
                while (j < 30) {
                    A[i][j] = i + j + seed;
                    j = j + 1;
                }
                i = i + 1;
            }

            i = 0;
            while (i < 32) {
                int j = 0;
                while (j < 30) {
                    A[i][j] = A[i][j] * A[i][j] + A[i][j + 2] + seed;
                    j = j + 1;
                }
                i = i + 1;
            }
            return A[0][0];
        }
        "#,
    );

    assert_eq!(ctx.stats.counter("polyhedral-fusion", "rewrites"), 0);
    assert!(
        ctx.stats
            .counter("polyhedral-fusion", "rejected_illegal_schedule")
            >= 1
    );
}

#[test]
fn o1_polyhedral_fusion_rejects_mismatched_domains() {
    let (_program, ctx) = run_o1_fixture(
        r#"
        int A[32][32];

        int main() {
            int seed = getint();
            int i = 0;
            while (i < 32) {
                int j = 0;
                while (j < 32) {
                    A[i][j] = i + j + seed;
                    j = j + 1;
                }
                i = i + 1;
            }

            i = 1;
            while (i < 32) {
                int j = 0;
                while (j < 32) {
                    A[i][j] = A[i][j] * A[i][j] + seed;
                    j = j + 1;
                }
                i = i + 1;
            }
            return A[31][31];
        }
        "#,
    );

    assert_eq!(ctx.stats.counter("polyhedral-fusion", "rewrites"), 0);
    assert!(
        ctx.stats
            .counter("polyhedral-fusion", "rejected_domain_mismatch")
            >= 1
    );
}

#[test]
fn o1_polyhedral_fusion_versions_dynamic_row_major_extent() {
    let (program, ctx) = run_o1_fixture(
        r#"
        int A[1024][1024];

        int main() {
            int rows = getint();
            int cols = getint();
            int seed = getint();
            int i = 0;
            while (i < rows) {
                int j = 0;
                while (j < cols) {
                    A[i][j] = i + j + seed;
                    j = j + 1;
                }
                i = i + 1;
            }

            i = 0;
            while (i < rows) {
                int j = 0;
                while (j < cols) {
                    A[i][j] = A[i][j] * A[i][j] + seed;
                    j = j + 1;
                }
                i = i + 1;
            }
            return A[0][0];
        }
        "#,
    );

    assert!(ctx.stats.counter("polyhedral-fusion", "versioned_rewrites") >= 1);
    assert!(
        ctx.stats
            .counter("polyhedral-fusion", "guarded_conflicting_pairs")
            >= 1
    );
    let dump = dump_mir(&program);
    assert_eq!(
        dump.matches("temp .polyhedral.fusion.guard").count(),
        1,
        "runtime fusion emitted more than one dispatch local:\n{dump}"
    );
    assert!(
        dump.lines()
            .any(|line| line.contains("le.i32") && line.contains("i32:1024")),
        "runtime fusion did not materialize the proven row radix:\n{dump}"
    );
}

#[test]
fn o1_polyhedral_fusion_rejects_guarded_shifted_access() {
    let (_program, ctx) = run_o1_fixture(
        r#"
        int A[1024][1024];

        int main() {
            int n = getint();
            int seed = getint();
            int i = 0;
            while (i < n) {
                int j = 0;
                while (j < n) {
                    A[i][j] = i + j + seed;
                    j = j + 1;
                }
                i = i + 1;
            }

            i = 0;
            while (i < n) {
                int j = 0;
                while (j < n) {
                    A[i][j] = A[i][j + 1] + seed;
                    j = j + 1;
                }
                i = i + 1;
            }
            return A[0][0];
        }
        "#,
    );

    assert_eq!(ctx.stats.counter("polyhedral-fusion", "rewrites"), 0);
    assert_eq!(
        ctx.stats.counter("polyhedral-fusion", "versioned_rewrites"),
        0
    );
}

#[test]
fn o1_polyhedral_fusion_preserves_effectful_connector() {
    let (_program, ctx) = run_o1_fixture(
        r#"
        int A[32][32];

        int main() {
            int seed = getint();
            int marker = seed;
            int i = 0;
            while (i < 32) {
                int j = 0;
                while (j < 32) {
                    A[i][j] = i + j + seed;
                    j = j + 1;
                }
                i = i + 1;
            }

            marker = marker + seed;
            i = 0;
            while (i < 32) {
                int j = 0;
                while (j < 32) {
                    A[i][j] = A[i][j] * A[i][j] + seed;
                    j = j + 1;
                }
                i = i + 1;
            }
            return A[31][31] + marker;
        }
        "#,
    );

    assert_eq!(ctx.stats.counter("polyhedral-fusion", "rewrites"), 0);
    assert!(
        ctx.stats
            .counter("polyhedral-fusion", "rejected_connector_effects")
            >= 1
    );
}

#[test]
fn loop_group_materializes_invariant_array_load_operands() {
    let mut program = checked_mir(
        r#"
        float A[16][16];
        float B[16][16];

        int main() {
            int n = getint();
            int i = 0;
            while (i < n) {
                int k = 0;
                while (k < n) {
                    B[i][k] = B[i][k] + A[i][i];
                    k = k + 1;
                }
                i = i + 1;
            }
            return 0;
        }
        "#,
    );
    let mut passes: Vec<Box<dyn MirPass>> = vec![Box::new(LoopOptimizerPipeline)];
    let mut ctx = MirPassContext::new(MirPassDebugOptions {
        verify_each: true,
        ..MirPassDebugOptions::default()
    });

    if let Err(err) = run_mir_pipeline(&mut program, &mut passes, &mut ctx) {
        panic!("{err}");
    }

    assert!(
        ctx.stats
            .counter("loop-invariant-load-materialization", "loads_materialized")
            >= 1
    );
    assert!(
        ctx.stats.counter(
            "loop-optimizer",
            "child.loop-invariant-load-materialization.changed"
        ) >= 1
    );
}

#[derive(Clone, Copy)]
enum CounterReject {
    Shape,
    Profitability,
}

impl RejectReason for CounterReject {
    fn class(self) -> RejectClass {
        match self {
            Self::Shape => RejectClass::Capability,
            Self::Profitability => RejectClass::Profitability,
        }
    }

    fn counter_name(self) -> &'static str {
        match self {
            Self::Shape => "rejected_shape",
            Self::Profitability => "rejected_profitability",
        }
    }
}

struct NoopPass;

impl MirPass for NoopPass {
    fn info(&self) -> PassInfo {
        PassInfo::new("noop")
    }

    fn run_with_context(
        &mut self,
        _program: &mut MirProgram,
        _ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        Ok(PreservedAnalyses::All)
    }
}

struct DisabledPass;

impl MirPass for DisabledPass {
    fn info(&self) -> PassInfo {
        PassInfo::disabled_by("disabled", "PATH")
    }

    fn run_with_context(
        &mut self,
        _program: &mut MirProgram,
        _ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        panic!("disabled pass should not run");
    }
}

struct AliasPass;

impl MirPass for AliasPass {
    fn info(&self) -> PassInfo {
        PassInfo::new("canonical")
    }

    fn run_with_context(
        &mut self,
        _program: &mut MirProgram,
        _ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        Ok(PreservedAnalyses::All)
    }
}

struct DriverPass;

impl MirPass for DriverPass {
    fn info(&self) -> PassInfo {
        PassInfo::new("driver")
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        FunctionPassDriver::new(self.info(), AnalysisUsage::none()).run(
            program,
            ctx,
            |_function, _analyses, counters| {
                counters.inc("functions_seen");
                Ok(ChangeSet::none())
            },
        )
    }
}

fn pass_names(passes: Vec<Box<dyn MirPass>>) -> Vec<&'static str> {
    passes.into_iter().map(|pass| pass.info().name).collect()
}

fn run_o1_fixture(source: &str) -> (MirProgram, MirPassContext) {
    let mut program = checked_mir(source);
    let mut passes = o1_pipeline();
    let mut ctx = MirPassContext::new(MirPassDebugOptions {
        verify_each: true,
        ..MirPassDebugOptions::default()
    });
    if let Err(error) = run_mir_pipeline(&mut program, &mut passes, &mut ctx) {
        panic!("full O1 fixture failed: {error}");
    }
    if let Err(error) = verify_mir_program(&program) {
        panic!("full O1 fixture failed final verification: {error}");
    }
    (program, ctx)
}

fn checked_mir(source: &str) -> MirProgram {
    match build_mir(source) {
        Ok(program) => program,
        Err(err) => panic!("{err}"),
    }
}
