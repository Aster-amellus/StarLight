use std::collections::BTreeMap;
use std::time::Duration;

use starlight_compiler::error::CompileError;
use starlight_compiler::mir::pass_manager::{
    MirAnalysisKind, PassOutcome, PassStats, PreservedAnalyses, PreservedAnalysisSet,
};
use starlight_compiler::mir::passes::counters::{PassCounters, RejectClass, RejectReason};
use starlight_compiler::mir::passes::framework::{
    AnalysisUsage, ChangeSet, FunctionPassDriver, PassInfo,
};
use starlight_compiler::mir::passes::loop_group::{
    LoopOptimizerPipeline, MAX_SCALAR_CLEANUP_ROUNDS,
};
use starlight_compiler::mir::passes::pipeline::o1_pipeline;
use starlight_compiler::mir::{
    BasicBlockId, MirPass, MirPassContext, MirPassDebugOptions, MirProgram, Terminator,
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
fn lowers_nonvoid_fallthrough_to_unreachable_and_main_fallthrough_to_zero() {
    let program = checked_mir(
        r#"
        int search(int limit) {
            while (1) {
                if (limit == 0) {
                    return 7;
                }
                limit = limit - 1;
            }
        }

        int main() {}
        "#,
    );
    let search = program
        .functions
        .iter()
        .find(|function| {
            program
                .symbols
                .get(function.symbol)
                .is_some_and(|symbol| symbol.name == "search")
        })
        .unwrap_or_else(|| panic!("missing search function"));
    assert!(
        search
            .blocks
            .iter()
            .any(|(_, block)| matches!(block.terminator, Terminator::Unreachable))
    );
    assert!(
        !search
            .blocks
            .iter()
            .any(|(_, block)| matches!(block.terminator, Terminator::Return(None)))
    );

    let main = program
        .functions
        .iter()
        .find(|function| {
            program
                .symbols
                .get(function.symbol)
                .is_some_and(|symbol| symbol.name == "main")
        })
        .unwrap_or_else(|| panic!("missing main function"));
    assert!(main.blocks.iter().any(|(_, block)| {
        matches!(
            block.terminator,
            Terminator::Return(Some(starlight_compiler::mir::Operand::Const(
                starlight_compiler::hir::ConstValue::I32(0)
            )))
        )
    }));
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
    let outcome = ChangeSet::scalar_values().preserved();
    let preserved = outcome.preserved_analyses();

    let PreservedAnalysisSet::Some(set) = preserved else {
        panic!("expected scalar value changes to preserve structural analyses");
    };
    assert!(set.contains(MirAnalysisKind::Cfg));
    assert!(set.contains(MirAnalysisKind::DominatorTree));
    assert!(set.contains(MirAnalysisKind::LoopInfo));
    assert!(set.contains(MirAnalysisKind::AliasFacts));
    assert!(!set.contains(MirAnalysisKind::RangeFacts));

    let memory_outcome = ChangeSet::scalar_values()
        .union(ChangeSet::memory())
        .preserved();
    let PreservedAnalysisSet::Some(memory_set) = memory_outcome.preserved_analyses() else {
        panic!("expected scalar memory changes to preserve structural analyses");
    };
    assert!(memory_set.contains(MirAnalysisKind::AliasFacts));

    let local_outcome = ChangeSet::memory().union(ChangeSet::locals()).preserved();
    let PreservedAnalysisSet::Some(local_set) = local_outcome.preserved_analyses() else {
        panic!("expected local changes to preserve CFG analyses");
    };
    assert!(!local_set.contains(MirAnalysisKind::AliasFacts));
}

#[test]
fn changeset_address_preserves_structure_but_module_changes_invalidate_all() {
    assert!(matches!(
        ChangeSet::address_values().preserved().preserved_analyses(),
        PreservedAnalysisSet::Some(_)
    ));
    assert_eq!(
        ChangeSet::function_list().preserved().preserved_analyses(),
        PreservedAnalysisSet::None
    );
    assert_eq!(
        ChangeSet::none().preserved().preserved_analyses(),
        PreservedAnalysisSet::All
    );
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
fn scalar_value_change_invalidates_reaching_definition_but_reuses_inputs() {
    let program = checked_mir(
        r#"
        int main() {
            int x = 1;
            int y = x + 1;
            return y;
        }
        "#,
    );
    let function = &program.functions[0];
    let mut ctx = MirPassContext::default();

    ctx.analyses.reaching_definitions(function);
    ctx.analyses.reaching_definitions(function);
    ctx.analyses
        .invalidate(&ChangeSet::scalar_values().preserved());
    ctx.analyses.reaching_definitions(function);

    let stats = ctx.analyses.stats();
    assert_eq!(stats.build_count(MirAnalysisKind::ReachingDefinition), 2);
    assert_eq!(stats.miss_count(MirAnalysisKind::ReachingDefinition), 2);
    assert_eq!(stats.hit_count(MirAnalysisKind::ReachingDefinition), 1);
    assert_eq!(stats.build_count(MirAnalysisKind::Cfg), 1);
    assert_eq!(stats.build_count(MirAnalysisKind::AliasFacts), 1);
}

#[test]
fn function_change_invalidates_only_that_functions_analysis_cache() {
    let program = checked_mir(
        r#"
        int helper(int x) { return x + 1; }
        int main() { return helper(2); }
        "#,
    );
    let first = &program.functions[0];
    let second = &program.functions[1];
    let mut ctx = MirPassContext::default();

    ctx.analyses.range_facts(first);
    ctx.analyses.range_facts(second);
    ctx.analyses
        .invalidate(&PassOutcome::functions(BTreeMap::from([(
            first.symbol,
            ChangeSet::scalar_values(),
        )])));
    ctx.analyses.range_facts(first);
    ctx.analyses.range_facts(second);

    let stats = ctx.analyses.stats();
    assert_eq!(stats.build_count(MirAnalysisKind::RangeFacts), 3);
    assert_eq!(stats.hit_count(MirAnalysisKind::RangeFacts), 1);
    assert_eq!(
        ctx.analyses
            .function_epoch(first.symbol, MirAnalysisKind::RangeFacts),
        1
    );
    assert_eq!(
        ctx.analyses
            .function_epoch(second.symbol, MirAnalysisKind::RangeFacts),
        0
    );
}

#[test]
fn pass_stats_attach_only_counter_deltas_to_each_invocation() {
    let mut stats = PassStats::default();

    stats.inc("pass", "rewrites", 2);
    stats.record_run("pass", Duration::from_micros(3));
    stats.inc("pass", "rewrites", 5);
    stats.record_run("pass", Duration::from_micros(4));

    assert_eq!(stats.counter("pass", "rewrites"), 7);
    assert_eq!(stats.runs()[0].counters.get("rewrites"), Some(&2));
    assert_eq!(stats.runs()[1].counters.get("rewrites"), Some(&5));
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
fn stable_pipeline_has_no_removed_research_passes() {
    let stable = pass_names(o1_pipeline());

    assert!(!stable.contains(&"scalar-eqsat"));
    assert!(!stable.contains(&"kernel-eqsat"));
    assert!(!stable.contains(&"schedule-search"));
    assert!(!stable.contains(&"loop-global-promotion"));
    assert!(!stable.contains(&"loop-modular-recurrence-collapse"));
    assert!(!stable.contains(&"loop-state-recurrence"));
}

#[test]
fn stable_pipeline_uses_loop_group() {
    let stable = pass_names(o1_pipeline());

    assert_eq!(MAX_SCALAR_CLEANUP_ROUNDS, 8);
    assert!(stable.contains(&"loop-optimizer"));
    assert!(stable.contains(&"scalar-cleanup"));
    assert_eq!(
        stable.last(),
        Some(&"loop-simplify"),
        "the final top-level canonicalizer must restore dedicated exits for SSA"
    );
    assert!(!stable.contains(&"global-load-hoisting"));
    assert!(!stable.contains(&"loop-invariant-code-motion"));
    assert!(!stable.contains(&"licm"));
    assert!(!stable.contains(&"loop-reduce"));
    assert!(!stable.contains(&"indvars"));
    assert!(!stable.contains(&"loop-address-strength-reduction"));
    assert!(!stable.contains(&"loop-scalar-strength-reduction"));
}

#[test]
fn o1_pipeline_does_not_repeat_structurally_redundant_cfg_cleanup() {
    let stable = pass_names(o1_pipeline());
    assert_eq!(
        &stable[..3],
        &[
            "simplify-cfg",
            "defer-zero-initialization",
            "large-zero-init-lowering",
        ],
        "moving entry statements cannot expose a CFG simplification: {stable:?}"
    );

    let late_function_dce = stable
        .iter()
        .rposition(|name| *name == "function-dead-code-elimination")
        .expect("missing late function DCE");
    assert_eq!(
        stable.get(late_function_dce + 1),
        Some(&"scalar-cleanup"),
        "scalar cleanup owns the CFG cleanup after late inlining: {stable:?}"
    );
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
    let late_inline_pos = stable
        .iter()
        .rposition(|name| *name == "small-function-inlining")
        .expect("missing late cleanup inlining");

    assert!(dead_store_pos < loop_optimizer_pos);
    assert!(loop_optimizer_pos < late_inline_pos);
}

#[test]
fn o1_pipeline_revisits_load_store_after_late_scalar_cleanup() {
    let stable = pass_names(o1_pipeline());
    let late_load_store = stable
        .iter()
        .rposition(|name| *name == "load-store-forwarding")
        .expect("missing late load/store forwarding");
    let preceding_scalar_cleanup = stable[..late_load_store]
        .iter()
        .rposition(|name| *name == "scalar-cleanup")
        .expect("missing scalar cleanup before late load/store forwarding");
    let dominated_load_cse = stable
        .iter()
        .position(|name| *name == "dominated-load-cse")
        .expect("missing dominated load CSE");

    assert!(preceding_scalar_cleanup < late_load_store);
    assert!(late_load_store < dominated_load_cse);
}

#[test]
fn loop_group_records_phase_and_child_stats() {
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
    assert!(stencil < branch_jam);
    assert!(stencil < loop_reduce);
    assert!(loop_reduce < carried_forwarding);
    assert_eq!(ctx.stats.pass_count("loop-simplify"), 1);
}

#[test]
fn loop_group_reports_aggregate_child_changes() {
    let mut program = checked_mir(
        r#"
        int width;
        int main() {
            width = getint();
            int i = 0;
            while (i < width) {
                i = i + 1;
            }
            return i;
        }
        "#,
    );
    let mut pass = LoopOptimizerPipeline;
    let mut ctx = MirPassContext::default();
    let outcome = pass
        .run_with_context(&mut program, &mut ctx)
        .unwrap_or_else(|err| panic!("{err}"));

    assert!(outcome.changed());
    assert!(outcome.aggregate_change().memory_effects);
}

#[test]
fn loop_group_tail_cleanup_does_not_admit_unproved_runtime_stride() {
    let mut program = checked_mir(
        r#"
        int data[4096];

        int main() {
            int size = getint();
            int width = getint();
            int height = size / width;
            int row = 0;
            while (row < height) {
                int column = 0;
                while (column < width) {
                    if (row < column) {
                        column = column + 1;
                        continue;
                    }
                    data[column * height + row] =
                        data[row * width + column];
                    column = column + 1;
                }
                row = row + 1;
            }
            return data[0];
        }
        "#,
    );
    let mut passes = o1_pipeline();
    let mut ctx = MirPassContext::new(MirPassDebugOptions {
        verify_each: true,
        ..MirPassDebugOptions::default()
    });

    if let Err(err) = run_mir_pipeline(&mut program, &mut passes, &mut ctx) {
        panic!("{err}");
    }

    assert_eq!(ctx.stats.counter("loop-tail-exit", "rewrites"), 1);
    assert_eq!(
        ctx.stats
            .counter("loop-reduce", "runtime_stride_candidates_applied"),
        0,
        "an unbounded i32 stride/index has no no-wrap proof for a 64-bit pointer recurrence"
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

fn checked_mir(source: &str) -> MirProgram {
    match build_mir(source) {
        Ok(program) => program,
        Err(err) => panic!("{err}"),
    }
}
