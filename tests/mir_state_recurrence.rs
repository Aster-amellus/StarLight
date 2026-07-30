#![allow(clippy::panic)]

use starlight_compiler::build_mir;
use starlight_compiler::mir::analysis::alias::{AliasFacts, MemoryKey};
use starlight_compiler::mir::analysis::loop_transition::{LoopTransition, StateKey};
use starlight_compiler::mir::analysis::{Cfg, DominatorTree, LoopInfo};
use starlight_compiler::mir::pass_manager::MirPassContext;
use starlight_compiler::mir::passes::cfg::SimplifyCfg;
use starlight_compiler::mir::passes::copy_prop::CopyProp;
use starlight_compiler::mir::passes::dead_temp::DeadTempElim;
use starlight_compiler::mir::passes::loop_simplify::LoopSimplify;
use starlight_compiler::mir::passes::loop_state_recurrence::LoopStateRecurrence;
use starlight_compiler::mir::passes::scalar_canonicalization::ScalarCanonicalization;
use starlight_compiler::mir::{MirPass, MirProgram, dump_mir, verify_mir_program};

const PASS_NAME: &str = "loop-state-recurrence";

#[test]
fn loop_transition_models_direct_global_state() {
    let program = prepared_program(
        r#"
int state;
int main() {
    int i = 0;
    while (i < 8) {
        state = (state + 17) % 257;
        i = i + 1;
    }
    return state;
}
"#,
    );
    let function = &program.functions[0];
    let cfg = Cfg::new(function);
    let dominators = DominatorTree::new(function, &cfg);
    let loops = LoopInfo::new(function, &cfg, &dominators);
    let alias = AliasFacts::new(function);
    let transitions = loops
        .loops
        .iter()
        .filter_map(|natural_loop| natural_loop.unique_latch())
        .flat_map(|latch| LoopTransition::analyze_block(function, latch, &alias))
        .collect::<Vec<_>>();

    let Some(transition) = transitions
        .iter()
        .find(|transition| matches!(transition.state(), StateKey::Memory(MemoryKey::Global(_))))
    else {
        panic!("expected one direct-global state transition");
    };
    assert!(function.locals.get(transition.result()).is_some());
}

#[test]
fn collapses_global_modular_recurrence_by_equation() {
    let source = r#"
int state;

int advance() {
    int i = 0;
    while (i < 8) {
        int added = state + 17;
        int reduced = added % 257;
        state = reduced;
        i = i + 1;
    }
    return state;
}

int main() {
    state = getint();
    return advance();
}
"#;
    let (program, context) = run_pass(source);

    assert_eq!(
        context.stats.counter(PASS_NAME, "collapsed_loops"),
        1,
        "control={} state={} memory={} boundary={} domain={} trips={}\n{}",
        context.stats.counter(PASS_NAME, "rejected_control"),
        context.stats.counter(PASS_NAME, "rejected_state"),
        context.stats.counter(PASS_NAME, "rejected_memory"),
        context.stats.counter(PASS_NAME, "rejected_boundary"),
        context.stats.counter(PASS_NAME, "rejected_domain"),
        context.stats.counter(PASS_NAME, "rejected_trips"),
        dump_mir(&program),
    );
    assert_eq!(context.stats.counter(PASS_NAME, "eliminated_backedges"), 1);
    verify(&program, "global modular recurrence");
}

#[test]
fn rejects_second_global_effect_without_mutation() {
    let source = r#"
int state;
int observed;

int advance() {
    int i = 0;
    while (i < 8) {
        state = (state + 17) % 257;
        observed = observed + 1;
        i = i + 1;
    }
    return state + observed;
}

int main() {
    return advance();
}
"#;
    let mut program = prepared_program(source);
    let before = dump_mir(&program);
    let context = run_state_recurrence(&mut program);

    assert_eq!(context.stats.counter(PASS_NAME, "collapsed_loops"), 0);
    assert!(
        context.stats.counter(PASS_NAME, "rejected_state")
            + context.stats.counter(PASS_NAME, "rejected_memory")
            >= 1,
        "the second global effect must reject whole-loop summarization"
    );
    assert_eq!(dump_mir(&program), before);
    verify(&program, "second global rejection");
}

#[test]
fn rejects_unprofitable_short_recurrence() {
    let source = r#"
int state;

int advance() {
    int i = 0;
    while (i < 4) {
        state = (state + 17) % 257;
        i = i + 1;
    }
    return state;
}

int main() {
    return advance();
}
"#;
    let mut program = prepared_program(source);
    let before = dump_mir(&program);
    let context = run_state_recurrence(&mut program);

    assert_eq!(context.stats.counter(PASS_NAME, "collapsed_loops"), 0);
    assert!(
        context.stats.counter(PASS_NAME, "rejected_trips") >= 1,
        "four total iterations leave only three iterations after peeling"
    );
    assert_eq!(dump_mir(&program), before);
    verify(&program, "short recurrence rejection");
}

fn run_pass(source: &str) -> (MirProgram, MirPassContext) {
    let mut program = prepared_program(source);
    let context = run_state_recurrence(&mut program);
    (program, context)
}

fn prepared_program(source: &str) -> MirProgram {
    let mut program = build_mir(source).unwrap_or_else(|error| panic!("{error}"));
    run_cleanup_pass(&mut SimplifyCfg, &mut program);
    run_cleanup_pass(&mut ScalarCanonicalization, &mut program);
    run_cleanup_pass(&mut CopyProp, &mut program);
    run_cleanup_pass(&mut DeadTempElim, &mut program);
    run_cleanup_pass(&mut LoopSimplify, &mut program);
    verify(&program, "prepared loop");
    program
}

fn run_cleanup_pass(pass: &mut dyn MirPass, program: &mut MirProgram) {
    pass.run(program).unwrap_or_else(|error| panic!("{error}"));
}

fn run_state_recurrence(program: &mut MirProgram) -> MirPassContext {
    let mut context = MirPassContext::default();
    LoopStateRecurrence
        .run_with_context(program, &mut context)
        .unwrap_or_else(|error| panic!("{error}"));
    context
}

fn verify(program: &MirProgram, stage: &str) {
    if let Err(error) = verify_mir_program(program) {
        panic!("{stage}: {error}");
    }
}
