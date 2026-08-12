#![allow(clippy::panic)]

use starlight_compiler::build_mir;
use starlight_compiler::hir::{ConstValue, ScalarType};
use starlight_compiler::mir::analysis::alias::{AliasFacts, MemoryKey};
use starlight_compiler::mir::analysis::loop_transition::{LoopTransition, StateKey};
use starlight_compiler::mir::analysis::{Cfg, DominatorTree, LoopInfo};
use starlight_compiler::mir::pass_manager::MirPassContext;
use starlight_compiler::mir::passes::cfg::SimplifyCfg;
use starlight_compiler::mir::passes::copy_prop::CopyProp;
use starlight_compiler::mir::passes::dead_temp::DeadTempElim;
use starlight_compiler::mir::passes::loop_group::LoopOptimizerPipeline;
use starlight_compiler::mir::passes::loop_simplify::LoopSimplify;
use starlight_compiler::mir::passes::loop_state_recurrence::LoopStateRecurrence;
use starlight_compiler::mir::passes::scalar_canonicalization::ScalarCanonicalization;
use starlight_compiler::mir::{
    LocalDecl, LocalKind, MirBinaryOp, MirPass, MirProgram, MirType, Operand, Place, Rvalue,
    Statement, dump_mir, verify_mir_program,
};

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

#[test]
fn rejects_memory_summary_with_address_exposed_bound() {
    let mut program = prepared_program(
        r#"
int state;

int advance() {
    int i = 0;
    while (i < 8) {
        state = (state + 17) % 257;
        i = i + 1;
    }
    return state;
}

int main() {
    return advance();
}
"#,
    );
    let function = &mut program.functions[0];
    let bound = function.locals.push(LocalDecl {
        name: Some(".memory.bound".to_string()),
        ty: MirType::I32,
        object: None,
        kind: LocalKind::Source,
    });
    let pointer = function.locals.push(LocalDecl {
        name: Some(".memory.bound.addr".to_string()),
        ty: MirType::Pointer {
            pointee: ScalarType::I32,
        },
        object: None,
        kind: LocalKind::Temp,
    });
    let cfg = Cfg::new(function);
    let dominators = DominatorTree::new(function, &cfg);
    let loops = LoopInfo::new(function, &cfg, &dominators);
    let header = loops.loops[0].header;
    let Some(header_block) = function.blocks.get_mut(header) else {
        panic!("missing memory recurrence header");
    };
    let Some(Statement::Assign {
        rvalue:
            Rvalue::Binary {
                op: MirBinaryOp::Lt,
                rhs,
                ..
            },
        ..
    }) = header_block.statements.first_mut()
    else {
        panic!("missing memory recurrence guard");
    };
    *rhs = Operand::Copy(Box::new(Place::Local(bound)));
    let Some(entry) = function.blocks.get_mut(function.entry) else {
        panic!("missing memory recurrence entry");
    };
    entry.statements.splice(
        0..0,
        [
            Statement::Assign {
                place: Place::Local(bound),
                rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(8))),
            },
            Statement::Assign {
                place: Place::Local(pointer),
                rvalue: Rvalue::AddressOf(Place::Local(bound)),
            },
        ],
    );
    verify(&program, "address-exposed memory bound fixture");
    let before = dump_mir(&program);
    let context = run_state_recurrence(&mut program);

    assert_eq!(context.stats.counter(PASS_NAME, "collapsed_loops"), 0);
    assert!(
        context.stats.counter(PASS_NAME, "rejected_state") >= 1,
        "a copied bound with address exposure cannot be snapshotted:\n{}",
        dump_mir(&program)
    );
    assert_eq!(dump_mir(&program), before);
    verify(&program, "address-exposed memory bound rejection");
}

#[test]
fn summarizes_sequential_and_simultaneous_four_state_loops() {
    let source = r#"
int run(int iterations) {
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

int main() {
    return run(getint());
}
"#;
    let (program, context) = run_pass(source);

    assert_eq!(
        context.stats.counter(PASS_NAME, "linear_summaries"),
        2,
        "{}",
        dump_mir(&program)
    );
    assert_eq!(
        context.stats.counter(PASS_NAME, "linear_candidates_seen"),
        2
    );
    assert_eq!(
        program
            .globals
            .iter()
            .filter(|global| matches!(
                global.init,
                starlight_compiler::hir::GlobalInit::ConstWords(_)
            ))
            .count(),
        2,
        "sequential and simultaneous assignment have different transition matrices"
    );
    verify(&program, "two linear transition summaries");
}

#[test]
fn deduplicates_identical_linear_transition_tables() {
    let source = r#"
int run(int iterations) {
    int a = 1;
    int b = 2;
    int i = 0;
    while (i < iterations) {
        a = a + b;
        b = a + b;
        i = i + 1;
    }
    int first = a + b;

    a = 3;
    b = 4;
    i = 0;
    while (i < iterations) {
        a = a + b;
        b = a + b;
        i = i + 1;
    }
    return first + a + b;
}

int main() {
    return run(getint());
}
"#;
    let (program, context) = run_pass(source);

    assert_eq!(
        context.stats.counter(PASS_NAME, "linear_summaries"),
        2,
        "{}",
        dump_mir(&program)
    );
    assert_eq!(
        program
            .globals
            .iter()
            .filter(|global| matches!(
                global.init,
                starlight_compiler::hir::GlobalInit::ConstWords(_)
            ))
            .count(),
        1,
        "equal matrices must share one hidden power table"
    );
    verify(&program, "deduplicated linear transition table");
}

#[test]
fn rejects_non_linear_local_transition_without_mutation() {
    let source = r#"
int run(int iterations) {
    int a = 2;
    int b = 3;
    int i = 0;
    while (i < iterations) {
        a = a * b;
        b = b + 1;
        i = i + 1;
    }
    return a + b;
}

int main() {
    return run(getint());
}
"#;
    let mut program = prepared_program(source);
    let before = dump_mir(&program);
    let context = run_state_recurrence(&mut program);

    assert_eq!(context.stats.counter(PASS_NAME, "linear_summaries"), 0);
    assert!(context.stats.counter(PASS_NAME, "rejected_linear") >= 1);
    assert_eq!(dump_mir(&program), before);
    verify(&program, "non-linear local transition rejection");
}

#[test]
fn rejects_linear_summary_with_address_exposed_bound() -> Result<(), String> {
    let source = r#"
int run(int iterations) {
    int a = 1;
    int b = 2;
    int i = 0;
    while (i < iterations) {
        a = a + b;
        b = b + a;
        i = i + 1;
    }
    return a + b;
}

int main() {
    return run(getint());
}
"#;
    let mut program = prepared_program(source);
    let function = &mut program.functions[0];
    let bound = function.locals.iter().find_map(|(local, declaration)| {
        (declaration.name.as_deref() == Some("iterations")).then_some(local)
    });
    let Some(bound) = bound else {
        return Err("missing iterations local".to_string());
    };
    let pointer = function.locals.push(LocalDecl {
        name: Some(".linear.bound.addr".to_string()),
        ty: MirType::Pointer {
            pointee: ScalarType::I32,
        },
        object: None,
        kind: LocalKind::Temp,
    });
    let Some(entry) = function.blocks.get_mut(function.entry) else {
        return Err("missing run entry block".to_string());
    };
    entry.statements.insert(
        0,
        Statement::Assign {
            place: Place::Local(pointer),
            rvalue: Rvalue::AddressOf(Place::Local(bound)),
        },
    );
    verify(&program, "address-exposed bound fixture");
    let before = dump_mir(&program);
    let context = run_state_recurrence(&mut program);

    assert_eq!(context.stats.counter(PASS_NAME, "linear_summaries"), 0);
    assert!(
        context
            .stats
            .counter(PASS_NAME, "rejected_changing_linear_bound")
            >= 1,
        "copied-local loop bounds must not be address-exposed: candidates={} linear={} changing_bound={}\n{}",
        context.stats.counter(PASS_NAME, "linear_candidates_seen"),
        context.stats.counter(PASS_NAME, "rejected_linear"),
        context
            .stats
            .counter(PASS_NAME, "rejected_changing_linear_bound"),
        dump_mir(&program)
    );
    assert_eq!(dump_mir(&program), before);
    verify(&program, "address-exposed bound rejection");
    Ok(())
}

#[test]
fn rejects_source_linear_recurrence_with_mutated_trip_bound() {
    let source = r#"
int run(int n) {
    int i = 0;
    int x = 0;
    while (i < n) {
        x = x + 1;
        n = n - x;
        i = i + 1;
    }
    return x * 1000 + n * 10 + i;
}

int main() {
    return run(100);
}
"#;
    let mut program = prepared_program(source);
    let before = dump_mir(&program);
    let context = run_state_recurrence(&mut program);

    assert_eq!(context.stats.counter(PASS_NAME, "linear_summaries"), 0);
    assert!(
        context
            .stats
            .counter(PASS_NAME, "rejected_changing_linear_bound")
            >= 1,
        "the summary must reject a trip bound defined by the loop:\n{}",
        dump_mir(&program)
    );
    assert_eq!(dump_mir(&program), before);
    verify(&program, "source loop-mutated bound rejection");
}

#[test]
fn loop_optimizer_runs_linear_and_memory_transition_strategies() {
    let source = r#"
int state;

int linear(int iterations) {
    int a = 1;
    int b = 2;
    int i = 0;
    while (i < iterations) {
        a = a + b;
        b = b + a;
        i = i + 1;
    }
    return a + b;
}

int modular() {
    int i = 0;
    while (i < 8) {
        state = (state + 17) % 257;
        i = i + 1;
    }
    return state;
}

int main() {
    state = getint();
    return linear(getint()) + modular();
}
"#;
    let mut program = prepared_program(source);
    let mut context = MirPassContext::default();
    LoopOptimizerPipeline
        .run_with_context(&mut program, &mut context)
        .unwrap_or_else(|error| panic!("loop optimizer failed: {error}"));

    assert_eq!(
        context.stats.counter(PASS_NAME, "linear_summaries"),
        1,
        "the production loop pipeline must run the local linear strategy"
    );
    assert_eq!(
        context.stats.counter(PASS_NAME, "collapsed_loops"),
        1,
        "the existing memory strategy must still run after a linear rewrite"
    );
    verify(&program, "combined transition strategies");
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
