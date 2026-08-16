#![allow(clippy::expect_used, clippy::unwrap_used)]

use starlight_compiler::build_mir;
use starlight_compiler::collection::Arena;
use starlight_compiler::hir::{
    ConstValue, FunctionSig, GlobalInit, HirType, ParamSig, ScalarType, Symbol, SymbolId,
    SymbolKind, SymbolTable,
};
use starlight_compiler::mir::analysis::alias::{AliasFacts, MemoryKey};
use starlight_compiler::mir::analysis::memory_ssa::{MemoryAccessKind, MemorySsaLite};
use starlight_compiler::mir::analysis::scev::ScevAnalysis;
use starlight_compiler::mir::analysis::{Cfg, DominatorTree, FunctionEffectAnalysis, LoopInfo};
use starlight_compiler::mir::core::loop_shape::{LoopSimplifyForm, analyze_counted_loop};
use starlight_compiler::mir::pass_manager::{MirPassContext, MirPassDebugOptions, PassOutcome};
use starlight_compiler::mir::passes::call_cse::PureCallCse;
use starlight_compiler::mir::passes::cfg::SimplifyCfg;
use starlight_compiler::mir::passes::const_fold::ConstFold;
use starlight_compiler::mir::passes::copy_prop::CopyProp;
use starlight_compiler::mir::passes::cse_local::CseLocal;
use starlight_compiler::mir::passes::dead_store::DeadStoreElim;
use starlight_compiler::mir::passes::dead_temp::DeadTempElim;
use starlight_compiler::mir::passes::defer_zero_init::DeferZeroInit;
use starlight_compiler::mir::passes::dominated_load_cse::DominatedLoadCse;
use starlight_compiler::mir::passes::function_dce::FunctionDce;
use starlight_compiler::mir::passes::global_initializer_store_elim::GlobalInitializerStoreElim;
use starlight_compiler::mir::passes::inline_small::{
    InlineRecursiveGuards, InlineSelfRecursiveOnce, InlineSmall,
};
use starlight_compiler::mir::passes::licm::LoopInvariantCodeMotion;
use starlight_compiler::mir::passes::load_store::LoadStoreForward;
use starlight_compiler::mir::passes::loop_address::LoopStrengthReduce;
use starlight_compiler::mir::passes::loop_carried_store_forwarding::LoopCarriedStoreForwarding;
use starlight_compiler::mir::passes::loop_global::LoopGlobalValueHoist;
use starlight_compiler::mir::passes::loop_overwrite::LoopOverwriteElim;
use starlight_compiler::mir::passes::loop_pure_call_cse::LoopPureCallCse;
use starlight_compiler::mir::passes::loop_simple_unroll::SimpleLoopUnroll;
use starlight_compiler::mir::passes::loop_simplify::LoopSimplify;
use starlight_compiler::mir::passes::loop_tail_exit::LoopTailExit;
use starlight_compiler::mir::passes::pipeline::o1_pipeline;
use starlight_compiler::mir::passes::region_scalar_promotion::RegionScalarPromotion;
use starlight_compiler::mir::passes::scalar_canonicalization::ScalarCanonicalization;
use starlight_compiler::mir::passes::structural_recursion::StructuralRecursionElim;
use starlight_compiler::mir::passes::tail_recursion::TailRecursionElim;
use starlight_compiler::mir::passes::update_store::ReuseUpdateStoreAddress;
use starlight_compiler::mir::passes::zero_init_loop::LargeZeroInitLoop;
use starlight_compiler::mir::{
    BasicBlock, BasicBlockId, LocalDecl, LocalId, LocalKind, MirBinaryOp, MirFunction, MirGlobal,
    MirObjectType, MirPass, MirProgram, MirType, MirUnaryOp, Operand, Place, Rvalue, Statement,
    Terminator, dump_mir, run_o1_passes, verify_mir_program,
};

#[test]
fn loop_optimizer_uses_llvm_style_pass_names() {
    use starlight_compiler::mir::passes::licm::LoopInvariantCodeMotion;
    use starlight_compiler::mir::passes::loop_address::LoopStrengthReduce;
    use starlight_compiler::mir::passes::loop_group::LoopOptimizerPipeline;
    use starlight_compiler::mir::passes::loop_unroll_and_jam::LoopUnrollAndJam;

    assert_eq!(LoopOptimizerPipeline.info().name, "loop-optimizer");
    assert_eq!(LoopInvariantCodeMotion.info().name, "licm");
    assert!(
        LoopInvariantCodeMotion
            .info()
            .matches("loop-invariant-code-motion")
    );
    assert_eq!(LoopStrengthReduce.info().name, "loop-reduce");
    assert!(
        LoopStrengthReduce
            .info()
            .matches("address-strength-reduction")
    );
    assert_eq!(LoopUnrollAndJam.info().name, "loop-unroll-and-jam");
    assert!(LoopStrengthReduce.info().matches("indvars"));
    assert!(
        LoopStrengthReduce
            .info()
            .matches("scalar-strength-reduction")
    );
}

#[test]
fn o1_runs_pure_call_cse_before_first_small_function_inlining() {
    let pass_names = o1_pipeline()
        .iter()
        .map(|pass| pass.info().name)
        .collect::<Vec<_>>();
    let first_call_cse = pass_names
        .iter()
        .position(|name| *name == "pure-call-cse")
        .expect("O1 pipeline must contain pure-call-cse");
    let first_inlining = pass_names
        .iter()
        .position(|name| *name == "small-function-inlining")
        .expect("O1 pipeline must contain small-function-inlining");
    let last_call_cse = pass_names
        .iter()
        .rposition(|name| *name == "pure-call-cse")
        .expect("O1 pipeline must retain late pure-call-cse");

    assert!(
        first_call_cse < first_inlining,
        "expected early pure-call-cse before inlining, got {pass_names:?}"
    );
    assert!(
        last_call_cse > first_inlining,
        "expected late pure-call-cse after inlining, got {pass_names:?}"
    );
}

#[test]
fn o1_rejects_move_bearing_mir_before_running_passes() {
    let mut locals = Arena::new();
    let source = push_i32_local(&mut locals, "source");
    let moved = push_temp_i32_local(&mut locals, "moved");
    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(moved),
            rvalue: Rvalue::Use(Operand::Move(Box::new(Place::Local(source)))),
        }],
        terminator: Terminator::Return(Some(copy_local(moved))),
    });
    let mut program = program_with_main(locals, blocks);
    let before = dump_mir(&program);

    let error = match run_o1_passes(&mut program) {
        Ok(()) => panic!("O1 accepted MIR with Move consumption"),
        Err(error) => error,
    };

    assert!(
        error.to_string().contains("O1 requires Move-free MIR"),
        "unexpected O1 rejection: {error}"
    );
    assert_eq!(
        dump_mir(&program),
        before,
        "rejection must precede mutation"
    );
}

#[test]
fn o1_rejects_move_nested_in_an_address_expression() {
    let mut locals = Arena::new();
    let array = push_i32_array_local(&mut locals, "array", 4);
    let index = push_i32_local(&mut locals, "index");
    let address = push_temp_pointer_local(&mut locals, "address");
    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(address),
            rvalue: Rvalue::AddressOf(Place::Index {
                base: Box::new(Place::Local(array)),
                index: Operand::Move(Box::new(Place::Local(index))),
                stride: 1,
                element: ScalarType::I32,
            }),
        }],
        terminator: Terminator::Return(Some(const_i32(0))),
    });
    let mut program = program_with_main(locals, blocks);
    let before = dump_mir(&program);

    let error = match run_o1_passes(&mut program) {
        Ok(()) => panic!("O1 accepted a Move nested in an address expression"),
        Err(error) => error,
    };

    assert!(
        error.to_string().contains("O1 requires Move-free MIR"),
        "unexpected O1 rejection: {error}"
    );
    assert_eq!(
        dump_mir(&program),
        before,
        "rejection must precede mutation"
    );
}

#[test]
fn o1_establishes_loop_form_before_early_overwrite_elimination() {
    let pass_names = o1_pipeline()
        .iter()
        .map(|pass| pass.info().name)
        .collect::<Vec<_>>();
    let overwrite = pass_names
        .iter()
        .position(|name| *name == "loop-overwrite-elimination")
        .expect("O1 pipeline must contain loop-overwrite-elimination");

    assert_eq!(
        overwrite
            .checked_sub(1)
            .and_then(|index| pass_names.get(index)),
        Some(&"loop-simplify"),
        "loop-overwrite must consume canonical loop form: {pass_names:?}"
    );
}

#[test]
fn o1_revisits_small_function_inlining_after_loop_simplification() {
    let pass_names = o1_pipeline()
        .iter()
        .map(|pass| pass.info().name)
        .collect::<Vec<_>>();
    let bitwise_reduction = pass_names
        .iter()
        .position(|name| *name == "loop-bitwise-digit-reduction")
        .expect("O1 pipeline must contain loop-bitwise-digit-reduction");
    let loop_simplify = pass_names
        .iter()
        .skip(bitwise_reduction)
        .position(|name| *name == "loop-simplify")
        .map(|offset| bitwise_reduction + offset)
        .expect("O1 pipeline must restore loop form after late inlining");

    assert_eq!(
        &pass_names[bitwise_reduction..=loop_simplify],
        &[
            "loop-bitwise-digit-reduction",
            "simplify-cfg",
            "small-function-inlining",
            "loop-simplify",
        ],
        "closed-form cleanup must expose late inlining before loop consumers: {pass_names:?}"
    );
}

#[test]
fn o1_eliminates_initializer_stores_after_function_dce_and_before_address_lowering() {
    let pass_names = o1_pipeline()
        .iter()
        .map(|pass| pass.info().name)
        .collect::<Vec<_>>();
    let function_dce = pass_names
        .iter()
        .position(|name| *name == "function-dead-code-elimination")
        .expect("O1 pipeline must contain function DCE");
    let initializer_store_elim = pass_names
        .iter()
        .position(|name| *name == "global-initializer-store-elimination")
        .expect("O1 pipeline must contain global initializer-store elimination");
    let loop_optimizer = pass_names
        .iter()
        .position(|name| *name == "loop-optimizer")
        .expect("O1 pipeline must contain loop address lowering");

    assert!(function_dce < initializer_store_elim, "{pass_names:?}");
    assert!(initializer_store_elim < loop_optimizer, "{pass_names:?}");
}

#[test]
fn simplify_cfg_folds_const_branch_and_removes_dead_blocks() {
    let mut program = program_with_const_branch();
    let mut pass = SimplifyCfg;

    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    assert_eq!(function.entry.raw(), 0);
    assert_eq!(function.blocks.len(), 1);

    let block_id = BasicBlockId::from_raw(0);
    let Some(block) = function.blocks.get(block_id) else {
        panic!("missing optimized entry block");
    };
    assert_eq!(
        block.terminator,
        Terminator::Return(Some(Operand::Const(ConstValue::I32(2))))
    );
}

#[test]
fn simplify_cfg_keeps_consuming_discriminant_when_targets_match() {
    let mut locals = Arena::new();
    let flag = push_i32_local(&mut locals, "flag");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::SwitchBool {
            discr: Operand::Move(Box::new(Place::Local(flag))),
            false_target: BasicBlockId::from_raw(1),
            true_target: BasicBlockId::from_raw(1),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(const_i32(0))),
    });

    let mut program = program_with_main(locals, blocks);
    run_simplify_cfg(&mut program);

    assert!(matches!(
        test_block(&program.functions[0], 0).terminator,
        Terminator::SwitchBool {
            discr: Operand::Move(_),
            false_target,
            true_target,
        } if false_target == true_target
    ));
}

#[test]
fn simplify_cfg_threads_empty_goto_chain() {
    let mut locals = Arena::new();
    let x = push_i32_local(&mut locals, "x");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![assign_i32(x, 1)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Goto(BasicBlockId::from_raw(2)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
    });
    blocks.push(BasicBlock {
        statements: vec![assign_i32(x, 2)],
        terminator: Terminator::Return(Some(copy_local(x))),
    });

    let mut program = program_with_main(locals, blocks);
    run_simplify_cfg(&mut program);

    let function = &program.functions[0];
    assert_eq!(function.entry.raw(), 0);
    assert_eq!(function.blocks.len(), 1);
    let block = test_block(function, 0);
    assert_eq!(block.statements.len(), 2);
    assert_eq!(block.terminator, Terminator::Return(Some(copy_local(x))));
}

#[test]
fn simplify_cfg_merges_linear_blocks() {
    let mut locals = Arena::new();
    let x = push_i32_local(&mut locals, "x");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![assign_i32(x, 1)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![assign_i32(x, 2)],
        terminator: Terminator::Return(Some(copy_local(x))),
    });

    let mut program = program_with_main(locals, blocks);
    run_simplify_cfg(&mut program);

    let function = &program.functions[0];
    assert_eq!(function.blocks.len(), 1);
    let block = test_block(function, 0);
    assert_eq!(block.statements.len(), 2);
    assert_eq!(block.terminator, Terminator::Return(Some(copy_local(x))));
}

#[test]
fn simplify_cfg_keeps_multi_predecessor_target_separate() {
    let mut locals = Arena::new();
    let flag = push_i32_local(&mut locals, "flag");
    let x = push_i32_local(&mut locals, "x");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::SwitchBool {
            discr: copy_local(flag),
            false_target: BasicBlockId::from_raw(1),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![assign_i32(x, 1)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
    });
    blocks.push(BasicBlock {
        statements: vec![assign_i32(x, 2)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
    });
    blocks.push(BasicBlock {
        statements: vec![assign_i32(x, 3)],
        terminator: Terminator::Return(Some(copy_local(x))),
    });

    let mut program = program_with_main(locals, blocks);
    run_simplify_cfg(&mut program);

    let function = &program.functions[0];
    assert_eq!(function.blocks.len(), 4);
    assert_eq!(
        test_block(function, 1).terminator,
        Terminator::Goto(BasicBlockId::from_raw(3))
    );
    assert_eq!(
        test_block(function, 2).terminator,
        Terminator::Goto(BasicBlockId::from_raw(3))
    );
}

#[test]
fn simplify_cfg_does_not_merge_entry_target() {
    let mut locals = Arena::new();
    let flag = push_i32_local(&mut locals, "flag");
    let x = push_i32_local(&mut locals, "x");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::SwitchBool {
            discr: copy_local(flag),
            false_target: BasicBlockId::from_raw(1),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![assign_i32(x, 1)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(0)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(x))),
    });

    let mut program = program_with_main(locals, blocks);
    run_simplify_cfg(&mut program);

    let function = &program.functions[0];
    assert_eq!(function.blocks.len(), 3);
    assert_eq!(
        test_block(function, 1).terminator,
        Terminator::Goto(BasicBlockId::from_raw(0))
    );
}

#[test]
fn loop_simplify_inserts_unique_preheader_for_conditional_loop_entry() {
    let mut locals = Arena::new();
    let cond = push_i32_local(&mut locals, "cond");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::SwitchBool {
            discr: copy_local(cond),
            false_target: BasicBlockId::from_raw(3),
            true_target: BasicBlockId::from_raw(1),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Goto(BasicBlockId::from_raw(2)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(const_i32(0))),
    });

    let mut program = program_with_main(locals, blocks);
    let symbol = program.functions[0].symbol;
    let mut pass = LoopSimplify;
    let mut ctx = MirPassContext::default();
    let outcome = pass
        .run_with_context(&mut program, &mut ctx)
        .unwrap_or_else(|err| panic!("{err}"));
    let PassOutcome::Functions(changes) = outcome else {
        panic!("expected function-local loop-simplify outcome");
    };
    assert_eq!(changes.keys().copied().collect::<Vec<_>>(), vec![symbol]);

    let function = &program.functions[0];
    assert_eq!(function.blocks.len(), 5);
    assert_eq!(
        test_block(function, 0).terminator,
        Terminator::SwitchBool {
            discr: copy_local(cond),
            false_target: BasicBlockId::from_raw(3),
            true_target: BasicBlockId::from_raw(4),
        }
    );
    assert_eq!(
        test_block(function, 4).terminator,
        Terminator::Goto(BasicBlockId::from_raw(1))
    );
    assert_eq!(
        test_block(function, 2).terminator,
        Terminator::Goto(BasicBlockId::from_raw(1))
    );
}

#[test]
fn loop_simplify_keeps_unique_conditional_latch() {
    let mut locals = Arena::new();
    let stay_in_loop = push_i32_local(&mut locals, "stay_in_loop");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Goto(BasicBlockId::from_raw(2)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::SwitchBool {
            discr: copy_local(stay_in_loop),
            false_target: BasicBlockId::from_raw(3),
            true_target: BasicBlockId::from_raw(1),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(const_i32(0))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = LoopSimplify;
    let mut ctx = MirPassContext::default();
    let outcome = pass
        .run_with_context(&mut program, &mut ctx)
        .unwrap_or_else(|err| panic!("{err}"));

    assert_eq!(program.functions[0].blocks.len(), 4);
    assert_eq!(outcome, PassOutcome::Functions(Default::default()));
    assert_eq!(ctx.stats.counter("loop-simplify", "latches_inserted"), 0);
    assert_eq!(
        ctx.stats
            .counter("loop-simplify", "single_non_goto_latches"),
        1
    );

    let function = &program.functions[0];
    let cfg = Cfg::new(function);
    let doms = DominatorTree::new(function, &cfg);
    let loops = LoopInfo::new(function, &cfg, &doms);
    let [natural_loop] = loops.loops.as_slice() else {
        panic!("expected one loop, got {:?}", loops.loops);
    };
    let form = LoopSimplifyForm::analyze(function, &cfg, natural_loop)
        .unwrap_or_else(|| panic!("expected loop-simplify form"));
    assert_eq!(form.latch(), BasicBlockId::from_raw(2));
    assert_eq!(form.unique_plain_goto_latch(function), None);
}

#[test]
fn loop_simplify_inserts_preheader_for_entry_header_loop() {
    let mut locals = Arena::new();
    let cond = push_i32_local(&mut locals, "cond");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::SwitchBool {
            discr: copy_local(cond),
            false_target: BasicBlockId::from_raw(1),
            true_target: BasicBlockId::from_raw(0),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(const_i32(0))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = LoopSimplify;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    assert_ne!(function.entry, BasicBlockId::from_raw(0));
    assert_eq!(
        function
            .blocks
            .get(function.entry)
            .map(|block| &block.terminator),
        Some(&Terminator::Goto(BasicBlockId::from_raw(0)))
    );
    if let Err(err) = verify_mir_program(&program) {
        panic!("{err}");
    }
}

#[test]
fn loop_simplify_merges_multiple_backedges_into_one_latch() {
    let mut locals = Arena::new();
    let header_cond = push_i32_local(&mut locals, "header_cond");
    let body_cond = push_i32_local(&mut locals, "body_cond");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::SwitchBool {
            discr: copy_local(header_cond),
            false_target: BasicBlockId::from_raw(4),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::SwitchBool {
            discr: copy_local(body_cond),
            false_target: BasicBlockId::from_raw(3),
            true_target: BasicBlockId::from_raw(1),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(const_i32(0))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = LoopSimplify;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    let cfg = Cfg::new(function);
    let doms = DominatorTree::new(function, &cfg);
    let loops = LoopInfo::new(function, &cfg, &doms);
    let [natural_loop] = loops.loops.as_slice() else {
        panic!("expected one loop, got {:?}", loops.loops);
    };
    let Some(latch) = natural_loop.unique_latch() else {
        panic!("expected one latch, got {:?}", natural_loop.latches);
    };
    assert_eq!(
        function.blocks.get(latch).map(|block| &block.terminator),
        Some(&Terminator::Goto(BasicBlockId::from_raw(1)))
    );
    assert_eq!(
        cfg.predecessors(BasicBlockId::from_raw(1)),
        &[BasicBlockId::from_raw(0), latch]
    );
    if let Err(err) = verify_mir_program(&program) {
        panic!("{err}");
    }
}

#[test]
fn loop_simplify_creates_dedicated_exit_and_is_idempotent() {
    let mut locals = Arena::new();
    let enter_loop = push_i32_local(&mut locals, "enter_loop");
    let stay_in_loop = push_i32_local(&mut locals, "stay_in_loop");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::SwitchBool {
            discr: copy_local(enter_loop),
            false_target: BasicBlockId::from_raw(4),
            true_target: BasicBlockId::from_raw(1),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Goto(BasicBlockId::from_raw(2)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::SwitchBool {
            discr: copy_local(stay_in_loop),
            false_target: BasicBlockId::from_raw(4),
            true_target: BasicBlockId::from_raw(3),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Goto(BasicBlockId::from_raw(2)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(const_i32(0))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = LoopSimplify;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    let cfg = Cfg::new(function);
    let loop_exit = match &test_block(function, 2).terminator {
        Terminator::SwitchBool { false_target, .. } => *false_target,
        other => panic!("expected loop guard, got {other:?}"),
    };
    assert_ne!(loop_exit, BasicBlockId::from_raw(4));
    assert_eq!(
        function
            .blocks
            .get(loop_exit)
            .map(|block| &block.terminator),
        Some(&Terminator::Goto(BasicBlockId::from_raw(4)))
    );
    assert_eq!(cfg.predecessors(loop_exit), &[BasicBlockId::from_raw(2)]);
    assert_eq!(
        cfg.predecessors(BasicBlockId::from_raw(4)),
        &[BasicBlockId::from_raw(0), loop_exit]
    );

    let block_count = function.blocks.len();
    let mut second_pass = LoopSimplify;
    let mut ctx = MirPassContext::default();
    if let Err(err) = second_pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }
    assert_eq!(program.functions[0].blocks.len(), block_count);
    assert_eq!(ctx.stats.counter("loop-simplify", "changed_functions"), 0);
    assert_eq!(
        ctx.stats
            .counter("loop-simplify", "canonical_loops_verified"),
        1
    );
    let function = &program.functions[0];
    let cfg = Cfg::new(function);
    let doms = DominatorTree::new(function, &cfg);
    let loops = LoopInfo::new(function, &cfg, &doms);
    assert!(
        loops
            .loops
            .iter()
            .all(|natural_loop| LoopSimplifyForm::analyze(function, &cfg, natural_loop).is_some())
    );
    if let Err(err) = verify_mir_program(&program) {
        panic!("{err}");
    }
}

#[test]
fn loop_simplify_batches_all_dedicated_exits_for_one_loop() {
    let mut locals = Arena::new();
    let enter_loop = push_i32_local(&mut locals, "enter_loop");
    let outside_choice = push_i32_local(&mut locals, "outside_choice");
    let first_exit = push_i32_local(&mut locals, "first_exit");
    let second_exit = push_i32_local(&mut locals, "second_exit");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::SwitchBool {
            discr: copy_local(enter_loop),
            false_target: BasicBlockId::from_raw(1),
            true_target: BasicBlockId::from_raw(7),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::SwitchBool {
            discr: copy_local(outside_choice),
            false_target: BasicBlockId::from_raw(5),
            true_target: BasicBlockId::from_raw(6),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::SwitchBool {
            discr: copy_local(first_exit),
            false_target: BasicBlockId::from_raw(3),
            true_target: BasicBlockId::from_raw(5),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::SwitchBool {
            discr: copy_local(second_exit),
            false_target: BasicBlockId::from_raw(4),
            true_target: BasicBlockId::from_raw(6),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Goto(BasicBlockId::from_raw(2)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(const_i32(0))),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(const_i32(1))),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Goto(BasicBlockId::from_raw(2)),
    });

    let mut program = program_with_main(locals, blocks);
    let mut ctx = MirPassContext::default();
    LoopSimplify
        .run_with_context(&mut program, &mut ctx)
        .unwrap_or_else(|error| panic!("{error}"));

    assert_eq!(
        ctx.stats
            .counter("loop-simplify", "dedicated_exits_inserted"),
        2
    );
    let function = &program.functions[0];
    let cfg = Cfg::new(function);
    let doms = DominatorTree::new(function, &cfg);
    let loops = LoopInfo::new(function, &cfg, &doms);
    let natural_loop = loops
        .loops
        .iter()
        .find(|natural_loop| natural_loop.header == BasicBlockId::from_raw(2))
        .unwrap_or_else(|| panic!("missing two-exit loop"));
    let form = LoopSimplifyForm::analyze(function, &cfg, natural_loop)
        .unwrap_or_else(|| panic!("two-exit loop is not simplified"));
    assert_eq!(form.dedicated_exits().len(), 2);
    if let Err(error) = verify_mir_program(&program) {
        panic!("{error}");
    }
}

#[test]
fn loop_simplify_merges_only_path_equivalent_induction_updates() {
    let mut locals = Arena::new();
    let induction = push_i32_local(&mut locals, "induction");
    let choose = push_i32_local(&mut locals, "choose");
    let loop_cmp = push_temp_i32_local(&mut locals, "loop_cmp");
    let next_a = push_temp_i32_local(&mut locals, "next_a");
    let next_b = push_temp_i32_local(&mut locals, "next_b");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![assign_i32(induction, 0), assign_i32(choose, 0)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(loop_cmp),
            rvalue: binary_i32(MirBinaryOp::Lt, copy_local(induction), const_i32(10)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(loop_cmp),
            false_target: BasicBlockId::from_raw(5),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::SwitchBool {
            discr: copy_local(choose),
            false_target: BasicBlockId::from_raw(3),
            true_target: BasicBlockId::from_raw(4),
        },
    });
    for (next, target) in [
        (next_a, BasicBlockId::from_raw(6)),
        (next_b, BasicBlockId::from_raw(6)),
    ] {
        blocks.push(BasicBlock {
            statements: vec![
                Statement::Assign {
                    place: Place::Local(next),
                    rvalue: binary_i32(MirBinaryOp::Add, copy_local(induction), const_i32(1)),
                },
                Statement::Assign {
                    place: Place::Local(induction),
                    rvalue: Rvalue::Use(copy_local(next)),
                },
            ],
            terminator: Terminator::Goto(target),
        });
    }
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(induction))),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });

    let mut program = program_with_main(locals, blocks);
    let mut unequal = program.clone();
    test_block_mut(&mut unequal.functions[0], 4).statements[0] = Statement::Assign {
        place: Place::Local(next_b),
        rvalue: binary_i32(MirBinaryOp::Add, copy_local(induction), const_i32(2)),
    };
    let mut unequal_pass = LoopSimplify;
    let mut unequal_ctx = MirPassContext::default();
    unequal_pass
        .run_with_context(&mut unequal, &mut unequal_ctx)
        .unwrap_or_else(|err| panic!("{err}"));
    assert_eq!(
        unequal_ctx
            .stats
            .counter("loop-simplify", "path_inductions_merged"),
        0
    );
    assert!(test_block(&unequal.functions[0], 6).statements.is_empty());

    let mut pass = LoopSimplify;
    let mut ctx = MirPassContext::default();
    pass.run_with_context(&mut program, &mut ctx)
        .unwrap_or_else(|err| panic!("{err}"));
    assert_eq!(
        ctx.stats.counter("loop-simplify", "path_inductions_merged"),
        1
    );
    assert_eq!(test_block(&program.functions[0], 3).statements.len(), 1);
    assert_eq!(test_block(&program.functions[0], 4).statements.len(), 1);
    assert_eq!(
        test_block(&program.functions[0], 6).statements,
        vec![Statement::Assign {
            place: Place::Local(induction),
            rvalue: binary_i32(MirBinaryOp::Add, copy_local(induction), const_i32(1),),
        }]
    );

    let function = &program.functions[0];
    let cfg = Cfg::new(function);
    let doms = DominatorTree::new(function, &cfg);
    let loops = LoopInfo::new(function, &cfg, &doms);
    let natural_loop = loops
        .loops
        .iter()
        .find(|natural_loop| natural_loop.header == BasicBlockId::from_raw(1))
        .unwrap_or_else(|| panic!("expected path-merged loop"));
    let scev = ScevAnalysis::new_with_loop_info(function, &cfg, &loops);
    let counted = analyze_counted_loop(function, &cfg, natural_loop, &scev)
        .unwrap_or_else(|| panic!("path-merged loop must be counted"));
    assert_eq!(counted.induction, induction);
    assert_eq!(counted.step, 1);
}

#[test]
fn loop_tail_exit_ignores_unobservable_scalar_work_around_comparisons() {
    let mut program = tail_exit_candidate_program(false);
    let header_dead = push_temp_i32_local(&mut program.functions[0].locals, "header_dead");
    let guard_dead = push_temp_i32_local(&mut program.functions[0].locals, "guard_dead");
    test_block_mut(&mut program.functions[0], 2)
        .statements
        .insert(0, assign_i32(header_dead, 11));
    test_block_mut(&mut program.functions[0], 3)
        .statements
        .push(assign_i32(guard_dead, 13));

    let mut ctx = MirPassContext::default();
    run_loop_tail_exit(&mut program, &mut ctx);

    assert_eq!(ctx.stats.counter("loop-tail-exit", "rewrites"), 1);
    assert!(matches!(
        test_block(&program.functions[0], 2).statements.first(),
        Some(Statement::Assign {
            place: Place::Local(local),
            rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(11))),
        }) if *local == header_dead
    ));
    let guard_statements = &test_block(&program.functions[0], 3).statements;
    assert_eq!(guard_statements.len(), 2);
    assert_eq!(guard_statements.last(), Some(&assign_i32(guard_dead, 13)));
    assert!(matches!(
        test_block(&program.functions[0], 3).terminator,
        Terminator::SwitchBool { true_target, .. }
            if true_target == BasicBlockId::from_raw(6)
    ));
}

#[test]
fn loop_tail_exit_rejects_unobservable_address_with_memory_input() {
    let mut program = tail_exit_candidate_program(false);
    let base = push_temp_pointer_local(&mut program.functions[0].locals, "base");
    let index_address = push_temp_pointer_local(&mut program.functions[0].locals, "index_address");
    let address = push_temp_pointer_local(&mut program.functions[0].locals, "address");
    test_block_mut(&mut program.functions[0], 3)
        .statements
        .insert(
            0,
            Statement::Assign {
                place: Place::Local(address),
                rvalue: Rvalue::AddressOf(Place::Index {
                    base: Box::new(Place::Deref(base)),
                    index: Operand::Copy(Box::new(Place::Deref(index_address))),
                    stride: 1,
                    element: ScalarType::I32,
                }),
            },
        );

    let mut ctx = MirPassContext::default();
    run_loop_tail_exit(&mut program, &mut ctx);

    assert_eq!(
        ctx.stats.counter("loop-tail-exit", "rewrites"),
        0,
        "tail-exit may not skip address-input memory reads as dead scalar work"
    );
}

#[test]
fn loop_tail_exit_rejects_unobservable_address_with_moved_index() {
    let mut program = tail_exit_candidate_program(false);
    let token = push_temp_i32_local(&mut program.functions[0].locals, "token");
    let array = push_i32_array_local(&mut program.functions[0].locals, "array", 4);
    let address = push_temp_pointer_local(&mut program.functions[0].locals, "address");
    test_block_mut(&mut program.functions[0], 0)
        .statements
        .push(assign_i32(token, 1));
    test_block_mut(&mut program.functions[0], 3)
        .statements
        .insert(
            0,
            Statement::Assign {
                place: Place::Local(address),
                rvalue: Rvalue::AddressOf(Place::Index {
                    base: Box::new(Place::Local(array)),
                    index: Operand::Move(Box::new(Place::Local(token))),
                    stride: 1,
                    element: ScalarType::I32,
                }),
            },
        );

    let mut ctx = MirPassContext::default();
    run_loop_tail_exit(&mut program, &mut ctx);

    assert_eq!(
        ctx.stats.counter("loop-tail-exit", "rewrites"),
        0,
        "tail-exit may not erase a Move nested in an address computation"
    );
}

#[test]
fn loop_tail_exit_keeps_observable_guard_work() {
    let mut program = tail_exit_candidate_program(false);
    let observed = push_temp_i32_local(&mut program.functions[0].locals, "observed");
    test_block_mut(&mut program.functions[0], 3)
        .statements
        .push(assign_i32(observed, 13));
    test_block_mut(&mut program.functions[0], 6).terminator =
        Terminator::Return(Some(copy_local(observed)));

    let mut ctx = MirPassContext::default();
    run_loop_tail_exit(&mut program, &mut ctx);

    assert_eq!(ctx.stats.counter("loop-tail-exit", "rewrites"), 0);
}

#[test]
fn loop_tail_exit_rejects_wrapping_multi_step_tail() {
    let mut program = tail_exit_candidate_program(false);
    let skip = test_block_mut(&mut program.functions[0], 5);
    let Statement::Assign {
        rvalue: Rvalue::Binary { rhs, .. },
        ..
    } = &mut skip.statements[0]
    else {
        panic!("expected the skip-path induction increment");
    };
    *rhs = const_i32(2);

    run_loop_tail_exit(&mut program, &mut MirPassContext::default());

    assert_eq!(program.functions[0].blocks.len(), 8);
    assert!(matches!(
        test_block(&program.functions[0], 3).terminator,
        Terminator::SwitchBool {
            false_target,
            true_target,
            ..
        } if false_target == BasicBlockId::from_raw(4)
            && true_target == BasicBlockId::from_raw(5)
    ));
}

#[test]
fn loop_tail_exit_rejects_comparison_that_overwrites_induction() {
    let mut program = tail_exit_candidate_program(false);
    let induction = LocalId::from_raw(1);
    let guard = test_block_mut(&mut program.functions[0], 3);
    let Statement::Assign { place, .. } = &mut guard.statements[0] else {
        panic!("expected the tail comparison");
    };
    *place = Place::Local(induction);
    let Terminator::SwitchBool { discr, .. } = &mut guard.terminator else {
        panic!("expected the tail guard");
    };
    *discr = copy_local(induction);

    run_loop_tail_exit(&mut program, &mut MirPassContext::default());

    assert_eq!(program.functions[0].blocks.len(), 8);
    assert!(matches!(
        test_block(&program.functions[0], 3).terminator,
        Terminator::SwitchBool {
            false_target,
            true_target,
            ..
        } if false_target == BasicBlockId::from_raw(4)
            && true_target == BasicBlockId::from_raw(5)
    ));
}

#[test]
fn loop_tail_exit_keeps_address_taken_induction_tail() {
    let mut program = tail_exit_candidate_program(false);
    let induction = LocalId::from_raw(1);
    let pointer = push_temp_pointer_local(&mut program.functions[0].locals, "j.addr");
    test_block_mut(&mut program.functions[0], 0)
        .statements
        .push(Statement::Assign {
            place: Place::Local(pointer),
            rvalue: Rvalue::AddressOf(Place::Local(induction)),
        });
    test_block_mut(&mut program.functions[0], 6).terminator =
        Terminator::Return(Some(copy_place(Place::Deref(pointer))));

    run_loop_tail_exit(&mut program, &mut MirPassContext::default());

    assert_eq!(program.functions[0].blocks.len(), 8);
    assert!(matches!(
        test_block(&program.functions[0], 3).terminator,
        Terminator::SwitchBool {
            false_target,
            true_target,
            ..
        } if false_target == BasicBlockId::from_raw(4)
            && true_target == BasicBlockId::from_raw(5)
    ));
}

#[test]
fn loop_tail_exit_does_not_remove_address_taken_guard_value() {
    let mut program = tail_exit_candidate_program(false);
    let guard_value = LocalId::from_raw(5);
    let pointer = push_temp_pointer_local(&mut program.functions[0].locals, "guard.addr");
    test_block_mut(&mut program.functions[0], 0)
        .statements
        .push(Statement::Assign {
            place: Place::Local(pointer),
            rvalue: Rvalue::AddressOf(Place::Local(guard_value)),
        });
    test_block_mut(&mut program.functions[0], 6).terminator =
        Terminator::Return(Some(copy_place(Place::Deref(pointer))));

    let mut ctx = MirPassContext::default();
    run_loop_tail_exit(&mut program, &mut ctx);

    // Redirect keeps the last true guard value and its defining comparison.
    assert_eq!(program.functions[0].blocks.len(), 8);
    assert_eq!(ctx.stats.counter("loop-tail-exit", "rewrites"), 1);
}

#[test]
fn loop_tail_exit_preserves_directly_live_guard_value() {
    let mut program = tail_exit_candidate_program(false);
    let guard_value = LocalId::from_raw(5);
    test_block_mut(&mut program.functions[0], 6).terminator =
        Terminator::Return(Some(copy_local(guard_value)));

    let mut ctx = MirPassContext::default();
    run_loop_tail_exit(&mut program, &mut ctx);

    // Redirect preserves the original tail's final `true` comparison value.
    assert_eq!(program.functions[0].blocks.len(), 8);
    assert_eq!(ctx.stats.counter("loop-tail-exit", "rewrites"), 1);
}

#[test]
fn loop_tail_exit_preserves_observable_final_header_condition() {
    let mut program = tail_exit_candidate_program(false);
    let loop_condition = LocalId::from_raw(4);
    test_block_mut(&mut program.functions[0], 6).terminator =
        Terminator::Return(Some(copy_local(loop_condition)));

    let mut ctx = MirPassContext::default();
    run_loop_tail_exit(&mut program, &mut ctx);

    // The original loop reaches its exit only after the header comparison
    // writes false. Redirecting the empty tail straight to the exit would
    // leave the preceding true value in this observable local.
    assert_eq!(ctx.stats.counter("loop-tail-exit", "rewrites"), 0);
    assert!(matches!(
        test_block(&program.functions[0], 3).terminator,
        Terminator::SwitchBool {
            false_target,
            true_target,
            ..
        } if false_target == BasicBlockId::from_raw(4)
            && true_target == BasicBlockId::from_raw(5)
    ));
}

#[test]
fn loop_tail_exit_rejects_tail_that_changes_loop_bound() {
    let mut program = tail_exit_candidate_program(false);
    let bound = LocalId::from_raw(2);
    test_block_mut(&mut program.functions[0], 5)
        .statements
        .insert(
            0,
            Statement::Assign {
                place: Place::Local(bound),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(bound), const_i32(1)),
            },
        );

    run_loop_tail_exit(&mut program, &mut MirPassContext::default());

    assert_eq!(program.functions[0].blocks.len(), 8);
    assert!(matches!(
        test_block(&program.functions[0], 3).terminator,
        Terminator::SwitchBool {
            false_target,
            true_target,
            ..
        } if false_target == BasicBlockId::from_raw(4)
            && true_target == BasicBlockId::from_raw(5)
    ));
}

#[test]
fn loop_tail_exit_rejects_effectful_bridge_before_guard() {
    let mut program = tail_exit_candidate_program(false);
    let marker = push_temp_i32_local(&mut program.functions[0].locals, "bridge.effect");
    let bridge = program.functions[0].blocks.push(BasicBlock {
        statements: vec![assign_i32(marker, 1)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
    });
    let Terminator::SwitchBool { true_target, .. } =
        &mut test_block_mut(&mut program.functions[0], 2).terminator
    else {
        panic!("expected the inner-loop header");
    };
    *true_target = bridge;

    run_loop_tail_exit(&mut program, &mut MirPassContext::default());

    assert_eq!(program.functions[0].blocks.len(), 9);
    assert!(matches!(
        test_block(&program.functions[0], 3).terminator,
        Terminator::SwitchBool {
            false_target,
            true_target,
            ..
        } if false_target == BasicBlockId::from_raw(4)
            && true_target == BasicBlockId::from_raw(5)
    ));
}

#[test]
fn loop_tail_exit_rejects_guard_reentry_that_bypasses_header() {
    let mut program = tail_exit_candidate_program(false);
    let sum = LocalId::from_raw(3);
    let branch = push_temp_i32_local(&mut program.functions[0].locals, "body.reenter");
    let body = test_block_mut(&mut program.functions[0], 4);
    body.statements.push(Statement::Assign {
        place: Place::Local(branch),
        rvalue: binary_i32(MirBinaryOp::Eq, copy_local(sum), const_i32(0)),
    });
    body.terminator = Terminator::SwitchBool {
        discr: copy_local(branch),
        false_target: BasicBlockId::from_raw(2),
        true_target: BasicBlockId::from_raw(3),
    };

    let mut ctx = MirPassContext::default();
    run_loop_tail_exit(&mut program, &mut ctx);

    // The body-to-guard edge bypasses `j < n`. Neither redirecting the true
    // edge nor deleting the guard is legal because `j + 1` may then wrap and
    // the rewritten body cycle may never re-check the loop bound.
    assert_eq!(ctx.stats.counter("loop-tail-exit", "rewrites"), 0);
    assert!(matches!(
        test_block(&program.functions[0], 3).terminator,
        Terminator::SwitchBool {
            false_target,
            true_target,
            ..
        } if false_target == BasicBlockId::from_raw(4)
            && true_target == BasicBlockId::from_raw(5)
    ));
}

#[test]
fn loop_tail_exit_does_not_cache_bound_across_uncovered_reentry() {
    let mut program = tail_exit_candidate_program(false);
    let invariant = LocalId::from_raw(0);
    let sum = LocalId::from_raw(3);
    let branch = push_temp_i32_local(&mut program.functions[0].locals, "body.branch");
    let body_statements =
        std::mem::take(&mut test_block_mut(&mut program.functions[0], 4).statements);
    let body_latch = program.functions[0].blocks.push(BasicBlock {
        statements: body_statements,
        terminator: Terminator::Goto(BasicBlockId::from_raw(2)),
    });
    let uncovered = program.functions[0].blocks.push(BasicBlock {
        statements: vec![assign_i32(invariant, 100)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(5)),
    });
    let body = test_block_mut(&mut program.functions[0], 4);
    body.statements = vec![Statement::Assign {
        place: Place::Local(branch),
        rvalue: binary_i32(MirBinaryOp::Eq, copy_local(sum), const_i32(0)),
    }];
    body.terminator = Terminator::SwitchBool {
        discr: copy_local(branch),
        false_target: uncovered,
        true_target: body_latch,
    };
    test_block_mut(&mut program.functions[0], 5).terminator =
        Terminator::Goto(BasicBlockId::from_raw(2));

    let mut ctx = MirPassContext::default();
    run_loop_tail_exit(&mut program, &mut ctx);

    // Redirecting the proven-empty tail remains legal across this re-entry.
    assert_eq!(ctx.stats.counter("loop-tail-exit", "rewrites"), 1);
}

#[test]
fn loop_tail_exit_keeps_tail_when_induction_is_live_after_exit() {
    let mut program = tail_exit_candidate_program(true);
    run_loop_tail_exit(&mut program, &mut MirPassContext::default());

    let function = &program.functions[0];
    let guard = test_block(function, 3);
    assert!(matches!(
        guard.terminator,
        Terminator::SwitchBool {
            false_target,
            true_target,
            ..
        } if false_target == BasicBlockId::from_raw(4)
            && true_target == BasicBlockId::from_raw(5)
    ));
}

#[test]
fn loop_global_value_hoist_reuses_readonly_scalar_global_in_loop() {
    let mut locals = Arena::new();
    let i = push_i32_local(&mut locals, "i");
    let cmp = push_temp_i32_local(&mut locals, "cmp");
    let next = push_temp_i32_local(&mut locals, "next");
    let width = SymbolId::from_raw(1);
    let array = SymbolId::from_raw(2);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![assign_i32(i, 0)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(cmp),
            rvalue: binary_i32(MirBinaryOp::Lt, copy_local(i), copy_global(width)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(cmp),
            false_target: BasicBlockId::from_raw(3),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Index {
                    base: Box::new(Place::Global(array)),
                    index: copy_local(i),
                    stride: 1,
                    element: ScalarType::I32,
                },
                rvalue: Rvalue::Use(copy_local(i)),
            },
            Statement::Assign {
                place: Place::Local(next),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(i), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(i),
                rvalue: Rvalue::Use(copy_local(next)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(i))),
    });

    let mut program = program_with_main(locals, blocks);
    program.globals = vec![i32_global(width), i32_array_global(array, 8)];
    let mut pass = LoopGlobalValueHoist;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    let hoisted = local_named(function, ".loop.global.1");
    assert_eq!(
        test_block(function, 0).statements.last(),
        Some(&Statement::Assign {
            place: Place::Local(hoisted),
            rvalue: Rvalue::Use(copy_global(width)),
        })
    );
    assert_eq!(
        test_block(function, 1).statements[0],
        Statement::Assign {
            place: Place::Local(cmp),
            rvalue: binary_i32(MirBinaryOp::Lt, copy_local(i), copy_local(hoisted)),
        }
    );
}

#[derive(Clone, Copy)]
enum LoopBoundSource {
    Constant(i32),
    CopiedConstant(i32),
    Param,
}

fn region_scalar_promotion_loop_program(
    bound_source: LoopBoundSource,
    pressure_local_count: usize,
) -> MirProgram {
    let mut locals = Arena::new();
    let i = push_i32_local(&mut locals, "i");
    let acc = push_i32_local(&mut locals, "acc");
    let bound = match bound_source {
        LoopBoundSource::Constant(_) | LoopBoundSource::CopiedConstant(_) => {
            push_i32_local(&mut locals, "bound")
        }
        LoopBoundSource::Param => push_param_i32_local(&mut locals, "bound"),
    };
    let bound_source_local = matches!(bound_source, LoopBoundSource::CopiedConstant(_))
        .then(|| push_i32_local(&mut locals, "bound.source"));
    let cmp = push_temp_i32_local(&mut locals, "cmp");
    let next = push_temp_i32_local(&mut locals, "next");
    let pressure_locals = (0..pressure_local_count)
        .map(|index| push_temp_i32_local(&mut locals, &format!("pressure{index}")))
        .collect::<Vec<_>>();
    let cell = SymbolId::from_raw(1);
    let mut blocks = Arena::new();

    let mut entry = vec![assign_i32(i, 0), assign_i32(acc, 0)];
    match bound_source {
        LoopBoundSource::Constant(value) => entry.push(assign_i32(bound, value)),
        LoopBoundSource::CopiedConstant(value) => {
            let Some(source) = bound_source_local else {
                panic!("missing copied bound source");
            };
            entry.push(assign_i32(source, value));
            entry.push(Statement::Assign {
                place: Place::Local(bound),
                rvalue: Rvalue::Use(copy_local(source)),
            });
        }
        LoopBoundSource::Param => {}
    }
    entry.extend(
        pressure_locals
            .iter()
            .copied()
            .enumerate()
            .map(|(index, local)| assign_i32(local, index as i32)),
    );
    blocks.push(BasicBlock {
        statements: entry,
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Goto(BasicBlockId::from_raw(2)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(cmp),
            rvalue: binary_i32(MirBinaryOp::Lt, copy_local(i), copy_local(bound)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(cmp),
            false_target: BasicBlockId::from_raw(4),
            true_target: BasicBlockId::from_raw(3),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(acc),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(acc), copy_global(cell)),
            },
            Statement::Assign {
                place: Place::Global(cell),
                rvalue: Rvalue::Use(copy_local(acc)),
            },
            Statement::Assign {
                place: Place::Local(next),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(i), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(i),
                rvalue: Rvalue::Use(copy_local(next)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(2)),
    });
    let exit = pressure_locals
        .iter()
        .copied()
        .map(|local| Statement::Assign {
            place: Place::Local(acc),
            rvalue: binary_i32(MirBinaryOp::Add, copy_local(acc), copy_local(local)),
        })
        .collect::<Vec<_>>();
    blocks.push(BasicBlock {
        statements: exit,
        terminator: Terminator::Return(Some(copy_local(acc))),
    });

    let mut program = program_with_main(locals, blocks);
    program.globals = vec![i32_global(cell)];
    program
}

fn run_region_scalar_promotion(program: &mut MirProgram) -> MirPassContext {
    let mut pass = RegionScalarPromotion;
    let mut ctx = MirPassContext::default();
    if let Err(err) = pass.run_with_context(program, &mut ctx) {
        panic!("{err}");
    }
    ctx
}

#[test]
fn region_scalar_promotion_reaches_entry_defined_loop_bound() {
    let mut program = region_scalar_promotion_loop_program(LoopBoundSource::Constant(4), 0);
    let ctx = run_region_scalar_promotion(&mut program);

    assert_eq!(
        ctx.stats
            .counter("region-scalar-promotion", "loop_promoted_globals"),
        1
    );
    let function = &program.functions[0];
    let cell = SymbolId::from_raw(1);
    let promoted = local_named(function, ".region.loop.global.1");
    let acc = local_named(function, "acc");
    let i = local_named(function, "i");
    let next = local_named(function, "next");
    assert_eq!(
        test_block(function, 1).statements,
        vec![Statement::Assign {
            place: Place::Local(promoted),
            rvalue: Rvalue::Use(copy_global(cell)),
        }]
    );
    assert_eq!(
        test_block(function, 3).statements,
        vec![
            Statement::Assign {
                place: Place::Local(acc),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(acc), copy_local(promoted)),
            },
            Statement::Assign {
                place: Place::Local(promoted),
                rvalue: Rvalue::Use(copy_local(acc)),
            },
            Statement::Assign {
                place: Place::Local(next),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(i), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(i),
                rvalue: Rvalue::Use(copy_local(next)),
            },
        ]
    );
    if let Err(err) = verify_mir_program(&program) {
        panic!("invalid MIR after region scalar promotion: {err}");
    }
}

#[test]
fn region_scalar_promotion_reaches_cross_block_copy_chain_bound() {
    let mut program = region_scalar_promotion_loop_program(LoopBoundSource::CopiedConstant(4), 0);
    let ctx = run_region_scalar_promotion(&mut program);

    assert_eq!(
        ctx.stats
            .counter("region-scalar-promotion", "loop_promoted_globals"),
        1
    );
    if let Err(err) = verify_mir_program(&program) {
        panic!("invalid MIR after cross-block bound proof: {err}");
    }
}

#[test]
fn region_scalar_promotion_rejects_unproven_loop_bound() {
    let mut program = region_scalar_promotion_loop_program(LoopBoundSource::Param, 0);
    let ctx = run_region_scalar_promotion(&mut program);

    assert_eq!(
        ctx.stats
            .counter("region-scalar-promotion", "loop_rejected_bound"),
        1
    );
    assert_eq!(
        ctx.stats
            .counter("region-scalar-promotion", "loop_promoted_globals"),
        0
    );
    let function = &program.functions[0];
    assert!(
        function
            .locals
            .iter()
            .all(|(_, local)| local.name.as_deref() != Some(".region.loop.global.1"))
    );
    if let Err(err) = verify_mir_program(&program) {
        panic!("invalid MIR after rejecting unproven loop bound: {err}");
    }
}

#[test]
fn region_scalar_promotion_rejects_pressure_heavy_loop() {
    let mut program = region_scalar_promotion_loop_program(LoopBoundSource::Constant(4), 24);
    let ctx = run_region_scalar_promotion(&mut program);

    assert_eq!(
        ctx.stats
            .counter("region-scalar-promotion", "loop_rejected_pressure"),
        1
    );
    assert_eq!(
        ctx.stats
            .counter("region-scalar-promotion", "loop_promoted_globals"),
        0
    );
    let function = &program.functions[0];
    assert!(
        function
            .locals
            .iter()
            .all(|(_, local)| local.name.as_deref() != Some(".region.loop.global.1"))
    );
    if let Err(err) = verify_mir_program(&program) {
        panic!("invalid MIR after rejecting pressure-heavy loop: {err}");
    }
}

#[test]
fn loop_info_exposes_readonly_global_hoist_across_multiple_backedges() {
    let mut locals = Arena::new();
    let choose_body = push_i32_local(&mut locals, "choose_body");
    let first_backedge = push_i32_local(&mut locals, "first_backedge");
    let second_backedge = push_i32_local(&mut locals, "second_backedge");
    let snapshot = push_temp_i32_local(&mut locals, "snapshot");
    let width = SymbolId::from_raw(1);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(snapshot),
            rvalue: Rvalue::Use(copy_global(width)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(choose_body),
            false_target: BasicBlockId::from_raw(2),
            true_target: BasicBlockId::from_raw(3),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::SwitchBool {
            discr: copy_local(first_backedge),
            false_target: BasicBlockId::from_raw(4),
            true_target: BasicBlockId::from_raw(1),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::SwitchBool {
            discr: copy_local(second_backedge),
            false_target: BasicBlockId::from_raw(4),
            true_target: BasicBlockId::from_raw(1),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(snapshot))),
    });

    let mut program = program_with_main(locals, blocks);
    program.globals = vec![i32_global(width)];

    let mut ctx = MirPassContext::default();
    let mut simplify = LoopSimplify;
    if let Err(err) = simplify.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }
    let mut hoist = LoopGlobalValueHoist;
    if let Err(err) = hoist.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }
    assert_eq!(
        ctx.stats.counter("global-load-hoisting", "hoisted_globals"),
        1
    );
    let function = &program.functions[0];
    let hoisted = local_named(function, ".loop.global.1");
    assert_eq!(
        test_block(function, 0).statements,
        vec![Statement::Assign {
            place: Place::Local(hoisted),
            rvalue: Rvalue::Use(copy_global(width)),
        }]
    );
    assert_eq!(
        test_block(function, 1).statements,
        vec![Statement::Assign {
            place: Place::Local(snapshot),
            rvalue: Rvalue::Use(copy_local(hoisted)),
        }]
    );
    if let Err(err) = verify_mir_program(&program) {
        panic!("{err}");
    }
}

#[test]
fn loop_global_value_hoist_keeps_global_read_when_loop_writes_same_global() {
    let mut locals = Arena::new();
    let i = push_i32_local(&mut locals, "i");
    let cmp = push_temp_i32_local(&mut locals, "cmp");
    let next = push_temp_i32_local(&mut locals, "next");
    let width = SymbolId::from_raw(1);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![assign_i32(i, 0)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(cmp),
            rvalue: binary_i32(MirBinaryOp::Lt, copy_local(i), copy_global(width)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(cmp),
            false_target: BasicBlockId::from_raw(3),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Global(width),
                rvalue: Rvalue::Use(copy_local(i)),
            },
            Statement::Assign {
                place: Place::Local(next),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(i), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(i),
                rvalue: Rvalue::Use(copy_local(next)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(i))),
    });

    let mut program = program_with_main(locals, blocks);
    program.globals = vec![i32_global(width)];
    let mut pass = LoopGlobalValueHoist;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert_eq!(test_block(&program.functions[0], 0).statements.len(), 1);
    assert_eq!(
        test_block(&program.functions[0], 1).statements[0],
        Statement::Assign {
            place: Place::Local(cmp),
            rvalue: binary_i32(MirBinaryOp::Lt, copy_local(i), copy_global(width)),
        }
    );
}

#[test]
fn loop_global_value_hoist_tracks_known_nonalias_indirect_store_base() {
    let width = SymbolId::from_raw(1);
    let output = SymbolId::from_raw(2);
    let mut program = loop_global_indirect_store_program(output);

    let mut pass = LoopGlobalValueHoist;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    let hoisted = local_named(function, ".loop.global.1");
    assert_eq!(
        test_block(function, 0).statements.last(),
        Some(&Statement::Assign {
            place: Place::Local(hoisted),
            rvalue: Rvalue::Use(copy_global(width)),
        })
    );
    assert!(
        matches!(
            &test_block(function, 1).statements[0],
            Statement::Assign {
                rvalue: Rvalue::Binary { rhs, .. },
                ..
            } if *rhs == copy_local(hoisted)
        ),
        "the loop bound should reuse the preheader value"
    );
}

#[test]
fn loop_global_value_hoist_rejects_known_same_global_indirect_store_base() {
    let width = SymbolId::from_raw(1);
    let mut program = loop_global_indirect_store_program(width);

    let mut pass = LoopGlobalValueHoist;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    assert!(
        function
            .locals
            .iter()
            .all(|(_, local)| local.name.as_deref() != Some(".loop.global.1"))
    );
    assert!(
        matches!(
            &test_block(function, 1).statements[0],
            Statement::Assign {
                rvalue: Rvalue::Binary { rhs, .. },
                ..
            } if *rhs == copy_global(width)
        ),
        "an indirect write to the bound must keep the global load in the loop"
    );
}

#[test]
fn loop_global_value_hoist_tracks_known_local_indirect_store_base() {
    let output = SymbolId::from_raw(2);
    let mut program = loop_global_indirect_store_program(output);
    let function = &mut program.functions[0];
    let local_array = function.locals.push(LocalDecl {
        name: Some("local_array".to_string()),
        ty: MirType::I32,
        object: Some(MirObjectType {
            element: ScalarType::I32,
            dims: vec![8],
            layout: None,
        }),
        kind: LocalKind::Source,
    });
    let Statement::Assign { rvalue, .. } = &mut test_block_mut(function, 0).statements[1] else {
        panic!("expected store-address definition");
    };
    *rvalue = Rvalue::AddressOf(Place::Local(local_array));

    let mut pass = LoopGlobalValueHoist;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert!(
        program.functions[0]
            .locals
            .iter()
            .any(|(_, local)| local.name.as_deref() == Some(".loop.global.1"))
    );
}

#[test]
fn loop_global_value_hoist_rejects_unknown_indirect_store_base() {
    let output = SymbolId::from_raw(2);
    let mut program = loop_global_indirect_store_program(output);
    let store_address = local_named(&program.functions[0], "store_address");
    let function = &mut program.functions[0];
    let Some(address_decl) = function.locals.get_mut(store_address) else {
        panic!("missing store-address local");
    };
    address_decl.kind = LocalKind::Param;
    function.sig.params = vec![ParamSig::array(ScalarType::I32, Vec::new())];
    let preheader = &mut test_block_mut(function, 0).statements;
    preheader.remove(2);
    preheader.remove(1);
    if let Err(err) = verify_mir_program(&program) {
        panic!("invalid pointer-param fixture: {err}");
    }

    let mut pass = LoopGlobalValueHoist;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert!(
        program.functions[0]
            .locals
            .iter()
            .all(|(_, local)| local.name.as_deref() != Some(".loop.global.1"))
    );
}

#[test]
fn loop_global_value_hoist_does_not_backpropagate_pointer_param_reassignment() {
    let output = SymbolId::from_raw(2);
    let mut program = loop_global_indirect_store_program(output);
    let store_address = local_named(&program.functions[0], "store_address");
    let function = &mut program.functions[0];
    let Some(address_decl) = function.locals.get_mut(store_address) else {
        panic!("missing store-address local");
    };
    address_decl.kind = LocalKind::Param;
    function.sig.params = vec![ParamSig::array(ScalarType::I32, Vec::new())];
    let preheader = &mut test_block_mut(function, 0).statements;
    preheader.remove(2);
    preheader.remove(1);
    // This definition executes only after the loop. Flow-insensitive pointer
    // facts must not use it to reinterpret the incoming parameter store.
    test_block_mut(function, 3)
        .statements
        .push(Statement::Assign {
            place: Place::Local(store_address),
            rvalue: Rvalue::AddressOf(Place::Global(output)),
        });
    if let Err(err) = verify_mir_program(&program) {
        panic!("invalid pointer-reassignment fixture: {err}");
    }

    let mut pass = LoopGlobalValueHoist;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert!(
        program.functions[0]
            .locals
            .iter()
            .all(|(_, local)| local.name.as_deref() != Some(".loop.global.1"))
    );
}

#[test]
fn loop_global_value_hoist_rejects_conflicting_pointer_bases() {
    let width = SymbolId::from_raw(1);
    let output = SymbolId::from_raw(2);
    let mut program = loop_global_indirect_store_program(output);
    let store_address = local_named(&program.functions[0], "store_address");
    test_block_mut(&mut program.functions[0], 0)
        .statements
        .push(Statement::Assign {
            place: Place::Local(store_address),
            rvalue: Rvalue::AddressOf(Place::Global(width)),
        });

    let mut pass = LoopGlobalValueHoist;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert!(
        program.functions[0]
            .locals
            .iter()
            .all(|(_, local)| local.name.as_deref() != Some(".loop.global.1"))
    );
}

#[test]
fn loop_global_value_hoist_rejects_pointer_loaded_from_global_memory() {
    let output = SymbolId::from_raw(2);
    let pointer_global = SymbolId::from_raw(3);
    let mut program = loop_global_indirect_store_program(output);
    let Statement::Assign { rvalue, .. } =
        &mut test_block_mut(&mut program.functions[0], 0).statements[1]
    else {
        panic!("expected store-address definition");
    };
    // Loading a pointer value from memory says nothing about the object that
    // the loaded value points to, even when the pointer itself is global.
    *rvalue = Rvalue::Use(copy_global(pointer_global));
    program.globals.push(MirGlobal {
        symbol: pointer_global,
        ty: MirType::Pointer {
            pointee: ScalarType::I32,
        },
        object: None,
        layout: None,
        init: GlobalInit::Zero,
        compiler_internal: false,
    });
    if let Err(err) = verify_mir_program(&program) {
        panic!("invalid pointer-load fixture: {err}");
    }

    let mut pass = LoopGlobalValueHoist;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert!(
        program.functions[0]
            .locals
            .iter()
            .all(|(_, local)| local.name.as_deref() != Some(".loop.global.1"))
    );
}

fn loop_global_indirect_store_program(store_symbol: SymbolId) -> MirProgram {
    let mut locals = Arena::new();
    let store_address = push_temp_pointer_local(&mut locals, "store_address");
    let store_origin = push_temp_pointer_local(&mut locals, "store_origin");
    let i = push_i32_local(&mut locals, "i");
    let cmp = push_temp_i32_local(&mut locals, "cmp");
    let next = push_temp_i32_local(&mut locals, "next");
    let width = SymbolId::from_raw(1);
    let output = SymbolId::from_raw(2);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            assign_i32(i, 0),
            Statement::Assign {
                place: Place::Local(store_origin),
                rvalue: Rvalue::AddressOf(Place::Global(store_symbol)),
            },
            Statement::Assign {
                place: Place::Local(store_address),
                rvalue: Rvalue::Use(copy_local(store_origin)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(cmp),
            rvalue: binary_i32(MirBinaryOp::Lt, copy_local(i), copy_global(width)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(cmp),
            false_target: BasicBlockId::from_raw(3),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Store {
                address: copy_local(store_address),
                value: copy_local(i),
                ty: ScalarType::I32,
            },
            Statement::Assign {
                place: Place::Local(next),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(i), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(i),
                rvalue: Rvalue::Use(copy_local(next)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(i))),
    });

    let mut program = program_with_main(locals, blocks);
    program.globals = vec![i32_global(width), i32_array_global(output, 8)];
    program
}

#[test]
fn const_fold_folds_binary_and_rewrites_later_temp_use() {
    let mut locals = Arena::new();
    let temp = push_temp_i32_local(&mut locals, "tmp");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(temp),
            rvalue: Rvalue::Binary {
                op: MirBinaryOp::Add,
                lhs: Operand::Const(ConstValue::I32(1)),
                rhs: Operand::Const(ConstValue::I32(2)),
                ty: ScalarType::I32,
            },
        }],
        terminator: Terminator::Return(Some(copy_local(temp))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = ConstFold;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    let block = test_block(function, 0);
    assert_eq!(block.statements[0], assign_i32(temp, 3));
    assert_eq!(
        block.terminator,
        Terminator::Return(Some(Operand::Const(ConstValue::I32(3))))
    );
}

#[test]
fn const_fold_keeps_division_by_zero_runtime_behavior() {
    let mut locals = Arena::new();
    let temp = push_temp_i32_local(&mut locals, "tmp");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(temp),
            rvalue: Rvalue::Binary {
                op: MirBinaryOp::Div,
                lhs: Operand::Const(ConstValue::I32(1)),
                rhs: Operand::Const(ConstValue::I32(0)),
                ty: ScalarType::I32,
            },
        }],
        terminator: Terminator::Return(Some(copy_local(temp))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = ConstFold;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    let block = test_block(function, 0);
    assert!(matches!(
        block.statements[0],
        Statement::Assign {
            rvalue: Rvalue::Binary {
                op: MirBinaryOp::Div,
                ..
            },
            ..
        }
    ));
}

#[test]
fn const_fold_preserves_consuming_move_operand() {
    let mut locals = Arena::new();
    let source = push_temp_i32_local(&mut locals, "source");
    let destination = push_temp_i32_local(&mut locals, "destination");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            assign_i32(source, 7),
            Statement::Assign {
                place: Place::Local(destination),
                rvalue: Rvalue::Use(Operand::Move(Box::new(Place::Local(source)))),
            },
        ],
        terminator: Terminator::Return(Some(copy_local(destination))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = ConstFold;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert_eq!(
        test_block(&program.functions[0], 0).statements[1],
        Statement::Assign {
            place: Place::Local(destination),
            rvalue: Rvalue::Use(Operand::Move(Box::new(Place::Local(source)))),
        },
        "constant knowledge must not replace a consuming read"
    );
}

#[test]
fn loop_address_strength_reduces_repeated_zero_offset_index() {
    let mut locals = Arena::new();
    let i = push_i32_local(&mut locals, "i");
    let sum = push_i32_local(&mut locals, "sum");
    let cmp = push_temp_i32_local(&mut locals, "cmp");
    let pair = push_temp_i32_local(&mut locals, "pair");
    let value = push_temp_i32_local(&mut locals, "value");
    let next = push_temp_i32_local(&mut locals, "next");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![assign_i32(i, 0), assign_i32(sum, 0)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(cmp),
            rvalue: binary_i32(MirBinaryOp::Lt, copy_local(i), const_i32(100)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(cmp),
            false_target: BasicBlockId::from_raw(3),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(pair),
                rvalue: binary_i32(
                    MirBinaryOp::Add,
                    copy_place(indexed_global_place(i)),
                    copy_place(indexed_global_place(i)),
                ),
            },
            Statement::Assign {
                place: Place::Local(value),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(sum), copy_local(pair)),
            },
            Statement::Assign {
                place: Place::Local(sum),
                rvalue: Rvalue::Use(copy_local(value)),
            },
            Statement::Assign {
                place: Place::Local(next),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(i), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(i),
                rvalue: Rvalue::Use(copy_local(next)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(sum))),
    });
    let mut program = program_with_main(locals, blocks);

    let mut pass = LoopStrengthReduce;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    let ptr = match function
        .locals
        .iter()
        .find_map(|(id, local)| (local.name.as_deref() == Some("idx.ptr")).then_some(id))
    {
        Some(ptr) => ptr,
        None => panic!("missing idx.ptr local"),
    };
    let body = test_block(function, 2);
    assert!(body.statements.iter().any(|statement| {
        let Statement::Assign {
            rvalue: Rvalue::Binary { lhs, rhs, .. },
            ..
        } = statement
        else {
            return false;
        };
        operand_is_deref(lhs, ptr) || operand_is_deref(rhs, ptr)
    }));
}

#[test]
fn loop_address_strength_rejects_consuming_index_operand() {
    let mut locals = Arena::new();
    let i = push_i32_local(&mut locals, "i");
    let sum = push_i32_local(&mut locals, "sum");
    let cmp = push_temp_i32_local(&mut locals, "cmp");
    let pair = push_temp_i32_local(&mut locals, "pair");
    let value = push_temp_i32_local(&mut locals, "value");
    let next = push_temp_i32_local(&mut locals, "next");
    let consuming_index = Place::Index {
        base: Box::new(Place::Global(SymbolId::from_raw(1))),
        index: Operand::Move(Box::new(Place::Local(i))),
        stride: 1,
        element: ScalarType::I32,
    };
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![assign_i32(i, 0), assign_i32(sum, 0)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(cmp),
            rvalue: binary_i32(MirBinaryOp::Lt, copy_local(i), const_i32(4)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(cmp),
            false_target: BasicBlockId::from_raw(3),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(pair),
                rvalue: binary_i32(
                    MirBinaryOp::Add,
                    copy_place(consuming_index.clone()),
                    copy_place(consuming_index.clone()),
                ),
            },
            Statement::Assign {
                place: Place::Local(value),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(sum), copy_local(pair)),
            },
            Statement::Assign {
                place: Place::Local(sum),
                rvalue: Rvalue::Use(copy_local(value)),
            },
            Statement::Assign {
                place: Place::Local(next),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(i), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(i),
                rvalue: Rvalue::Use(copy_local(next)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(sum))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = LoopStrengthReduce;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert!(
        program.functions[0]
            .locals
            .iter()
            .all(|(_, local)| local.name.as_deref() != Some("idx.ptr")),
        "replacing the address expression would erase per-use Move consumption"
    );
    assert_eq!(
        test_block(&program.functions[0], 2).statements[0],
        Statement::Assign {
            place: Place::Local(pair),
            rvalue: binary_i32(
                MirBinaryOp::Add,
                copy_place(consuming_index.clone()),
                copy_place(consuming_index),
            ),
        }
    );
}

#[test]
fn loop_address_strength_rejects_hidden_address_exposed_affine_prefix() {
    let mut locals = Arena::new();
    let i = push_i32_local(&mut locals, "i");
    let prefix = push_i32_local(&mut locals, "prefix");
    let prefix_address = push_temp_pointer_local(&mut locals, "prefix.address");
    let sum = push_i32_local(&mut locals, "sum");
    let cmp = push_temp_i32_local(&mut locals, "cmp");
    let affine = push_temp_i32_local(&mut locals, "affine");
    let pair = push_temp_i32_local(&mut locals, "pair");
    let value = push_temp_i32_local(&mut locals, "value");
    let next = push_temp_i32_local(&mut locals, "next");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            assign_i32(i, 0),
            assign_i32(prefix, 1),
            Statement::Assign {
                place: Place::Local(prefix_address),
                rvalue: Rvalue::AddressOf(Place::Local(prefix)),
            },
            assign_i32(sum, 0),
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(cmp),
            rvalue: binary_i32(MirBinaryOp::Lt, copy_local(i), const_i32(16)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(cmp),
            false_target: BasicBlockId::from_raw(3),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Store {
                address: copy_local(prefix_address),
                value: const_i32(5),
                ty: ScalarType::I32,
            },
            Statement::Assign {
                place: Place::Local(affine),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(i), copy_local(prefix)),
            },
            Statement::Assign {
                place: Place::Local(pair),
                rvalue: binary_i32(
                    MirBinaryOp::Add,
                    copy_place(indexed_global_place(affine)),
                    copy_place(indexed_global_place(affine)),
                ),
            },
            Statement::Assign {
                place: Place::Local(value),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(sum), copy_local(pair)),
            },
            Statement::Assign {
                place: Place::Local(sum),
                rvalue: Rvalue::Use(copy_local(value)),
            },
            Statement::Assign {
                place: Place::Local(next),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(i), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(i),
                rvalue: Rvalue::Use(copy_local(next)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(sum))),
    });
    let mut program = program_with_main(locals, blocks);
    program.globals = vec![i32_array_global(SymbolId::from_raw(1), 64)];
    if let Err(err) = verify_mir_program(&program) {
        panic!("invalid hidden-prefix fixture: {err}");
    }

    let mut pass = LoopStrengthReduce;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert!(
        program.functions[0]
            .locals
            .iter()
            .all(|(_, local)| local.name.as_deref() != Some("idx.ptr")),
        "a cursor cannot snapshot an address-exposed affine prefix"
    );
    if let Err(err) = verify_mir_program(&program) {
        panic!("invalid MIR after rejecting hidden address-exposed prefix: {err}");
    }
}

#[test]
fn loop_reduce_preserves_existing_counted_index_rewrite() {
    let mut program = match build_mir(
        r#"
        int a[16];

        int main() {
            int i = 0;
            while (i < 16) {
                a[i] = i;
                i = i + 1;
            }
            return a[15];
        }
        "#,
    ) {
        Ok(program) => program,
        Err(err) => panic!("{err}"),
    };

    if let Err(err) = run_o1_passes(&mut program) {
        panic!("{err}");
    }

    let function = function_named(&program, "main");
    let ptr_locals = function
        .locals
        .iter()
        .filter(|(_, local)| {
            local
                .name
                .as_deref()
                .is_some_and(|name| name.contains("idx.ptr"))
        })
        .count();
    assert!(
        ptr_locals >= 1,
        "loop-reduce should still materialize pointer recurrences in the full O1 pipeline"
    );
}

#[test]
fn loop_address_strength_keeps_single_candidate_for_low_pressure_loop() {
    let mut locals = Arena::new();
    let i = push_i32_local(&mut locals, "i");
    let sum = push_i32_local(&mut locals, "sum");
    let cmp = push_temp_i32_local(&mut locals, "cmp");
    let value = push_temp_i32_local(&mut locals, "value");
    let next = push_temp_i32_local(&mut locals, "next");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![assign_i32(i, 0), assign_i32(sum, 0)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(cmp),
            rvalue: binary_i32(MirBinaryOp::Lt, copy_local(i), const_i32(100)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(cmp),
            false_target: BasicBlockId::from_raw(3),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(value),
                rvalue: binary_i32(
                    MirBinaryOp::Add,
                    copy_local(sum),
                    copy_place(indexed_global_place(i)),
                ),
            },
            Statement::Assign {
                place: Place::Local(sum),
                rvalue: Rvalue::Use(copy_local(value)),
            },
            Statement::Assign {
                place: Place::Local(next),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(i), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(i),
                rvalue: Rvalue::Use(copy_local(next)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(sum))),
    });
    let mut program = program_with_main(locals, blocks);

    let mut pass = LoopStrengthReduce;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    let ptr = match function
        .locals
        .iter()
        .find_map(|(id, local)| (local.name.as_deref() == Some("idx.ptr")).then_some(id))
    {
        Some(ptr) => ptr,
        None => panic!("missing idx.ptr local"),
    };
    let body = test_block(function, 2);
    assert!(body.statements.iter().any(|statement| {
        let Statement::Assign {
            rvalue: Rvalue::Binary { lhs, rhs, .. },
            ..
        } = statement
        else {
            return false;
        };
        operand_is_deref(lhs, ptr) || operand_is_deref(rhs, ptr)
    }));
}

#[test]
fn loop_address_strength_rejects_use_after_induction_update() {
    let mut locals = Arena::new();
    let i = push_i32_local(&mut locals, "i");
    let sum = push_i32_local(&mut locals, "sum");
    let cmp = push_temp_i32_local(&mut locals, "cmp");
    let next = push_temp_i32_local(&mut locals, "next");
    let value = push_temp_i32_local(&mut locals, "value");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![assign_i32(i, 100), assign_i32(sum, 0)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(cmp),
            rvalue: binary_i32(MirBinaryOp::Ne, copy_local(i), const_i32(0)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(cmp),
            false_target: BasicBlockId::from_raw(3),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(next),
                rvalue: binary_i32(MirBinaryOp::Sub, copy_local(i), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(i),
                rvalue: Rvalue::Use(copy_local(next)),
            },
            Statement::Assign {
                place: Place::Local(value),
                rvalue: binary_i32(
                    MirBinaryOp::Add,
                    copy_local(sum),
                    copy_place(indexed_global_place(i)),
                ),
            },
            Statement::Assign {
                place: Place::Local(sum),
                rvalue: Rvalue::Use(copy_local(value)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(sum))),
    });
    let mut program = program_with_main(locals, blocks);

    let mut pass = LoopStrengthReduce;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    assert!(
        function
            .locals
            .iter()
            .all(|(_, local)| local.name.as_deref() != Some("idx.ptr"))
    );
}

#[test]
fn loop_address_strength_rejects_wrapping_affine_index() {
    let mut program = mir_from_source(
        r#"
        int data[1];

        int main() {
            int i = 0;
            int sum = 0;
            while (i < 5) {
                if (i % 4 == 0) {
                    sum = sum + data[i * 1073741824];
                }
                i = i + 1;
            }
            return sum;
        }
        "#,
    );
    let mut simplify = LoopSimplify;
    if let Err(err) = simplify.run(&mut program) {
        panic!("{err}");
    }

    let mut pass = LoopStrengthReduce;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert!(
        program.functions[0]
            .locals
            .iter()
            .all(|(_, local)| local.name.as_deref() != Some("idx.ptr")),
        "pointer recurrence is not equivalent when the source i32 index wraps"
    );
}

#[test]
fn loop_address_strength_rejects_runtime_stride_that_wraps_before_first_use() {
    let mut program = mir_from_source(
        r#"
        int data[1];

        int main() {
            int scale = -2147483647 - 1;
            int i = -1;
            int sum = 0;
            while (i < 1) {
                if (i == 0) {
                    sum = sum + data[i * scale];
                }
                i = i + 1;
            }
            return sum;
        }
        "#,
    );
    let mut simplify = LoopSimplify;
    if let Err(err) = simplify.run(&mut program) {
        panic!("{err}");
    }

    let mut pass = LoopStrengthReduce;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert!(
        program.functions[0]
            .locals
            .iter()
            .all(|(_, local)| local.name.as_deref() != Some("idx.runtime.ptr")),
        "a 64-bit cursor cannot carry an i32 recurrence across a wrapping seed"
    );
}

#[test]
fn loop_address_strength_rejects_affine_definition_after_use() {
    let mut locals = Arena::new();
    let i = push_i32_local(&mut locals, "i");
    let scale = push_i32_local(&mut locals, "scale");
    let index = push_temp_i32_local(&mut locals, "index");
    let cmp = push_temp_i32_local(&mut locals, "cmp");
    let first = push_temp_i32_local(&mut locals, "first");
    let second = push_temp_i32_local(&mut locals, "second");
    let next = push_temp_i32_local(&mut locals, "next");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![assign_i32(i, 0), assign_i32(scale, 2), assign_i32(index, 0)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(cmp),
            rvalue: binary_i32(MirBinaryOp::Lt, copy_local(i), const_i32(4)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(cmp),
            false_target: BasicBlockId::from_raw(3),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(first),
                rvalue: Rvalue::Use(copy_place(indexed_global_place(index))),
            },
            Statement::Assign {
                place: Place::Local(second),
                rvalue: Rvalue::Use(copy_place(indexed_global_place(index))),
            },
            Statement::Assign {
                place: Place::Local(index),
                rvalue: binary_i32(MirBinaryOp::Mul, copy_local(i), copy_local(scale)),
            },
            Statement::Assign {
                place: Place::Local(next),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(i), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(i),
                rvalue: Rvalue::Use(copy_local(next)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(second))),
    });
    let mut program = program_with_main(locals, blocks);
    program.globals = vec![i32_array_global(SymbolId::from_raw(1), 32)];

    let mut pass = LoopStrengthReduce;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert!(
        program.functions[0].locals.iter().all(|(_, local)| {
            !matches!(local.name.as_deref(), Some("idx.ptr" | "idx.runtime.ptr"))
        }),
        "a later affine definition is not the value reaching an earlier access"
    );
}

#[test]
fn loop_address_strength_reduces_affine_definition_before_dead_redefinition() {
    let mut locals = Arena::new();
    let i = push_i32_local(&mut locals, "i");
    let index = push_temp_i32_local(&mut locals, "index");
    let cmp = push_temp_i32_local(&mut locals, "cmp");
    let first = push_temp_i32_local(&mut locals, "first");
    let second = push_temp_i32_local(&mut locals, "second");
    let next = push_temp_i32_local(&mut locals, "next");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![assign_i32(i, 0), assign_i32(index, 0)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(cmp),
            rvalue: binary_i32(MirBinaryOp::Lt, copy_local(i), const_i32(4)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(cmp),
            false_target: BasicBlockId::from_raw(3),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(index),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(i), copy_local(i)),
            },
            Statement::Assign {
                place: Place::Local(first),
                rvalue: Rvalue::Use(copy_place(indexed_global_place(index))),
            },
            Statement::Assign {
                place: Place::Local(second),
                rvalue: Rvalue::Use(copy_place(indexed_global_place(index))),
            },
            Statement::Assign {
                place: Place::Local(index),
                rvalue: Rvalue::Use(const_i32(0)),
            },
            Statement::Assign {
                place: Place::Local(next),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(i), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(i),
                rvalue: Rvalue::Use(copy_local(next)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(second))),
    });
    let mut program = program_with_main(locals, blocks);
    program.globals = vec![i32_array_global(SymbolId::from_raw(1), 32)];

    let mut pass = LoopStrengthReduce;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    let ptr = local_named(function, "idx.runtime.ptr");
    let body = test_block(function, 2);
    assert!(body.statements.iter().any(|statement| {
        matches!(
            statement,
            Statement::Assign {
                place: Place::Local(local),
                rvalue: Rvalue::Use(operand),
            } if *local == first && operand_is_deref(operand, ptr)
        )
    }));
    assert!(body.statements.iter().any(|statement| {
        matches!(
            statement,
            Statement::Assign {
                place: Place::Local(local),
                rvalue: Rvalue::Use(operand),
            } if *local == second && operand_is_deref(operand, ptr)
        )
    }));
}

#[test]
fn loop_address_strength_rejects_accesses_reached_by_different_affine_definitions() {
    let mut locals = Arena::new();
    let i = push_i32_local(&mut locals, "i");
    let index = push_temp_i32_local(&mut locals, "index");
    let cmp = push_temp_i32_local(&mut locals, "cmp");
    let branch_cmp = push_temp_i32_local(&mut locals, "branch_cmp");
    let first = push_temp_i32_local(&mut locals, "first");
    let second = push_temp_i32_local(&mut locals, "second");
    let next = push_temp_i32_local(&mut locals, "next");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![assign_i32(i, 0), assign_i32(index, 0)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(cmp),
            rvalue: binary_i32(MirBinaryOp::Lt, copy_local(i), const_i32(4)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(cmp),
            false_target: BasicBlockId::from_raw(6),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(branch_cmp),
            rvalue: binary_i32(MirBinaryOp::Lt, copy_local(i), const_i32(2)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(branch_cmp),
            false_target: BasicBlockId::from_raw(4),
            true_target: BasicBlockId::from_raw(3),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(index),
            rvalue: binary_i32(MirBinaryOp::Mul, copy_local(i), const_i32(2)),
        }],
        terminator: Terminator::Goto(BasicBlockId::from_raw(5)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(index),
            rvalue: binary_i32(MirBinaryOp::Mul, copy_local(i), const_i32(3)),
        }],
        terminator: Terminator::Goto(BasicBlockId::from_raw(5)),
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(first),
                rvalue: Rvalue::Use(copy_place(indexed_global_place(index))),
            },
            Statement::Assign {
                place: Place::Local(second),
                rvalue: Rvalue::Use(copy_place(indexed_global_place(index))),
            },
            Statement::Assign {
                place: Place::Local(next),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(i), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(i),
                rvalue: Rvalue::Use(copy_local(next)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(second))),
    });
    let mut program = program_with_main(locals, blocks);
    program.globals = vec![i32_array_global(SymbolId::from_raw(1), 32)];

    let mut pass = LoopStrengthReduce;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert!(
        program.functions[0].locals.iter().all(|(_, local)| {
            !matches!(local.name.as_deref(), Some("idx.ptr" | "idx.runtime.ptr"))
        }),
        "identical access sites reached by different affine definitions are not one stream"
    );
}

#[test]
fn loop_address_strength_skips_single_use_candidates_under_pressure() {
    let mut locals = Arena::new();
    let i = push_i32_local(&mut locals, "i");
    let sum = push_i32_local(&mut locals, "sum");
    let cmp = push_temp_i32_local(&mut locals, "cmp");
    let v0 = push_temp_i32_local(&mut locals, "v0");
    let v1 = push_temp_i32_local(&mut locals, "v1");
    let v2 = push_temp_i32_local(&mut locals, "v2");
    let v3 = push_temp_i32_local(&mut locals, "v3");
    let v4 = push_temp_i32_local(&mut locals, "v4");
    let acc0 = push_temp_i32_local(&mut locals, "acc0");
    let acc1 = push_temp_i32_local(&mut locals, "acc1");
    let acc2 = push_temp_i32_local(&mut locals, "acc2");
    let acc3 = push_temp_i32_local(&mut locals, "acc3");
    let next = push_temp_i32_local(&mut locals, "next");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![assign_i32(i, 0), assign_i32(sum, 0)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(cmp),
            rvalue: binary_i32(MirBinaryOp::Lt, copy_local(i), const_i32(100)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(cmp),
            false_target: BasicBlockId::from_raw(3),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(v0),
                rvalue: Rvalue::Use(copy_place(indexed_global_stride_place(i, 1))),
            },
            Statement::Assign {
                place: Place::Local(v1),
                rvalue: Rvalue::Use(copy_place(indexed_global_stride_place(i, 2))),
            },
            Statement::Assign {
                place: Place::Local(v2),
                rvalue: Rvalue::Use(copy_place(indexed_global_stride_place(i, 3))),
            },
            Statement::Assign {
                place: Place::Local(v3),
                rvalue: Rvalue::Use(copy_place(indexed_global_stride_place(i, 4))),
            },
            Statement::Assign {
                place: Place::Local(v4),
                rvalue: Rvalue::Use(copy_place(indexed_global_stride_place(i, 5))),
            },
            Statement::Assign {
                place: Place::Local(acc0),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(v0), copy_local(v1)),
            },
            Statement::Assign {
                place: Place::Local(acc1),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(acc0), copy_local(v2)),
            },
            Statement::Assign {
                place: Place::Local(acc2),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(acc1), copy_local(v3)),
            },
            Statement::Assign {
                place: Place::Local(acc3),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(acc2), copy_local(v4)),
            },
            Statement::Assign {
                place: Place::Local(sum),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(sum), copy_local(acc3)),
            },
            Statement::Assign {
                place: Place::Local(next),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(i), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(i),
                rvalue: Rvalue::Use(copy_local(next)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(sum))),
    });
    let mut program = program_with_main(locals, blocks);

    let mut pass = LoopStrengthReduce;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    assert!(
        function
            .locals
            .iter()
            .all(|(_, local)| local.name.as_deref() != Some("idx.ptr"))
    );
}

#[test]
fn loop_address_strength_reduces_conditional_latch_backedge() {
    let mut locals = Arena::new();
    let i = push_i32_local(&mut locals, "i");
    let sum = push_i32_local(&mut locals, "sum");
    let cmp = push_temp_i32_local(&mut locals, "cmp");
    let value = push_temp_i32_local(&mut locals, "value");
    let next = push_temp_i32_local(&mut locals, "next");
    let again = push_temp_i32_local(&mut locals, "again");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![assign_i32(i, 0), assign_i32(sum, 0)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(cmp),
            rvalue: binary_i32(MirBinaryOp::Lt, copy_local(i), const_i32(100)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(cmp),
            false_target: BasicBlockId::from_raw(3),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(value),
                rvalue: binary_i32(
                    MirBinaryOp::Add,
                    copy_place(indexed_global_place(i)),
                    copy_place(indexed_global_place(i)),
                ),
            },
            Statement::Assign {
                place: Place::Local(sum),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(sum), copy_local(value)),
            },
            Statement::Assign {
                place: Place::Local(next),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(i), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(i),
                rvalue: Rvalue::Use(copy_local(next)),
            },
            Statement::Assign {
                place: Place::Local(again),
                rvalue: binary_i32(MirBinaryOp::Lt, copy_local(i), const_i32(100)),
            },
        ],
        terminator: Terminator::SwitchBool {
            discr: copy_local(again),
            false_target: BasicBlockId::from_raw(3),
            true_target: BasicBlockId::from_raw(1),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(sum))),
    });
    let mut program = program_with_main(locals, blocks);

    let mut pass = LoopStrengthReduce;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    let ptr = match function
        .locals
        .iter()
        .find_map(|(id, local)| (local.name.as_deref() == Some("idx.ptr")).then_some(id))
    {
        Some(ptr) => ptr,
        None => panic!("missing idx.ptr local"),
    };
    let body = test_block(function, 2);
    assert!(body.statements.iter().any(|statement| {
        let Statement::Assign {
            rvalue: Rvalue::Binary { lhs, rhs, .. },
            ..
        } = statement
        else {
            return false;
        };
        operand_is_deref(lhs, ptr) || operand_is_deref(rhs, ptr)
    }));
}

#[test]
fn loop_address_strength_reduces_affine_neighbor_indices() {
    let mut locals = Arena::new();
    let i = push_i32_local(&mut locals, "i");
    let sum = push_i32_local(&mut locals, "sum");
    let cmp = push_temp_i32_local(&mut locals, "cmp");
    let prev = push_temp_i32_local(&mut locals, "prev");
    let next_index = push_temp_i32_local(&mut locals, "next_index");
    let pair = push_temp_i32_local(&mut locals, "pair");
    let value = push_temp_i32_local(&mut locals, "value");
    let next = push_temp_i32_local(&mut locals, "next");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![assign_i32(i, 1), assign_i32(sum, 0)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(cmp),
            rvalue: binary_i32(MirBinaryOp::Lt, copy_local(i), const_i32(99)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(cmp),
            false_target: BasicBlockId::from_raw(3),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(prev),
                rvalue: binary_i32(MirBinaryOp::Sub, copy_local(i), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(next_index),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(i), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(pair),
                rvalue: binary_i32(
                    MirBinaryOp::Add,
                    copy_place(indexed_global_place(prev)),
                    copy_place(indexed_global_place(i)),
                ),
            },
            Statement::Assign {
                place: Place::Local(value),
                rvalue: binary_i32(
                    MirBinaryOp::Add,
                    copy_local(pair),
                    copy_place(indexed_global_place(next_index)),
                ),
            },
            Statement::Assign {
                place: Place::Local(sum),
                rvalue: Rvalue::Use(copy_local(value)),
            },
            Statement::Assign {
                place: Place::Local(next),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(i), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(i),
                rvalue: Rvalue::Use(copy_local(next)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(sum))),
    });
    let mut program = program_with_main(locals, blocks);

    let mut pass = LoopStrengthReduce;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    let ptr = match function
        .locals
        .iter()
        .find_map(|(id, local)| (local.name.as_deref() == Some("idx.ptr")).then_some(id))
    {
        Some(ptr) => ptr,
        None => panic!("missing idx.ptr local"),
    };
    let body = test_block(function, 2);
    assert!(body.statements.iter().any(|statement| {
        let Statement::Assign {
            rvalue: Rvalue::Binary { lhs, rhs, .. },
            ..
        } = statement
        else {
            return false;
        };
        operand_is_index_from_deref(lhs, ptr, -1) || operand_is_index_from_deref(rhs, ptr, -1)
    }));
    assert!(body.statements.iter().any(|statement| {
        let Statement::Assign {
            rvalue: Rvalue::Binary { lhs, rhs, .. },
            ..
        } = statement
        else {
            return false;
        };
        operand_is_index_from_deref(lhs, ptr, 1) || operand_is_index_from_deref(rhs, ptr, 1)
    }));
}

#[test]
fn loop_address_strength_keeps_unadmitted_constant_prefix_neighbors_unreduced() {
    let mut locals = Arena::new();
    let k = push_i32_local(&mut locals, "k");
    let row = push_i32_local(&mut locals, "row");
    let sum = push_i32_local(&mut locals, "sum");
    let cmp = push_temp_i32_local(&mut locals, "cmp");
    let prev_row = push_temp_i32_local(&mut locals, "prev_row");
    let next_row = push_temp_i32_local(&mut locals, "next_row");
    let main_pair = push_temp_i32_local(&mut locals, "main_pair");
    let with_prev = push_temp_i32_local(&mut locals, "with_prev");
    let with_next = push_temp_i32_local(&mut locals, "with_next");
    let with_noise_a = push_temp_i32_local(&mut locals, "with_noise_a");
    let value = push_temp_i32_local(&mut locals, "value");
    let next = push_temp_i32_local(&mut locals, "next");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![assign_i32(k, 1), assign_i32(row, 8), assign_i32(sum, 0)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(cmp),
            rvalue: binary_i32(MirBinaryOp::Lt, copy_local(k), const_i32(15)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(cmp),
            false_target: BasicBlockId::from_raw(3),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(prev_row),
                rvalue: binary_i32(MirBinaryOp::Sub, copy_local(row), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(next_row),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(row), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(main_pair),
                rvalue: binary_i32(
                    MirBinaryOp::Add,
                    copy_place(indexed_global_row_stride_place(
                        SymbolId::from_raw(1),
                        row,
                        k,
                        250,
                    )),
                    copy_place(indexed_global_row_stride_place(
                        SymbolId::from_raw(1),
                        row,
                        k,
                        250,
                    )),
                ),
            },
            Statement::Assign {
                place: Place::Local(with_prev),
                rvalue: binary_i32(
                    MirBinaryOp::Add,
                    copy_local(main_pair),
                    copy_place(indexed_global_row_stride_place(
                        SymbolId::from_raw(1),
                        prev_row,
                        k,
                        250,
                    )),
                ),
            },
            Statement::Assign {
                place: Place::Local(with_next),
                rvalue: binary_i32(
                    MirBinaryOp::Add,
                    copy_local(with_prev),
                    copy_place(indexed_global_row_stride_place(
                        SymbolId::from_raw(1),
                        next_row,
                        k,
                        250,
                    )),
                ),
            },
            Statement::Assign {
                place: Place::Local(with_noise_a),
                rvalue: binary_i32(
                    MirBinaryOp::Add,
                    copy_local(with_next),
                    copy_place(indexed_global_row_stride_place(
                        SymbolId::from_raw(2),
                        row,
                        k,
                        250,
                    )),
                ),
            },
            Statement::Assign {
                place: Place::Local(value),
                rvalue: binary_i32(
                    MirBinaryOp::Add,
                    copy_local(with_noise_a),
                    copy_place(indexed_global_row_stride_place(
                        SymbolId::from_raw(3),
                        row,
                        k,
                        250,
                    )),
                ),
            },
            Statement::Assign {
                place: Place::Local(sum),
                rvalue: Rvalue::Use(copy_local(value)),
            },
            Statement::Assign {
                place: Place::Local(next),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(k), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(k),
                rvalue: Rvalue::Use(copy_local(next)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(sum))),
    });
    let mut program = program_with_main(locals, blocks);
    program.globals = vec![
        i32_array_global(SymbolId::from_raw(1), 4096),
        i32_array_global(SymbolId::from_raw(2), 4096),
        i32_array_global(SymbolId::from_raw(3), 4096),
    ];

    let mut pass = LoopStrengthReduce;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    let ptrs = function
        .locals
        .iter()
        .filter_map(|(id, local)| (local.name.as_deref() == Some("idx.ptr")).then_some(id))
        .collect::<Vec<_>>();
    assert!(
        !ptrs.is_empty(),
        "the repeated main stream remains admissible"
    );
    let body = test_block(function, 2);
    let reused_for_both_neighbors = ptrs.iter().any(|ptr| {
        let has_prev = body.statements.iter().any(|statement| {
            matches!(
                statement,
                Statement::Assign {
                    rvalue: Rvalue::Binary { rhs, .. },
                    ..
                } if operand_is_index_from_deref_with_stride(rhs, *ptr, -1, 250)
            )
        });
        let has_next = body.statements.iter().any(|statement| {
            matches!(
                statement,
                Statement::Assign {
                    rvalue: Rvalue::Binary { rhs, .. },
                    ..
                } if operand_is_index_from_deref_with_stride(rhs, *ptr, 1, 250)
            )
        });
        has_prev && has_next
    });
    assert!(
        !reused_for_both_neighbors,
        "a loop-body prefix relation needs its own reaching-definition and no-wrap proof"
    );
}

#[test]
fn loop_address_strength_rejects_wrapping_preheader_prefix_coalescing() {
    let mut locals = Arena::new();
    let k = push_i32_local(&mut locals, "k");
    let row = push_i32_local(&mut locals, "row");
    let next_row = push_temp_i32_local(&mut locals, "next_row");
    let sum = push_i32_local(&mut locals, "sum");
    let cmp = push_temp_i32_local(&mut locals, "cmp");
    let row_pair = push_temp_i32_local(&mut locals, "row_pair");
    let next_pair = push_temp_i32_local(&mut locals, "next_pair");
    let value = push_temp_i32_local(&mut locals, "value");
    let next = push_temp_i32_local(&mut locals, "next");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            assign_i32(k, 0),
            assign_i32(row, i32::MAX),
            Statement::Assign {
                place: Place::Local(next_row),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(row), const_i32(1)),
            },
            assign_i32(sum, 0),
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(cmp),
            rvalue: binary_i32(MirBinaryOp::Lt, copy_local(k), const_i32(4)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(cmp),
            false_target: BasicBlockId::from_raw(3),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(row_pair),
                rvalue: binary_i32(
                    MirBinaryOp::Add,
                    copy_place(indexed_global_row_stride_place(
                        SymbolId::from_raw(1),
                        row,
                        k,
                        8,
                    )),
                    copy_place(indexed_global_row_stride_place(
                        SymbolId::from_raw(1),
                        row,
                        k,
                        8,
                    )),
                ),
            },
            Statement::Assign {
                place: Place::Local(next_pair),
                rvalue: binary_i32(
                    MirBinaryOp::Add,
                    copy_place(indexed_global_row_stride_place(
                        SymbolId::from_raw(1),
                        next_row,
                        k,
                        8,
                    )),
                    copy_place(indexed_global_row_stride_place(
                        SymbolId::from_raw(1),
                        next_row,
                        k,
                        8,
                    )),
                ),
            },
            Statement::Assign {
                place: Place::Local(value),
                rvalue: binary_i32(
                    MirBinaryOp::Add,
                    copy_local(row_pair),
                    copy_local(next_pair),
                ),
            },
            Statement::Assign {
                place: Place::Local(sum),
                rvalue: Rvalue::Use(copy_local(value)),
            },
            Statement::Assign {
                place: Place::Local(next),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(k), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(k),
                rvalue: Rvalue::Use(copy_local(next)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(sum))),
    });
    let mut program = program_with_main(locals, blocks);
    program.globals = vec![i32_array_global(SymbolId::from_raw(1), 4096)];

    let mut pass = LoopStrengthReduce;
    let mut ctx = MirPassContext::new(MirPassDebugOptions::default());
    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    assert_eq!(
        ctx.stats
            .counter("loop-reduce", "constant_prefix_cursors_coalesced"),
        0,
        "row + 1 wraps and therefore is not a mathematical pointer offset"
    );
    assert_eq!(
        program.functions[0]
            .locals
            .iter()
            .filter(|(_, local)| local.name.as_deref() == Some("idx.ptr"))
            .count(),
        2,
        "both individually legal streams need separate cursors"
    );
}

#[test]
fn loop_address_strength_does_not_rewrite_address_exposed_prefix_neighbor() {
    let mut locals = Arena::new();
    let k = push_i32_local(&mut locals, "k");
    let row = push_param_i32_local(&mut locals, "row");
    let next_row = push_temp_i32_local(&mut locals, "next_row");
    let next_row_address = push_temp_pointer_local(&mut locals, "next_row.address");
    let sum = push_i32_local(&mut locals, "sum");
    let cmp = push_temp_i32_local(&mut locals, "cmp");
    let main_pair = push_temp_i32_local(&mut locals, "main_pair");
    let with_next = push_temp_i32_local(&mut locals, "with_next");
    let next = push_temp_i32_local(&mut locals, "next");
    let neighbor = indexed_global_row_stride_place(SymbolId::from_raw(1), k, next_row, 250);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            assign_i32(k, 1),
            Statement::Assign {
                place: Place::Local(next_row),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(row), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(next_row_address),
                rvalue: Rvalue::AddressOf(Place::Local(next_row)),
            },
            assign_i32(sum, 0),
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(cmp),
            rvalue: binary_i32(MirBinaryOp::Lt, copy_local(k), const_i32(15)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(cmp),
            false_target: BasicBlockId::from_raw(3),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(main_pair),
                rvalue: binary_i32(
                    MirBinaryOp::Add,
                    copy_place(indexed_global_row_stride_place(
                        SymbolId::from_raw(1),
                        k,
                        row,
                        250,
                    )),
                    copy_place(indexed_global_row_stride_place(
                        SymbolId::from_raw(1),
                        k,
                        row,
                        250,
                    )),
                ),
            },
            Statement::Store {
                address: copy_local(next_row_address),
                value: const_i32(5),
                ty: ScalarType::I32,
            },
            Statement::Assign {
                place: Place::Local(with_next),
                rvalue: binary_i32(
                    MirBinaryOp::Add,
                    copy_local(main_pair),
                    copy_place(neighbor.clone()),
                ),
            },
            Statement::Assign {
                place: Place::Local(sum),
                rvalue: Rvalue::Use(copy_local(with_next)),
            },
            Statement::Assign {
                place: Place::Local(next),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(k), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(k),
                rvalue: Rvalue::Use(copy_local(next)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(sum))),
    });
    let signature = FunctionSig {
        ret: HirType::I32,
        params: vec![ParamSig::scalar(HirType::I32)],
    };
    let mut symbols = SymbolTable::new();
    let main = symbols.alloc(function_symbol("main", signature.clone()));
    let global = symbols.alloc(Symbol {
        id: SymbolId::from_raw(0),
        name: "address_exposed_prefix_data".to_string(),
        kind: SymbolKind::GlobalObject,
        ty: HirType::I32,
        array: None,
        is_const: false,
        const_value: None,
        signature: None,
        common_c_signature: None,
    });
    assert_eq!(global, SymbolId::from_raw(1));
    let mut program = MirProgram {
        symbols,
        globals: vec![i32_array_global(global, 4096)],
        functions: vec![MirFunction {
            symbol: main,
            sig: signature,
            locals,
            blocks,
            entry: BasicBlockId::from_raw(0),
        }],
    };
    if let Err(err) = verify_mir_program(&program) {
        panic!("invalid address-exposed prefix fixture: {err}");
    }

    let mut pass = LoopStrengthReduce;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    assert!(
        function
            .locals
            .iter()
            .any(|(_, local)| local.name.as_deref() == Some("idx.ptr")),
        "the independent repeated row stream should still be reduced"
    );
    let rhs = test_block(function, 2)
        .statements
        .iter()
        .find_map(|statement| match statement {
            Statement::Assign {
                place: Place::Local(local),
                rvalue: Rvalue::Binary { rhs, .. },
            } if *local == with_next => Some(rhs),
            _ => None,
        })
        .unwrap_or_else(|| panic!("missing address-exposed neighbor read"));
    let mut reads_next_row = false;
    starlight_compiler::mir::core::visit::visit_operand_locals(rhs, &mut |local| {
        reads_next_row |= local == next_row;
    });
    assert!(
        reads_next_row,
        "the rewritten access must still evaluate next_row after the indirect store"
    );
    if let Err(err) = verify_mir_program(&program) {
        panic!("invalid MIR after rejecting address-exposed prefix rewrite: {err}");
    }
}

#[test]
fn loop_address_strength_reduces_branchy_inner_loop() {
    let mut locals = Arena::new();
    let i = push_i32_local(&mut locals, "i");
    let sum = push_i32_local(&mut locals, "sum");
    let cmp = push_temp_i32_local(&mut locals, "cmp");
    let branch_cmp = push_temp_i32_local(&mut locals, "branch_cmp");
    let left = push_temp_i32_local(&mut locals, "left");
    let right = push_temp_i32_local(&mut locals, "right");
    let next_sum = push_temp_i32_local(&mut locals, "next_sum");
    let next = push_temp_i32_local(&mut locals, "next");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![assign_i32(i, 0), assign_i32(sum, 0)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(cmp),
            rvalue: binary_i32(MirBinaryOp::Lt, copy_local(i), const_i32(100)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(cmp),
            false_target: BasicBlockId::from_raw(6),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(branch_cmp),
            rvalue: binary_i32(MirBinaryOp::Lt, copy_local(i), const_i32(50)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(branch_cmp),
            false_target: BasicBlockId::from_raw(4),
            true_target: BasicBlockId::from_raw(3),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(left),
                rvalue: Rvalue::Use(copy_place(indexed_global_place(i))),
            },
            Statement::Assign {
                place: Place::Local(next_sum),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(sum), copy_local(left)),
            },
            Statement::Assign {
                place: Place::Local(sum),
                rvalue: Rvalue::Use(copy_local(next_sum)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(5)),
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(right),
                rvalue: Rvalue::Use(copy_place(indexed_global_place(i))),
            },
            Statement::Assign {
                place: Place::Local(next_sum),
                rvalue: binary_i32(MirBinaryOp::Sub, copy_local(sum), copy_local(right)),
            },
            Statement::Assign {
                place: Place::Local(sum),
                rvalue: Rvalue::Use(copy_local(next_sum)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(5)),
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(next),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(i), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(i),
                rvalue: Rvalue::Use(copy_local(next)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(sum))),
    });
    let mut program = program_with_main(locals, blocks);

    let mut pass = LoopStrengthReduce;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    let ptr = match function
        .locals
        .iter()
        .find_map(|(id, local)| (local.name.as_deref() == Some("idx.ptr")).then_some(id))
    {
        Some(ptr) => ptr,
        None => panic!("missing idx.ptr local"),
    };
    let true_arm = test_block(function, 3);
    let false_arm = test_block(function, 4);
    assert!(matches!(
        true_arm.statements[0],
        Statement::Assign {
            rvalue: Rvalue::Use(ref value),
            ..
        } if operand_is_deref(value, ptr)
    ));
    assert!(matches!(
        false_arm.statements[0],
        Statement::Assign {
            rvalue: Rvalue::Use(ref value),
            ..
        } if operand_is_deref(value, ptr)
    ));
    assert!(test_block(function, 5).statements.iter().any(|statement| {
        matches!(
            statement,
            Statement::Assign {
                place: Place::Local(local),
                rvalue: Rvalue::AddressOf(Place::Index {
                    base,
                    index: Operand::Const(ConstValue::I32(1)),
                    ..
                }),
            } if *local == ptr && base.as_ref() == &Place::Deref(ptr)
        )
    }));
}

#[test]
fn loop_address_strength_reduces_triangular_runtime_stride_store() {
    let mut locals = Arena::new();
    let i = push_i32_local(&mut locals, "i");
    let j = push_i32_local(&mut locals, "j");
    let colsize = push_i32_local(&mut locals, "colsize");
    let cmp = push_temp_i32_local(&mut locals, "cmp");
    let skip_cmp = push_temp_i32_local(&mut locals, "skip_cmp");
    let product = push_temp_i32_local(&mut locals, "product");
    let target = push_temp_i32_local(&mut locals, "target");
    let target_copies = (0..6)
        .map(|index| push_temp_i32_local(&mut locals, &format!("target_copy{index}")))
        .collect::<Vec<_>>();
    let next_store = push_temp_i32_local(&mut locals, "next_store");
    let next_skip = push_temp_i32_local(&mut locals, "next_skip");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![assign_i32(i, 3), assign_i32(j, 0), assign_i32(colsize, 16)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Goto(BasicBlockId::from_raw(2)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(cmp),
            rvalue: binary_i32(MirBinaryOp::Lt, copy_local(j), const_i32(8)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(cmp),
            false_target: BasicBlockId::from_raw(6),
            true_target: BasicBlockId::from_raw(3),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(skip_cmp),
            rvalue: binary_i32(MirBinaryOp::Lt, copy_local(i), copy_local(j)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(skip_cmp),
            false_target: BasicBlockId::from_raw(4),
            true_target: BasicBlockId::from_raw(5),
        },
    });
    let mut store_statements = vec![
        Statement::Assign {
            place: Place::Local(product),
            rvalue: binary_i32(MirBinaryOp::Mul, copy_local(j), copy_local(colsize)),
        },
        Statement::Assign {
            place: Place::Local(target),
            rvalue: binary_i32(MirBinaryOp::Add, copy_local(product), copy_local(i)),
        },
    ];
    let mut copied_target = target;
    for target_copy in target_copies {
        store_statements.push(Statement::Assign {
            place: Place::Local(target_copy),
            rvalue: Rvalue::Use(copy_local(copied_target)),
        });
        copied_target = target_copy;
    }
    store_statements.extend([
        Statement::Assign {
            place: indexed_global_place(copied_target),
            rvalue: Rvalue::Use(copy_local(j)),
        },
        Statement::Assign {
            place: Place::Local(next_store),
            rvalue: binary_i32(MirBinaryOp::Add, copy_local(j), const_i32(1)),
        },
        Statement::Assign {
            place: Place::Local(j),
            rvalue: Rvalue::Use(copy_local(next_store)),
        },
    ]);
    blocks.push(BasicBlock {
        statements: store_statements,
        terminator: Terminator::Goto(BasicBlockId::from_raw(2)),
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(next_skip),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(j), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(j),
                rvalue: Rvalue::Use(copy_local(next_skip)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(j))),
    });
    let mut program = program_with_main(locals, blocks);

    let mut pass = LoopStrengthReduce;
    let mut ctx = MirPassContext::new(MirPassDebugOptions::default());
    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    assert_eq!(
        ctx.stats
            .counter("loop-reduce", "runtime_stride_candidates_applied"),
        1
    );
    let function = &program.functions[0];
    let ptr =
        match function.locals.iter().find_map(|(id, local)| {
            (local.name.as_deref() == Some("idx.runtime.ptr")).then_some(id)
        }) {
            Some(ptr) => ptr,
            None => panic!("missing idx.runtime.ptr local"),
        };
    let store = test_block(function, 4);
    assert!(store.statements.iter().any(|statement| {
        matches!(
            statement,
            Statement::Assign {
                place: Place::Deref(local),
                ..
            } if *local == ptr
        )
    }));
    assert!(store.statements.iter().any(|statement| {
        matches!(
            statement,
            Statement::Assign {
                place: Place::Local(local),
                rvalue: Rvalue::AddressOf(Place::Index {
                    base,
                    index,
                    stride: 1,
                    ..
                }),
            } if *local == ptr && base.as_ref() == &Place::Deref(ptr) && index == &copy_local(colsize)
        )
    }));
}

#[test]
fn loop_address_strength_rejects_address_taken_runtime_stride_scale() {
    let mut locals = Arena::new();
    let i = push_i32_local(&mut locals, "i");
    let j = push_i32_local(&mut locals, "j");
    let colsize = push_i32_local(&mut locals, "colsize");
    let colsize_addr = push_temp_pointer_local(&mut locals, "colsize.addr");
    let cmp = push_temp_i32_local(&mut locals, "cmp");
    let skip_cmp = push_temp_i32_local(&mut locals, "skip_cmp");
    let product = push_temp_i32_local(&mut locals, "product");
    let target = push_temp_i32_local(&mut locals, "target");
    let next_store = push_temp_i32_local(&mut locals, "next_store");
    let next_skip = push_temp_i32_local(&mut locals, "next_skip");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            assign_i32(i, 3),
            assign_i32(j, 0),
            assign_i32(colsize, 16),
            Statement::Assign {
                place: Place::Local(colsize_addr),
                rvalue: Rvalue::AddressOf(Place::Local(colsize)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Goto(BasicBlockId::from_raw(2)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(cmp),
            rvalue: binary_i32(MirBinaryOp::Lt, copy_local(j), const_i32(8)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(cmp),
            false_target: BasicBlockId::from_raw(6),
            true_target: BasicBlockId::from_raw(3),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(skip_cmp),
            rvalue: binary_i32(MirBinaryOp::Lt, copy_local(i), copy_local(j)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(skip_cmp),
            false_target: BasicBlockId::from_raw(4),
            true_target: BasicBlockId::from_raw(5),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Store {
                address: copy_local(colsize_addr),
                value: const_i32(32),
                ty: ScalarType::I32,
            },
            Statement::Assign {
                place: Place::Local(product),
                rvalue: binary_i32(MirBinaryOp::Mul, copy_local(j), copy_local(colsize)),
            },
            Statement::Assign {
                place: Place::Local(target),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(product), copy_local(i)),
            },
            Statement::Assign {
                place: indexed_global_place(target),
                rvalue: Rvalue::Use(copy_local(j)),
            },
            Statement::Assign {
                place: Place::Local(next_store),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(j), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(j),
                rvalue: Rvalue::Use(copy_local(next_store)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(2)),
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(next_skip),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(j), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(j),
                rvalue: Rvalue::Use(copy_local(next_skip)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(j))),
    });
    let mut program = program_with_main(locals, blocks);
    program.symbols.alloc(Symbol {
        id: SymbolId::from_raw(0),
        name: "runtime_scale_data".to_string(),
        kind: SymbolKind::GlobalObject,
        ty: HirType::I32,
        array: None,
        is_const: false,
        const_value: None,
        signature: None,
        common_c_signature: None,
    });
    program.globals = vec![i32_array_global(SymbolId::from_raw(1), 128)];

    let mut pass = LoopStrengthReduce;
    let mut ctx = MirPassContext::new(MirPassDebugOptions::default());
    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    assert_eq!(
        ctx.stats
            .counter("loop-reduce", "runtime_stride_candidates_applied"),
        0
    );
    assert!(
        program.functions[0]
            .locals
            .iter()
            .all(|(_, local)| { local.name.as_deref() != Some("idx.runtime.ptr") })
    );
    if let Err(err) = verify_mir_program(&program) {
        panic!("invalid MIR after rejecting address-taken runtime scale: {err}");
    }
}

#[test]
fn loop_address_strength_rejects_memory_valued_runtime_stride_scale() {
    let mut program = mir_from_source(
        r#"
        int data[512];
        int stride;

        int main() {
            int j = 0;
            while (j < 8) {
                data[j * stride + 3] = j;
                stride = stride + 1;
                j = j + 1;
            }
            return data[3];
        }
        "#,
    );
    let mut simplify = LoopSimplify;
    if let Err(err) = simplify.run(&mut program) {
        panic!("{err}");
    }
    let mut pass = LoopStrengthReduce;
    let mut ctx = MirPassContext::new(MirPassDebugOptions::default());
    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    assert_eq!(
        ctx.stats
            .counter("loop-reduce", "runtime_stride_candidates_applied"),
        0,
        "a memory-valued stride is not stable merely because its Place is structural"
    );
    assert!(
        program.functions[0]
            .locals
            .iter()
            .all(|(_, local)| local.name.as_deref() != Some("idx.runtime.ptr"))
    );
    if let Err(err) = verify_mir_program(&program) {
        panic!("invalid MIR after rejecting memory-valued runtime scale: {err}");
    }
}

#[test]
fn loop_address_strength_reduces_delayed_induction_copy_chain() {
    let mut locals = Arena::new();
    let i = push_i32_local(&mut locals, "i");
    let sum = push_i32_local(&mut locals, "sum");
    let cmp = push_temp_i32_local(&mut locals, "cmp");
    let next = push_temp_i32_local(&mut locals, "next");
    let next_copy = push_temp_i32_local(&mut locals, "next_copy");
    let pair = push_temp_i32_local(&mut locals, "pair");
    let value = push_temp_i32_local(&mut locals, "value");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![assign_i32(i, 0), assign_i32(sum, 0)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(cmp),
            rvalue: binary_i32(MirBinaryOp::Lt, copy_local(i), const_i32(100)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(cmp),
            false_target: BasicBlockId::from_raw(3),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(next),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(i), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(next_copy),
                rvalue: Rvalue::Use(copy_local(next)),
            },
            Statement::Assign {
                place: Place::Local(pair),
                rvalue: binary_i32(
                    MirBinaryOp::Add,
                    copy_place(indexed_global_place(i)),
                    copy_place(indexed_global_place(next_copy)),
                ),
            },
            Statement::Assign {
                place: Place::Local(value),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(sum), copy_local(pair)),
            },
            Statement::Assign {
                place: Place::Local(sum),
                rvalue: Rvalue::Use(copy_local(value)),
            },
            Statement::Assign {
                place: Place::Local(i),
                rvalue: Rvalue::Use(copy_local(next_copy)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(sum))),
    });
    let mut program = program_with_main(locals, blocks);

    let mut pass = LoopStrengthReduce;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    let ptr = match function
        .locals
        .iter()
        .find_map(|(id, local)| (local.name.as_deref() == Some("idx.ptr")).then_some(id))
    {
        Some(ptr) => ptr,
        None => panic!("missing idx.ptr local"),
    };
    let body = test_block(function, 2);
    assert!(body.statements.iter().any(|statement| {
        let Statement::Assign {
            rvalue: Rvalue::Binary { lhs, rhs, .. },
            ..
        } = statement
        else {
            return false;
        };
        (operand_is_deref(lhs, ptr) && operand_is_index_from_deref(rhs, ptr, 1))
            || (operand_is_deref(rhs, ptr) && operand_is_index_from_deref(lhs, ptr, 1))
    }));
}

#[test]
fn loop_address_strength_reduces_scaled_induction_indices() {
    let mut locals = Arena::new();
    let i = push_i32_local(&mut locals, "i");
    let sum = push_i32_local(&mut locals, "sum");
    let cmp = push_temp_i32_local(&mut locals, "cmp");
    let scaled = push_temp_i32_local(&mut locals, "scaled");
    let next_scaled = push_temp_i32_local(&mut locals, "next_scaled");
    let pair = push_temp_i32_local(&mut locals, "pair");
    let value = push_temp_i32_local(&mut locals, "value");
    let next = push_temp_i32_local(&mut locals, "next");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![assign_i32(i, 0), assign_i32(sum, 0)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(cmp),
            rvalue: binary_i32(MirBinaryOp::Lt, copy_local(i), const_i32(100)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(cmp),
            false_target: BasicBlockId::from_raw(3),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(scaled),
                rvalue: binary_i32(MirBinaryOp::Mul, copy_local(i), const_i32(2)),
            },
            Statement::Assign {
                place: Place::Local(next_scaled),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(scaled), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(pair),
                rvalue: binary_i32(
                    MirBinaryOp::Add,
                    copy_place(indexed_global_place(scaled)),
                    copy_place(indexed_global_place(next_scaled)),
                ),
            },
            Statement::Assign {
                place: Place::Local(value),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(sum), copy_local(pair)),
            },
            Statement::Assign {
                place: Place::Local(sum),
                rvalue: Rvalue::Use(copy_local(value)),
            },
            Statement::Assign {
                place: Place::Local(next),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(i), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(i),
                rvalue: Rvalue::Use(copy_local(next)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(sum))),
    });
    let mut program = program_with_main(locals, blocks);

    let mut pass = LoopStrengthReduce;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    let ptr = match function
        .locals
        .iter()
        .find_map(|(id, local)| (local.name.as_deref() == Some("idx.ptr")).then_some(id))
    {
        Some(ptr) => ptr,
        None => panic!("missing idx.ptr local"),
    };
    let body = test_block(function, 2);
    assert!(body.statements.iter().any(|statement| {
        let Statement::Assign {
            rvalue: Rvalue::Binary { lhs, rhs, .. },
            ..
        } = statement
        else {
            return false;
        };
        (operand_is_deref(lhs, ptr) && operand_is_index_from_deref(rhs, ptr, 1))
            || (operand_is_deref(rhs, ptr) && operand_is_index_from_deref(lhs, ptr, 1))
    }));
    assert!(body.statements.iter().any(|statement| {
        matches!(
            statement,
            Statement::Assign {
                place: Place::Local(local),
                rvalue: Rvalue::AddressOf(Place::Index {
                    base,
                    index: Operand::Const(ConstValue::I32(1)),
                    stride: 2,
                    element: ScalarType::I32,
                }),
            } if *local == ptr && base.as_ref() == &Place::Deref(ptr)
        )
    }));
}

#[test]
fn loop_address_strength_allows_nested_loop_exit_through_preheader() {
    let mut locals = Arena::new();
    let i = push_i32_local(&mut locals, "i");
    let j = push_i32_local(&mut locals, "j");
    let outer_cmp = push_temp_i32_local(&mut locals, "outer_cmp");
    let inner_cmp = push_temp_i32_local(&mut locals, "inner_cmp");
    let right = push_temp_i32_local(&mut locals, "right");
    let need_swap = push_temp_i32_local(&mut locals, "need_swap");
    let tmp = push_temp_i32_local(&mut locals, "tmp");
    let next_j = push_temp_i32_local(&mut locals, "next_j");
    let next_i = push_temp_i32_local(&mut locals, "next_i");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![assign_i32(i, 0)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(outer_cmp),
            rvalue: binary_i32(MirBinaryOp::Lt, copy_local(i), const_i32(4)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(outer_cmp),
            false_target: BasicBlockId::from_raw(8),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![assign_i32(j, 0)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(inner_cmp),
            rvalue: binary_i32(MirBinaryOp::Lt, copy_local(j), const_i32(9)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(inner_cmp),
            false_target: BasicBlockId::from_raw(7),
            true_target: BasicBlockId::from_raw(4),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(right),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(j), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(need_swap),
                rvalue: binary_i32(
                    MirBinaryOp::Gt,
                    copy_place(indexed_global_place(j)),
                    copy_place(indexed_global_place(right)),
                ),
            },
        ],
        terminator: Terminator::SwitchBool {
            discr: copy_local(need_swap),
            false_target: BasicBlockId::from_raw(6),
            true_target: BasicBlockId::from_raw(5),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(tmp),
                rvalue: Rvalue::Use(copy_place(indexed_global_place(j))),
            },
            Statement::Assign {
                place: indexed_global_place(j),
                rvalue: Rvalue::Use(copy_place(indexed_global_place(right))),
            },
            Statement::Assign {
                place: indexed_global_place(right),
                rvalue: Rvalue::Use(copy_local(tmp)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(6)),
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(next_j),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(j), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(j),
                rvalue: Rvalue::Use(copy_local(next_j)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(next_i),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(i), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(i),
                rvalue: Rvalue::Use(copy_local(next_i)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(i))),
    });
    let mut program = program_with_main(locals, blocks);

    let mut pass = LoopStrengthReduce;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    let ptr = match function
        .locals
        .iter()
        .find_map(|(id, local)| (local.name.as_deref() == Some("idx.ptr")).then_some(id))
    {
        Some(ptr) => ptr,
        None => panic!("missing idx.ptr local"),
    };
    let compare = test_block(function, 4);
    assert!(compare.statements.iter().any(|statement| {
        let Statement::Assign {
            rvalue: Rvalue::Binary { lhs, rhs, .. },
            ..
        } = statement
        else {
            return false;
        };
        operand_is_deref(lhs, ptr) || operand_is_index_from_deref(rhs, ptr, 1)
    }));
    let swap = test_block(function, 5);
    assert!(swap.statements.iter().any(|statement| {
        matches!(
            statement,
            Statement::Assign {
                place: Place::Deref(local),
                ..
            } if *local == ptr
        )
    }));
    assert!(swap.statements.iter().any(|statement| {
        matches!(
            statement,
            Statement::Assign {
                rvalue: Rvalue::Use(value),
                ..
            } if operand_is_index_from_deref(value, ptr, 1)
        )
    }));
    assert!(swap.statements.iter().any(|statement| {
        matches!(
            statement,
            Statement::Assign {
                place: Place::Index {
                    base,
                    index: Operand::Const(ConstValue::I32(1)),
                    ..
                },
                ..
            } if base.as_ref() == &Place::Deref(ptr)
        )
    }));
}

#[test]
fn loop_address_strength_skips_single_use_nested_reentry() {
    let mut locals = Arena::new();
    let i = push_i32_local(&mut locals, "i");
    let j = push_i32_local(&mut locals, "j");
    let sum = push_i32_local(&mut locals, "sum");
    let outer_cmp = push_temp_i32_local(&mut locals, "outer_cmp");
    let inner_cmp = push_temp_i32_local(&mut locals, "inner_cmp");
    let value = push_temp_i32_local(&mut locals, "value");
    let next_j = push_temp_i32_local(&mut locals, "next_j");
    let next_i = push_temp_i32_local(&mut locals, "next_i");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![assign_i32(i, 0), assign_i32(sum, 0)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(outer_cmp),
            rvalue: binary_i32(MirBinaryOp::Lt, copy_local(i), const_i32(4)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(outer_cmp),
            false_target: BasicBlockId::from_raw(6),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![assign_i32(j, 0)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(inner_cmp),
            rvalue: binary_i32(MirBinaryOp::Lt, copy_local(j), const_i32(9)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(inner_cmp),
            false_target: BasicBlockId::from_raw(5),
            true_target: BasicBlockId::from_raw(4),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(value),
                rvalue: binary_i32(
                    MirBinaryOp::Add,
                    copy_local(sum),
                    copy_place(indexed_global_place(j)),
                ),
            },
            Statement::Assign {
                place: Place::Local(sum),
                rvalue: Rvalue::Use(copy_local(value)),
            },
            Statement::Assign {
                place: Place::Local(next_j),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(j), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(j),
                rvalue: Rvalue::Use(copy_local(next_j)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(next_i),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(i), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(i),
                rvalue: Rvalue::Use(copy_local(next_i)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(sum))),
    });
    let mut program = program_with_main(locals, blocks);

    let mut pass = LoopStrengthReduce;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert!(
        program.functions[0]
            .locals
            .iter()
            .all(|(_, local)| local.name.as_deref() != Some("idx.ptr"))
    );
}

#[test]
fn loop_address_strength_reduces_cowalking_single_use_nested_reentry() {
    let mut locals = Arena::new();
    let i = push_i32_local(&mut locals, "i");
    let j = push_i32_local(&mut locals, "j");
    let sum = push_i32_local(&mut locals, "sum");
    let outer_cmp = push_temp_i32_local(&mut locals, "outer_cmp");
    let inner_cmp = push_temp_i32_local(&mut locals, "inner_cmp");
    let lhs = push_temp_i32_local(&mut locals, "lhs");
    let value = push_temp_i32_local(&mut locals, "value");
    let next_j = push_temp_i32_local(&mut locals, "next_j");
    let next_i = push_temp_i32_local(&mut locals, "next_i");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![assign_i32(i, 0), assign_i32(sum, 0)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(outer_cmp),
            rvalue: binary_i32(MirBinaryOp::Lt, copy_local(i), const_i32(4)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(outer_cmp),
            false_target: BasicBlockId::from_raw(6),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![assign_i32(j, 0)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(inner_cmp),
            rvalue: binary_i32(MirBinaryOp::Lt, copy_local(j), const_i32(9)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(inner_cmp),
            false_target: BasicBlockId::from_raw(5),
            true_target: BasicBlockId::from_raw(4),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(lhs),
                rvalue: binary_i32(
                    MirBinaryOp::Add,
                    copy_place(indexed_global_row_place(SymbolId::from_raw(1), i, j)),
                    copy_place(indexed_global_row_place(SymbolId::from_raw(2), i, j)),
                ),
            },
            Statement::Assign {
                place: Place::Local(value),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(sum), copy_local(lhs)),
            },
            Statement::Assign {
                place: Place::Local(sum),
                rvalue: Rvalue::Use(copy_local(value)),
            },
            Statement::Assign {
                place: indexed_global_row_place(SymbolId::from_raw(3), i, j),
                rvalue: Rvalue::Use(copy_local(sum)),
            },
            Statement::Assign {
                place: Place::Local(next_j),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(j), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(j),
                rvalue: Rvalue::Use(copy_local(next_j)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(next_i),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(i), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(i),
                rvalue: Rvalue::Use(copy_local(next_i)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(sum))),
    });
    let mut program = program_with_main(locals, blocks);
    program.globals = vec![
        i32_array_global(SymbolId::from_raw(1), 4096),
        i32_array_global(SymbolId::from_raw(2), 4096),
        i32_array_global(SymbolId::from_raw(3), 4096),
    ];

    let mut pass = LoopStrengthReduce;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    let ptrs = function
        .locals
        .iter()
        .filter_map(|(id, local)| (local.name.as_deref() == Some("idx.ptr")).then_some(id))
        .collect::<Vec<_>>();
    assert_eq!(ptrs.len(), 3);
    let body = test_block(function, 4);
    assert!(ptrs.iter().all(|ptr| {
        body.statements
            .iter()
            .any(|statement| statement_uses_deref(statement, *ptr))
    }));
}

#[test]
fn loop_address_strength_reduces_mixed_use_cowalking_nested_reentry() {
    // Model a matrix kernel with one read/write row stream and one read-only
    // row stream. The first stream is independently profitable; the second is
    // the single additional cursor admitted by the mixed co-walking rule.
    let mut locals = Arena::new();
    let i = push_i32_local(&mut locals, "i");
    let j = push_i32_local(&mut locals, "j");
    let dst_base = push_temp_pointer_local(&mut locals, "dst_base");
    let src_base = push_temp_pointer_local(&mut locals, "src_base");
    let outer_cmp = push_temp_i32_local(&mut locals, "outer_cmp");
    let inner_cmp = push_temp_i32_local(&mut locals, "inner_cmp");
    let dst_value = push_temp_i32_local(&mut locals, "dst_value");
    let src_value = push_temp_i32_local(&mut locals, "src_value");
    let product = push_temp_i32_local(&mut locals, "product");
    let result = push_temp_i32_local(&mut locals, "result");
    let next_j = push_temp_i32_local(&mut locals, "next_j");
    let next_i = push_temp_i32_local(&mut locals, "next_i");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            assign_i32(i, 0),
            Statement::Assign {
                place: Place::Local(dst_base),
                rvalue: Rvalue::AddressOf(Place::Global(SymbolId::from_raw(1))),
            },
            Statement::Assign {
                place: Place::Local(src_base),
                rvalue: Rvalue::AddressOf(Place::Global(SymbolId::from_raw(2))),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(outer_cmp),
            rvalue: binary_i32(MirBinaryOp::Lt, copy_local(i), const_i32(4)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(outer_cmp),
            false_target: BasicBlockId::from_raw(6),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![assign_i32(j, 0)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(inner_cmp),
            rvalue: binary_i32(MirBinaryOp::Lt, copy_local(j), const_i32(9)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(inner_cmp),
            false_target: BasicBlockId::from_raw(5),
            true_target: BasicBlockId::from_raw(4),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(dst_value),
                rvalue: Rvalue::Use(copy_place(indexed_pointer_row_place(dst_base, i, j))),
            },
            Statement::Assign {
                place: Place::Local(src_value),
                rvalue: Rvalue::Use(copy_place(indexed_pointer_row_place(src_base, i, j))),
            },
            Statement::Assign {
                place: Place::Local(product),
                rvalue: binary_i32(MirBinaryOp::Mul, copy_local(dst_value), const_i32(3)),
            },
            Statement::Assign {
                place: Place::Local(result),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(product), copy_local(src_value)),
            },
            Statement::Assign {
                place: indexed_pointer_row_place(dst_base, i, j),
                rvalue: Rvalue::Use(copy_local(result)),
            },
            Statement::Assign {
                place: Place::Local(next_j),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(j), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(j),
                rvalue: Rvalue::Use(copy_local(next_j)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(next_i),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(i), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(i),
                rvalue: Rvalue::Use(copy_local(next_i)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(const_i32(0))),
    });
    let mut program = program_with_main(locals, blocks);
    program.globals = vec![
        i32_array_global(SymbolId::from_raw(1), 4096),
        i32_array_global(SymbolId::from_raw(2), 4096),
    ];

    let mut pass = LoopStrengthReduce;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    let ptrs = function
        .locals
        .iter()
        .filter_map(|(id, local)| (local.name.as_deref() == Some("idx.ptr")).then_some(id))
        .collect::<Vec<_>>();
    assert_eq!(ptrs.len(), 2);
    let body = test_block(function, 4);
    assert!(ptrs.iter().all(|ptr| {
        body.statements
            .iter()
            .any(|statement| statement_uses_deref(statement, *ptr))
    }));
}

#[test]
fn loop_address_strength_reduces_exact_pair_of_single_use_deref_cowalkers() {
    let mut program = pointer_nested_cowalk_program(2);
    let mut pass = LoopStrengthReduce;
    let mut ctx = MirPassContext::default();

    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    let ptrs = function
        .locals
        .iter()
        .filter_map(|(id, local)| (local.name.as_deref() == Some("idx.ptr")).then_some(id))
        .collect::<Vec<_>>();
    assert_eq!(ptrs.len(), 2);
    let body = test_block(function, 4);
    assert!(ptrs.iter().all(|ptr| {
        body.statements
            .iter()
            .any(|statement| statement_uses_deref(statement, *ptr))
    }));
    assert_eq!(
        ctx.stats
            .counter("loop-reduce", "paired_nested_cowalk_candidates_retained"),
        2
    );
    assert_eq!(
        ctx.stats
            .counter("loop-reduce", "mixed_cowalk_candidates_retained"),
        0
    );
    assert!(verify_mir_program(&program).is_ok());
}

#[test]
fn loop_address_strength_reduces_four_deref_cowalkers() {
    let mut program = pointer_nested_cowalk_program(4);
    let mut pass = LoopStrengthReduce;
    let mut ctx = MirPassContext::default();

    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    let ptrs = function
        .locals
        .iter()
        .filter_map(|(id, local)| (local.name.as_deref() == Some("idx.ptr")).then_some(id))
        .collect::<Vec<_>>();
    assert_eq!(ptrs.len(), 4);
    assert_eq!(
        ctx.stats
            .counter("loop-reduce", "paired_nested_cowalk_candidates_retained"),
        4
    );
    let body = test_block(function, 4);
    assert!(ptrs.iter().all(|ptr| {
        body.statements
            .iter()
            .any(|statement| statement_uses_deref(statement, *ptr))
    }));
    assert!(verify_mir_program(&program).is_ok());
}

#[test]
fn loop_address_strength_does_not_reuse_grouped_cursor_output() {
    let (mut program, output_address) = pointer_nested_address_result_cowalk_program();
    let mut pass = LoopStrengthReduce;
    let mut ctx = MirPassContext::default();

    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    assert_eq!(
        function
            .locals
            .iter()
            .filter(|(_, local)| local.name.as_deref() == Some("idx.ptr"))
            .count(),
        1,
        "the observable address result needs a distinct cursor; the other three closed results should carry their own recurrences"
    );
    assert_eq!(
        ctx.stats.counter(
            "loop-reduce",
            "grouped_address_result_reuse_rejected_boundary"
        ),
        1
    );
    assert!(test_block(function, 6).statements.iter().any(|statement| {
        matches!(
            statement,
            Statement::Store { address, .. }
                if operand_local(address) == Some(output_address)
        )
    }));
    assert!(verify_mir_program(&program).is_ok());
}

#[test]
fn loop_address_strength_projects_reused_grouped_cursor_pressure() {
    let mut program = pointer_nested_interleaved_address_result_cowalk_program(8);
    let mut pass = LoopStrengthReduce;
    let mut ctx = MirPassContext::default();

    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    assert_eq!(
        ctx.stats.counter(
            "loop-reduce",
            "optional_cursor_candidates_rejected_pressure"
        ),
        0,
        "reused address results already live together must not be charged as four new cursors: {:#?}",
        ctx.stats
    );
    assert_eq!(
        ctx.stats
            .counter("loop-reduce", "paired_nested_cowalk_candidates_retained"),
        4
    );
    assert!(verify_mir_program(&program).is_ok());
}

#[test]
fn loop_address_strength_keeps_one_single_use_deref_stream_unreduced() {
    let mut program = pointer_nested_cowalk_program(1);
    let mut pass = LoopStrengthReduce;
    let mut ctx = MirPassContext::default();

    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    assert!(
        program.functions[0]
            .locals
            .iter()
            .all(|(_, local)| local.name.as_deref() != Some("idx.ptr"))
    );
    assert_eq!(
        ctx.stats
            .counter("loop-reduce", "paired_nested_cowalk_candidates_retained"),
        0
    );
    assert!(verify_mir_program(&program).is_ok());
}

#[test]
fn loop_address_strength_keeps_three_single_use_deref_streams_unreduced() {
    let mut program = pointer_nested_cowalk_program(3);
    let mut pass = LoopStrengthReduce;
    let mut ctx = MirPassContext::default();

    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    assert!(
        program.functions[0]
            .locals
            .iter()
            .all(|(_, local)| local.name.as_deref() != Some("idx.ptr"))
    );
    assert_eq!(
        ctx.stats
            .counter("loop-reduce", "paired_nested_cowalk_candidates_retained"),
        0
    );
    assert!(verify_mir_program(&program).is_ok());
}

#[test]
fn loop_address_strength_reduces_three_cowalkers_with_repeated_anchor() {
    let mut program = pointer_nested_cowalk_program(4);
    add_repeated_nested_cowalk_anchor(&mut program);
    let mut pass = LoopStrengthReduce;
    let mut ctx = MirPassContext::default();

    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    assert_eq!(
        program.functions[0]
            .locals
            .iter()
            .filter(|(_, local)| local.name.as_deref() == Some("idx.ptr"))
            .count(),
        4
    );
    assert_eq!(
        ctx.stats
            .counter("loop-reduce", "mixed_cowalk_candidates_retained"),
        3
    );
    assert!(verify_mir_program(&program).is_ok());
}

#[test]
fn loop_address_strength_uses_one_admission_for_anchored_pair() {
    let mut program = pointer_nested_cowalk_program(3);
    add_repeated_nested_cowalk_anchor(&mut program);
    let mut pass = LoopStrengthReduce;
    let mut ctx = MirPassContext::default();

    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    assert_eq!(
        program.functions[0]
            .locals
            .iter()
            .filter(|(_, local)| local.name.as_deref() == Some("idx.ptr"))
            .count(),
        3
    );
    assert_eq!(
        ctx.stats
            .counter("loop-reduce", "mixed_cowalk_candidates_retained"),
        2
    );
    assert_eq!(
        ctx.stats
            .counter("loop-reduce", "paired_nested_cowalk_candidates_retained"),
        0
    );
    assert!(verify_mir_program(&program).is_ok());
}

#[test]
fn loop_address_strength_rejects_three_cowalkers_under_integer_pressure() {
    let mut program = pointer_nested_cowalk_program_with_pressure(4, 18);
    add_repeated_nested_cowalk_anchor(&mut program);
    let mut pass = LoopStrengthReduce;
    let mut ctx = MirPassContext::default();

    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    assert_eq!(
        program.functions[0]
            .locals
            .iter()
            .filter(|(_, local)| local.name.as_deref() == Some("idx.ptr"))
            .count(),
        1
    );
    assert_eq!(
        ctx.stats.counter(
            "loop-reduce",
            "optional_cursor_candidates_rejected_pressure"
        ),
        3
    );
    assert!(verify_mir_program(&program).is_ok());
}

#[test]
fn loop_address_strength_does_not_form_pair_with_post_update_stream() {
    let mut program = pointer_nested_cowalk_program(2);
    let body = test_block_mut(&mut program.functions[0], 4);
    let post_update_stream = body.statements.remove(1);
    body.statements.push(post_update_stream);
    let mut pass = LoopStrengthReduce;
    let mut ctx = MirPassContext::default();

    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    assert!(
        program.functions[0]
            .locals
            .iter()
            .all(|(_, local)| local.name.as_deref() != Some("idx.ptr"))
    );
    assert_eq!(
        ctx.stats
            .counter("loop-reduce", "rejected_preupdated_induction"),
        1
    );
    assert!(verify_mir_program(&program).is_ok());
}

#[test]
fn loop_address_strength_rejects_paired_cowalk_under_integer_pressure() {
    let mut program = pointer_nested_cowalk_program_with_pressure(2, 18);
    let mut pass = LoopStrengthReduce;
    let mut ctx = MirPassContext::default();

    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    assert!(
        program.functions[0]
            .locals
            .iter()
            .all(|(_, local)| local.name.as_deref() != Some("idx.ptr"))
    );
    assert_eq!(
        ctx.stats.counter(
            "loop-reduce",
            "optional_cursor_candidates_rejected_pressure"
        ),
        2
    );
    assert!(verify_mir_program(&program).is_ok());
}

#[test]
fn loop_address_strength_does_not_use_flat_strided_anchor_for_nested_cowalk() {
    let mut locals = Arena::new();
    let i = push_i32_local(&mut locals, "i");
    let j = push_i32_local(&mut locals, "j");
    let sum = push_i32_local(&mut locals, "sum");
    let flat_idx = push_temp_i32_local(&mut locals, "flat_idx");
    let nested_probe = push_temp_i32_local(&mut locals, "nested_probe");
    let outer_cmp = push_temp_i32_local(&mut locals, "outer_cmp");
    let inner_cmp = push_temp_i32_local(&mut locals, "inner_cmp");
    let value = push_temp_i32_local(&mut locals, "value");
    let next_j = push_temp_i32_local(&mut locals, "next_j");
    let next_i = push_temp_i32_local(&mut locals, "next_i");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![assign_i32(i, 0), assign_i32(sum, 0)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(outer_cmp),
            rvalue: binary_i32(MirBinaryOp::Lt, copy_local(i), const_i32(4)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(outer_cmp),
            false_target: BasicBlockId::from_raw(6),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![assign_i32(j, 0)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(inner_cmp),
            rvalue: binary_i32(MirBinaryOp::Lt, copy_local(j), const_i32(9)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(inner_cmp),
            false_target: BasicBlockId::from_raw(5),
            true_target: BasicBlockId::from_raw(4),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(flat_idx),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(i), copy_local(j)),
            },
            Statement::Assign {
                place: Place::Local(nested_probe),
                rvalue: Rvalue::Use(copy_place(indexed_global_row_place(
                    SymbolId::from_raw(2),
                    i,
                    j,
                ))),
            },
            Statement::Assign {
                place: Place::Local(value),
                rvalue: binary_i32(
                    MirBinaryOp::Add,
                    copy_local(sum),
                    copy_place(indexed_global_stride_place(flat_idx, 250)),
                ),
            },
            Statement::Assign {
                place: Place::Local(sum),
                rvalue: Rvalue::Use(copy_local(value)),
            },
            Statement::Assign {
                place: Place::Local(next_j),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(j), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(j),
                rvalue: Rvalue::Use(copy_local(next_j)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(next_i),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(i), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(i),
                rvalue: Rvalue::Use(copy_local(next_i)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(sum))),
    });
    let mut program = program_with_main(locals, blocks);
    program.globals = vec![
        i32_array_global(SymbolId::from_raw(1), 4096),
        i32_array_global(SymbolId::from_raw(2), 4096),
    ];

    let mut pass = LoopStrengthReduce;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    let ptr = local_named(function, "idx.ptr");
    // A profitable flat strided stream does not establish the bounded nested
    // row cohort needed to admit an additional stride-one live cursor.
    assert_eq!(
        function
            .locals
            .iter()
            .filter(|(_, local)| local.name.as_deref() == Some("idx.ptr"))
            .count(),
        1
    );
    let body = test_block(function, 4);
    assert!(body.statements.iter().any(|statement| {
        matches!(
            statement,
            Statement::Assign {
                rvalue: Rvalue::Binary { rhs, .. },
                ..
            } if operand_is_deref(rhs, ptr)
        )
    }));
    let latch = test_block(function, 4);
    assert!(latch.statements.iter().any(|statement| {
        matches!(
            statement,
            Statement::Assign {
                place: Place::Local(local),
                rvalue: Rvalue::AddressOf(Place::Index { stride: 250, .. }),
            } if *local == ptr
        )
    }));
}

#[test]
fn loop_address_strength_skips_single_use_strided_deref_nested_reentry() {
    let mut locals = Arena::new();
    let i = push_i32_local(&mut locals, "i");
    let j = push_i32_local(&mut locals, "j");
    let sum = push_i32_local(&mut locals, "sum");
    let base = push_temp_pointer_local(&mut locals, "base");
    let outer_cmp = push_temp_i32_local(&mut locals, "outer_cmp");
    let inner_cmp = push_temp_i32_local(&mut locals, "inner_cmp");
    let value = push_temp_i32_local(&mut locals, "value");
    let next_j = push_temp_i32_local(&mut locals, "next_j");
    let next_i = push_temp_i32_local(&mut locals, "next_i");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            assign_i32(i, 0),
            assign_i32(sum, 0),
            Statement::Assign {
                place: Place::Local(base),
                rvalue: Rvalue::AddressOf(Place::Global(SymbolId::from_raw(1))),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(outer_cmp),
            rvalue: binary_i32(MirBinaryOp::Lt, copy_local(i), const_i32(4)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(outer_cmp),
            false_target: BasicBlockId::from_raw(6),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![assign_i32(j, 0)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(inner_cmp),
            rvalue: binary_i32(MirBinaryOp::Lt, copy_local(j), const_i32(9)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(inner_cmp),
            false_target: BasicBlockId::from_raw(5),
            true_target: BasicBlockId::from_raw(4),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(value),
                rvalue: binary_i32(
                    MirBinaryOp::Add,
                    copy_local(sum),
                    copy_place(Place::Index {
                        base: Box::new(Place::Deref(base)),
                        index: copy_local(j),
                        stride: 250,
                        element: ScalarType::I32,
                    }),
                ),
            },
            Statement::Assign {
                place: Place::Local(sum),
                rvalue: Rvalue::Use(copy_local(value)),
            },
            Statement::Assign {
                place: Place::Local(next_j),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(j), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(j),
                rvalue: Rvalue::Use(copy_local(next_j)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(next_i),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(i), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(i),
                rvalue: Rvalue::Use(copy_local(next_i)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(sum))),
    });
    let mut program = program_with_main(locals, blocks);
    program.globals = vec![i32_array_global(SymbolId::from_raw(1), 4096)];

    let mut pass = LoopStrengthReduce;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert!(
        program.functions[0]
            .locals
            .iter()
            .all(|(_, local)| local.name.as_deref() != Some("idx.ptr"))
    );
}

#[test]
fn loop_address_strength_reduces_single_use_deref_fill_store_nested_reentry() {
    let mut locals = Arena::new();
    let i = push_i32_local(&mut locals, "i");
    let j = push_i32_local(&mut locals, "j");
    let base = push_temp_pointer_local(&mut locals, "base");
    let outer_cmp = push_temp_i32_local(&mut locals, "outer_cmp");
    let inner_cmp = push_temp_i32_local(&mut locals, "inner_cmp");
    let next_j = push_temp_i32_local(&mut locals, "next_j");
    let next_i = push_temp_i32_local(&mut locals, "next_i");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            assign_i32(i, 0),
            Statement::Assign {
                place: Place::Local(base),
                rvalue: Rvalue::AddressOf(Place::Global(SymbolId::from_raw(1))),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(outer_cmp),
            rvalue: binary_i32(MirBinaryOp::Lt, copy_local(i), const_i32(4)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(outer_cmp),
            false_target: BasicBlockId::from_raw(6),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![assign_i32(j, 0)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(inner_cmp),
            rvalue: binary_i32(MirBinaryOp::Lt, copy_local(j), const_i32(9)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(inner_cmp),
            false_target: BasicBlockId::from_raw(5),
            true_target: BasicBlockId::from_raw(4),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Index {
                    base: Box::new(Place::Deref(base)),
                    index: copy_local(j),
                    stride: 1,
                    element: ScalarType::I32,
                },
                rvalue: Rvalue::Use(const_i32(0)),
            },
            Statement::Assign {
                place: Place::Local(next_j),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(j), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(j),
                rvalue: Rvalue::Use(copy_local(next_j)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(next_i),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(i), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(i),
                rvalue: Rvalue::Use(copy_local(next_i)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(i))),
    });
    let mut program = program_with_main(locals, blocks);
    program.globals = vec![i32_array_global(SymbolId::from_raw(1), 4096)];

    let mut pass = LoopStrengthReduce;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    let ptr = local_named(function, "idx.ptr");
    let body = test_block(function, 4);
    assert!(body.statements.iter().any(|statement| {
        matches!(
            statement,
            Statement::Assign {
                place: Place::Deref(local),
                ..
            } if *local == ptr
        )
    }));
    assert!(body.statements.iter().any(|statement| {
        matches!(
            statement,
            Statement::Assign {
                place: Place::Local(local),
                rvalue: Rvalue::AddressOf(Place::Index {
                    base,
                    index: Operand::Const(ConstValue::I32(1)),
                    stride: 1,
                    ..
                }),
            } if *local == ptr && base.as_ref() == &Place::Deref(ptr)
        )
    }));
}

#[test]
fn loop_address_strength_reduces_one_dynamic_streaming_store_under_reentry() {
    let mut program =
        dynamic_streaming_store_program(64, 0, StreamingLoopGuard::HeaderTested, false);
    let mut pass = LoopStrengthReduce;
    let mut ctx = MirPassContext::default();

    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    let value = local_named(function, "value");
    let induction = local_named(function, "inner");
    let ptrs = function
        .locals
        .iter()
        .filter_map(|(id, local)| (local.name.as_deref() == Some("idx.ptr")).then_some(id))
        .collect::<Vec<_>>();
    assert_eq!(ptrs.len(), 1);
    let ptr = ptrs[0];
    assert!(test_block(function, 2).statements.iter().any(|statement| {
        matches!(
            statement,
            Statement::Assign {
                place: Place::Local(destination),
                rvalue: Rvalue::AddressOf(Place::Index {
                    base,
                    index: Operand::Copy(index),
                    stride: 1,
                    element: ScalarType::I32,
                }),
            } if *destination == ptr
                && base.as_ref() == &Place::Global(SymbolId::from_raw(1))
                && index.as_ref() == &Place::Local(induction)
        )
    }));
    let body = test_block(function, 4);
    assert_eq!(
        body.statements
            .iter()
            .filter(|statement| {
                matches!(
                    statement,
                    Statement::Assign {
                        place: Place::Deref(destination),
                        rvalue: Rvalue::Use(Operand::Copy(rhs)),
                    } if *destination == ptr && rhs.as_ref() == &Place::Local(value)
                )
            })
            .count(),
        1
    );
    assert_eq!(
        function
            .blocks
            .iter()
            .flat_map(|(_, block)| &block.statements)
            .filter(|statement| {
                matches!(
                    statement,
                    Statement::Assign {
                        place: Place::Local(destination),
                        ..
                    } if *destination == ptr
                )
            })
            .count(),
        2,
        "the cursor must have exactly one reentry seed and one latch update"
    );
    assert!(body.statements.iter().all(|statement| {
        !matches!(
            statement,
            Statement::Assign {
                place: Place::Index { base, .. },
                ..
            } if base.as_ref() == &Place::Global(SymbolId::from_raw(1))
        )
    }));
    assert!(matches!(
        body.statements.last(),
        Some(Statement::Assign {
            place: Place::Local(destination),
            rvalue: Rvalue::AddressOf(Place::Index {
                base,
                index: Operand::Const(ConstValue::I32(1)),
                stride: 1,
                element: ScalarType::I32,
            }),
        }) if *destination == ptr && base.as_ref() == &Place::Deref(ptr)
    ));
    assert_eq!(
        ctx.stats
            .counter("loop-reduce", "streaming_store_candidates_considered"),
        1
    );
    assert_eq!(
        ctx.stats
            .counter("loop-reduce", "optional_cursor_pressure_checks"),
        1
    );
    assert_eq!(
        ctx.stats
            .counter("loop-reduce", "streaming_store_candidates_retained"),
        1
    );
    assert_eq!(
        ctx.stats.counter(
            "loop-reduce",
            "optional_cursor_candidates_rejected_pressure"
        ),
        0
    );
    assert_eq!(ctx.stats.counter("loop-reduce", "candidates_applied"), 1);
    assert!(verify_mir_program(&program).is_ok());
}

#[test]
fn loop_address_strength_rejects_dynamic_store_after_induction_update() {
    let mut program =
        dynamic_streaming_store_program(64, 0, StreamingLoopGuard::HeaderTested, true);
    let mut pass = LoopStrengthReduce;
    let mut ctx = MirPassContext::default();

    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    assert!(
        program.functions[0]
            .locals
            .iter()
            .all(|(_, local)| local.name.as_deref() != Some("idx.ptr"))
    );
    assert_eq!(
        ctx.stats
            .counter("loop-reduce", "rejected_preupdated_induction"),
        1
    );
    assert_eq!(
        ctx.stats
            .counter("loop-reduce", "streaming_store_candidates_retained"),
        0
    );
    assert_eq!(
        ctx.stats
            .counter("loop-reduce", "optional_cursor_pressure_checks"),
        0
    );
    assert!(verify_mir_program(&program).is_ok());
}

#[test]
fn loop_address_strength_accepts_dynamic_streaming_store_at_pressure_limit() {
    let mut program =
        dynamic_streaming_store_program(64, 15, StreamingLoopGuard::HeaderTested, false);
    let mut pass = LoopStrengthReduce;
    let mut ctx = MirPassContext::default();

    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    assert_eq!(
        program.functions[0]
            .locals
            .iter()
            .filter(|(_, local)| local.name.as_deref() == Some("idx.ptr"))
            .count(),
        1
    );
    assert_eq!(
        ctx.stats
            .counter("loop-reduce", "optional_cursor_existing_integer_pressure"),
        19
    );
    assert_eq!(
        ctx.stats.counter(
            "loop-reduce",
            "optional_cursor_candidates_rejected_pressure"
        ),
        0
    );
    assert_eq!(
        ctx.stats
            .counter("loop-reduce", "streaming_store_candidates_retained"),
        1
    );
    assert!(verify_mir_program(&program).is_ok());
}

#[test]
fn loop_address_strength_rejects_dynamic_streaming_store_over_pressure_limit() {
    let mut program =
        dynamic_streaming_store_program(64, 16, StreamingLoopGuard::HeaderTested, false);
    let mut pass = LoopStrengthReduce;
    let mut ctx = MirPassContext::default();

    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    assert!(
        program.functions[0]
            .locals
            .iter()
            .all(|(_, local)| local.name.as_deref() != Some("idx.ptr"))
    );
    assert_eq!(
        ctx.stats
            .counter("loop-reduce", "optional_cursor_existing_integer_pressure"),
        20
    );
    assert_eq!(
        ctx.stats.counter(
            "loop-reduce",
            "optional_cursor_candidates_rejected_pressure"
        ),
        1
    );
    assert_eq!(
        ctx.stats
            .counter("loop-reduce", "streaming_store_candidates_retained"),
        0
    );
    assert!(verify_mir_program(&program).is_ok());
}

#[test]
fn loop_address_strength_rejects_short_dynamic_streaming_store() {
    let mut program =
        dynamic_streaming_store_program(2, 0, StreamingLoopGuard::HeaderTested, false);
    let mut pass = LoopStrengthReduce;
    let mut ctx = MirPassContext::default();

    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    assert!(
        program.functions[0]
            .locals
            .iter()
            .all(|(_, local)| local.name.as_deref() != Some("idx.ptr"))
    );
    assert_eq!(
        ctx.stats
            .counter("loop-reduce", "streaming_store_candidates_considered"),
        0
    );
    assert!(verify_mir_program(&program).is_ok());
}

#[test]
fn loop_address_strength_proves_exact_rotated_streaming_trip_boundary() {
    for (trip_count, expected_cursors) in [(2, 0), (3, 1)] {
        let mut program =
            dynamic_streaming_store_program(trip_count, 0, StreamingLoopGuard::Rotated, false);
        let function = &mut program.functions[0];
        let latch = BasicBlockId::from_raw(3);
        let mut discr = match &test_block(function, 3).terminator {
            Terminator::SwitchBool { discr, .. } => discr.clone(),
            _ => panic!("missing rotated bool switch"),
        };
        for index in 0..10 {
            let copy = push_temp_i32_local(&mut function.locals, &format!("guard_copy{index}"));
            test_block_mut(function, 3)
                .statements
                .push(Statement::Assign {
                    place: Place::Local(copy),
                    rvalue: Rvalue::Use(discr),
                });
            discr = copy_local(copy);
        }
        let Terminator::SwitchBool {
            discr: switch_discr,
            ..
        } = &mut function
            .blocks
            .get_mut(latch)
            .unwrap_or_else(|| panic!("missing rotated latch"))
            .terminator
        else {
            panic!("missing rotated bool switch");
        };
        *switch_discr = discr;
        let mut pass = LoopStrengthReduce;
        let mut ctx = MirPassContext::default();

        if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
            panic!("trip count {trip_count}: {err}");
        }

        let function = &program.functions[0];
        let cursors = function
            .locals
            .iter()
            .filter_map(|(id, local)| (local.name.as_deref() == Some("idx.ptr")).then_some(id))
            .collect::<Vec<_>>();
        assert_eq!(cursors.len(), expected_cursors, "trip count {trip_count}");
        assert_eq!(
            ctx.stats
                .counter("loop-reduce", "streaming_store_candidates_considered"),
            expected_cursors,
            "trip count {trip_count}"
        );
        if let Some(ptr) = cursors.first().copied() {
            assert!(test_block(function, 2).statements.iter().any(|statement| {
                matches!(
                    statement,
                    Statement::Assign {
                        place: Place::Local(destination),
                        rvalue: Rvalue::AddressOf(Place::Index {
                            base,
                            index: Operand::Copy(index),
                            stride: 1,
                            element: ScalarType::I32,
                        }),
                    } if *destination == ptr
                        && base.as_ref() == &Place::Global(SymbolId::from_raw(1))
                        && index.as_ref() == &Place::Local(local_named(function, "inner"))
                )
            }));
            assert!(matches!(
                test_block(function, 3).statements.last(),
                Some(Statement::Assign {
                    place: Place::Local(destination),
                    rvalue: Rvalue::AddressOf(Place::Index {
                        base,
                        index: Operand::Const(ConstValue::I32(1)),
                        stride: 1,
                        element: ScalarType::I32,
                    }),
                }) if *destination == ptr && base.as_ref() == &Place::Deref(ptr)
            ));
        }
        assert!(verify_mir_program(&program).is_ok());
    }
}

#[test]
fn loop_address_strength_proves_stable_local_streaming_bound() {
    for (trip_count, expected_cursors) in [(2, 0), (3, 1)] {
        let mut program =
            dynamic_streaming_store_program(trip_count, 0, StreamingLoopGuard::HeaderTested, false);
        let function = &mut program.functions[0];
        let bound = push_temp_i32_local(&mut function.locals, "stable_bound");
        test_block_mut(function, 0)
            .statements
            .push(assign_i32(bound, trip_count));
        let comparison = test_block_mut(function, 3)
            .statements
            .first_mut()
            .unwrap_or_else(|| panic!("missing header comparison"));
        let Statement::Assign {
            rvalue: Rvalue::Binary { rhs, .. },
            ..
        } = comparison
        else {
            panic!("expected header comparison assignment");
        };
        *rhs = copy_local(bound);
        assert!(verify_mir_program(&program).is_ok());

        let mut pass = LoopStrengthReduce;
        let mut ctx = MirPassContext::default();
        if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
            panic!("trip count {trip_count}: {err}");
        }

        assert_eq!(
            program.functions[0]
                .locals
                .iter()
                .filter(|(_, local)| local.name.as_deref() == Some("idx.ptr"))
                .count(),
            expected_cursors,
            "trip count {trip_count}"
        );
        assert_eq!(
            ctx.stats
                .counter("loop-reduce", "streaming_store_candidates_considered"),
            expected_cursors,
            "trip count {trip_count}"
        );
        assert!(verify_mir_program(&program).is_ok());
    }
}

#[test]
fn loop_address_strength_rejects_rotated_guard_defined_after_comparison() {
    let mut program = dynamic_streaming_store_program(3, 0, StreamingLoopGuard::Rotated, false);
    let function = &mut program.functions[0];
    let induction = local_named(function, "inner");
    let comparison = local_named(function, "inner_cmp");
    let late_next = push_temp_i32_local(&mut function.locals, "late_next");
    test_block_mut(function, 2)
        .statements
        .push(assign_i32(late_next, 0));
    let latch = test_block_mut(function, 3);
    let comparison_index = latch
        .statements
        .iter()
        .position(|statement| {
            matches!(
                statement,
                Statement::Assign {
                    place: Place::Local(destination),
                    ..
                } if *destination == comparison
            )
        })
        .unwrap_or_else(|| panic!("missing rotated comparison"));
    let Statement::Assign {
        rvalue: Rvalue::Binary { lhs, .. },
        ..
    } = &mut latch.statements[comparison_index]
    else {
        panic!("expected rotated comparison assignment");
    };
    *lhs = copy_local(late_next);
    // The assignment describes the next iteration, not the value already
    // consumed above. A loop-wide affine map must not use it to prove trips.
    latch.statements.insert(
        comparison_index + 1,
        Statement::Assign {
            place: Place::Local(late_next),
            rvalue: binary_i32(MirBinaryOp::Add, copy_local(induction), const_i32(1)),
        },
    );
    assert!(verify_mir_program(&program).is_ok());

    let mut pass = LoopStrengthReduce;
    let mut ctx = MirPassContext::default();
    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    assert!(
        program.functions[0]
            .locals
            .iter()
            .all(|(_, local)| local.name.as_deref() != Some("idx.ptr"))
    );
    assert_eq!(
        ctx.stats
            .counter("loop-reduce", "streaming_store_candidates_considered"),
        0
    );
    assert!(verify_mir_program(&program).is_ok());
}

#[test]
fn loop_address_strength_rejects_address_taken_rotated_guard() {
    let mut program = dynamic_streaming_store_program(3, 0, StreamingLoopGuard::Rotated, false);
    let function = &mut program.functions[0];
    let comparison = local_named(function, "inner_cmp");
    let comparison_address = push_temp_pointer_local(&mut function.locals, "inner_cmp.addr");
    test_block_mut(function, 2)
        .statements
        .push(Statement::Assign {
            place: Place::Local(comparison_address),
            rvalue: Rvalue::AddressOf(Place::Local(comparison)),
        });
    // An indirect store between the comparison and switch can replace the
    // branch value even though no direct local definition is visible.
    test_block_mut(function, 3)
        .statements
        .push(Statement::Store {
            address: copy_local(comparison_address),
            value: const_i32(0),
            ty: ScalarType::I32,
        });
    assert!(verify_mir_program(&program).is_ok());

    let mut pass = LoopStrengthReduce;
    let mut ctx = MirPassContext::default();
    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    assert!(
        program.functions[0]
            .locals
            .iter()
            .all(|(_, local)| local.name.as_deref() != Some("idx.ptr"))
    );
    assert_eq!(
        ctx.stats
            .counter("loop-reduce", "streaming_store_candidates_considered"),
        0
    );
    assert!(verify_mir_program(&program).is_ok());
}

#[test]
fn loop_address_strength_rejects_address_taken_streaming_bound() {
    let mut program =
        dynamic_streaming_store_program(3, 0, StreamingLoopGuard::HeaderTested, false);
    let function = &mut program.functions[0];
    let bound = push_temp_i32_local(&mut function.locals, "dynamic_bound");
    let bound_address = push_temp_pointer_local(&mut function.locals, "dynamic_bound.addr");
    test_block_mut(function, 0).statements.extend([
        assign_i32(bound, 3),
        Statement::Assign {
            place: Place::Local(bound_address),
            rvalue: Rvalue::AddressOf(Place::Local(bound)),
        },
    ]);
    let header = test_block_mut(function, 3);
    let comparison = header
        .statements
        .first_mut()
        .unwrap_or_else(|| panic!("missing header comparison"));
    let Statement::Assign {
        rvalue: Rvalue::Binary { rhs, .. },
        ..
    } = comparison
    else {
        panic!("expected header comparison assignment");
    };
    *rhs = copy_local(bound);
    test_block_mut(function, 4)
        .statements
        .push(Statement::Store {
            address: copy_local(bound_address),
            value: const_i32(0),
            ty: ScalarType::I32,
        });
    assert!(verify_mir_program(&program).is_ok());

    let mut pass = LoopStrengthReduce;
    let mut ctx = MirPassContext::default();
    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    assert!(
        program.functions[0]
            .locals
            .iter()
            .all(|(_, local)| local.name.as_deref() != Some("idx.ptr"))
    );
    assert_eq!(
        ctx.stats
            .counter("loop-reduce", "streaming_store_candidates_considered"),
        0
    );
    assert!(verify_mir_program(&program).is_ok());
}

#[test]
fn loop_address_strength_rejects_stale_scev_streaming_start() {
    let mut program =
        dynamic_streaming_store_program(3, 0, StreamingLoopGuard::HeaderTested, false);
    let function = &mut program.functions[0];
    let induction = local_named(function, "inner");
    let value = local_named(function, "value");
    // SCEV-lite can skip this unsupported final definition and report the
    // earlier `inner = 0`. At runtime `value` starts at one, so the first inner
    // loop has only two trips and cannot repay a cursor seed under this gate.
    test_block_mut(function, 2)
        .statements
        .push(Statement::Assign {
            place: Place::Local(induction),
            rvalue: binary_i32(MirBinaryOp::Add, copy_local(value), const_i32(0)),
        });
    assert!(verify_mir_program(&program).is_ok());

    let mut pass = LoopStrengthReduce;
    let mut ctx = MirPassContext::default();
    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    assert!(
        program.functions[0]
            .locals
            .iter()
            .all(|(_, local)| local.name.as_deref() != Some("idx.ptr"))
    );
    assert_eq!(
        ctx.stats
            .counter("loop-reduce", "streaming_store_candidates_considered"),
        0
    );
    assert!(verify_mir_program(&program).is_ok());
}

#[test]
fn loop_address_strength_rejects_conditional_dynamic_streaming_store() {
    let mut program = mir_from_source(
        r#"
        int stream[128];

        int main() {
            int outer = 0;
            int value = 1;
            while (outer < 4) {
                int i = 0;
                while (i < 64) {
                    value = value + i;
                    if (i % 2 == 0) {
                        stream[i] = value;
                    }
                    i = i + 1;
                }
                outer = outer + 1;
            }
            return value;
        }
        "#,
    );
    let mut pass = LoopStrengthReduce;
    let mut ctx = MirPassContext::default();

    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    assert!(
        function_named(&program, "main")
            .locals
            .iter()
            .all(|(_, local)| local.name.as_deref() != Some("idx.ptr"))
    );
    assert_eq!(
        ctx.stats
            .counter("loop-reduce", "streaming_store_candidates_considered"),
        1
    );
    assert_eq!(
        ctx.stats
            .counter("loop-reduce", "streaming_store_candidates_rejected_control"),
        1
    );
    assert_eq!(
        ctx.stats
            .counter("loop-reduce", "optional_cursor_pressure_checks"),
        0
    );
    assert!(verify_mir_program(&program).is_ok());
}

#[test]
fn loop_address_strength_refreshes_facts_between_two_inductions() {
    let mut program = mir_from_source(
        r#"
        int matrix[8][8];

        int main() {
            int outer = 0;
            int value = 0;
            while (outer < 4) {
                int i = 0;
                int j = 0;
                while (i < 8) {
                    value = value + matrix[i][j] + matrix[i][j];
                    i = i + 1;
                    j = j + 1;
                }
                outer = outer + 1;
            }
            return value;
        }
        "#,
    );

    for _ in 0..2 {
        let mut pass = LoopStrengthReduce;
        let mut ctx = MirPassContext::default();
        if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
            panic!("{err}");
        }
        assert_eq!(
            function_named(&program, "main")
                .locals
                .iter()
                .filter(|(_, local)| local.name.as_deref() == Some("idx.ptr"))
                .count(),
            1,
            "a second induction must not consume facts predating the first cursor"
        );
        assert!(verify_mir_program(&program).is_ok());
    }
}

#[test]
fn loop_address_strength_rejects_call_crossing_pointer_recurrence() {
    let mut locals = Arena::new();
    let i = push_i32_local(&mut locals, "i");
    let sum = push_i32_local(&mut locals, "sum");
    let cmp = push_temp_i32_local(&mut locals, "cmp");
    let pair = push_temp_i32_local(&mut locals, "pair");
    let value = push_temp_i32_local(&mut locals, "value");
    let next = push_temp_i32_local(&mut locals, "next");
    let callee = SymbolId::from_raw(1);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![assign_i32(i, 0), assign_i32(sum, 0)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(cmp),
            rvalue: binary_i32(MirBinaryOp::Lt, copy_local(i), const_i32(100)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(cmp),
            false_target: BasicBlockId::from_raw(4),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(pair),
                rvalue: binary_i32(
                    MirBinaryOp::Add,
                    copy_place(indexed_global_place(i)),
                    copy_place(indexed_global_place(i)),
                ),
            },
            Statement::Assign {
                place: Place::Local(value),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(sum), copy_local(pair)),
            },
            Statement::Assign {
                place: Place::Local(sum),
                rvalue: Rvalue::Use(copy_local(value)),
            },
        ],
        terminator: Terminator::Call {
            callee,
            args: Vec::new(),
            destination: None,
            target: BasicBlockId::from_raw(3),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(next),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(i), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(i),
                rvalue: Rvalue::Use(copy_local(next)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(sum))),
    });
    let mut program = program_with_main(locals, blocks);

    let mut pass = LoopStrengthReduce;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert!(
        program.functions[0]
            .locals
            .iter()
            .all(|(_, local)| local.name.as_deref() != Some("idx.ptr"))
    );
}

#[test]
fn loop_address_strength_reduces_invariant_prefixed_index() {
    let mut locals = Arena::new();
    let j = push_i32_local(&mut locals, "j");
    let row = push_i32_local(&mut locals, "row");
    let idx = push_temp_i32_local(&mut locals, "idx");
    let sum = push_i32_local(&mut locals, "sum");
    let cmp = push_temp_i32_local(&mut locals, "cmp");
    let value = push_temp_i32_local(&mut locals, "value");
    let next = push_temp_i32_local(&mut locals, "next");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![assign_i32(j, 0), assign_i32(row, 128), assign_i32(sum, 0)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(cmp),
            rvalue: binary_i32(MirBinaryOp::Lt, copy_local(j), const_i32(8)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(cmp),
            false_target: BasicBlockId::from_raw(3),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(idx),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(row), copy_local(j)),
            },
            Statement::Assign {
                place: Place::Local(value),
                rvalue: binary_i32(
                    MirBinaryOp::Add,
                    copy_place(indexed_global_place(idx)),
                    copy_place(indexed_global_place(idx)),
                ),
            },
            Statement::Assign {
                place: Place::Local(sum),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(sum), copy_local(value)),
            },
            Statement::Assign {
                place: Place::Local(next),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(j), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(j),
                rvalue: Rvalue::Use(copy_local(next)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(sum))),
    });
    let mut program = program_with_main(locals, blocks);

    let mut pass = LoopStrengthReduce;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    let ptr = match function
        .locals
        .iter()
        .find_map(|(id, local)| (local.name.as_deref() == Some("idx.ptr")).then_some(id))
    {
        Some(ptr) => ptr,
        None => panic!("missing idx.ptr local"),
    };
    let preheader = test_block(function, 0);
    assert!(preheader.statements.iter().any(|statement| {
        matches!(
            statement,
            Statement::Assign {
                place: Place::Local(local),
                rvalue: Rvalue::AddressOf(Place::Index {
                    base,
                    ..
                }),
            } if *local == ptr
                && matches!(
                    base.as_ref(),
                    Place::Index {
                        index: Operand::Copy(prefix),
                        ..
                    } if prefix.as_ref() == &Place::Local(row)
                )
        )
    }));
    let body = test_block(function, 2);
    assert!(body.statements.iter().any(|statement| {
        let Statement::Assign {
            rvalue: Rvalue::Binary { lhs, rhs, .. },
            ..
        } = statement
        else {
            return false;
        };
        operand_is_deref(lhs, ptr) || operand_is_deref(rhs, ptr)
    }));
}

#[test]
fn loop_address_strength_reduces_nested_invariant_suffix_index() {
    let mut program = match build_mir(
        r#"
        int A[1024][1024];
        int C[1024][1024];

        int main() {
            int n = getint();
            int i = 0;
            while (i < n) {
                int j = 0;
                while (j < n) {
                    int k = 0;
                    int sum = 0;
                    while (k < n) {
                        sum = sum + C[i][k] * A[k][j];
                        k = k + 1;
                    }
                    A[i][j] = sum;
                    j = j + 1;
                }
                i = i + 1;
            }
            return A[0][0];
        }
        "#,
    ) {
        Ok(program) => program,
        Err(err) => panic!("{err}"),
    };
    if let Err(err) = run_o1_passes(&mut program) {
        panic!("{err}");
    }

    let function = function_named(&program, "main");
    let has_strided_direct_cursor = function.locals.iter().any(|(ptr, local)| {
        local.name.as_deref() == Some("idx.ptr")
            && function.blocks.iter().any(|(_, block)| {
                block
                    .statements
                    .iter()
                    .any(|statement| statement_multiplies_direct_deref(statement, ptr))
            })
            && function.blocks.iter().any(|(_, block)| {
                block
                    .statements
                    .iter()
                    .any(|statement| statement_advances_cursor_by_stride(statement, ptr, 1024))
            })
    });
    assert!(
        has_strided_direct_cursor,
        "A[k][j] should become a direct cursor advanced by the row stride"
    );
    let has_stride_one_nested_cowalker = function.locals.iter().any(|(ptr, local)| {
        local.name.as_deref() == Some("idx.ptr")
            && function.blocks.iter().any(|(_, block)| {
                block
                    .statements
                    .iter()
                    .any(|statement| statement_uses_deref(statement, ptr))
            })
            && function.blocks.iter().any(|(_, block)| {
                block
                    .statements
                    .iter()
                    .any(|statement| statement_advances_cursor_by_stride(statement, ptr, 1))
            })
    });
    // The independently profitable A[k][j] row cursor bounds the extra live
    // range, so C[i][k] should co-walk by one element instead of rebuilding
    // its nested address on every k iteration. Scalar cleanup may materialize
    // the dereference before the multiply, so the invariant is cursor use and
    // advancement rather than a particular consumer statement shape.
    assert!(
        has_stride_one_nested_cowalker,
        "C[i][k] should become the unique stride-one nested co-walker"
    );
}

#[test]
fn loop_address_strength_rejects_loop_defined_deref_base() {
    let mut locals = Arena::new();
    let i = push_i32_local(&mut locals, "i");
    let sum = push_i32_local(&mut locals, "sum");
    let ptr = push_temp_pointer_local(&mut locals, "ptr");
    let cmp = push_temp_i32_local(&mut locals, "cmp");
    let value = push_temp_i32_local(&mut locals, "value");
    let next = push_temp_i32_local(&mut locals, "next");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![assign_i32(i, 0), assign_i32(sum, 0)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(cmp),
            rvalue: binary_i32(MirBinaryOp::Lt, copy_local(i), const_i32(100)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(cmp),
            false_target: BasicBlockId::from_raw(3),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(ptr),
                rvalue: Rvalue::AddressOf(Place::Global(SymbolId::from_raw(1))),
            },
            Statement::Assign {
                place: Place::Local(value),
                rvalue: binary_i32(
                    MirBinaryOp::Add,
                    copy_local(sum),
                    copy_place(Place::Index {
                        base: Box::new(Place::Deref(ptr)),
                        index: copy_local(i),
                        stride: 1,
                        element: ScalarType::I32,
                    }),
                ),
            },
            Statement::Assign {
                place: Place::Local(sum),
                rvalue: Rvalue::Use(copy_local(value)),
            },
            Statement::Assign {
                place: Place::Local(next),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(i), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(i),
                rvalue: Rvalue::Use(copy_local(next)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(sum))),
    });
    let mut program = program_with_main(locals, blocks);

    let mut pass = LoopStrengthReduce;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    assert!(
        !function
            .locals
            .iter()
            .any(|(_, local)| local.name.as_deref() == Some("idx.ptr"))
    );
}

#[test]
fn loop_carried_store_forwarding_carries_previous_store_value() {
    let (mut program, ids) = loop_carried_store_forwarding_program(false, 0, 1);
    let mut pass = LoopCarriedStoreForwarding;
    let mut ctx = MirPassContext::default();

    if let Err(error) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{error}");
    }

    let function = &program.functions[0];
    let carry = local_named(function, "loop.carry");
    let preheader = test_block(function, 0);
    let body = test_block(function, 2);
    let seed = test_block(function, 4);

    assert!(matches!(
        preheader.terminator,
        Terminator::SwitchBool {
            false_target,
            true_target,
            ..
        } if false_target == BasicBlockId::from_raw(3)
            && true_target == BasicBlockId::from_raw(4)
    ));
    assert!(
        matches!(seed.terminator, Terminator::Goto(target) if target == BasicBlockId::from_raw(2))
    );
    assert!(matches!(
        seed.statements.as_slice(),
        [Statement::Assign {
            place: Place::Local(local),
            rvalue: Rvalue::Use(operand),
        }] if *local == carry
            && operand_is_index_from_deref(operand, ids.pointer, ids.read_offset)
    ));
    assert!(
        !body
            .statements
            .iter()
            .any(|statement| { statement_uses_exact_deref_offset(statement, ids.pointer, -1) })
    );
    assert!(body.statements.iter().any(|statement| {
        matches!(
            statement,
            Statement::Assign {
                place: Place::Local(local),
                rvalue: Rvalue::Use(value),
            } if *local == carry && operand_is_local(value, ids.stored_value)
        )
    }));
    assert_eq!(
        ctx.stats
            .counter("loop-carried-store-forwarding", "rewrites"),
        1
    );
    assert!(verify_mir_program(&program).is_ok());
}

#[test]
fn loop_carried_store_forwarding_uses_affine_stream_distance() {
    let (mut program, ids) = loop_carried_store_forwarding_program(false, 0, 2);
    let mut context = MirPassContext::default();

    LoopCarriedStoreForwarding
        .run_with_context(&mut program, &mut context)
        .unwrap_or_else(|error| panic!("{error}"));

    let carry = local_named(&program.functions[0], "loop.carry");
    assert!(matches!(
        test_block(&program.functions[0], 4).statements.as_slice(),
        [Statement::Assign {
            place: Place::Local(local),
            rvalue: Rvalue::Use(operand),
        }] if *local == carry
            && operand_is_index_from_deref(operand, ids.pointer, ids.read_offset)
    ));
    assert_eq!(
        context
            .stats
            .counter("loop-carried-store-forwarding", "rewrites"),
        1
    );
    assert!(verify_mir_program(&program).is_ok());
}

#[test]
fn loop_carried_store_forwarding_rejects_may_alias_write() {
    let (mut program, _) = loop_carried_store_forwarding_program(true, 0, 1);
    let before = format!("{:#?}", program.functions[0].blocks);
    let mut pass = LoopCarriedStoreForwarding;
    let mut ctx = MirPassContext::default();

    if let Err(error) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{error}");
    }

    assert_eq!(format!("{:#?}", program.functions[0].blocks), before);
    assert_eq!(
        ctx.stats
            .counter("loop-carried-store-forwarding", "rejected_alias"),
        1
    );
    assert_eq!(
        ctx.stats
            .counter("loop-carried-store-forwarding", "rewrites"),
        0
    );
    assert!(verify_mir_program(&program).is_ok());
}

#[test]
fn loop_carried_store_forwarding_rejects_integer_pressure() {
    let (mut program, _) = loop_carried_store_forwarding_program(false, 20, 1);
    let mut pass = LoopCarriedStoreForwarding;
    let mut ctx = MirPassContext::default();

    if let Err(error) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{error}");
    }

    assert!(
        program.functions[0]
            .locals
            .iter()
            .all(|(_, local)| local.name.as_deref() != Some("loop.carry"))
    );
    assert_eq!(
        ctx.stats
            .counter("loop-carried-store-forwarding", "rejected_pressure"),
        1
    );
    assert_eq!(
        ctx.stats
            .counter("loop-carried-store-forwarding", "rewrites"),
        0
    );
    assert!(verify_mir_program(&program).is_ok());
}

fn exact_trip_unroll_candidate_program(
    trip_count: i32,
    extra_statements: usize,
) -> (MirProgram, LocalId, LocalId, usize) {
    let mut locals = Arena::new();
    let induction = push_i32_local(&mut locals, "i");
    let sum = push_i32_local(&mut locals, "sum");
    let condition = push_temp_i32_local(&mut locals, "condition");
    let pointer = push_temp_pointer_local(&mut locals, "pointer");
    let loaded = push_temp_i32_local(&mut locals, "loaded");
    let next_sum = push_temp_i32_local(&mut locals, "next_sum");
    let next_induction = push_temp_i32_local(&mut locals, "next_induction");
    let noise = (0..extra_statements)
        .map(|index| push_temp_i32_local(&mut locals, &format!("noise_{index}")))
        .collect::<Vec<_>>();

    let mut body = vec![
        Statement::Assign {
            place: Place::Local(loaded),
            rvalue: Rvalue::Load(Place::Deref(pointer)),
        },
        Statement::Assign {
            place: Place::Local(next_sum),
            rvalue: binary_i32(MirBinaryOp::Add, copy_local(sum), copy_local(loaded)),
        },
        Statement::Assign {
            place: Place::Local(sum),
            rvalue: Rvalue::Use(copy_local(next_sum)),
        },
    ];
    body.extend(
        noise
            .into_iter()
            .enumerate()
            .map(|(index, local)| Statement::Assign {
                place: Place::Local(local),
                rvalue: binary_i32(
                    MirBinaryOp::Add,
                    copy_local(induction),
                    const_i32(index as i32),
                ),
            }),
    );
    body.extend([
        Statement::Assign {
            place: Place::Local(next_induction),
            rvalue: binary_i32(MirBinaryOp::Add, copy_local(induction), const_i32(1)),
        },
        Statement::Assign {
            place: Place::Local(induction),
            rvalue: Rvalue::Use(copy_local(next_induction)),
        },
    ]);
    let body_statements = body.len();

    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements: vec![assign_i32(induction, 0), assign_i32(sum, 0)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(condition),
            rvalue: binary_i32(
                MirBinaryOp::Lt,
                copy_local(induction),
                const_i32(trip_count),
            ),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(condition),
            false_target: BasicBlockId::from_raw(3),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: body,
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(sum),
            rvalue: binary_i32(
                MirBinaryOp::Add,
                copy_local(induction),
                copy_local(condition),
            ),
        }],
        terminator: Terminator::Return(Some(copy_local(sum))),
    });

    (
        program_with_main(locals, blocks),
        induction,
        condition,
        body_statements,
    )
}

#[test]
fn simple_loop_unroll_keeps_dynamic_trip_loop_scalar_in_o1() {
    let mut program = match build_mir(
        r#"
        int values[16];
        int main() {
            int n = getint();
            int i = 0;
            int sum = 0;
            while (i < n) {
                sum = sum + values[i];
                i = i + 1;
            }
            return sum;
        }
        "#,
    ) {
        Ok(program) => program,
        Err(error) => panic!("failed to build unroll fixture: {error}"),
    };
    if let Err(error) = run_o1_passes(&mut program) {
        panic!("O1 failed for simple-unroll fixture: {error}");
    }

    let function = &program.functions[0];
    assert!(!function.locals.iter().any(|(_, declaration)| {
        declaration
            .name
            .as_deref()
            .is_some_and(|name| name.starts_with(".unroll."))
    }));
    if let Err(error) = verify_mir_program(&program) {
        panic!("invalid MIR after simple loop unroll: {error}");
    }
}

#[test]
fn simple_loop_unroll_preserves_runtime_guard_live_out_on_scalar_loop() {
    let (mut program, _, condition, _) = exact_trip_unroll_candidate_program(8, 0);
    let bound = push_param_i32_local(&mut program.functions[0].locals, "bound");
    let Some(Statement::Assign {
        rvalue: Rvalue::Binary { rhs, .. },
        ..
    }) = test_block_mut(&mut program.functions[0], 1)
        .statements
        .first_mut()
    else {
        panic!("missing runtime counted-loop comparison");
    };
    *rhs = copy_local(bound);

    let mut pass = SimpleLoopUnroll;
    let mut ctx = MirPassContext::default();
    let original_blocks = program.functions[0].blocks.len();
    if let Err(error) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("runtime scalar-loop preservation failed: {error}");
    }

    assert_eq!(ctx.stats.counter("simple-loop-unroll", "loops_unrolled"), 0);
    assert_eq!(program.functions[0].blocks.len(), original_blocks);
    assert!(matches!(
        test_block(&program.functions[0], 1).terminator,
        Terminator::SwitchBool { ref discr, .. } if operand_is_local(discr, condition)
    ));
    if let Err(error) = verify_mir_program(&program) {
        panic!("invalid MIR after repairing runtime guard live-out: {error}");
    }
}

#[test]
fn simple_loop_unroll_accepts_address_taken_unclobbered_bound() {
    let (mut program, _, _, _) = exact_trip_unroll_candidate_program(5, 0);
    let function = &mut program.functions[0];
    let bound = push_i32_local(&mut function.locals, "bound");
    let bound_address = push_temp_pointer_local(&mut function.locals, "bound.addr");
    test_block_mut(function, 0).statements.extend([
        assign_i32(bound, 5),
        Statement::Assign {
            place: Place::Local(bound_address),
            rvalue: Rvalue::AddressOf(Place::Local(bound)),
        },
    ]);
    let Some(Statement::Assign {
        rvalue: Rvalue::Binary { rhs, .. },
        ..
    }) = test_block_mut(function, 1).statements.first_mut()
    else {
        panic!("missing counted-loop comparison");
    };
    *rhs = copy_local(bound);
    if let Err(error) = verify_mir_program(&program) {
        panic!("invalid address-taken stable-bound fixture: {error}");
    }

    let mut pass = SimpleLoopUnroll;
    let mut ctx = MirPassContext::default();
    if let Err(error) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("address-taken stable-bound unroll failed: {error}");
    }

    assert_eq!(ctx.stats.counter("simple-loop-unroll", "full_unrolls"), 1);
    assert_eq!(ctx.stats.counter("simple-loop-unroll", "loops_unrolled"), 1);
    if let Err(error) = verify_mir_program(&program) {
        panic!("invalid MIR after address-taken stable-bound unroll: {error}");
    }
}

#[test]
fn simple_loop_unroll_rejects_alias_store_clobbered_bound() {
    let (mut program, _, _, _) = exact_trip_unroll_candidate_program(5, 0);
    let function = &mut program.functions[0];
    let bound = push_i32_local(&mut function.locals, "bound");
    let bound_address = push_temp_pointer_local(&mut function.locals, "bound.addr");
    test_block_mut(function, 0).statements.extend([
        assign_i32(bound, 5),
        Statement::Assign {
            place: Place::Local(bound_address),
            rvalue: Rvalue::AddressOf(Place::Local(bound)),
        },
    ]);
    let Some(Statement::Assign {
        rvalue: Rvalue::Binary { rhs, .. },
        ..
    }) = test_block_mut(function, 1).statements.first_mut()
    else {
        panic!("missing counted-loop comparison");
    };
    *rhs = copy_local(bound);
    test_block_mut(function, 2).statements.insert(
        0,
        Statement::Store {
            address: copy_local(bound_address),
            value: const_i32(0),
            ty: ScalarType::I32,
        },
    );
    if let Err(error) = verify_mir_program(&program) {
        panic!("invalid address-taken bound fixture: {error}");
    }

    let original_blocks = program.functions[0].blocks.len();
    let mut pass = SimpleLoopUnroll;
    let mut ctx = MirPassContext::default();
    if let Err(error) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("address-taken bound rejection failed: {error}");
    }

    assert_eq!(ctx.stats.counter("simple-loop-unroll", "loops_unrolled"), 0);
    assert_eq!(program.functions[0].blocks.len(), original_blocks);
    if let Err(error) = verify_mir_program(&program) {
        panic!("invalid MIR after address-taken bound rejection: {error}");
    }
}

#[test]
fn simple_loop_unroll_rejects_consuming_header_bound() {
    let (mut program, _, condition, _) = exact_trip_unroll_candidate_program(5, 0);
    let function = &mut program.functions[0];
    let bound = push_i32_local(&mut function.locals, "bound");
    test_block_mut(function, 0)
        .statements
        .push(assign_i32(bound, 5));
    let Some(Statement::Assign {
        rvalue: Rvalue::Binary { rhs, .. },
        ..
    }) = test_block_mut(function, 1).statements.first_mut()
    else {
        panic!("missing counted-loop comparison");
    };
    *rhs = Operand::Move(Box::new(Place::Local(bound)));

    let mut pass = SimpleLoopUnroll;
    let mut ctx = MirPassContext::default();
    if let Err(error) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("consuming-bound rejection failed: {error}");
    }

    assert_eq!(ctx.stats.counter("simple-loop-unroll", "loops_unrolled"), 0);
    assert!(matches!(
        test_block(&program.functions[0], 1).statements.first(),
        Some(Statement::Assign {
            place: Place::Local(local),
            rvalue: Rvalue::Binary {
                rhs: Operand::Move(place),
                ..
            },
        }) if *local == condition && place.as_ref() == &Place::Local(bound)
    ));
}

#[test]
fn simple_loop_unroll_keeps_unknown_binary_noise_when_eliminating_single_trip_loop() {
    let (mut program, _, _, _) = exact_trip_unroll_candidate_program(1, 0);
    let invalid = program.functions[0].locals.push(LocalDecl {
        name: Some("invalid_float_remainder".to_string()),
        ty: MirType::F32,
        object: None,
        kind: LocalKind::Temp,
    });
    test_block_mut(&mut program.functions[0], 2)
        .statements
        .insert(
            0,
            Statement::Assign {
                place: Place::Local(invalid),
                rvalue: Rvalue::Binary {
                    op: MirBinaryOp::Rem,
                    lhs: Operand::Const(ConstValue::F32(5.0f32.to_bits())),
                    rhs: Operand::Const(ConstValue::F32(2.0f32.to_bits())),
                    ty: ScalarType::F32,
                },
            },
        );

    let mut pass = SimpleLoopUnroll;
    let mut ctx = MirPassContext::default();
    if let Err(error) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("single-trip unknown binary preservation failed: {error}");
    }

    assert_eq!(ctx.stats.counter("simple-loop-unroll", "loops_unrolled"), 1);
    assert!(program.functions[0].blocks.iter().any(|(_, block)| {
        block.statements.iter().any(|statement| {
            matches!(
                statement,
                Statement::Assign {
                    rvalue: Rvalue::Binary {
                        op: MirBinaryOp::Rem,
                        ty: ScalarType::F32,
                        ..
                    },
                    ..
                }
            )
        })
    }));
}

#[test]
fn simple_loop_unroll_keeps_memory_indexed_address_noise_when_eliminating_single_trip_loop() {
    let (mut program, _, _, _) = exact_trip_unroll_candidate_program(1, 0);
    let array = push_i32_array_local(&mut program.functions[0].locals, "array", 4);
    let index_pointer = push_temp_pointer_local(&mut program.functions[0].locals, "index_pointer");
    let plain_address = push_temp_pointer_local(&mut program.functions[0].locals, "plain_address");
    let indexed_address =
        push_temp_pointer_local(&mut program.functions[0].locals, "indexed_address");
    let indexed_place = Place::Index {
        base: Box::new(Place::Local(array)),
        index: Operand::Copy(Box::new(Place::Deref(index_pointer))),
        stride: 1,
        element: ScalarType::I32,
    };
    test_block_mut(&mut program.functions[0], 2)
        .statements
        .insert(
            0,
            Statement::Assign {
                place: Place::Local(plain_address),
                rvalue: Rvalue::AddressOf(Place::Local(array)),
            },
        );
    test_block_mut(&mut program.functions[0], 2)
        .statements
        .insert(
            1,
            Statement::Assign {
                place: Place::Local(indexed_address),
                rvalue: Rvalue::AddressOf(indexed_place),
            },
        );

    let mut pass = SimpleLoopUnroll;
    let mut ctx = MirPassContext::default();
    if let Err(error) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("single-trip address noise preservation failed: {error}");
    }

    assert_eq!(ctx.stats.counter("simple-loop-unroll", "loops_unrolled"), 1);
    assert!(program.functions[0].blocks.iter().any(|(_, block)| {
        block.statements.iter().any(|statement| {
            matches!(
                statement,
                Statement::Assign {
                    place: Place::Local(local),
                    rvalue: Rvalue::AddressOf(Place::Index { .. }),
                } if *local == indexed_address
            )
        })
    }));
    assert!(program.functions[0].blocks.iter().any(|(_, block)| {
        block.statements.iter().any(|statement| {
            matches!(
                statement,
                Statement::Assign {
                    place: Place::Local(local),
                    rvalue: Rvalue::AddressOf(Place::Local(local_array)),
                } if *local == plain_address && *local_array == array
            )
        })
    }));
    if let Err(error) = verify_mir_program(&program) {
        panic!("invalid MIR after address noise preservation: {error}");
    }
}

#[test]
fn simple_loop_unroll_fully_unrolls_exact_five_trip_loop_and_restores_live_outs() {
    let (mut program, induction, condition, body_statements) =
        exact_trip_unroll_candidate_program(5, 0);
    let mut pass = SimpleLoopUnroll;
    let mut ctx = MirPassContext::default();
    if let Err(error) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("exact-trip full unroll failed: {error}");
    }

    assert_eq!(ctx.stats.counter("simple-loop-unroll", "full_unrolls"), 1);
    let header = test_block(&program.functions[0], 1);
    assert_eq!(
        header.statements.len(),
        body_statements * 5 + 1,
        "five bodies plus the original false guard value must remain"
    );
    assert_eq!(
        header
            .statements
            .iter()
            .filter(|statement| {
                matches!(
                    statement,
                    Statement::Assign {
                        place: Place::Local(local),
                        ..
                    } if *local == induction
                )
            })
            .count(),
        5,
        "the final cloned increment must leave the induction at five"
    );
    assert_eq!(
        header.statements.last(),
        Some(&Statement::Assign {
            place: Place::Local(condition),
            rvalue: Rvalue::Use(const_i32(0)),
        })
    );
    assert!(matches!(
        header.terminator,
        Terminator::Goto(target) if target == BasicBlockId::from_raw(3)
    ));
    assert!(test_block(&program.functions[0], 2).statements.is_empty());
    if let Err(error) = verify_mir_program(&program) {
        panic!("invalid MIR after exact-trip full unroll: {error}");
    }
}

#[test]
fn simple_loop_unroll_resolves_cross_block_bound_at_its_definition_point() {
    let (mut program, _, condition, body_statements) = exact_trip_unroll_candidate_program(5, 0);
    let function = &mut program.functions[0];
    let source = push_i32_local(&mut function.locals, "bound.source");
    let bound = push_i32_local(&mut function.locals, "bound");
    let new_entry = function.blocks.push(BasicBlock {
        statements: vec![
            assign_i32(source, 5),
            Statement::Assign {
                place: Place::Local(bound),
                rvalue: Rvalue::Use(copy_local(source)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(0)),
    });
    function.entry = new_entry;
    test_block_mut(function, 0)
        .statements
        .push(assign_i32(source, 1));
    let Some(Statement::Assign {
        rvalue: Rvalue::Binary { rhs, .. },
        ..
    }) = test_block_mut(function, 1).statements.first_mut()
    else {
        panic!("missing counted-loop comparison");
    };
    *rhs = copy_local(bound);

    let mut pass = SimpleLoopUnroll;
    let mut ctx = MirPassContext::default();
    if let Err(error) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("cross-block bound unroll failed: {error}");
    }

    assert_eq!(ctx.stats.counter("simple-loop-unroll", "full_unrolls"), 1);
    assert_eq!(
        test_block(&program.functions[0], 1).statements.len(),
        body_statements * 5 + 1,
        "the copied bound observes source=5 before the later source=1 definition"
    );
    assert_eq!(
        test_block(&program.functions[0], 1).statements.last(),
        Some(&Statement::Assign {
            place: Place::Local(condition),
            rvalue: Rvalue::Use(const_i32(0)),
        })
    );
    if let Err(error) = verify_mir_program(&program) {
        panic!("invalid MIR after cross-block bound unroll: {error}");
    }
}

#[test]
fn simple_loop_unroll_eliminates_large_exact_single_trip_loop_without_cloning() {
    let (mut program, _, _, body_statements) = exact_trip_unroll_candidate_program(1, 32);
    let bound = push_i32_local(&mut program.functions[0].locals, "bound");
    test_block_mut(&mut program.functions[0], 0)
        .statements
        .push(assign_i32(bound, 1));
    let Some(Statement::Assign {
        rvalue: Rvalue::Binary { rhs, .. },
        ..
    }) = test_block_mut(&mut program.functions[0], 1)
        .statements
        .first_mut()
    else {
        panic!("missing counted-loop comparison");
    };
    *rhs = copy_local(bound);
    assert!(body_statements > 14);
    let mut pass = SimpleLoopUnroll;
    let mut ctx = MirPassContext::default();
    if let Err(error) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("large single-trip loop elimination failed: {error}");
    }

    assert_eq!(ctx.stats.counter("simple-loop-unroll", "full_unrolls"), 1);
    let header = test_block(&program.functions[0], 1);
    assert_eq!(
        header.statements.len(),
        body_statements + 1,
        "the body must move once and retain the final false guard value"
    );
    assert!(matches!(
        header.terminator,
        Terminator::Goto(target) if target == BasicBlockId::from_raw(3)
    ));
    assert!(test_block(&program.functions[0], 2).statements.is_empty());
    if let Err(error) = verify_mir_program(&program) {
        panic!("invalid MIR after large single-trip loop elimination: {error}");
    }
}

#[test]
fn simple_loop_unroll_preserves_zero_trip_entry_outputs() {
    let (mut program, induction, condition, _) = exact_trip_unroll_candidate_program(0, 0);
    let mut pass = SimpleLoopUnroll;
    let mut ctx = MirPassContext::default();
    if let Err(error) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("zero-trip full unroll failed: {error}");
    }

    assert_eq!(ctx.stats.counter("simple-loop-unroll", "full_unrolls"), 1);
    let header = test_block(&program.functions[0], 1);
    assert_eq!(
        header.statements,
        vec![Statement::Assign {
            place: Place::Local(condition),
            rvalue: Rvalue::Use(const_i32(0)),
        }]
    );
    assert!(
        header
            .statements
            .iter()
            .all(|statement| !matches!(statement, Statement::Assign {
            place: Place::Local(local),
            ..
        } if *local == induction))
    );
    if let Err(error) = verify_mir_program(&program) {
        panic!("invalid MIR after zero-trip full unroll: {error}");
    }
}

#[test]
fn simple_loop_unroll_rejects_over_limit_or_observable_guard_full_unroll() {
    let (mut program, _, _, _) = exact_trip_unroll_candidate_program(6, 0);
    let mut pass = SimpleLoopUnroll;
    let mut ctx = MirPassContext::default();
    if let Err(error) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("over-limit scalar fallback failed: {error}");
    }

    assert_eq!(ctx.stats.counter("simple-loop-unroll", "full_unrolls"), 0);
    assert_eq!(
        ctx.stats
            .counter("simple-loop-unroll", "rejected_full_unroll_trip_count"),
        1
    );
    assert_eq!(ctx.stats.counter("simple-loop-unroll", "loops_unrolled"), 0);
    assert!(!program.functions[0].locals.iter().any(|(_, local)| {
        local
            .name
            .as_deref()
            .is_some_and(|name| name.starts_with(".unroll."))
    }));

    let (mut observable, _, condition, _) = exact_trip_unroll_candidate_program(5, 0);
    let pointer = observable.functions[0]
        .locals
        .iter()
        .find_map(|(local, declaration)| {
            (declaration.name.as_deref() == Some("pointer")).then_some(local)
        })
        .unwrap_or_else(|| panic!("missing pointer fixture local"));
    test_block_mut(&mut observable.functions[0], 0)
        .statements
        .push(Statement::Assign {
            place: Place::Local(pointer),
            rvalue: Rvalue::AddressOf(Place::Local(condition)),
        });
    let mut ctx = MirPassContext::default();
    if let Err(error) = pass.run_with_context(&mut observable, &mut ctx) {
        panic!("observable-guard fallback failed: {error}");
    }
    assert_eq!(ctx.stats.counter("simple-loop-unroll", "full_unrolls"), 0);
    assert_eq!(
        ctx.stats
            .counter("simple-loop-unroll", "rejected_legality_or_shape"),
        1
    );
}

#[test]
fn simple_loop_unroll_keeps_scalar_loop_above_full_statement_budget() {
    let (mut program, _, _, body_statements) = exact_trip_unroll_candidate_program(5, 6);
    assert_eq!(body_statements, 11);
    let mut pass = SimpleLoopUnroll;
    let mut ctx = MirPassContext::default();
    if let Err(error) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("statement-budget scalar fallback failed: {error}");
    }

    assert_eq!(ctx.stats.counter("simple-loop-unroll", "full_unrolls"), 0);
    assert_eq!(
        ctx.stats.counter(
            "simple-loop-unroll",
            "rejected_full_unroll_statement_budget"
        ),
        1
    );
    assert_eq!(ctx.stats.counter("simple-loop-unroll", "loops_unrolled"), 0);
    assert!(!program.functions[0].locals.iter().any(|(_, local)| {
        local
            .name
            .as_deref()
            .is_some_and(|name| name.starts_with(".unroll."))
    }));
}

#[test]
fn simple_loop_unroll_rejects_loop_with_call() {
    let mut program = match build_mir(
        r#"
        int main() {
            int n = getint();
            int i = 0;
            int sum = 0;
            while (i < n) {
                sum = sum + getint();
                i = i + 1;
            }
            return sum;
        }
        "#,
    ) {
        Ok(program) => program,
        Err(error) => panic!("failed to build call-loop fixture: {error}"),
    };
    if let Err(error) = run_o1_passes(&mut program) {
        panic!("O1 failed for call-loop fixture: {error}");
    }

    assert!(!program.functions[0].locals.iter().any(|(_, local)| {
        local
            .name
            .as_deref()
            .is_some_and(|name| name.starts_with(".unroll."))
    }));
    if let Err(error) = verify_mir_program(&program) {
        panic!("invalid MIR after rejecting call loop: {error}");
    }
}

#[test]
fn scalar_canonicalization_rewrites_basic_i32_identities() {
    let mut locals = Arena::new();
    let x = push_i32_local(&mut locals, "x");
    let add = push_temp_i32_local(&mut locals, "add");
    let mul = push_temp_i32_local(&mut locals, "mul");
    let eq = push_temp_i32_local(&mut locals, "eq");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(add),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(x), const_i32(0)),
            },
            Statement::Assign {
                place: Place::Local(mul),
                rvalue: binary_i32(MirBinaryOp::Mul, copy_local(x), const_i32(0)),
            },
            Statement::Assign {
                place: Place::Local(eq),
                rvalue: binary_i32(MirBinaryOp::Eq, copy_local(x), copy_local(x)),
            },
        ],
        terminator: Terminator::Return(Some(copy_local(add))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = ScalarCanonicalization;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let block = test_block(&program.functions[0], 0);
    assert_eq!(
        block.statements[0],
        Statement::Assign {
            place: Place::Local(add),
            rvalue: Rvalue::Use(copy_local(x)),
        }
    );
    assert_eq!(block.statements[1], assign_i32(mul, 0));
    assert_eq!(block.statements[2], assign_i32(eq, 1));
}

#[test]
fn scalar_canonicalization_preserves_move_consumption() {
    let mut locals = Arena::new();
    let source = push_i32_local(&mut locals, "source");
    let destination = push_temp_i32_local(&mut locals, "destination");
    let mut blocks = Arena::new();
    let original = Rvalue::Binary {
        op: MirBinaryOp::Mul,
        lhs: Operand::Move(Box::new(Place::Local(source))),
        rhs: const_i32(0),
        ty: ScalarType::I32,
    };

    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(destination),
            rvalue: original.clone(),
        }],
        terminator: Terminator::Return(Some(copy_local(destination))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = ScalarCanonicalization;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert_eq!(
        test_block(&program.functions[0], 0).statements[0],
        Statement::Assign {
            place: Place::Local(destination),
            rvalue: original,
        },
        "algebraic folding must not erase a consuming operand"
    );
}

#[test]
fn scalar_canonicalization_does_not_expand_move_bearing_definition() {
    let mut locals = Arena::new();
    let source = push_i32_local(&mut locals, "source");
    let masked = push_temp_i32_local(&mut locals, "masked");
    let result = push_temp_i32_local(&mut locals, "result");
    let original = binary_i32(MirBinaryOp::BitAnd, copy_local(masked), const_i32(7));
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(masked),
                rvalue: binary_i32(
                    MirBinaryOp::BitAnd,
                    Operand::Move(Box::new(Place::Local(source))),
                    const_i32(15),
                ),
            },
            Statement::Assign {
                place: Place::Local(result),
                rvalue: original.clone(),
            },
        ],
        terminator: Terminator::Return(Some(copy_local(result))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = ScalarCanonicalization;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert_eq!(
        test_block(&program.functions[0], 0).statements[1],
        Statement::Assign {
            place: Place::Local(result),
            rvalue: original,
        },
        "expanding the prior definition would consume source a second time"
    );
}

#[test]
fn scalar_canonicalization_rewrites_identity_rules() {
    let mut locals = Arena::new();
    let x = push_i32_local(&mut locals, "x");
    let add = push_temp_i32_local(&mut locals, "add");
    let mul = push_temp_i32_local(&mut locals, "mul");
    let and = push_temp_i32_local(&mut locals, "and");
    let xor = push_temp_i32_local(&mut locals, "xor");
    let shift = push_temp_i32_local(&mut locals, "shift");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(add),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(x), const_i32(0)),
            },
            Statement::Assign {
                place: Place::Local(mul),
                rvalue: binary_i32(MirBinaryOp::Mul, const_i32(1), copy_local(add)),
            },
            Statement::Assign {
                place: Place::Local(and),
                rvalue: binary_i32(MirBinaryOp::BitAnd, copy_local(mul), const_i32(0)),
            },
            Statement::Assign {
                place: Place::Local(xor),
                rvalue: binary_i32(MirBinaryOp::BitXor, copy_local(x), copy_local(x)),
            },
            Statement::Assign {
                place: Place::Local(shift),
                rvalue: binary_i32(MirBinaryOp::Shl, copy_local(xor), const_i32(0)),
            },
        ],
        terminator: Terminator::Return(Some(copy_local(shift))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = ScalarCanonicalization;
    let mut ctx = MirPassContext::default();
    let preserved = match pass.run_with_context(&mut program, &mut ctx) {
        Ok(preserved) => preserved,
        Err(err) => panic!("{err}"),
    };

    assert!(matches!(preserved, PassOutcome::Functions(_)));
    assert!(preserved.changed());
    assert_eq!(ctx.stats.counter("scalar-canonicalization", "applied"), 5);
    assert_eq!(ctx.stats.counter("scalar-canonicalization", "add_zero"), 1);
    assert_eq!(ctx.stats.counter("scalar-canonicalization", "mul_one"), 1);
    assert_eq!(
        ctx.stats.counter("scalar-canonicalization", "bitand_zero"),
        1
    );
    assert_eq!(
        ctx.stats.counter("scalar-canonicalization", "bitxor_self"),
        1
    );
    assert_eq!(
        ctx.stats.counter("scalar-canonicalization", "shift_zero"),
        1
    );

    let block = test_block(&program.functions[0], 0);
    assert_eq!(
        block.statements[0],
        Statement::Assign {
            place: Place::Local(add),
            rvalue: Rvalue::Use(copy_local(x)),
        }
    );
    assert_eq!(
        block.statements[1],
        Statement::Assign {
            place: Place::Local(mul),
            rvalue: Rvalue::Use(copy_local(add)),
        }
    );
    assert_eq!(block.statements[2], assign_i32(and, 0));
    assert_eq!(block.statements[3], assign_i32(xor, 0));
    assert_eq!(
        block.statements[4],
        Statement::Assign {
            place: Place::Local(shift),
            rvalue: Rvalue::Use(copy_local(xor)),
        }
    );
}

#[test]
fn scalar_canonicalization_rejects_logical_not_xor_for_non_boolean_operands() {
    let mut locals = Arena::new();
    let lhs = push_i32_local(&mut locals, "lhs");
    let rhs = push_i32_local(&mut locals, "rhs");
    let either = push_temp_i32_local(&mut locals, "either");
    let both = push_temp_i32_local(&mut locals, "both");
    let not_both = push_temp_i32_local(&mut locals, "not_both");
    let result = push_temp_i32_local(&mut locals, "result");
    let original = binary_i32(
        MirBinaryOp::BitAnd,
        copy_local(either),
        copy_local(not_both),
    );
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(either),
                rvalue: binary_i32(MirBinaryOp::BitOr, copy_local(lhs), copy_local(rhs)),
            },
            Statement::Assign {
                place: Place::Local(both),
                rvalue: binary_i32(MirBinaryOp::BitAnd, copy_local(lhs), copy_local(rhs)),
            },
            Statement::Assign {
                place: Place::Local(not_both),
                rvalue: Rvalue::Unary {
                    op: MirUnaryOp::Not,
                    arg: copy_local(both),
                    ty: ScalarType::I32,
                },
            },
            Statement::Assign {
                place: Place::Local(result),
                rvalue: original.clone(),
            },
        ],
        terminator: Terminator::Return(Some(copy_local(result))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = ScalarCanonicalization;
    let mut ctx = MirPassContext::default();
    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    assert_eq!(
        ctx.stats
            .counter("scalar-canonicalization", "xor_from_or_and_not"),
        0
    );
    assert_eq!(
        test_block(&program.functions[0], 0).statements[3],
        Statement::Assign {
            place: Place::Local(result),
            rvalue: original,
        },
        "logical-not identity is false outside the boolean domain"
    );
}

#[test]
fn scalar_canonicalization_rewrites_logical_not_xor_for_proven_booleans() {
    let mut locals = Arena::new();
    let x = push_i32_local(&mut locals, "x");
    let y = push_i32_local(&mut locals, "y");
    let lhs = push_temp_i32_local(&mut locals, "lhs");
    let rhs = push_temp_i32_local(&mut locals, "rhs");
    let either = push_temp_i32_local(&mut locals, "either");
    let both = push_temp_i32_local(&mut locals, "both");
    let not_both = push_temp_i32_local(&mut locals, "not_both");
    let result = push_temp_i32_local(&mut locals, "result");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(lhs),
                rvalue: binary_i32(MirBinaryOp::Ne, copy_local(x), const_i32(0)),
            },
            Statement::Assign {
                place: Place::Local(rhs),
                rvalue: binary_i32(MirBinaryOp::Lt, copy_local(y), const_i32(0)),
            },
            Statement::Assign {
                place: Place::Local(either),
                rvalue: binary_i32(MirBinaryOp::BitOr, copy_local(lhs), copy_local(rhs)),
            },
            Statement::Assign {
                place: Place::Local(both),
                rvalue: binary_i32(MirBinaryOp::BitAnd, copy_local(lhs), copy_local(rhs)),
            },
            Statement::Assign {
                place: Place::Local(not_both),
                rvalue: Rvalue::Unary {
                    op: MirUnaryOp::Not,
                    arg: copy_local(both),
                    ty: ScalarType::I32,
                },
            },
            Statement::Assign {
                place: Place::Local(result),
                rvalue: binary_i32(
                    MirBinaryOp::BitAnd,
                    copy_local(either),
                    copy_local(not_both),
                ),
            },
        ],
        terminator: Terminator::Return(Some(copy_local(result))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = ScalarCanonicalization;
    let mut ctx = MirPassContext::default();
    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    assert_eq!(
        ctx.stats
            .counter("scalar-canonicalization", "xor_from_or_and_not"),
        1
    );
    assert_eq!(
        test_block(&program.functions[0], 0).statements[5],
        Statement::Assign {
            place: Place::Local(result),
            rvalue: binary_i32(MirBinaryOp::BitXor, copy_local(lhs), copy_local(rhs)),
        }
    );
}

#[test]
fn scalar_canonicalization_rewrites_const_side_condition_rules() {
    let mut locals = Arena::new();
    let x = push_i32_local(&mut locals, "x");
    let mul = push_temp_i32_local(&mut locals, "mul");
    let sh1 = push_temp_i32_local(&mut locals, "sh1");
    let sh2 = push_temp_i32_local(&mut locals, "sh2");
    let mask1 = push_temp_i32_local(&mut locals, "mask1");
    let mask2 = push_temp_i32_local(&mut locals, "mask2");
    let all_ones = push_temp_i32_local(&mut locals, "all_ones");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(mul),
                rvalue: binary_i32(MirBinaryOp::Mul, copy_local(x), const_i32(8)),
            },
            Statement::Assign {
                place: Place::Local(sh1),
                rvalue: binary_i32(MirBinaryOp::Shl, copy_local(x), const_i32(2)),
            },
            Statement::Assign {
                place: Place::Local(sh2),
                rvalue: binary_i32(MirBinaryOp::Shl, copy_local(sh1), const_i32(3)),
            },
            Statement::Assign {
                place: Place::Local(mask1),
                rvalue: binary_i32(MirBinaryOp::BitAnd, copy_local(x), const_i32(15)),
            },
            Statement::Assign {
                place: Place::Local(mask2),
                rvalue: binary_i32(MirBinaryOp::BitAnd, copy_local(mask1), const_i32(16)),
            },
            Statement::Assign {
                place: Place::Local(all_ones),
                rvalue: binary_i32(MirBinaryOp::BitAnd, copy_local(x), const_i32(-1)),
            },
        ],
        terminator: Terminator::Return(Some(copy_local(all_ones))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = ScalarCanonicalization;
    let mut ctx = MirPassContext::default();
    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    assert_eq!(ctx.stats.counter("scalar-canonicalization", "applied"), 5);
    assert_eq!(
        ctx.stats
            .counter("scalar-canonicalization", "rewrite_steps"),
        5
    );
    assert_eq!(
        ctx.stats
            .counter("scalar-canonicalization", "mul_pow2_to_shl"),
        1
    );
    assert_eq!(
        ctx.stats
            .counter("scalar-canonicalization", "shl_const_chain"),
        1
    );
    assert_eq!(
        ctx.stats
            .counter("scalar-canonicalization", "bitand_const_chain"),
        1
    );
    assert_eq!(
        ctx.stats.counter("scalar-canonicalization", "bitand_zero"),
        1
    );
    assert_eq!(
        ctx.stats
            .counter("scalar-canonicalization", "bitand_all_ones"),
        1
    );

    let block = test_block(&program.functions[0], 0);
    assert_eq!(
        block.statements[0],
        Statement::Assign {
            place: Place::Local(mul),
            rvalue: binary_i32(MirBinaryOp::Shl, copy_local(x), const_i32(3)),
        }
    );
    assert_eq!(
        block.statements[2],
        Statement::Assign {
            place: Place::Local(sh2),
            rvalue: binary_i32(MirBinaryOp::Shl, copy_local(x), const_i32(5)),
        }
    );
    assert_eq!(block.statements[4], assign_i32(mask2, 0));
    assert_eq!(
        block.statements[5],
        Statement::Assign {
            place: Place::Local(all_ones),
            rvalue: Rvalue::Use(copy_local(x)),
        }
    );
}

#[test]
fn scalar_canonicalization_rejects_shift_chain_with_invalid_component() {
    let mut locals = Arena::new();
    let x = push_i32_local(&mut locals, "x");
    let invalid_inner = push_temp_i32_local(&mut locals, "invalid_inner");
    let after_invalid_inner = push_temp_i32_local(&mut locals, "after_invalid_inner");
    let valid_inner = push_temp_i32_local(&mut locals, "valid_inner");
    let invalid_outer = push_temp_i32_local(&mut locals, "invalid_outer");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(invalid_inner),
                rvalue: binary_i32(MirBinaryOp::Shl, copy_local(x), const_i32(-1)),
            },
            Statement::Assign {
                place: Place::Local(after_invalid_inner),
                rvalue: binary_i32(MirBinaryOp::Shl, copy_local(invalid_inner), const_i32(2)),
            },
            Statement::Assign {
                place: Place::Local(valid_inner),
                rvalue: binary_i32(MirBinaryOp::Shl, copy_local(x), const_i32(2)),
            },
            Statement::Assign {
                place: Place::Local(invalid_outer),
                rvalue: binary_i32(MirBinaryOp::Shl, copy_local(valid_inner), const_i32(-1)),
            },
        ],
        terminator: Terminator::Return(Some(copy_local(invalid_outer))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = ScalarCanonicalization;
    let mut ctx = MirPassContext::default();
    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    assert_eq!(
        ctx.stats
            .counter("scalar-canonicalization", "shl_const_chain"),
        0
    );
    let block = test_block(&program.functions[0], 0);
    assert_eq!(
        block.statements[1],
        Statement::Assign {
            place: Place::Local(after_invalid_inner),
            rvalue: binary_i32(MirBinaryOp::Shl, copy_local(invalid_inner), const_i32(2),),
        }
    );
    assert_eq!(
        block.statements[3],
        Statement::Assign {
            place: Place::Local(invalid_outer),
            rvalue: binary_i32(MirBinaryOp::Shl, copy_local(valid_inner), const_i32(-1),),
        }
    );
}

#[test]
fn scalar_canonicalization_uses_range_for_divisibility_rules() {
    let mut locals = Arena::new();
    let x = push_i32_local(&mut locals, "x");
    let rem = push_temp_i32_local(&mut locals, "rem");
    let div = push_temp_i32_local(&mut locals, "div");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            assign_i32(x, 10),
            Statement::Assign {
                place: Place::Local(rem),
                rvalue: binary_i32(MirBinaryOp::Rem, copy_local(x), const_i32(8)),
            },
            Statement::Assign {
                place: Place::Local(div),
                rvalue: binary_i32(MirBinaryOp::Div, copy_local(x), const_i32(4)),
            },
        ],
        terminator: Terminator::Return(Some(copy_local(div))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = ScalarCanonicalization;
    let mut ctx = MirPassContext::default();
    let preserved = match pass.run_with_context(&mut program, &mut ctx) {
        Ok(preserved) => preserved,
        Err(err) => panic!("{err}"),
    };

    assert!(matches!(preserved, PassOutcome::Functions(_)));
    assert!(preserved.changed());
    assert_eq!(ctx.stats.counter("scalar-canonicalization", "applied"), 2);
    assert_eq!(
        ctx.stats
            .counter("scalar-canonicalization", "nonnegative_rem_pow2_to_bitand"),
        1
    );
    assert_eq!(
        ctx.stats
            .counter("scalar-canonicalization", "nonnegative_div_pow2_to_shr"),
        1
    );

    let block = test_block(&program.functions[0], 0);
    assert_eq!(
        block.statements[1],
        Statement::Assign {
            place: Place::Local(rem),
            rvalue: binary_i32(MirBinaryOp::BitAnd, copy_local(x), const_i32(7)),
        }
    );
    assert_eq!(
        block.statements[2],
        Statement::Assign {
            place: Place::Local(div),
            rvalue: binary_i32(MirBinaryOp::Shr, copy_local(x), const_i32(2)),
        }
    );
}

#[test]
fn scalar_canonicalization_uses_exact_divisibility_on_inverted_wrapper_edge() {
    let mut locals = Arena::new();
    let x = push_i32_local(&mut locals, "x");
    let remainder = push_temp_i32_local(&mut locals, "remainder");
    let not_divisible = push_temp_i32_local(&mut locals, "not_divisible");
    let inverted = push_temp_i32_local(&mut locals, "inverted");
    let quotient = push_temp_i32_local(&mut locals, "quotient");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(remainder),
                rvalue: binary_i32(MirBinaryOp::Rem, copy_local(x), const_i32(8)),
            },
            Statement::Assign {
                place: Place::Local(not_divisible),
                rvalue: binary_i32(MirBinaryOp::Ne, copy_local(remainder), const_i32(0)),
            },
            Statement::Assign {
                place: Place::Local(inverted),
                rvalue: binary_i32(MirBinaryOp::Eq, copy_local(not_divisible), const_i32(0)),
            },
        ],
        terminator: Terminator::SwitchBool {
            discr: copy_local(inverted),
            false_target: BasicBlockId::from_raw(2),
            true_target: BasicBlockId::from_raw(1),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(quotient),
            rvalue: binary_i32(MirBinaryOp::Div, copy_local(x), const_i32(4)),
        }],
        terminator: Terminator::Return(Some(copy_local(quotient))),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(const_i32(0))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = ScalarCanonicalization;
    let mut ctx = MirPassContext::default();
    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    assert_eq!(
        ctx.stats
            .counter("scalar-canonicalization", "exact_div_pow2_to_shr"),
        1
    );
    assert_eq!(
        ctx.stats
            .counter("scalar-canonicalization", "nonnegative_div_pow2_to_shr"),
        0,
        "the new exact-path rule must keep its own diagnostic counter"
    );
    assert_eq!(
        test_block(&program.functions[0], 1).statements[0],
        Statement::Assign {
            place: Place::Local(quotient),
            rvalue: binary_i32(MirBinaryOp::Shr, copy_local(x), const_i32(2)),
        }
    );

    for value in [i32::MIN, -16, -8, 0, 8, 16] {
        assert_eq!(value / 4, value >> 2, "exact multiple {value}");
    }
}

#[test]
fn scalar_canonicalization_requires_enough_divisibility_bits() {
    let mut program = mir_from_source(
        r#"
        int main() {
            int x = getint();
            if (x % 2 == 0) {
                return x / 4;
            }
            return 0;
        }
        "#,
    );
    let mut pass = ScalarCanonicalization;
    let mut ctx = MirPassContext::default();
    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    assert_eq!(
        ctx.stats
            .counter("scalar-canonicalization", "exact_div_pow2_to_shr"),
        0
    );
    assert!(program_binary_op_count(&program, MirBinaryOp::Div) >= 1);
}

#[test]
fn scalar_canonicalization_keeps_division_on_nonexact_remainder_edge() {
    let mut program = mir_from_source(
        r#"
        int main() {
            int x = getint();
            if (x % 8 != 0) {
                return x / 4;
            }
            return 0;
        }
        "#,
    );
    let mut pass = ScalarCanonicalization;
    let mut ctx = MirPassContext::default();
    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    assert_eq!(
        ctx.stats
            .counter("scalar-canonicalization", "exact_div_pow2_to_shr"),
        0
    );
    assert!(program_binary_op_count(&program, MirBinaryOp::Div) >= 1);
}

#[test]
fn scalar_canonicalization_drops_divisibility_at_cfg_join() {
    let mut program = mir_from_source(
        r#"
        int main() {
            int x = getint();
            int marker;
            if (x % 8 == 0) {
                marker = 1;
            } else {
                marker = 2;
            }
            return x / 4 + marker;
        }
        "#,
    );
    let mut pass = ScalarCanonicalization;
    let mut ctx = MirPassContext::default();
    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    assert_eq!(
        ctx.stats
            .counter("scalar-canonicalization", "exact_div_pow2_to_shr"),
        0
    );
    assert!(program_binary_op_count(&program, MirBinaryOp::Div) >= 1);
}

#[test]
fn scalar_canonicalization_kills_divisibility_after_redefinition() {
    let mut program = mir_from_source(
        r#"
        int main() {
            int x = getint();
            if (x % 8 == 0) {
                x = x + 1;
                return x / 4;
            }
            return 0;
        }
        "#,
    );
    let mut pass = ScalarCanonicalization;
    let mut ctx = MirPassContext::default();
    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    assert_eq!(
        ctx.stats
            .counter("scalar-canonicalization", "exact_div_pow2_to_shr"),
        0
    );
    assert!(program_binary_op_count(&program, MirBinaryOp::Div) >= 1);
}

#[test]
fn scalar_canonicalization_rejects_stale_range_after_same_block_store() {
    let mut locals = Arena::new();
    let x = push_i32_local(&mut locals, "x");
    let pointer = push_temp_pointer_local(&mut locals, "pointer");
    let comparison = push_temp_i32_local(&mut locals, "comparison");
    let normalized = push_temp_i32_local(&mut locals, "normalized");
    let quotient = push_temp_i32_local(&mut locals, "quotient");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(pointer),
                rvalue: Rvalue::AddressOf(Place::Local(x)),
            },
            Statement::Assign {
                place: Place::Local(comparison),
                rvalue: binary_i32(MirBinaryOp::Ge, copy_local(x), const_i32(0)),
            },
            Statement::Assign {
                place: Place::Local(normalized),
                rvalue: binary_i32(MirBinaryOp::Ne, copy_local(comparison), const_i32(0)),
            },
            // The branch observes the old nonnegative x, but the selected
            // block divides the stored -7. Truncating division is zero while
            // an arithmetic shift would incorrectly produce -1.
            Statement::Store {
                address: copy_local(pointer),
                value: const_i32(-7),
                ty: ScalarType::I32,
            },
        ],
        terminator: Terminator::SwitchBool {
            discr: copy_local(normalized),
            false_target: BasicBlockId::from_raw(2),
            true_target: BasicBlockId::from_raw(1),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(quotient),
            rvalue: binary_i32(MirBinaryOp::Div, copy_local(x), const_i32(8)),
        }],
        terminator: Terminator::Return(Some(copy_local(quotient))),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(const_i32(0))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = ScalarCanonicalization;
    let mut ctx = MirPassContext::default();
    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    assert_eq!(
        test_block(&program.functions[0], 1).statements[0],
        Statement::Assign {
            place: Place::Local(quotient),
            rvalue: binary_i32(MirBinaryOp::Div, copy_local(x), const_i32(8)),
        }
    );
    assert_eq!(
        ctx.stats
            .counter("scalar-canonicalization", "nonnegative_div_pow2_to_shr"),
        0
    );
}

#[test]
fn scalar_canonicalization_rejects_stale_range_after_successor_store() {
    let mut locals = Arena::new();
    let x = push_i32_local(&mut locals, "x");
    let pointer = push_temp_pointer_local(&mut locals, "pointer");
    let comparison = push_temp_i32_local(&mut locals, "comparison");
    let quotient = push_temp_i32_local(&mut locals, "quotient");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(pointer),
                rvalue: Rvalue::AddressOf(Place::Local(x)),
            },
            Statement::Assign {
                place: Place::Local(comparison),
                rvalue: binary_i32(MirBinaryOp::Ge, copy_local(x), const_i32(0)),
            },
        ],
        terminator: Terminator::SwitchBool {
            discr: copy_local(comparison),
            false_target: BasicBlockId::from_raw(2),
            true_target: BasicBlockId::from_raw(1),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Store {
                address: copy_local(pointer),
                value: const_i32(-7),
                ty: ScalarType::I32,
            },
            Statement::Assign {
                place: Place::Local(quotient),
                rvalue: binary_i32(MirBinaryOp::Div, copy_local(x), const_i32(8)),
            },
        ],
        terminator: Terminator::Return(Some(copy_local(quotient))),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(const_i32(0))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = ScalarCanonicalization;
    let mut ctx = MirPassContext::default();
    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    assert_eq!(
        test_block(&program.functions[0], 1).statements[1],
        Statement::Assign {
            place: Place::Local(quotient),
            rvalue: binary_i32(MirBinaryOp::Div, copy_local(x), const_i32(8)),
        }
    );
    assert_eq!(
        ctx.stats
            .counter("scalar-canonicalization", "nonnegative_div_pow2_to_shr"),
        0
    );
}

#[test]
fn scalar_canonicalization_rejects_address_taken_remainder_proof() {
    let mut locals = Arena::new();
    let x = push_i32_local(&mut locals, "x");
    let remainder = push_temp_i32_local(&mut locals, "remainder");
    let pointer = push_temp_pointer_local(&mut locals, "pointer");
    let comparison = push_temp_i32_local(&mut locals, "comparison");
    let quotient = push_temp_i32_local(&mut locals, "quotient");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(remainder),
                rvalue: binary_i32(MirBinaryOp::Rem, copy_local(x), const_i32(8)),
            },
            Statement::Assign {
                place: Place::Local(pointer),
                rvalue: Rvalue::AddressOf(Place::Local(remainder)),
            },
            Statement::Store {
                address: copy_local(pointer),
                value: const_i32(0),
                ty: ScalarType::I32,
            },
            Statement::Assign {
                place: Place::Local(comparison),
                rvalue: binary_i32(MirBinaryOp::Eq, copy_local(remainder), const_i32(0)),
            },
        ],
        terminator: Terminator::SwitchBool {
            discr: copy_local(comparison),
            false_target: BasicBlockId::from_raw(2),
            true_target: BasicBlockId::from_raw(1),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(quotient),
            rvalue: binary_i32(MirBinaryOp::Div, copy_local(x), const_i32(4)),
        }],
        terminator: Terminator::Return(Some(copy_local(quotient))),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(const_i32(0))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = ScalarCanonicalization;
    let mut ctx = MirPassContext::default();
    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    assert_eq!(
        ctx.stats
            .counter("scalar-canonicalization", "exact_div_pow2_to_shr"),
        0
    );
    assert_eq!(
        test_block(&program.functions[0], 1).statements[0],
        Statement::Assign {
            place: Place::Local(quotient),
            rvalue: binary_i32(MirBinaryOp::Div, copy_local(x), const_i32(4)),
        }
    );
}

#[test]
fn scalar_canonicalization_rejects_fact_across_projected_local_write() {
    let mut locals = Arena::new();
    let x = push_i32_local(&mut locals, "x");
    let remainder = push_temp_i32_local(&mut locals, "remainder");
    let comparison = push_temp_i32_local(&mut locals, "comparison");
    let quotient = push_temp_i32_local(&mut locals, "quotient");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(remainder),
                rvalue: binary_i32(MirBinaryOp::Rem, copy_local(x), const_i32(8)),
            },
            Statement::Assign {
                place: Place::Local(comparison),
                rvalue: binary_i32(MirBinaryOp::Eq, copy_local(remainder), const_i32(0)),
            },
        ],
        terminator: Terminator::SwitchBool {
            discr: copy_local(comparison),
            false_target: BasicBlockId::from_raw(2),
            true_target: BasicBlockId::from_raw(1),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Index {
                    base: Box::new(Place::Local(x)),
                    index: const_i32(0),
                    stride: 1,
                    element: ScalarType::I32,
                },
                rvalue: Rvalue::Use(const_i32(-7)),
            },
            Statement::Assign {
                place: Place::Local(quotient),
                rvalue: binary_i32(MirBinaryOp::Div, copy_local(x), const_i32(4)),
            },
        ],
        terminator: Terminator::Return(Some(copy_local(quotient))),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(const_i32(0))),
    });

    let mut program = program_with_main(locals, blocks);
    if let Err(err) = verify_mir_program(&program) {
        panic!("projected local write must remain verifier-legal: {err}");
    }
    let mut pass = ScalarCanonicalization;
    let mut ctx = MirPassContext::default();
    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    assert_eq!(
        ctx.stats
            .counter("scalar-canonicalization", "exact_div_pow2_to_shr"),
        0
    );
    assert_eq!(
        test_block(&program.functions[0], 1).statements[1],
        Statement::Assign {
            place: Place::Local(quotient),
            rvalue: binary_i32(MirBinaryOp::Div, copy_local(x), const_i32(4)),
        }
    );
}

#[test]
fn scalar_canonicalization_folds_comparison_proven_by_predecessor_range() {
    let mut locals = Arena::new();
    let x = push_i32_local(&mut locals, "x");
    let is_two = push_temp_i32_local(&mut locals, "is_two");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![assign_i32(x, 1)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(is_two),
            rvalue: binary_i32(MirBinaryOp::Eq, copy_local(x), const_i32(2)),
        }],
        terminator: Terminator::Return(Some(copy_local(is_two))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = ScalarCanonicalization;
    let mut ctx = MirPassContext::default();
    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    assert_eq!(
        test_block(&program.functions[0], 1).statements[0],
        assign_i32(is_two, 0)
    );
    assert_eq!(
        ctx.stats
            .counter("scalar-canonicalization", "range_proven_comparison"),
        1
    );
}

#[test]
fn scalar_canonicalization_does_not_fold_comparison_after_possible_wrap() {
    let mut locals = Arena::new();
    let x = push_i32_local(&mut locals, "x");
    let is_nonnegative = push_temp_i32_local(&mut locals, "is_nonnegative");
    let wrapped = push_temp_i32_local(&mut locals, "wrapped");
    let is_negative = push_temp_i32_local(&mut locals, "is_negative");
    let comparison = binary_i32(MirBinaryOp::Lt, copy_local(wrapped), const_i32(0));
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(is_nonnegative),
            rvalue: binary_i32(MirBinaryOp::Ge, copy_local(x), const_i32(0)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(is_nonnegative),
            false_target: BasicBlockId::from_raw(2),
            true_target: BasicBlockId::from_raw(1),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(wrapped),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(x), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(is_negative),
                rvalue: comparison.clone(),
            },
        ],
        terminator: Terminator::Return(Some(copy_local(is_negative))),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(const_i32(0))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = ScalarCanonicalization;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert_eq!(
        test_block(&program.functions[0], 1).statements[1],
        Statement::Assign {
            place: Place::Local(is_negative),
            rvalue: comparison,
        }
    );
}

#[test]
fn scalar_canonicalization_rewrites_local_boolean_expression_rules() {
    let mut locals = Arena::new();
    let x = push_i32_local(&mut locals, "x");
    let eq = push_temp_i32_local(&mut locals, "eq");
    let ne = push_temp_i32_local(&mut locals, "ne");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(eq),
                rvalue: binary_i32(MirBinaryOp::Eq, copy_local(x), copy_local(x)),
            },
            Statement::Assign {
                place: Place::Local(ne),
                rvalue: binary_i32(MirBinaryOp::Ne, copy_local(x), copy_local(x)),
            },
        ],
        terminator: Terminator::Return(Some(copy_local(eq))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = ScalarCanonicalization;
    let mut ctx = MirPassContext::default();
    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    assert_eq!(ctx.stats.counter("scalar-canonicalization", "applied"), 2);
    assert_eq!(ctx.stats.counter("scalar-canonicalization", "eq_self"), 1);
    assert_eq!(ctx.stats.counter("scalar-canonicalization", "ne_self"), 1);

    let block = test_block(&program.functions[0], 0);
    assert_eq!(block.statements[0], assign_i32(eq, 1));
    assert_eq!(block.statements[1], assign_i32(ne, 0));
}

#[test]
fn scalar_canonicalization_rewrites_i32_mul_by_power_of_two_to_shift() {
    let mut locals = Arena::new();
    let x = push_i32_local(&mut locals, "x");
    let rhs_pow2 = push_temp_i32_local(&mut locals, "rhs_pow2");
    let lhs_pow2 = push_temp_i32_local(&mut locals, "lhs_pow2");
    let non_pow2 = push_temp_i32_local(&mut locals, "non_pow2");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(rhs_pow2),
                rvalue: binary_i32(MirBinaryOp::Mul, copy_local(x), const_i32(4096)),
            },
            Statement::Assign {
                place: Place::Local(lhs_pow2),
                rvalue: binary_i32(MirBinaryOp::Mul, const_i32(4), copy_local(x)),
            },
            Statement::Assign {
                place: Place::Local(non_pow2),
                rvalue: binary_i32(MirBinaryOp::Mul, copy_local(x), const_i32(12)),
            },
        ],
        terminator: Terminator::Return(Some(copy_local(rhs_pow2))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = ScalarCanonicalization;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let block = test_block(&program.functions[0], 0);
    assert_eq!(
        block.statements[0],
        Statement::Assign {
            place: Place::Local(rhs_pow2),
            rvalue: binary_i32(MirBinaryOp::Shl, copy_local(x), const_i32(12)),
        }
    );
    assert_eq!(
        block.statements[1],
        Statement::Assign {
            place: Place::Local(lhs_pow2),
            rvalue: binary_i32(MirBinaryOp::Shl, copy_local(x), const_i32(2)),
        }
    );
    assert_eq!(
        block.statements[2],
        Statement::Assign {
            place: Place::Local(non_pow2),
            rvalue: binary_i32(MirBinaryOp::Mul, copy_local(x), const_i32(12)),
        }
    );
}

#[test]
fn scalar_canonicalization_rewrites_logical_and_or_constant_gates() {
    let mut locals = Arena::new();
    let x = push_i32_local(&mut locals, "x");
    let cmp = push_temp_i32_local(&mut locals, "cmp");
    let and_zero = push_temp_i32_local(&mut locals, "and_zero");
    let or_one = push_temp_i32_local(&mut locals, "or_one");
    let or_zero = push_temp_i32_local(&mut locals, "or_zero");
    let and_one = push_temp_i32_local(&mut locals, "and_one");
    let bit_or_one = push_temp_i32_local(&mut locals, "bit_or_one");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(cmp),
                rvalue: binary_i32(MirBinaryOp::Ne, copy_local(x), const_i32(0)),
            },
            Statement::Assign {
                place: Place::Local(and_zero),
                rvalue: binary_i32(MirBinaryOp::And, copy_local(x), const_i32(0)),
            },
            Statement::Assign {
                place: Place::Local(or_one),
                rvalue: binary_i32(MirBinaryOp::Or, copy_local(x), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(or_zero),
                rvalue: binary_i32(MirBinaryOp::Or, copy_local(x), const_i32(0)),
            },
            Statement::Assign {
                place: Place::Local(and_one),
                rvalue: binary_i32(MirBinaryOp::And, copy_local(cmp), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(bit_or_one),
                rvalue: binary_i32(MirBinaryOp::BitOr, copy_local(cmp), const_i32(1)),
            },
        ],
        terminator: Terminator::Return(Some(copy_local(or_zero))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = ScalarCanonicalization;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let block = test_block(&program.functions[0], 0);
    assert_eq!(block.statements[1], assign_i32(and_zero, 0));
    assert_eq!(block.statements[2], assign_i32(or_one, 1));
    assert_eq!(
        block.statements[3],
        Statement::Assign {
            place: Place::Local(or_zero),
            rvalue: binary_i32(MirBinaryOp::Ne, copy_local(x), const_i32(0)),
        }
    );
    assert_eq!(
        block.statements[4],
        Statement::Assign {
            place: Place::Local(and_one),
            rvalue: Rvalue::Use(copy_local(cmp)),
        }
    );
    assert_eq!(block.statements[5], assign_i32(bit_or_one, 1));
}

#[test]
fn scalar_canonicalization_folds_block_local_i32_linear_zero() {
    let mut locals = Arena::new();
    let a = push_i32_local(&mut locals, "a");
    let b = push_i32_local(&mut locals, "b");
    let sum = push_temp_i32_local(&mut locals, "sum");
    let t0 = push_temp_i32_local(&mut locals, "t0");
    let zero0 = push_temp_i32_local(&mut locals, "zero0");
    let xor_like = push_temp_i32_local(&mut locals, "xor_like");
    let zero1 = push_temp_i32_local(&mut locals, "zero1");
    let t1 = push_temp_i32_local(&mut locals, "t1");
    let zero2 = push_temp_i32_local(&mut locals, "zero2");
    let result = push_temp_i32_local(&mut locals, "result");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(sum),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(a), copy_local(b)),
            },
            Statement::Assign {
                place: Place::Local(t0),
                rvalue: binary_i32(MirBinaryOp::Sub, copy_local(a), copy_local(sum)),
            },
            Statement::Assign {
                place: Place::Local(zero0),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(t0), copy_local(b)),
            },
            Statement::Assign {
                place: Place::Local(xor_like),
                rvalue: binary_i32(MirBinaryOp::Sub, copy_local(zero0), copy_local(sum)),
            },
            Statement::Assign {
                place: Place::Local(zero1),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(xor_like), copy_local(sum)),
            },
            Statement::Assign {
                place: Place::Local(t1),
                rvalue: binary_i32(MirBinaryOp::Sub, copy_local(xor_like), copy_local(zero1)),
            },
            Statement::Assign {
                place: Place::Local(zero2),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(t1), copy_local(sum)),
            },
            Statement::Assign {
                place: Place::Local(result),
                rvalue: binary_i32(MirBinaryOp::Sub, copy_local(zero2), copy_local(zero1)),
            },
        ],
        terminator: Terminator::Return(Some(copy_local(result))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = ScalarCanonicalization;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let block = test_block(&program.functions[0], 0);
    assert_eq!(block.statements[2], assign_i32(zero0, 0));
    assert_eq!(block.statements[4], assign_i32(zero1, 0));
    assert_eq!(block.statements[6], assign_i32(zero2, 0));
    assert_eq!(block.statements[7], assign_i32(result, 0));
}

#[test]
fn scalar_canonicalization_invalidates_linear_exprs_when_source_local_changes() {
    let mut locals = Arena::new();
    let a = push_i32_local(&mut locals, "a");
    let t = push_temp_i32_local(&mut locals, "t");
    let result = push_temp_i32_local(&mut locals, "result");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(t),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(a), const_i32(1)),
            },
            assign_i32(a, 2),
            Statement::Assign {
                place: Place::Local(result),
                rvalue: binary_i32(MirBinaryOp::Sub, copy_local(t), copy_local(a)),
            },
        ],
        terminator: Terminator::Return(Some(copy_local(result))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = ScalarCanonicalization;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let block = test_block(&program.functions[0], 0);
    assert_eq!(
        block.statements[2],
        Statement::Assign {
            place: Place::Local(result),
            rvalue: binary_i32(MirBinaryOp::Sub, copy_local(t), copy_local(a)),
        }
    );
}

#[test]
fn scalar_canonicalization_removes_redundant_bool_ne_zero() {
    let mut locals = Arena::new();
    let lhs = push_i32_local(&mut locals, "lhs");
    let rhs = push_i32_local(&mut locals, "rhs");
    let cmp = push_temp_i32_local(&mut locals, "cmp");
    let normalized = push_temp_i32_local(&mut locals, "normalized");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(cmp),
                rvalue: binary_i32(MirBinaryOp::Lt, copy_local(lhs), copy_local(rhs)),
            },
            Statement::Assign {
                place: Place::Local(normalized),
                rvalue: binary_i32(MirBinaryOp::Ne, copy_local(cmp), const_i32(0)),
            },
        ],
        terminator: Terminator::Return(Some(copy_local(normalized))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = ScalarCanonicalization;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let block = test_block(&program.functions[0], 0);
    assert_eq!(
        block.statements[1],
        Statement::Assign {
            place: Place::Local(normalized),
            rvalue: Rvalue::Use(copy_local(cmp)),
        }
    );
}

#[test]
fn scalar_canonicalization_rewrites_bool_ne_zero_across_cfg_join() {
    let mut locals = Arena::new();
    let input = push_i32_local(&mut locals, "input");
    let condition = push_i32_local(&mut locals, "condition");
    let flag = push_i32_local(&mut locals, "flag");
    let normalized = push_temp_i32_local(&mut locals, "normalized");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(input),
                rvalue: Rvalue::Load(Place::Global(SymbolId::from_raw(1))),
            },
            Statement::Assign {
                place: Place::Local(condition),
                rvalue: binary_i32(MirBinaryOp::Ne, copy_local(input), const_i32(0)),
            },
        ],
        terminator: Terminator::SwitchBool {
            discr: copy_local(condition),
            false_target: BasicBlockId::from_raw(2),
            true_target: BasicBlockId::from_raw(1),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![assign_i32(flag, 0)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
    });
    blocks.push(BasicBlock {
        statements: vec![assign_i32(flag, 1)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(normalized),
            rvalue: binary_i32(MirBinaryOp::Ne, copy_local(flag), const_i32(0)),
        }],
        terminator: Terminator::Return(Some(copy_local(normalized))),
    });

    let mut program = program_with_main(locals, blocks);
    program.globals = vec![i32_global(SymbolId::from_raw(1))];
    let mut pass = ScalarCanonicalization;
    let mut ctx = MirPassContext::default();
    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    assert_eq!(
        ctx.stats.counter("scalar-canonicalization", "bool_ne_zero"),
        1
    );
    assert_eq!(
        test_block(&program.functions[0], 3).statements[0],
        Statement::Assign {
            place: Place::Local(normalized),
            rvalue: Rvalue::Use(copy_local(flag)),
        }
    );
}

#[test]
fn scalar_canonicalization_does_not_rewrite_bool_ne_zero_when_join_can_be_two() {
    let mut locals = Arena::new();
    let input = push_i32_local(&mut locals, "input");
    let condition = push_i32_local(&mut locals, "condition");
    let flag = push_i32_local(&mut locals, "flag");
    let normalized = push_temp_i32_local(&mut locals, "normalized");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(input),
                rvalue: Rvalue::Load(Place::Global(SymbolId::from_raw(1))),
            },
            Statement::Assign {
                place: Place::Local(condition),
                rvalue: binary_i32(MirBinaryOp::Ne, copy_local(input), const_i32(0)),
            },
        ],
        terminator: Terminator::SwitchBool {
            discr: copy_local(condition),
            false_target: BasicBlockId::from_raw(2),
            true_target: BasicBlockId::from_raw(1),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![assign_i32(flag, 0)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
    });
    blocks.push(BasicBlock {
        statements: vec![assign_i32(flag, 2)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(normalized),
            rvalue: binary_i32(MirBinaryOp::Ne, copy_local(flag), const_i32(0)),
        }],
        terminator: Terminator::Return(Some(copy_local(normalized))),
    });

    let mut program = program_with_main(locals, blocks);
    program.globals = vec![i32_global(SymbolId::from_raw(1))];
    let mut pass = ScalarCanonicalization;
    let mut ctx = MirPassContext::default();
    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    assert_eq!(
        ctx.stats.counter("scalar-canonicalization", "bool_ne_zero"),
        0
    );
    assert_eq!(
        test_block(&program.functions[0], 3).statements[0],
        Statement::Assign {
            place: Place::Local(normalized),
            rvalue: binary_i32(MirBinaryOp::Ne, copy_local(flag), const_i32(0)),
        }
    );
}

#[test]
fn copy_prop_rewrites_copy_chain_across_unrelated_store() {
    let mut locals = Arena::new();
    let x = push_i32_local(&mut locals, "x");
    let first = push_temp_i32_local(&mut locals, "first");
    let second = push_temp_i32_local(&mut locals, "second");
    let after_store = push_temp_i32_local(&mut locals, "after_store");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            assign_i32(x, 7),
            Statement::Assign {
                place: Place::Local(first),
                rvalue: Rvalue::Use(copy_local(x)),
            },
            Statement::Assign {
                place: Place::Local(second),
                rvalue: Rvalue::Use(copy_local(first)),
            },
            Statement::Store {
                address: const_i32(0),
                value: copy_local(second),
                ty: ScalarType::I32,
            },
            Statement::Assign {
                place: Place::Local(after_store),
                rvalue: Rvalue::Use(copy_local(x)),
            },
        ],
        terminator: Terminator::Return(Some(copy_local(second))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = CopyProp;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let block = test_block(&program.functions[0], 0);
    assert_eq!(block.statements[1], assign_i32(first, 7));
    assert_eq!(block.statements[2], assign_i32(second, 7));
    assert_eq!(
        block.statements[3],
        Statement::Store {
            address: const_i32(0),
            value: const_i32(7),
            ty: ScalarType::I32,
        }
    );
    assert_eq!(block.statements[4], assign_i32(after_store, 7));
    assert_eq!(block.terminator, Terminator::Return(Some(const_i32(7))));
}

#[test]
fn copy_prop_preserves_consumed_storage_identity() {
    let mut locals = Arena::new();
    let source = push_i32_local(&mut locals, "source");
    let copied = push_temp_i32_local(&mut locals, "copied");
    let destination = push_temp_i32_local(&mut locals, "destination");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(copied),
                rvalue: Rvalue::Use(copy_local(source)),
            },
            Statement::Assign {
                place: Place::Local(destination),
                rvalue: Rvalue::Use(Operand::Move(Box::new(Place::Local(copied)))),
            },
        ],
        terminator: Terminator::Return(Some(copy_local(destination))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = CopyProp;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert_eq!(
        test_block(&program.functions[0], 0).statements[1],
        Statement::Assign {
            place: Place::Local(destination),
            rvalue: Rvalue::Use(Operand::Move(Box::new(Place::Local(copied)))),
        },
        "copy propagation must not retarget consuming storage"
    );
}

#[test]
fn copy_prop_driver_records_counters_and_invalidates_addresses() {
    let mut locals = Arena::new();
    let x = push_i32_local(&mut locals, "x");
    let first = push_temp_i32_local(&mut locals, "first");
    let second = push_temp_i32_local(&mut locals, "second");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            assign_i32(x, 7),
            Statement::Assign {
                place: Place::Local(first),
                rvalue: Rvalue::Use(copy_local(x)),
            },
            Statement::Assign {
                place: Place::Local(second),
                rvalue: Rvalue::Use(copy_local(first)),
            },
        ],
        terminator: Terminator::Return(Some(copy_local(second))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = CopyProp;
    let mut ctx = MirPassContext::default();
    let preserved = match pass.run_with_context(&mut program, &mut ctx) {
        Ok(preserved) => preserved,
        Err(err) => panic!("{err}"),
    };

    assert!(matches!(preserved, PassOutcome::Functions(_)));
    assert!(preserved.changed());
    assert!(ctx.stats.counter("copy-propagation", "candidates") >= 2);
    assert!(ctx.stats.counter("copy-propagation", "applied") >= 2);
}

#[test]
fn copy_prop_folds_address_of_deref_and_forwards_pointer_into_load() {
    let mut locals = Arena::new();
    let pointer = push_temp_pointer_local(&mut locals, "pointer");
    let redundant_address = push_temp_pointer_local(&mut locals, "redundant_address");
    let loaded = push_temp_i32_local(&mut locals, "loaded");
    let global = SymbolId::from_raw(1);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(pointer),
                rvalue: Rvalue::AddressOf(Place::Global(global)),
            },
            Statement::Assign {
                place: Place::Local(redundant_address),
                rvalue: Rvalue::AddressOf(Place::Deref(pointer)),
            },
            Statement::Assign {
                place: Place::Local(loaded),
                rvalue: Rvalue::Load(Place::Deref(redundant_address)),
            },
        ],
        terminator: Terminator::Return(Some(copy_local(loaded))),
    });

    let mut program = program_with_main(locals, blocks);
    program.globals.push(i32_array_global(global, 1));
    let mut pass = CopyProp;
    let mut ctx = MirPassContext::default();
    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    let block = test_block(&program.functions[0], 0);
    assert_eq!(
        block.statements[1],
        Statement::Assign {
            place: Place::Local(redundant_address),
            rvalue: Rvalue::Use(copy_local(pointer)),
        }
    );
    assert_eq!(
        block.statements[2],
        Statement::Assign {
            place: Place::Local(loaded),
            rvalue: Rvalue::Load(Place::Deref(pointer)),
        }
    );
    assert_eq!(
        ctx.stats
            .counter("copy-propagation", "folded_address_of_deref"),
        1
    );
    assert!(verify_mir_program(&program).is_ok());
}

#[test]
fn copy_prop_does_not_forward_address_taken_local_across_store() {
    let mut locals = Arena::new();
    let x = push_i32_local(&mut locals, "x");
    let ptr = push_temp_pointer_local(&mut locals, "ptr");
    let first = push_temp_i32_local(&mut locals, "first");
    let after_store = push_temp_i32_local(&mut locals, "after_store");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            assign_i32(x, 7),
            Statement::Assign {
                place: Place::Local(ptr),
                rvalue: Rvalue::AddressOf(Place::Local(x)),
            },
            Statement::Assign {
                place: Place::Local(first),
                rvalue: Rvalue::Use(copy_local(x)),
            },
            Statement::Store {
                address: copy_local(ptr),
                value: const_i32(9),
                ty: ScalarType::I32,
            },
            Statement::Assign {
                place: Place::Local(after_store),
                rvalue: Rvalue::Use(copy_local(first)),
            },
        ],
        terminator: Terminator::Return(Some(copy_local(after_store))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = CopyProp;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let block = test_block(&program.functions[0], 0);
    assert_eq!(
        block.statements[2],
        Statement::Assign {
            place: Place::Local(first),
            rvalue: Rvalue::Use(copy_local(x)),
        }
    );
    assert_eq!(
        block.statements[4],
        Statement::Assign {
            place: Place::Local(after_store),
            rvalue: Rvalue::Use(copy_local(first)),
        }
    );
}

#[test]
fn cse_local_reuses_repeated_pure_temp_expression() {
    let mut locals = Arena::new();
    let a = push_i32_local(&mut locals, "a");
    let b = push_i32_local(&mut locals, "b");
    let first = push_temp_i32_local(&mut locals, "first");
    let second = push_temp_i32_local(&mut locals, "second");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(first),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(a), copy_local(b)),
            },
            Statement::Assign {
                place: Place::Local(second),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(a), copy_local(b)),
            },
        ],
        terminator: Terminator::Return(Some(copy_local(second))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = CseLocal;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let block = test_block(&program.functions[0], 0);
    assert_eq!(
        block.statements[1],
        Statement::Assign {
            place: Place::Local(second),
            rvalue: Rvalue::Use(copy_local(first)),
        }
    );
}

#[test]
fn cse_local_does_not_cache_self_referential_assignment() {
    let mut locals = Arena::new();
    let a = push_i32_local(&mut locals, "a");
    let accum = push_temp_i32_local(&mut locals, "accum");
    let next = push_temp_i32_local(&mut locals, "next");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(accum),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(a), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(accum),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(accum), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(next),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(accum), const_i32(1)),
            },
        ],
        terminator: Terminator::Return(Some(copy_local(next))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = CseLocal;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let block = test_block(&program.functions[0], 0);
    assert_eq!(
        block.statements[2],
        Statement::Assign {
            place: Place::Local(next),
            rvalue: binary_i32(MirBinaryOp::Add, copy_local(accum), const_i32(1)),
        }
    );
}

#[test]
fn cse_local_reuses_pure_expression_across_unrelated_store() {
    let mut locals = Arena::new();
    let a = push_i32_local(&mut locals, "a");
    let b = push_i32_local(&mut locals, "b");
    let first = push_temp_i32_local(&mut locals, "first");
    let second = push_temp_i32_local(&mut locals, "second");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(first),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(a), copy_local(b)),
            },
            Statement::Store {
                address: const_i32(0),
                value: const_i32(1),
                ty: ScalarType::I32,
            },
            Statement::Assign {
                place: Place::Local(second),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(a), copy_local(b)),
            },
        ],
        terminator: Terminator::Return(Some(copy_local(second))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = CseLocal;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let block = test_block(&program.functions[0], 0);
    assert_eq!(
        block.statements[2],
        Statement::Assign {
            place: Place::Local(second),
            rvalue: Rvalue::Use(copy_local(first)),
        }
    );
}

#[test]
fn cse_local_kills_global_dependent_expression_across_global_write() {
    let mut locals = Arena::new();
    let a = push_i32_local(&mut locals, "a");
    let first = push_temp_i32_local(&mut locals, "first");
    let second = push_temp_i32_local(&mut locals, "second");
    let global = SymbolId::from_raw(1);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(first),
                rvalue: binary_i32(MirBinaryOp::Add, copy_global(global), copy_local(a)),
            },
            Statement::Assign {
                place: Place::Global(global),
                rvalue: Rvalue::Use(const_i32(5)),
            },
            Statement::Assign {
                place: Place::Local(second),
                rvalue: binary_i32(MirBinaryOp::Add, copy_global(global), copy_local(a)),
            },
        ],
        terminator: Terminator::Return(Some(copy_local(second))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = CseLocal;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let block = test_block(&program.functions[0], 0);
    assert_eq!(
        block.statements[2],
        Statement::Assign {
            place: Place::Local(second),
            rvalue: binary_i32(MirBinaryOp::Add, copy_global(global), copy_local(a)),
        }
    );
}

#[test]
fn cse_local_kills_local_object_expression_across_local_object_write() {
    let mut locals = Arena::new();
    let array = push_i32_array_local(&mut locals, "array", 1);
    let first = push_temp_i32_local(&mut locals, "first");
    let second = push_temp_i32_local(&mut locals, "second");
    let element = Place::Index {
        base: Box::new(Place::Local(array)),
        index: const_i32(0),
        stride: 1,
        element: ScalarType::I32,
    };
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(first),
                rvalue: binary_i32(
                    MirBinaryOp::Add,
                    Operand::Copy(Box::new(element.clone())),
                    const_i32(1),
                ),
            },
            Statement::Assign {
                place: element.clone(),
                rvalue: Rvalue::Use(const_i32(5)),
            },
            Statement::Assign {
                place: Place::Local(second),
                rvalue: binary_i32(
                    MirBinaryOp::Add,
                    Operand::Copy(Box::new(element.clone())),
                    const_i32(1),
                ),
            },
        ],
        terminator: Terminator::Return(Some(copy_local(second))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = CseLocal;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert_eq!(
        test_block(&program.functions[0], 0).statements[2],
        Statement::Assign {
            place: Place::Local(second),
            rvalue: binary_i32(
                MirBinaryOp::Add,
                Operand::Copy(Box::new(element)),
                const_i32(1),
            ),
        }
    );
}

#[test]
fn cse_local_kills_address_taken_expression_across_store() {
    let mut locals = Arena::new();
    let a = push_i32_local(&mut locals, "a");
    let b = push_i32_local(&mut locals, "b");
    let ptr = push_temp_pointer_local(&mut locals, "ptr");
    let first = push_temp_i32_local(&mut locals, "first");
    let second = push_temp_i32_local(&mut locals, "second");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(ptr),
                rvalue: Rvalue::AddressOf(Place::Local(a)),
            },
            Statement::Assign {
                place: Place::Local(first),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(a), copy_local(b)),
            },
            Statement::Store {
                address: copy_local(ptr),
                value: const_i32(1),
                ty: ScalarType::I32,
            },
            Statement::Assign {
                place: Place::Local(second),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(a), copy_local(b)),
            },
        ],
        terminator: Terminator::Return(Some(copy_local(second))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = CseLocal;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let block = test_block(&program.functions[0], 0);
    assert_eq!(
        block.statements[3],
        Statement::Assign {
            place: Place::Local(second),
            rvalue: binary_i32(MirBinaryOp::Add, copy_local(a), copy_local(b)),
        }
    );
}

#[test]
fn cse_local_reuses_commuted_pure_temp_expression() {
    let mut locals = Arena::new();
    let a = push_i32_local(&mut locals, "a");
    let b = push_i32_local(&mut locals, "b");
    let first = push_temp_i32_local(&mut locals, "first");
    let second = push_temp_i32_local(&mut locals, "second");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(first),
                rvalue: binary_i32(MirBinaryOp::BitXor, copy_local(a), copy_local(b)),
            },
            Statement::Assign {
                place: Place::Local(second),
                rvalue: binary_i32(MirBinaryOp::BitXor, copy_local(b), copy_local(a)),
            },
        ],
        terminator: Terminator::Return(Some(copy_local(second))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = CseLocal;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let block = test_block(&program.functions[0], 0);
    assert_eq!(
        block.statements[1],
        Statement::Assign {
            place: Place::Local(second),
            rvalue: Rvalue::Use(copy_local(first)),
        }
    );
}

#[test]
fn cse_local_reuses_repeated_address_expression() {
    let mut locals = Arena::new();
    let index = push_i32_local(&mut locals, "index");
    let first = push_temp_i32_local(&mut locals, "first_addr");
    let second = push_temp_i32_local(&mut locals, "second_addr");
    let indexed = indexed_global_place(index);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(first),
                rvalue: Rvalue::AddressOf(indexed.clone()),
            },
            Statement::Assign {
                place: Place::Local(second),
                rvalue: Rvalue::AddressOf(indexed),
            },
        ],
        terminator: Terminator::Return(Some(copy_local(second))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = CseLocal;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let block = test_block(&program.functions[0], 0);
    assert_eq!(
        block.statements[1],
        Statement::Assign {
            place: Place::Local(second),
            rvalue: Rvalue::Use(copy_local(first)),
        }
    );
}

#[test]
fn cse_local_kills_address_expression_when_memory_index_changes() {
    let mut locals = Arena::new();
    let first = push_temp_pointer_local(&mut locals, "first_addr");
    let second = push_temp_pointer_local(&mut locals, "second_addr");
    let array = SymbolId::from_raw(1);
    let index = SymbolId::from_raw(2);
    let indexed = Place::Index {
        base: Box::new(Place::Global(array)),
        index: copy_global(index),
        stride: 1,
        element: ScalarType::I32,
    };
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(first),
                rvalue: Rvalue::AddressOf(indexed.clone()),
            },
            Statement::Assign {
                place: Place::Global(index),
                rvalue: Rvalue::Use(const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(second),
                rvalue: Rvalue::AddressOf(indexed.clone()),
            },
        ],
        terminator: Terminator::Return(Some(copy_local(second))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = CseLocal;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let block = test_block(&program.functions[0], 0);
    assert_eq!(
        block.statements[2],
        Statement::Assign {
            place: Place::Local(second),
            rvalue: Rvalue::AddressOf(indexed),
        }
    );
}

#[test]
fn cse_local_reuses_expression_in_unique_branch_successor() {
    let mut locals = Arena::new();
    let flag = push_i32_local(&mut locals, "flag");
    let a = push_i32_local(&mut locals, "a");
    let b = push_i32_local(&mut locals, "b");
    let first = push_temp_i32_local(&mut locals, "first");
    let second = push_temp_i32_local(&mut locals, "second");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(first),
            rvalue: binary_i32(MirBinaryOp::Mul, copy_local(a), copy_local(b)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(flag),
            false_target: BasicBlockId::from_raw(2),
            true_target: BasicBlockId::from_raw(1),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(second),
            rvalue: binary_i32(MirBinaryOp::Mul, copy_local(a), copy_local(b)),
        }],
        terminator: Terminator::Return(Some(copy_local(second))),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(first))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = CseLocal;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let block = test_block(&program.functions[0], 1);
    assert_eq!(
        block.statements[0],
        Statement::Assign {
            place: Place::Local(second),
            rvalue: Rvalue::Use(copy_local(first)),
        }
    );
}

#[test]
fn pure_call_cse_reuses_repeated_call_across_unique_successor() {
    let mut symbols = SymbolTable::new();
    let main = symbols.alloc(function_symbol(
        "main",
        FunctionSig {
            ret: HirType::I32,
            params: Vec::new(),
        },
    ));
    let helper = symbols.alloc(function_symbol(
        "helper",
        FunctionSig {
            ret: HirType::I32,
            params: vec![ParamSig::scalar(HirType::I32)],
        },
    ));

    let mut main_locals = Arena::new();
    let x = push_i32_local(&mut main_locals, "x");
    let first = push_temp_i32_local(&mut main_locals, "first");
    let second = push_temp_i32_local(&mut main_locals, "second");
    let mut main_blocks = Arena::new();
    main_blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Call {
            callee: helper,
            args: vec![copy_local(x)],
            destination: Some(Place::Local(first)),
            target: BasicBlockId::from_raw(1),
        },
    });
    main_blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Call {
            callee: helper,
            args: vec![copy_local(x)],
            destination: Some(Place::Local(second)),
            target: BasicBlockId::from_raw(2),
        },
    });
    main_blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(second))),
    });

    let mut helper_locals = Arena::new();
    let param = push_param_i32_local(&mut helper_locals, "x");
    let plus_one = push_temp_i32_local(&mut helper_locals, "plus_one");
    let mut helper_blocks = Arena::new();
    helper_blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(plus_one),
            rvalue: binary_i32(MirBinaryOp::Add, copy_local(param), const_i32(1)),
        }],
        terminator: Terminator::Return(Some(copy_local(plus_one))),
    });

    let mut program = MirProgram {
        symbols,
        globals: Vec::new(),
        functions: vec![
            MirFunction {
                symbol: main,
                sig: FunctionSig {
                    ret: HirType::I32,
                    params: Vec::new(),
                },
                locals: main_locals,
                blocks: main_blocks,
                entry: BasicBlockId::from_raw(0),
            },
            MirFunction {
                symbol: helper,
                sig: FunctionSig {
                    ret: HirType::I32,
                    params: vec![ParamSig::scalar(HirType::I32)],
                },
                locals: helper_locals,
                blocks: helper_blocks,
                entry: BasicBlockId::from_raw(0),
            },
        ],
    };

    let mut pass = PureCallCse;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let main_function = &program.functions[0];
    assert_eq!(
        test_block(main_function, 1).terminator,
        Terminator::Goto(BasicBlockId::from_raw(2))
    );
    assert_eq!(
        test_block(main_function, 2).statements.first(),
        Some(&Statement::Assign {
            place: Place::Local(second),
            rvalue: Rvalue::Use(copy_local(first)),
        })
    );
}

#[test]
fn pure_call_cse_reuses_old_value_snapshot_after_source_redefinition() {
    let mut program = match build_mir(
        r#"
        int helper(int x) {
            return x * x + 1;
        }

        int main() {
            int value = getint();
            int first = helper(value);
            int snapshot = value;
            value = value + 1;
            int second = helper(snapshot);
            return first + second + value;
        }
        "#,
    ) {
        Ok(program) => program,
        Err(err) => panic!("{err}"),
    };

    let mut pass = PureCallCse;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert_eq!(call_count(&program, "main", "helper"), 1);
}

#[test]
fn pure_call_cse_rejects_address_exposed_scalar_argument() {
    let mut symbols = SymbolTable::new();
    let main = symbols.alloc(function_symbol(
        "main",
        FunctionSig {
            ret: HirType::I32,
            params: Vec::new(),
        },
    ));
    let helper = symbols.alloc(function_symbol(
        "helper",
        FunctionSig {
            ret: HirType::I32,
            params: vec![ParamSig::scalar(HirType::I32)],
        },
    ));

    let mut main_locals = Arena::new();
    let value = push_i32_local(&mut main_locals, "value");
    let address = push_temp_pointer_local(&mut main_locals, "value.address");
    let first = push_temp_i32_local(&mut main_locals, "first");
    let second = push_temp_i32_local(&mut main_locals, "second");
    let mut main_blocks = Arena::new();
    main_blocks.push(BasicBlock {
        statements: vec![assign_i32(value, 1)],
        terminator: Terminator::Call {
            callee: helper,
            args: vec![copy_local(value)],
            destination: Some(Place::Local(first)),
            target: BasicBlockId::from_raw(1),
        },
    });
    main_blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(address),
                rvalue: Rvalue::AddressOf(Place::Local(value)),
            },
            Statement::Store {
                address: copy_local(address),
                value: const_i32(2),
                ty: ScalarType::I32,
            },
        ],
        terminator: Terminator::Call {
            callee: helper,
            args: vec![copy_local(value)],
            destination: Some(Place::Local(second)),
            target: BasicBlockId::from_raw(2),
        },
    });
    main_blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(second))),
    });

    let mut helper_locals = Arena::new();
    let param = push_param_i32_local(&mut helper_locals, "x");
    let mut helper_blocks = Arena::new();
    helper_blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(param))),
    });
    let mut program = MirProgram {
        symbols,
        globals: Vec::new(),
        functions: vec![
            MirFunction {
                symbol: main,
                sig: FunctionSig {
                    ret: HirType::I32,
                    params: Vec::new(),
                },
                locals: main_locals,
                blocks: main_blocks,
                entry: BasicBlockId::from_raw(0),
            },
            MirFunction {
                symbol: helper,
                sig: FunctionSig {
                    ret: HirType::I32,
                    params: vec![ParamSig::scalar(HirType::I32)],
                },
                locals: helper_locals,
                blocks: helper_blocks,
                entry: BasicBlockId::from_raw(0),
            },
        ],
    };
    if let Err(err) = verify_mir_program(&program) {
        panic!("invalid address-exposed pure-call fixture: {err}");
    }

    let mut pass = PureCallCse;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert_eq!(call_count(&program, "main", "helper"), 2);
}

#[test]
fn pure_call_cse_does_not_launder_address_exposed_value_through_copies() {
    let mut program = match build_mir(
        r#"
        int helper(int x) {
            return x;
        }

        int main() {
            int value = 1;
            int before = value;
            int first = helper(before);
            int after = value;
            int second = helper(after);
            return first + second;
        }
        "#,
    ) {
        Ok(program) => program,
        Err(err) => panic!("{err}"),
    };
    let main_symbol = function_named(&program, "main").symbol;
    let helper_symbol = function_named(&program, "helper").symbol;
    let Some(main) = program
        .functions
        .iter_mut()
        .find(|function| function.symbol == main_symbol)
    else {
        panic!("missing mutable main function");
    };
    let value = local_named(main, "value");
    let address = push_temp_pointer_local(&mut main.locals, "value.address");
    let second_call_block = main
        .blocks
        .iter()
        .filter_map(|(block_id, block)| {
            matches!(block.terminator, Terminator::Call { callee, .. } if callee == helper_symbol)
                .then_some(block_id)
        })
        .nth(1);
    let Some(second_call_block) = second_call_block else {
        panic!("missing second helper call");
    };
    let Some(block) = main.blocks.get_mut(second_call_block) else {
        panic!("missing second helper call block");
    };
    block.statements.splice(
        0..0,
        [
            Statement::Assign {
                place: Place::Local(address),
                rvalue: Rvalue::AddressOf(Place::Local(value)),
            },
            Statement::Store {
                address: copy_local(address),
                value: const_i32(2),
                ty: ScalarType::I32,
            },
        ],
    );
    if let Err(err) = verify_mir_program(&program) {
        panic!("invalid copied address-exposed pure-call fixture: {err}");
    }

    let mut pass = PureCallCse;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert_eq!(call_count(&program, "main", "helper"), 2);
}

#[test]
fn pure_call_cse_does_not_propagate_value_numbers_through_join() {
    let mut program = match build_mir(
        r#"
        int helper(int x) {
            return x * x + 1;
        }

        int main() {
            int value = getint();
            int flag = getint();
            int first = 0;
            if (flag) {
                first = helper(value);
            }
            int second = helper(value);
            return first + second;
        }
        "#,
    ) {
        Ok(program) => program,
        Err(err) => panic!("{err}"),
    };

    let mut pass = PureCallCse;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert_eq!(call_count(&program, "main", "helper"), 2);
}

#[test]
fn loop_pure_call_cse_keeps_first_call_outside_the_steady_loop() {
    let mut program = pure_call_loop_program();
    let mut loop_simplify = LoopSimplify;
    if let Err(err) = loop_simplify.run(&mut program) {
        panic!("{err}");
    }

    let mut pass = LoopPureCallCse;
    let mut ctx = MirPassContext::default();
    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }
    assert_eq!(
        ctx.stats.counter("loop-pure-call-cse", "calls_reused"),
        1,
        "rejects: header_shape={} header_growth={} call_block={} impure={} result_shape={} result_alias={} result_definition={} result_use={} backedge={} modified_arg={}",
        ctx.stats
            .counter("loop-pure-call-cse", "rejected_header_shape"),
        ctx.stats
            .counter("loop-pure-call-cse", "rejected_header_growth"),
        ctx.stats
            .counter("loop-pure-call-cse", "rejected_call_block_shape"),
        ctx.stats
            .counter("loop-pure-call-cse", "rejected_impure_call"),
        ctx.stats
            .counter("loop-pure-call-cse", "rejected_result_shape"),
        ctx.stats
            .counter("loop-pure-call-cse", "rejected_result_alias"),
        ctx.stats
            .counter("loop-pure-call-cse", "rejected_result_definition"),
        ctx.stats
            .counter("loop-pure-call-cse", "rejected_result_use"),
        ctx.stats
            .counter("loop-pure-call-cse", "rejected_backedge_shape"),
        ctx.stats
            .counter("loop-pure-call-cse", "rejected_modified_argument"),
    );
    let mut simplify_cfg = SimplifyCfg;
    if let Err(err) = simplify_cfg.run(&mut program) {
        panic!("{err}");
    }
    if let Err(err) = verify_mir_program(&program) {
        panic!("{err}");
    }

    let helper = symbol_named(&program, "helper");
    let function = function_named(&program, "main");
    let (call_block, call_target) = helper_call_site(function, helper);
    let cfg = Cfg::new(function);
    let doms = DominatorTree::new(function, &cfg);
    let loops = LoopInfo::new(function, &cfg, &doms);
    let steady_loop = loops
        .loops
        .iter()
        .find(|natural_loop| natural_loop.blocks.contains(&call_target))
        .unwrap_or_else(|| {
            panic!(
                "missing steady loop containing bb{}; loops={:?}",
                call_target.raw(),
                loops.loops
            )
        });

    // The call remains on the first taken edge, but no backedge can reach it.
    // This is the structural fact that preserves zero-trip/trapping behavior
    // while changing N dynamic calls into one for every non-empty execution.
    assert!(
        !steady_loop.blocks.contains(&call_block),
        "call bb{} remained in {:?}; blocks={:?}",
        call_block.raw(),
        steady_loop,
        function.blocks
    );
    assert_eq!(cfg.predecessors(call_block).len(), 1);
    let entry_guard = cfg.predecessors(call_block)[0];
    let zero_trip_target = match function
        .blocks
        .get(entry_guard)
        .map(|block| &block.terminator)
    {
        Some(Terminator::SwitchBool {
            false_target,
            true_target,
            ..
        }) if *false_target == call_block => *true_target,
        Some(Terminator::SwitchBool {
            false_target,
            true_target,
            ..
        }) if *true_target == call_block => *false_target,
        other => panic!("call predecessor is not the cloned entry guard: {other:?}"),
    };
    assert!(!steady_loop.blocks.contains(&entry_guard));
    assert!(!steady_loop.blocks.contains(&zero_trip_target));
}

#[test]
fn loop_pure_call_cse_rejects_loop_variant_argument() {
    let mut program = match build_mir(
        r#"
        int helper(int x) {
            return x * x + 1;
        }

        int main() {
            int n = getint();
            int i = 0;
            int acc = 0;
            while (i < n) {
                acc = acc + helper(i);
                i = i + 1;
            }
            return acc;
        }
        "#,
    ) {
        Ok(program) => program,
        Err(err) => panic!("{err}"),
    };
    let mut loop_simplify = LoopSimplify;
    if let Err(err) = loop_simplify.run(&mut program) {
        panic!("{err}");
    }

    let mut pass = LoopPureCallCse;
    let mut ctx = MirPassContext::default();
    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    let helper = symbol_named(&program, "helper");
    let function = function_named(&program, "main");
    let (call_block, _) = helper_call_site(function, helper);
    assert!(block_is_in_natural_loop(function, call_block));
    assert_eq!(ctx.stats.counter("loop-pure-call-cse", "calls_reused"), 0);
}

#[test]
fn loop_pure_call_cse_rejects_address_exposed_argument() {
    let mut program = pure_call_loop_program();
    let mut loop_simplify = LoopSimplify;
    if let Err(err) = loop_simplify.run(&mut program) {
        panic!("{err}");
    }

    let helper = symbol_named(&program, "helper");
    let main_symbol = symbol_named(&program, "main");
    let function = program
        .functions
        .iter_mut()
        .find(|function| function.symbol == main_symbol)
        .unwrap_or_else(|| panic!("missing main"));
    let n = local_named(function, "n");
    let address = push_temp_pointer_local(&mut function.locals, "n.address");
    let (_, call_target) = helper_call_site(function, helper);
    let body = function
        .blocks
        .get_mut(call_target)
        .unwrap_or_else(|| panic!("missing helper continuation"));
    body.statements.insert(
        0,
        Statement::Assign {
            place: Place::Local(address),
            rvalue: Rvalue::AddressOf(Place::Local(n)),
        },
    );
    body.statements.insert(
        1,
        Statement::Store {
            address: copy_local(address),
            value: const_i32(1),
            ty: ScalarType::I32,
        },
    );
    if let Err(err) = verify_mir_program(&program) {
        panic!("invalid address-exposed loop pure-call fixture: {err}");
    }

    let mut pass = LoopPureCallCse;
    let mut ctx = MirPassContext::default();
    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    let function = function_named(&program, "main");
    let (call_block, _) = helper_call_site(function, helper);
    assert!(block_is_in_natural_loop(function, call_block));
    assert_eq!(ctx.stats.counter("loop-pure-call-cse", "calls_reused"), 0);
    assert_eq!(
        ctx.stats
            .counter("loop-pure-call-cse", "rejected_modified_argument"),
        1
    );
}

#[test]
fn loop_pure_call_cse_rejects_address_taken_result() {
    let mut program = pure_call_loop_program();
    let mut loop_simplify = LoopSimplify;
    if let Err(err) = loop_simplify.run(&mut program) {
        panic!("{err}");
    }

    let helper = symbol_named(&program, "helper");
    let main_symbol = symbol_named(&program, "main");
    let function = program
        .functions
        .iter_mut()
        .find(|function| function.symbol == main_symbol)
        .unwrap_or_else(|| panic!("missing main"));
    let (call_result, call_target) = function
        .blocks
        .iter()
        .find_map(|(_, block)| match &block.terminator {
            Terminator::Call {
                callee,
                destination: Some(Place::Local(result)),
                target,
                ..
            } if *callee == helper => Some((*result, *target)),
            _ => None,
        })
        .unwrap_or_else(|| panic!("missing helper call"));
    let result_address = push_temp_pointer_local(&mut function.locals, "result_address");
    let body = function
        .blocks
        .get_mut(call_target)
        .unwrap_or_else(|| panic!("missing helper continuation"));
    // Model the otherwise invisible aliasing counterexample directly in MIR:
    // after the first use, an indirect store corrupts the call destination.
    // The original next iteration restores it by calling helper again.
    body.statements.push(Statement::Assign {
        place: Place::Local(result_address),
        rvalue: Rvalue::AddressOf(Place::Local(call_result)),
    });
    body.statements.push(Statement::Store {
        address: copy_local(result_address),
        value: const_i32(7),
        ty: ScalarType::I32,
    });

    let mut pass = LoopPureCallCse;
    let mut ctx = MirPassContext::default();
    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }
    if let Err(err) = verify_mir_program(&program) {
        panic!("{err}");
    }

    let function = function_named(&program, "main");
    let (call_block, _) = helper_call_site(function, helper);
    assert!(block_is_in_natural_loop(function, call_block));
    assert_eq!(ctx.stats.counter("loop-pure-call-cse", "calls_reused"), 0);
}

#[test]
fn loop_pure_call_cse_rejects_second_function_wide_definition() {
    let mut program = pure_call_loop_program();
    let mut loop_simplify = LoopSimplify;
    if let Err(err) = loop_simplify.run(&mut program) {
        panic!("{err}");
    }

    let helper = symbol_named(&program, "helper");
    let main_symbol = symbol_named(&program, "main");
    let function = program
        .functions
        .iter_mut()
        .find(|function| function.symbol == main_symbol)
        .unwrap_or_else(|| panic!("missing main"));
    let call_result = function
        .blocks
        .iter()
        .find_map(|(_, block)| match &block.terminator {
            Terminator::Call {
                callee,
                destination: Some(Place::Local(result)),
                ..
            } if *callee == helper => Some(*result),
            _ => None,
        })
        .unwrap_or_else(|| panic!("missing helper call"));
    let exit = function
        .blocks
        .iter_mut()
        .find_map(|(_, block)| matches!(block.terminator, Terminator::Return(_)).then_some(block))
        .unwrap_or_else(|| panic!("missing loop exit"));
    exit.statements.push(Statement::Assign {
        place: Place::Local(call_result),
        rvalue: Rvalue::Use(const_i32(99)),
    });

    let mut pass = LoopPureCallCse;
    let mut ctx = MirPassContext::default();
    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    let function = function_named(&program, "main");
    let (call_block, _) = helper_call_site(function, helper);
    assert!(block_is_in_natural_loop(function, call_block));
    assert_eq!(ctx.stats.counter("loop-pure-call-cse", "calls_reused"), 0);
}

#[test]
fn loop_pure_call_cse_rejects_indexed_entry_discriminator_growth() {
    let mut program = pure_call_loop_program();
    let mut loop_simplify = LoopSimplify;
    if let Err(err) = loop_simplify.run(&mut program) {
        panic!("{err}");
    }

    let helper = symbol_named(&program, "helper");
    let guard = symbol_named(&program, "guard");
    let main_symbol = symbol_named(&program, "main");
    let header = {
        let function = function_named(&program, "main");
        let (call_block, _) = helper_call_site(function, helper);
        let cfg = Cfg::new(function);
        assert_eq!(cfg.predecessors(call_block).len(), 1);
        cfg.predecessors(call_block)[0]
    };
    let function = program
        .functions
        .iter_mut()
        .find(|function| function.symbol == main_symbol)
        .unwrap_or_else(|| panic!("missing main"));
    let block = function
        .blocks
        .get_mut(header)
        .unwrap_or_else(|| panic!("missing loop header"));
    let Terminator::SwitchBool { discr, .. } = &mut block.terminator else {
        panic!("loop header is not a boolean guard");
    };
    // Model a valid but expensive discriminator directly: cloning this place
    // would hide address arithmetic outside the statement-count budget.
    *discr = Operand::Copy(Box::new(Place::Index {
        base: Box::new(Place::Global(guard)),
        index: const_i32(0),
        stride: 4,
        element: ScalarType::I32,
    }));
    if let Err(err) = verify_mir_program(&program) {
        panic!("{err}");
    }

    let mut pass = LoopPureCallCse;
    let mut ctx = MirPassContext::default();
    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    let function = function_named(&program, "main");
    let (call_block, _) = helper_call_site(function, helper);
    assert!(block_is_in_natural_loop(function, call_block));
    assert_eq!(ctx.stats.counter("loop-pure-call-cse", "calls_reused"), 0);
    assert_eq!(
        ctx.stats
            .counter("loop-pure-call-cse", "rejected_header_growth"),
        1
    );
}

#[test]
fn loop_pure_call_cse_does_not_speculate_potentially_trapping_header_math() {
    let mut program = pure_call_loop_program();
    let mut loop_simplify = LoopSimplify;
    if let Err(err) = loop_simplify.run(&mut program) {
        panic!("{err}");
    }

    let helper = symbol_named(&program, "helper");
    let main_symbol = symbol_named(&program, "main");
    let header = {
        let function = function_named(&program, "main");
        let (call_block, _) = helper_call_site(function, helper);
        let cfg = Cfg::new(function);
        assert_eq!(cfg.predecessors(call_block).len(), 1);
        cfg.predecessors(call_block)[0]
    };
    let function = program
        .functions
        .iter_mut()
        .find(|function| function.symbol == main_symbol)
        .unwrap_or_else(|| panic!("missing main"));
    let divisor = function
        .locals
        .iter()
        .find_map(|(local, decl)| (decl.name.as_deref() == Some("n")).then_some(local))
        .unwrap_or_else(|| panic!("missing loop bound"));
    let quotient = push_temp_i32_local(&mut function.locals, "guard_quotient");
    function
        .blocks
        .get_mut(header)
        .unwrap_or_else(|| panic!("missing loop header"))
        .statements
        .insert(
            0,
            Statement::Assign {
                place: Place::Local(quotient),
                rvalue: binary_i32(MirBinaryOp::Div, const_i32(1), copy_local(divisor)),
            },
        );

    let mut pass = LoopPureCallCse;
    let mut ctx = MirPassContext::default();
    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    let function = function_named(&program, "main");
    let (call_block, _) = helper_call_site(function, helper);
    assert!(block_is_in_natural_loop(function, call_block));
    assert_eq!(ctx.stats.counter("loop-pure-call-cse", "calls_reused"), 0);
    assert_eq!(
        ctx.stats
            .counter("loop-pure-call-cse", "rejected_header_growth"),
        1
    );
}

#[test]
fn pure_call_cse_reuses_stable_memory_value_argument() {
    let mut program = match build_mir(
        r#"
        int data[4];

        int helper(int x) {
            return x + 1;
        }

        int main() {
            int i = getint();
            int first = helper(data[i]);
            int second = helper(data[i]);
            return first + second;
        }
        "#,
    ) {
        Ok(program) => program,
        Err(err) => panic!("{err}"),
    };

    let mut pass = PureCallCse;
    let mut ctx = MirPassContext::default();
    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    assert_eq!(call_count(&program, "main", "helper"), 1);
    assert_eq!(
        ctx.stats
            .counter("pure-call-cse", "memory_arg_calls_eliminated"),
        1
    );
}

#[test]
fn pure_call_cse_keeps_memory_argument_after_intervening_store() {
    let mut program = match build_mir(
        r#"
        int data[4];

        int helper(int x) {
            return x + 1;
        }

        int main() {
            int i = getint();
            int first = helper(data[i]);
            data[0] = 7;
            int second = helper(data[i]);
            return first + second;
        }
        "#,
    ) {
        Ok(program) => program,
        Err(err) => panic!("{err}"),
    };

    let mut pass = PureCallCse;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert_eq!(call_count(&program, "main", "helper"), 2);
}

#[test]
fn pure_call_cse_keeps_memory_argument_after_unknown_call() {
    let mut program = match build_mir(
        r#"
        int data[4];

        int helper(int x) {
            return x + 1;
        }

        int main() {
            int i = getint();
            int first = helper(data[i]);
            putint(0);
            int second = helper(data[i]);
            return first + second;
        }
        "#,
    ) {
        Ok(program) => program,
        Err(err) => panic!("{err}"),
    };

    let mut pass = PureCallCse;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert_eq!(call_count(&program, "main", "helper"), 2);
}

#[test]
fn pure_call_cse_keeps_memory_argument_after_index_redefinition() {
    let mut program = match build_mir(
        r#"
        int data[4];

        int helper(int x) {
            return x + 1;
        }

        int main() {
            int i = getint();
            int first = helper(data[i]);
            i = i + 1;
            int second = helper(data[i]);
            return first + second;
        }
        "#,
    ) {
        Ok(program) => program,
        Err(err) => panic!("{err}"),
    };

    let mut pass = PureCallCse;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert_eq!(call_count(&program, "main", "helper"), 2);
}

#[test]
fn loop_overwrite_elim_keeps_only_final_readonly_call_iteration() {
    let mut symbols = SymbolTable::new();
    let getarray = symbols.alloc(runtime_function_symbol(
        "array_input",
        FunctionSig {
            ret: HirType::I32,
            params: vec![ParamSig::array(ScalarType::I32, Vec::new())],
        },
    ));
    symbols.set_function_contract(
        getarray,
        starlight_compiler::hir::symbol::FunctionContract {
            returns_nonnegative: true,
        },
    );
    let array = symbols.alloc(Symbol {
        id: SymbolId::from_raw(0),
        name: "a".to_string(),
        kind: SymbolKind::GlobalObject,
        ty: HirType::I32,
        array: None,
        is_const: false,
        const_value: None,
        signature: None,
        common_c_signature: None,
    });
    let main = symbols.alloc(function_symbol(
        "main",
        FunctionSig {
            ret: HirType::I32,
            params: Vec::new(),
        },
    ));
    let helper = symbols.alloc(function_symbol(
        "helper",
        FunctionSig {
            ret: HirType::I32,
            params: vec![ParamSig::scalar(HirType::I32)],
        },
    ));

    let mut main_locals = Arena::new();
    let n = push_i32_local(&mut main_locals, "n");
    let arr = push_temp_pointer_local(&mut main_locals, "arr");
    let len = push_temp_i32_local(&mut main_locals, "len");
    let cond = push_temp_i32_local(&mut main_locals, "cond");
    let call_result = push_temp_i32_local(&mut main_locals, "call_result");
    let rem = push_temp_i32_local(&mut main_locals, "rem");
    let ans = push_i32_local(&mut main_locals, "ans");
    let dec = push_temp_i32_local(&mut main_locals, "dec");
    let dec_copies = (0..6)
        .map(|index| push_temp_i32_local(&mut main_locals, &format!("dec_copy{index}")))
        .collect::<Vec<_>>();

    let mut main_blocks = Arena::new();
    main_blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(arr),
            rvalue: Rvalue::AddressOf(Place::Global(array)),
        }],
        terminator: Terminator::Call {
            callee: getarray,
            args: vec![copy_local(arr)],
            destination: Some(Place::Local(len)),
            target: BasicBlockId::from_raw(1),
        },
    });
    main_blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(n),
            rvalue: Rvalue::Use(copy_local(len)),
        }],
        terminator: Terminator::Goto(BasicBlockId::from_raw(2)),
    });
    main_blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(cond),
            rvalue: binary_i32(MirBinaryOp::Ne, copy_local(n), const_i32(0)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(cond),
            false_target: BasicBlockId::from_raw(5),
            true_target: BasicBlockId::from_raw(3),
        },
    });
    main_blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Call {
            callee: helper,
            args: vec![copy_local(n)],
            destination: Some(Place::Local(call_result)),
            target: BasicBlockId::from_raw(4),
        },
    });
    let mut latch_statements = vec![
        Statement::Assign {
            place: Place::Local(rem),
            rvalue: binary_i32(MirBinaryOp::Rem, copy_local(call_result), const_i32(7)),
        },
        Statement::Assign {
            place: Place::Local(ans),
            rvalue: Rvalue::Use(copy_local(rem)),
        },
        Statement::Assign {
            place: Place::Local(dec),
            rvalue: binary_i32(MirBinaryOp::Sub, copy_local(n), const_i32(1)),
        },
    ];
    let mut copied_dec = dec;
    for dec_copy in dec_copies {
        latch_statements.push(Statement::Assign {
            place: Place::Local(dec_copy),
            rvalue: Rvalue::Use(copy_local(copied_dec)),
        });
        copied_dec = dec_copy;
    }
    latch_statements.push(Statement::Assign {
        place: Place::Local(n),
        rvalue: Rvalue::Use(copy_local(copied_dec)),
    });
    main_blocks.push(BasicBlock {
        statements: latch_statements,
        terminator: Terminator::Goto(BasicBlockId::from_raw(2)),
    });
    main_blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(ans))),
    });

    let mut helper_locals = Arena::new();
    let param = push_param_i32_local(&mut helper_locals, "x");
    let plus_one = push_temp_i32_local(&mut helper_locals, "plus_one");
    let mut helper_blocks = Arena::new();
    helper_blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(plus_one),
            rvalue: binary_i32(MirBinaryOp::Add, copy_local(param), const_i32(1)),
        }],
        terminator: Terminator::Return(Some(copy_local(plus_one))),
    });

    let mut program = MirProgram {
        symbols,
        globals: vec![i32_array_global(array, 16)],
        functions: vec![
            MirFunction {
                symbol: main,
                sig: FunctionSig {
                    ret: HirType::I32,
                    params: Vec::new(),
                },
                locals: main_locals,
                blocks: main_blocks,
                entry: BasicBlockId::from_raw(0),
            },
            MirFunction {
                symbol: helper,
                sig: FunctionSig {
                    ret: HirType::I32,
                    params: vec![ParamSig::scalar(HirType::I32)],
                },
                locals: helper_locals,
                blocks: helper_blocks,
                entry: BasicBlockId::from_raw(0),
            },
        ],
    };

    let mut addressed = program.clone();
    let answer_pointer =
        push_temp_pointer_local(&mut addressed.functions[0].locals, "answer.address");
    test_block_mut(&mut addressed.functions[0], 0)
        .statements
        .insert(
            0,
            Statement::Assign {
                place: Place::Local(answer_pointer),
                rvalue: Rvalue::AddressOf(Place::Local(ans)),
            },
        );
    test_block_mut(&mut addressed.functions[0], 5).terminator =
        Terminator::Return(Some(copy_place(Place::Deref(answer_pointer))));
    let mut addressed_context = MirPassContext::default();
    LoopOverwriteElim
        .run_with_context(&mut addressed, &mut addressed_context)
        .unwrap_or_else(|error| panic!("{error}"));
    assert_eq!(
        addressed_context
            .stats
            .counter("loop-overwrite-elimination", "loops_rewritten"),
        0,
        "address-exposed loop state must remain observable"
    );

    let mut pass = LoopOverwriteElim;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let main_function = &program.functions[0];
    let Terminator::Call { args, .. } = &test_block(main_function, 3).terminator else {
        panic!("expected retained helper call");
    };
    assert_eq!(args, &vec![const_i32(1)]);
    let latch = test_block(main_function, 4);
    assert_eq!(
        latch.statements[9],
        Statement::Assign {
            place: Place::Local(n),
            rvalue: Rvalue::Use(const_i32(0)),
        }
    );
    assert_eq!(
        latch.terminator,
        Terminator::Goto(BasicBlockId::from_raw(5))
    );
}

#[test]
fn loop_overwrite_elim_rejects_readonly_call_without_totality_proof() {
    let mut program = match build_mir(
        r#"
        int helper(int value) {
            int divisor = value - 2;
            return 100 / divisor;
        }

        int main() {
            int n = 5;
            int ans = 0;
            while (n) {
                ans = helper(n);
                n = n - 1;
            }
            return ans;
        }
        "#,
    ) {
        Ok(program) => program,
        Err(error) => panic!("{error}"),
    };
    let mut context = MirPassContext::default();

    if let Err(error) = LoopOverwriteElim.run_with_context(&mut program, &mut context) {
        panic!("{error}");
    }

    assert_eq!(
        context
            .stats
            .counter("loop-overwrite-elimination", "loops_rewritten"),
        0,
        "collapsing to the final iteration would skip the helper call at n == 2"
    );
}

#[test]
fn loop_overwrite_elim_rejects_readonly_call_without_termination_proof() {
    let mut program = match build_mir(
        r#"
        int helper(int value) {
            if (value == 2) {
                while (1) {
                }
            }
            return value + 1;
        }

        int main() {
            int n = 5;
            int ans = 0;
            while (n) {
                ans = helper(n);
                n = n - 1;
            }
            return ans;
        }
        "#,
    ) {
        Ok(program) => program,
        Err(error) => panic!("{error}"),
    };
    let mut context = MirPassContext::default();

    if let Err(error) = LoopOverwriteElim.run_with_context(&mut program, &mut context) {
        panic!("{error}");
    }

    assert_eq!(
        context
            .stats
            .counter("loop-overwrite-elimination", "loops_rewritten"),
        0,
        "collapsing to the final iteration would skip the non-returning helper call at n == 2"
    );
}

#[test]
fn function_totality_rejects_reachable_unreachable_terminator() {
    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Unreachable,
    });
    let program = program_with_main(Arena::new(), blocks);
    let main = program.functions[0].symbol;

    assert!(
        !FunctionEffectAnalysis::new(&program).is_total(main),
        "a reachable unreachable terminator does not prove normal return"
    );
}

#[test]
fn loop_overwrite_elim_rejects_skipped_body_statement_without_totality_proof() {
    let mut program = match build_mir(
        r#"
        int helper(int value) {
            return value + 1;
        }

        int main() {
            int n = 5;
            int shadow = 0;
            int ans = 0;
            while (n) {
                shadow = 100 / (n - 2);
                ans = helper(n);
                n = n - 1;
            }
            return ans;
        }
        "#,
    ) {
        Ok(program) => program,
        Err(error) => panic!("{error}"),
    };
    let mut context = MirPassContext::default();

    if let Err(error) = LoopOverwriteElim.run_with_context(&mut program, &mut context) {
        panic!("{error}");
    }

    assert_eq!(
        context
            .stats
            .counter("loop-overwrite-elimination", "loops_rewritten"),
        0,
        "the skipped body statement can trap on an earlier iteration"
    );
}

#[test]
fn loop_overwrite_elim_rejects_skipped_move_consumption() {
    let mut program = match build_mir(
        r#"
        int helper(int value) {
            return value + 1;
        }

        int main() {
            int n = 2;
            int token = 7;
            int ans = 0;
            while (n) {
                ans = helper(n);
                n = n - 1;
            }
            return ans;
        }
        "#,
    ) {
        Ok(program) => program,
        Err(error) => panic!("{error}"),
    };
    let helper = program
        .symbols
        .iter()
        .find_map(|(symbol, declaration)| (declaration.name == "helper").then_some(symbol))
        .unwrap_or_else(|| panic!("missing helper symbol"));
    let function = program
        .functions
        .iter_mut()
        .find(|function| {
            program
                .symbols
                .get(function.symbol)
                .is_some_and(|symbol| symbol.name == "main")
        })
        .unwrap_or_else(|| panic!("missing main function"));
    let token = local_named(function, "token");
    let consumed = push_temp_i32_local(&mut function.locals, "consumed");
    let call_block = function
        .blocks
        .iter()
        .find_map(|(block, data)| {
            matches!(data.terminator, Terminator::Call { callee, .. } if callee == helper)
                .then_some(block)
        })
        .unwrap_or_else(|| panic!("missing loop call block"));
    function
        .blocks
        .get_mut(call_block)
        .unwrap_or_else(|| panic!("missing loop call block"))
        .statements
        .push(Statement::Assign {
            place: Place::Local(consumed),
            rvalue: Rvalue::Use(Operand::Move(Box::new(Place::Local(token)))),
        });

    let mut context = MirPassContext::default();
    if let Err(error) = LoopOverwriteElim.run_with_context(&mut program, &mut context) {
        panic!("{error}");
    }

    assert_eq!(
        context
            .stats
            .counter("loop-overwrite-elimination", "loops_rewritten"),
        0,
        "collapsing two iterations to one would erase a Move consumption"
    );
}

#[test]
fn loop_overwrite_elim_rejects_skipped_move_in_address_computation() {
    let mut program = match build_mir(
        r#"
        int helper(int value) {
            return value + 1;
        }

        int main() {
            int n = 2;
            int token = 7;
            int ans = 0;
            while (n) {
                ans = helper(n);
                n = n - 1;
            }
            return ans;
        }
        "#,
    ) {
        Ok(program) => program,
        Err(error) => panic!("{error}"),
    };
    let helper = program
        .symbols
        .iter()
        .find_map(|(symbol, declaration)| (declaration.name == "helper").then_some(symbol))
        .unwrap_or_else(|| panic!("missing helper symbol"));
    let function = program
        .functions
        .iter_mut()
        .find(|function| {
            program
                .symbols
                .get(function.symbol)
                .is_some_and(|symbol| symbol.name == "main")
        })
        .unwrap_or_else(|| panic!("missing main function"));
    let token = local_named(function, "token");
    let array = push_i32_array_local(&mut function.locals, "array", 4);
    let address = push_temp_pointer_local(&mut function.locals, "address");
    let call_block = function
        .blocks
        .iter()
        .find_map(|(block, data)| {
            matches!(data.terminator, Terminator::Call { callee, .. } if callee == helper)
                .then_some(block)
        })
        .unwrap_or_else(|| panic!("missing loop call block"));
    function
        .blocks
        .get_mut(call_block)
        .unwrap_or_else(|| panic!("missing loop call block"))
        .statements
        .push(Statement::Assign {
            place: Place::Local(address),
            rvalue: Rvalue::AddressOf(Place::Index {
                base: Box::new(Place::Local(array)),
                index: Operand::Move(Box::new(Place::Local(token))),
                stride: 1,
                element: ScalarType::I32,
            }),
        });

    let mut context = MirPassContext::default();
    if let Err(error) = LoopOverwriteElim.run_with_context(&mut program, &mut context) {
        panic!("{error}");
    }

    assert_eq!(
        context
            .stats
            .counter("loop-overwrite-elimination", "loops_rewritten"),
        0,
        "collapsing two iterations to one would erase the nested Move consumption"
    );
}

#[test]
fn loop_overwrite_elim_rejects_skipped_header_prefix_without_totality_proof() {
    let mut program = match build_mir(
        r#"
        int helper(int value) {
            return value + 1;
        }

        int main() {
            int n = 2;
            int ans = 0;
            while (n) {
                ans = helper(n);
                n = n - 1;
            }
            return ans;
        }
        "#,
    ) {
        Ok(program) => program,
        Err(error) => panic!("{error}"),
    };
    let function = program
        .functions
        .iter_mut()
        .find(|function| {
            program
                .symbols
                .get(function.symbol)
                .is_some_and(|symbol| symbol.name == "main")
        })
        .unwrap_or_else(|| panic!("missing main function"));
    let induction = local_named(function, "n");
    let divisor = push_temp_i32_local(&mut function.locals, "header.divisor");
    let quotient = push_temp_i32_local(&mut function.locals, "header.quotient");
    let header = function
        .blocks
        .iter()
        .find_map(|(block_id, block)| {
            matches!(block.terminator, Terminator::SwitchBool { .. }).then_some(block_id)
        })
        .unwrap_or_else(|| panic!("missing countdown header"));
    test_block_mut(function, header.raw()).statements.splice(
        0..0,
        [
            Statement::Assign {
                place: Place::Local(divisor),
                rvalue: binary_i32(MirBinaryOp::Sub, copy_local(induction), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(quotient),
                rvalue: binary_i32(MirBinaryOp::Div, const_i32(100), copy_local(divisor)),
            },
        ],
    );

    let mut context = MirPassContext::default();
    if let Err(error) = LoopOverwriteElim.run_with_context(&mut program, &mut context) {
        panic!("{error}");
    }

    assert_eq!(
        context
            .stats
            .counter("loop-overwrite-elimination", "loops_rewritten"),
        0,
        "collapsing to n == 1 would skip the header division by zero"
    );
}

#[test]
fn loop_overwrite_elim_rejects_observable_final_header_value() {
    let mut program = match build_mir(
        r#"
        int helper(int value) {
            return value + 1;
        }

        int main() {
            int n = 2;
            int ans = 0;
            while (n) {
                ans = helper(n);
                n = n - 1;
            }
            return ans;
        }
        "#,
    ) {
        Ok(program) => program,
        Err(error) => panic!("{error}"),
    };
    let function = program
        .functions
        .iter_mut()
        .find(|function| {
            program
                .symbols
                .get(function.symbol)
                .is_some_and(|symbol| symbol.name == "main")
        })
        .unwrap_or_else(|| panic!("missing main function"));
    let (condition, exit) = function
        .blocks
        .iter()
        .find_map(|(_, block)| match &block.terminator {
            Terminator::SwitchBool {
                discr: Operand::Copy(place),
                false_target,
                ..
            } => match place.as_ref() {
                Place::Local(condition) => Some((*condition, *false_target)),
                _ => None,
            },
            _ => None,
        })
        .unwrap_or_else(|| panic!("missing countdown header"));
    function
        .blocks
        .get_mut(exit)
        .unwrap_or_else(|| panic!("missing countdown exit"))
        .terminator = Terminator::Return(Some(copy_local(condition)));

    let mut context = MirPassContext::default();
    if let Err(error) = LoopOverwriteElim.run_with_context(&mut program, &mut context) {
        panic!("{error}");
    }

    assert_eq!(
        context
            .stats
            .counter("loop-overwrite-elimination", "loops_rewritten"),
        0,
        "the removed final header evaluation supplies the observable false guard"
    );
}

#[test]
fn loop_overwrite_elim_rejects_loop_carried_scalar_state() {
    let mut program = match build_mir(
        r#"
        int helper(int value) {
            return value + 1;
        }

        int main() {
            int count = 5;
            int sum = 0;
            int result = 0;
            while (count) {
                sum = sum + count;
                result = helper(count);
                count = count - 1;
            }
            return result + sum;
        }
        "#,
    ) {
        Ok(program) => program,
        Err(error) => panic!("{error}"),
    };
    let mut context = MirPassContext::default();

    if let Err(error) = LoopOverwriteElim.run_with_context(&mut program, &mut context) {
        panic!("{error}");
    }

    assert_eq!(
        context
            .stats
            .counter("loop-overwrite-elimination", "loops_rewritten"),
        0
    );
    assert_eq!(call_count(&program, "main", "helper"), 1);
}

#[test]
fn pure_call_cse_keeps_call_after_argument_redefinition() {
    let mut symbols = SymbolTable::new();
    let main = symbols.alloc(function_symbol(
        "main",
        FunctionSig {
            ret: HirType::I32,
            params: Vec::new(),
        },
    ));
    let helper = symbols.alloc(function_symbol(
        "helper",
        FunctionSig {
            ret: HirType::I32,
            params: vec![ParamSig::scalar(HirType::I32)],
        },
    ));

    let mut main_locals = Arena::new();
    let x = push_i32_local(&mut main_locals, "x");
    let first = push_temp_i32_local(&mut main_locals, "first");
    let second = push_temp_i32_local(&mut main_locals, "second");
    let mut main_blocks = Arena::new();
    main_blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Call {
            callee: helper,
            args: vec![copy_local(x)],
            destination: Some(Place::Local(first)),
            target: BasicBlockId::from_raw(1),
        },
    });
    main_blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(x),
            rvalue: binary_i32(MirBinaryOp::Add, copy_local(x), const_i32(1)),
        }],
        terminator: Terminator::Call {
            callee: helper,
            args: vec![copy_local(x)],
            destination: Some(Place::Local(second)),
            target: BasicBlockId::from_raw(2),
        },
    });
    main_blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(second))),
    });

    let mut helper_locals = Arena::new();
    let param = push_param_i32_local(&mut helper_locals, "x");
    let mut helper_blocks = Arena::new();
    helper_blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(param))),
    });

    let mut program = MirProgram {
        symbols,
        globals: Vec::new(),
        functions: vec![
            MirFunction {
                symbol: main,
                sig: FunctionSig {
                    ret: HirType::I32,
                    params: Vec::new(),
                },
                locals: main_locals,
                blocks: main_blocks,
                entry: BasicBlockId::from_raw(0),
            },
            MirFunction {
                symbol: helper,
                sig: FunctionSig {
                    ret: HirType::I32,
                    params: vec![ParamSig::scalar(HirType::I32)],
                },
                locals: helper_locals,
                blocks: helper_blocks,
                entry: BasicBlockId::from_raw(0),
            },
        ],
    };

    let mut pass = PureCallCse;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert!(matches!(
        test_block(&program.functions[0], 1).terminator,
        Terminator::Call { .. }
    ));
}

#[test]
fn inline_small_inlines_leaf_function_with_array_local() {
    let mut symbols = SymbolTable::new();
    let main = symbols.alloc(function_symbol(
        "main",
        FunctionSig {
            ret: HirType::I32,
            params: Vec::new(),
        },
    ));
    let callee = symbols.alloc(function_symbol(
        "callee",
        FunctionSig {
            ret: HirType::I32,
            params: Vec::new(),
        },
    ));

    let mut main_locals = Arena::new();
    let result = push_i32_local(&mut main_locals, "result");
    let mut main_blocks = Arena::new();
    main_blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Call {
            callee,
            args: Vec::new(),
            destination: Some(Place::Local(result)),
            target: BasicBlockId::from_raw(1),
        },
    });
    main_blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(result))),
    });

    let mut callee_locals = Arena::new();
    let arr = callee_locals.push(LocalDecl {
        name: Some("arr".to_string()),
        ty: MirType::I32,
        object: Some(starlight_compiler::mir::MirObjectType {
            element: ScalarType::I32,
            dims: vec![4],
            layout: None,
        }),
        kind: LocalKind::Source,
    });
    let mut callee_blocks = Arena::new();
    callee_blocks.push(BasicBlock {
        statements: vec![zero_init_i32(arr, 4)],
        terminator: Terminator::Return(Some(const_i32(7))),
    });

    let mut program = MirProgram {
        symbols,
        globals: Vec::new(),
        functions: vec![
            MirFunction {
                symbol: main,
                sig: FunctionSig {
                    ret: HirType::I32,
                    params: Vec::new(),
                },
                locals: main_locals,
                blocks: main_blocks,
                entry: BasicBlockId::from_raw(0),
            },
            MirFunction {
                symbol: callee,
                sig: FunctionSig {
                    ret: HirType::I32,
                    params: Vec::new(),
                },
                locals: callee_locals,
                blocks: callee_blocks,
                entry: BasicBlockId::from_raw(0),
            },
        ],
    };

    let mut pass = InlineSmall;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let main_function = &program.functions[0];
    assert!(
        main_function
            .blocks
            .iter()
            .all(|(_, block)| !matches!(block.terminator, Terminator::Call { .. }))
    );
    assert!(main_function.locals.iter().any(|(_, local)| {
        local
            .object
            .as_ref()
            .is_some_and(|object| object.dims.as_slice() == [4])
    }));
}

#[test]
fn inline_small_keeps_large_compiler_frame_out_of_caller_frame() {
    let mut program = match build_mir(
        r#"
        int callee() {
            int values[32] = {};
            return values[0];
        }

        int main() {
            return callee();
        }
        "#,
    ) {
        Ok(program) => program,
        Err(err) => panic!("{err}"),
    };
    let callee = function_named(&program, "callee").symbol;
    let Some(callee_function) = program
        .functions
        .iter_mut()
        .find(|function| function.symbol == callee)
    else {
        panic!("missing callee");
    };
    let Some(frame) = callee_function.locals.iter().find_map(|(local, decl)| {
        decl.object
            .as_ref()
            .is_some_and(|object| object.dims.as_slice() == [32])
            .then_some(local)
    }) else {
        panic!("missing compiler frame");
    };
    let Some(frame_decl) = callee_function.locals.get_mut(frame) else {
        panic!("missing compiler frame declaration");
    };
    frame_decl.kind = LocalKind::CompilerFrame;
    let mut pass = InlineSmall;

    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert!(program.functions.iter().any(|function| {
        function.blocks.iter().any(|(_, block)| {
            matches!(block.terminator, Terminator::Call { callee: called, .. } if called == callee)
        })
    }));
}

#[test]
fn inline_small_inlines_non_recursive_nested_calls() {
    let mut symbols = SymbolTable::new();
    let main = symbols.alloc(function_symbol(
        "main",
        FunctionSig {
            ret: HirType::I32,
            params: Vec::new(),
        },
    ));
    let wrapper = symbols.alloc(function_symbol(
        "wrapper",
        FunctionSig {
            ret: HirType::I32,
            params: Vec::new(),
        },
    ));
    let leaf = symbols.alloc(function_symbol(
        "leaf",
        FunctionSig {
            ret: HirType::I32,
            params: Vec::new(),
        },
    ));

    let mut main_locals = Arena::new();
    let main_result = push_i32_local(&mut main_locals, "result");
    let mut main_blocks = Arena::new();
    main_blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Call {
            callee: wrapper,
            args: Vec::new(),
            destination: Some(Place::Local(main_result)),
            target: BasicBlockId::from_raw(1),
        },
    });
    main_blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(main_result))),
    });

    let mut wrapper_locals = Arena::new();
    let wrapper_result = push_temp_i32_local(&mut wrapper_locals, "result");
    let mut wrapper_blocks = Arena::new();
    wrapper_blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Call {
            callee: leaf,
            args: Vec::new(),
            destination: Some(Place::Local(wrapper_result)),
            target: BasicBlockId::from_raw(1),
        },
    });
    wrapper_blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(wrapper_result))),
    });

    let leaf_locals = Arena::new();
    let mut leaf_blocks = Arena::new();
    leaf_blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(const_i32(11))),
    });

    let mut program = MirProgram {
        symbols,
        globals: Vec::new(),
        functions: vec![
            MirFunction {
                symbol: main,
                sig: FunctionSig {
                    ret: HirType::I32,
                    params: Vec::new(),
                },
                locals: main_locals,
                blocks: main_blocks,
                entry: BasicBlockId::from_raw(0),
            },
            MirFunction {
                symbol: wrapper,
                sig: FunctionSig {
                    ret: HirType::I32,
                    params: Vec::new(),
                },
                locals: wrapper_locals,
                blocks: wrapper_blocks,
                entry: BasicBlockId::from_raw(0),
            },
            MirFunction {
                symbol: leaf,
                sig: FunctionSig {
                    ret: HirType::I32,
                    params: Vec::new(),
                },
                locals: leaf_locals,
                blocks: leaf_blocks,
                entry: BasicBlockId::from_raw(0),
            },
        ],
    };

    let mut pass = InlineSmall;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let main_function = &program.functions[0];
    assert!(
        main_function
            .blocks
            .iter()
            .all(|(_, block)| !matches!(block.terminator, Terminator::Call { .. }))
    );
    assert!(
        main_function
            .blocks
            .iter()
            .flat_map(|(_, block)| block.statements.iter())
            .any(|statement| matches!(
                statement,
                Statement::Assign {
                    rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(11))),
                    ..
                }
            ))
    );
}

#[test]
fn inline_small_inlines_tiny_leaf_into_large_caller() {
    let mut symbols = SymbolTable::new();
    let main = symbols.alloc(function_symbol(
        "main",
        FunctionSig {
            ret: HirType::I32,
            params: Vec::new(),
        },
    ));
    let leaf = symbols.alloc(function_symbol(
        "leaf",
        FunctionSig {
            ret: HirType::I32,
            params: Vec::new(),
        },
    ));

    let mut main_locals = Arena::new();
    let scratch = push_i32_local(&mut main_locals, "scratch");
    let result = push_i32_local(&mut main_locals, "result");
    let mut statements = Vec::new();
    for _ in 0..1700 {
        statements.push(Statement::Assign {
            place: Place::Local(scratch),
            rvalue: Rvalue::Use(const_i32(0)),
        });
    }
    let mut main_blocks = Arena::new();
    main_blocks.push(BasicBlock {
        statements,
        terminator: Terminator::Call {
            callee: leaf,
            args: Vec::new(),
            destination: Some(Place::Local(result)),
            target: BasicBlockId::from_raw(1),
        },
    });
    main_blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(result))),
    });

    let leaf_locals = Arena::new();
    let mut leaf_blocks = Arena::new();
    leaf_blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(const_i32(7))),
    });

    let mut program = MirProgram {
        symbols,
        globals: Vec::new(),
        functions: vec![
            MirFunction {
                symbol: main,
                sig: FunctionSig {
                    ret: HirType::I32,
                    params: Vec::new(),
                },
                locals: main_locals,
                blocks: main_blocks,
                entry: BasicBlockId::from_raw(0),
            },
            MirFunction {
                symbol: leaf,
                sig: FunctionSig {
                    ret: HirType::I32,
                    params: Vec::new(),
                },
                locals: leaf_locals,
                blocks: leaf_blocks,
                entry: BasicBlockId::from_raw(0),
            },
        ],
    };

    let mut pass = InlineSmall;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let main_function = &program.functions[0];
    assert!(
        main_function
            .blocks
            .iter()
            .all(|(_, block)| !matches!(block.terminator, Terminator::Call { .. }))
    );
    assert!(
        main_function
            .blocks
            .iter()
            .flat_map(|(_, block)| block.statements.iter())
            .any(|statement| matches!(
                statement,
                Statement::Assign {
                    rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(7))),
                    ..
                }
            ))
    );
}

#[test]
fn inline_small_rejects_recursive_candidates() {
    let mut symbols = SymbolTable::new();
    let main = symbols.alloc(function_symbol(
        "main",
        FunctionSig {
            ret: HirType::I32,
            params: Vec::new(),
        },
    ));
    let recursive = symbols.alloc(function_symbol(
        "recursive",
        FunctionSig {
            ret: HirType::I32,
            params: Vec::new(),
        },
    ));

    let mut main_locals = Arena::new();
    let main_result = push_i32_local(&mut main_locals, "result");
    let mut main_blocks = Arena::new();
    main_blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Call {
            callee: recursive,
            args: Vec::new(),
            destination: Some(Place::Local(main_result)),
            target: BasicBlockId::from_raw(1),
        },
    });
    main_blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(main_result))),
    });

    let mut recursive_locals = Arena::new();
    let recursive_result = push_temp_i32_local(&mut recursive_locals, "result");
    let mut recursive_blocks = Arena::new();
    recursive_blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Call {
            callee: recursive,
            args: Vec::new(),
            destination: Some(Place::Local(recursive_result)),
            target: BasicBlockId::from_raw(1),
        },
    });
    recursive_blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(recursive_result))),
    });

    let mut program = MirProgram {
        symbols,
        globals: Vec::new(),
        functions: vec![
            MirFunction {
                symbol: main,
                sig: FunctionSig {
                    ret: HirType::I32,
                    params: Vec::new(),
                },
                locals: main_locals,
                blocks: main_blocks,
                entry: BasicBlockId::from_raw(0),
            },
            MirFunction {
                symbol: recursive,
                sig: FunctionSig {
                    ret: HirType::I32,
                    params: Vec::new(),
                },
                locals: recursive_locals,
                blocks: recursive_blocks,
                entry: BasicBlockId::from_raw(0),
            },
        ],
    };

    let mut pass = InlineSmall;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert!(program.functions[0].blocks.iter().any(|(_, block)| {
        matches!(
            block.terminator,
            Terminator::Call { callee, .. } if callee == recursive
        )
    }));
}

#[test]
fn inline_recursive_guards_bypasses_direct_base_returns() {
    let (mut program, recursive, _, _) = recursive_guard_test_program(0, 16, false);
    let original_blocks = program.functions[0].blocks.len();

    let mut pass = InlineRecursiveGuards;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }
    if let Err(err) = verify_mir_program(&program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    assert!(function.blocks.len() > original_blocks);
    assert!(matches!(
        test_block(function, 5).terminator,
        Terminator::Goto(_)
    ));
    // The non-base edge retains one residual call; only the proven direct
    // base-return edges bypass it.
    assert_eq!(self_call_count(function, recursive), 1);
    let direct_equality_guards = function
        .blocks
        .iter()
        .filter(|(_, block)| {
            matches!(
                &block.terminator,
                Terminator::SwitchInt { cases, .. }
                    if cases.len() == 1 && cases[0].value == -1
            )
        })
        .collect::<Vec<_>>();
    assert_eq!(direct_equality_guards.len(), 1);
    assert!(
        direct_equality_guards[0]
            .1
            .statements
            .iter()
            .all(|statement| {
                !matches!(
                    statement,
                    Statement::Assign {
                        rvalue: Rvalue::Binary {
                            op: MirBinaryOp::Eq | MirBinaryOp::Ne,
                            ..
                        },
                        ..
                    }
                )
            })
    );
}

#[test]
fn inline_recursive_guards_preserves_ne_constant_side_and_targets() {
    let (mut program, _, _, result) = recursive_guard_test_program(0, 16, true);
    let Some(result) = result else {
        panic!("missing recursive test result");
    };
    let bit = local_named(&program.functions[0], "bit");
    let Statement::Assign { rvalue, .. } =
        &mut test_block_mut(&mut program.functions[0], 0).statements[0]
    else {
        panic!("missing recursive entry comparison");
    };
    *rvalue = binary_i32(MirBinaryOp::Ne, const_i32(-1), copy_local(bit));

    let mut pass = InlineRecursiveGuards;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }
    if let Err(err) = verify_mir_program(&program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    let Some((case_target, default_target)) = function.blocks.iter().find_map(|(_, block)| {
        let Terminator::SwitchInt {
            cases,
            default_target,
            ..
        } = &block.terminator
        else {
            return None;
        };
        (cases.len() == 1 && cases[0].value == -1).then_some((cases[0].target, *default_target))
    }) else {
        panic!("missing direct inequality guard");
    };
    assert_ne!(case_target, default_target);
    assert!(
        test_block(function, default_target.raw())
            .statements
            .iter()
            .any(|statement| {
                matches!(
                    statement,
                    Statement::Assign {
                        place: Place::Local(destination),
                        rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(7))),
                    } if *destination == result
                )
            })
    );
}

#[test]
fn inline_recursive_guards_keeps_direct_guard_value_with_later_use() {
    let (mut program, _, _, _) = recursive_guard_test_program(0, 16, false);
    let bit_is_base = local_named(&program.functions[0], "bit_is_base");
    let next_left = local_named(&program.functions[0], "next_left");
    let Statement::Assign { rvalue, .. } =
        &mut test_block_mut(&mut program.functions[0], 1).statements[0]
    else {
        panic!("missing recursive range setup");
    };
    *rvalue = binary_i32(MirBinaryOp::Add, copy_local(bit_is_base), const_i32(1));

    let mut pass = InlineRecursiveGuards;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }
    if let Err(err) = verify_mir_program(&program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    let Some((_, direct_guard)) = function.blocks.iter().find(|(_, block)| {
        matches!(
            &block.terminator,
            Terminator::SwitchInt { cases, .. }
                if cases.len() == 1 && cases[0].value == -1
        )
    }) else {
        panic!("missing direct equality guard");
    };
    let retained_result = direct_guard.statements.iter().find_map(|statement| {
        let Statement::Assign {
            place: Place::Local(local),
            rvalue:
                Rvalue::Binary {
                    op: MirBinaryOp::Eq,
                    ..
                },
        } = statement
        else {
            return None;
        };
        Some(*local)
    });
    let Some(retained_result) = retained_result else {
        panic!("missing retained multi-use comparison");
    };
    assert_ne!(retained_result, bit_is_base);
    assert_ne!(retained_result, next_left);
    assert!(function.blocks.iter().any(|(_, block)| {
        block.statements.iter().any(|statement| {
            matches!(
                statement,
                Statement::Assign {
                    rvalue: Rvalue::Binary {
                        lhs: Operand::Copy(place),
                        ..
                    },
                    ..
                } if place.as_ref() == &Place::Local(retained_result)
            )
        })
    }));
}

#[test]
fn inline_recursive_guards_rejects_side_effecting_prefix() {
    let (mut program, recursive, array, _) = recursive_guard_test_program(0, 16, false);
    let Some(entry) = program.functions[0]
        .blocks
        .get_mut(BasicBlockId::from_raw(0))
    else {
        panic!("missing recursive test entry");
    };
    entry.statements.insert(0, zero_init_i32(array, 4));
    let original_blocks = program.functions[0].blocks.len();

    let mut pass = InlineRecursiveGuards;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    assert_eq!(function.blocks.len(), original_blocks);
    assert!(matches!(
        test_block(function, 5).terminator,
        Terminator::Call { .. }
    ));
    assert_eq!(self_call_count(function, recursive), 1);
}

#[test]
fn inline_recursive_guards_rejects_expensive_entry_guard() {
    let (mut program, recursive, _, _) = recursive_guard_test_program(0, 16, false);
    let bit = local_named(&program.functions[0], "bit");
    let Statement::Assign { rvalue, .. } =
        &mut test_block_mut(&mut program.functions[0], 0).statements[0]
    else {
        panic!("missing recursive entry comparison");
    };
    *rvalue = binary_i32(MirBinaryOp::Div, copy_local(bit), const_i32(1));
    let original_blocks = program.functions[0].blocks.len();

    let mut pass = InlineRecursiveGuards;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert_eq!(program.functions[0].blocks.len(), original_blocks);
    assert_eq!(self_call_count(&program.functions[0], recursive), 1);
}

#[test]
fn inline_recursive_guards_rejects_materialized_guard_constant() {
    let (mut program, recursive, _, _) = recursive_guard_test_program(0, 16, false);
    let bit = local_named(&program.functions[0], "bit");
    let Statement::Assign { rvalue, .. } =
        &mut test_block_mut(&mut program.functions[0], 0).statements[0]
    else {
        panic!("missing recursive entry comparison");
    };
    *rvalue = binary_i32(MirBinaryOp::Eq, copy_local(bit), const_i32(50_000));
    let original_blocks = program.functions[0].blocks.len();

    let mut pass = InlineRecursiveGuards;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert_eq!(program.functions[0].blocks.len(), original_blocks);
    assert_eq!(self_call_count(&program.functions[0], recursive), 1);
}

#[test]
fn inline_recursive_guards_requires_two_proven_loop_iterations() {
    let (mut program, recursive, _, _) = recursive_guard_test_program(0, 1, false);
    let original_blocks = program.functions[0].blocks.len();

    let mut pass = InlineRecursiveGuards;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    assert_eq!(function.blocks.len(), original_blocks);
    assert!(matches!(
        test_block(function, 5).terminator,
        Terminator::Call { .. }
    ));
    assert_eq!(self_call_count(function, recursive), 1);
}

#[test]
fn inline_recursive_guards_rejects_unprofitable_binary_recursion() {
    let (mut program, recursive, _, _) = recursive_guard_test_program(0, 2, false);
    let original_blocks = program.functions[0].blocks.len();

    let mut pass = InlineRecursiveGuards;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert_eq!(program.functions[0].blocks.len(), original_blocks);
    assert_eq!(self_call_count(&program.functions[0], recursive), 1);
}

#[test]
fn inline_recursive_guards_charges_parameter_materialization() {
    let (mut program, recursive, _, _) = recursive_guard_test_program(0, 9, false);
    let original_blocks = program.functions[0].blocks.len();

    let mut pass = InlineRecursiveGuards;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert_eq!(program.functions[0].blocks.len(), original_blocks);
    assert_eq!(self_call_count(&program.functions[0], recursive), 1);
}

#[test]
fn inline_recursive_guards_charges_multi_instruction_rvalues() {
    let (mut program, recursive, _, _) = recursive_guard_test_program(0, 11, false);
    let bit = local_named(&program.functions[0], "bit");
    let first = push_temp_i32_local(&mut program.functions[0].locals, "extra_guard_0");
    let second = push_temp_i32_local(&mut program.functions[0].locals, "extra_guard_1");
    let entry = test_block_mut(&mut program.functions[0], 0);
    entry.statements.insert(
        0,
        Statement::Assign {
            place: Place::Local(first),
            rvalue: binary_i32(MirBinaryOp::Ge, copy_local(bit), const_i32(1)),
        },
    );
    entry.statements.insert(
        1,
        Statement::Assign {
            place: Place::Local(second),
            rvalue: binary_i32(MirBinaryOp::Ge, copy_local(first), const_i32(1)),
        },
    );
    let original_blocks = program.functions[0].blocks.len();

    let mut pass = InlineRecursiveGuards;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert_eq!(program.functions[0].blocks.len(), original_blocks);
    assert_eq!(self_call_count(&program.functions[0], recursive), 1);
}

#[test]
fn inline_recursive_guards_requires_loop_on_every_nonbase_path() {
    let (mut program, recursive, _, _) = recursive_guard_test_program(0, 16, false);
    let bit = local_named(&program.functions[0], "bit");
    let left = local_named(&program.functions[0], "left");
    let right = local_named(&program.functions[0], "right");
    let bypass_call = program.functions[0].blocks.next_id();
    let bypass_return = BasicBlockId::from_raw(bypass_call.raw() + 1);
    program.functions[0].blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Call {
            callee: recursive,
            args: vec![copy_local(bit), copy_local(left), copy_local(right)],
            destination: None,
            target: bypass_return,
        },
    });
    program.functions[0].blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(None),
    });
    test_block_mut(&mut program.functions[0], 3).terminator = Terminator::SwitchBool {
        discr: copy_local(bit),
        false_target: BasicBlockId::from_raw(4),
        true_target: bypass_call,
    };
    let original_blocks = program.functions[0].blocks.len();

    let mut pass = InlineRecursiveGuards;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }
    if let Err(err) = verify_mir_program(&program) {
        panic!("{err}");
    }

    assert_eq!(program.functions[0].blocks.len(), original_blocks);
    assert_eq!(self_call_count(&program.functions[0], recursive), 2);
}

#[test]
fn inline_recursive_guards_rejects_addressed_induction_start() {
    let (mut program, recursive, _, _) = recursive_guard_test_program(0, 16, false);
    let induction = local_named(&program.functions[0], "i");
    let address = push_temp_pointer_local(&mut program.functions[0].locals, "i_address");
    let preheader = test_block_mut(&mut program.functions[0], 3);
    preheader.statements.push(Statement::Assign {
        place: Place::Local(address),
        rvalue: Rvalue::AddressOf(Place::Local(induction)),
    });
    preheader.statements.push(Statement::Store {
        address: copy_local(address),
        value: const_i32(16),
        ty: ScalarType::I32,
    });
    let original_blocks = program.functions[0].blocks.len();

    let mut pass = InlineRecursiveGuards;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }
    if let Err(err) = verify_mir_program(&program) {
        panic!("{err}");
    }

    assert_eq!(program.functions[0].blocks.len(), original_blocks);
    assert_eq!(self_call_count(&program.functions[0], recursive), 1);
}

#[test]
fn inline_recursive_guards_respects_parameter_growth_budget() {
    let (mut program, recursive, _, _) = recursive_guard_test_program(6, 16, false);
    let original_blocks = program.functions[0].blocks.len();

    let mut pass = InlineRecursiveGuards;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    assert_eq!(function.blocks.len(), original_blocks);
    assert!(matches!(
        test_block(function, 5).terminator,
        Terminator::Call { .. }
    ));
    assert_eq!(self_call_count(function, recursive), 1);
}

#[test]
fn inline_recursive_guards_is_idempotent() {
    let (mut program, _, _, _) = recursive_guard_test_program(0, 16, false);
    let mut pass = InlineRecursiveGuards;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }
    let blocks_after_first = program.functions[0].blocks.len();
    let locals_after_first = program.functions[0].locals.len();

    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }
    if let Err(err) = verify_mir_program(&program) {
        panic!("{err}");
    }

    assert_eq!(program.functions[0].blocks.len(), blocks_after_first);
    assert_eq!(program.functions[0].locals.len(), locals_after_first);
}

#[test]
fn inline_recursive_guards_materializes_move_arguments_once() {
    let (mut program, recursive, _, _) = recursive_guard_test_program(0, 16, false);
    let bit = local_named(&program.functions[0], "bit");
    let Terminator::Call { args, .. } =
        &mut test_block_mut(&mut program.functions[0], 5).terminator
    else {
        panic!("missing recursive call");
    };
    args[0] = Operand::Move(Box::new(Place::Local(bit)));

    let mut pass = InlineRecursiveGuards;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }
    if let Err(err) = verify_mir_program(&program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    let moved_assignments = function
        .blocks
        .iter()
        .flat_map(|(_, block)| block.statements.iter())
        .filter(|statement| {
            matches!(
                statement,
                Statement::Assign {
                    rvalue: Rvalue::Use(Operand::Move(place)),
                    ..
                } if place.as_ref() == &Place::Local(bit)
            )
        })
        .count();
    assert_eq!(moved_assignments, 1);
    assert!(function.blocks.iter().all(|(_, block)| {
        !matches!(
            &block.terminator,
            Terminator::Call { callee, args, .. }
                if *callee == recursive && args.iter().any(|arg| matches!(arg, Operand::Move(_)))
        )
    }));
}

#[test]
fn inline_recursive_guards_writes_nonvoid_base_result() {
    let (mut program, _, _, result) = recursive_guard_test_program(0, 16, true);
    let Some(result) = result else {
        panic!("missing recursive result local");
    };

    let mut pass = InlineRecursiveGuards;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }
    if let Err(err) = verify_mir_program(&program) {
        panic!("{err}");
    }

    let base_assignments = program.functions[0]
        .blocks
        .iter()
        .flat_map(|(_, block)| block.statements.iter())
        .filter(|statement| {
            matches!(
                statement,
                Statement::Assign {
                    place: Place::Local(destination),
                    rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(7))),
                } if *destination == result
            )
        })
        .count();
    assert_eq!(base_assignments, 2);
}

fn recursive_guard_test_program(
    extra_params: usize,
    upper_bound: i32,
    nonvoid: bool,
) -> (MirProgram, SymbolId, LocalId, Option<LocalId>) {
    let mut symbols = SymbolTable::new();
    let signature = FunctionSig {
        ret: if nonvoid { HirType::I32 } else { HirType::Void },
        params: vec![ParamSig::scalar(HirType::I32); 3 + extra_params],
    };
    let recursive = symbols.alloc(function_symbol("recursive", signature.clone()));

    let mut locals = Arena::new();
    let bit = push_param_i32_local(&mut locals, "bit");
    let left = push_param_i32_local(&mut locals, "left");
    let right = push_param_i32_local(&mut locals, "right");
    let mut call_args = vec![copy_local(bit), copy_local(left), copy_local(right)];
    for index in 0..extra_params {
        let param = push_param_i32_local(&mut locals, &format!("extra_{index}"));
        call_args.push(copy_local(param));
    }
    let array = push_i32_array_local(&mut locals, "scratch", 4);
    let bit_is_base = push_temp_i32_local(&mut locals, "bit_is_base");
    let next_left = push_temp_i32_local(&mut locals, "next_left");
    let range_is_base = push_temp_i32_local(&mut locals, "range_is_base");
    let induction = push_i32_local(&mut locals, "i");
    let loop_condition = push_temp_i32_local(&mut locals, "loop_condition");
    let next_induction = push_temp_i32_local(&mut locals, "next_induction");
    let result = nonvoid.then(|| push_temp_i32_local(&mut locals, "result"));

    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(bit_is_base),
            rvalue: binary_i32(MirBinaryOp::Eq, copy_local(bit), const_i32(-1)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(bit_is_base),
            false_target: BasicBlockId::from_raw(1),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(next_left),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(left), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(range_is_base),
                rvalue: binary_i32(MirBinaryOp::Ge, copy_local(next_left), copy_local(right)),
            },
        ],
        terminator: Terminator::SwitchBool {
            discr: copy_local(range_is_base),
            false_target: BasicBlockId::from_raw(3),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(nonvoid.then(|| const_i32(7))),
    });
    blocks.push(BasicBlock {
        statements: vec![zero_init_i32(array, 4), assign_i32(induction, 0)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(4)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(loop_condition),
            rvalue: binary_i32(
                MirBinaryOp::Lt,
                copy_local(induction),
                const_i32(upper_bound),
            ),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(loop_condition),
            false_target: BasicBlockId::from_raw(7),
            true_target: BasicBlockId::from_raw(5),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Call {
            callee: recursive,
            args: call_args,
            destination: result.map(Place::Local),
            target: BasicBlockId::from_raw(6),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(next_induction),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(induction), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(induction),
                rvalue: Rvalue::Use(copy_local(next_induction)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(4)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(nonvoid.then(|| const_i32(0))),
    });

    (
        MirProgram {
            symbols,
            globals: Vec::new(),
            functions: vec![MirFunction {
                symbol: recursive,
                sig: signature,
                locals,
                blocks,
                entry: BasicBlockId::from_raw(0),
            }],
        },
        recursive,
        array,
        result,
    )
}

#[test]
fn inline_self_recursive_once_expands_bounded_current_levels() {
    let mut symbols = SymbolTable::new();
    let recursive = symbols.alloc(function_symbol(
        "recursive",
        FunctionSig {
            ret: HirType::I32,
            params: Vec::new(),
        },
    ));

    let mut locals = Arena::new();
    let call_result = push_temp_i32_local(&mut locals, "call_result");
    let next_result = push_temp_i32_local(&mut locals, "next_result");
    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Call {
            callee: recursive,
            args: Vec::new(),
            destination: Some(Place::Local(call_result)),
            target: BasicBlockId::from_raw(1),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(next_result),
            rvalue: binary_i32(MirBinaryOp::Add, copy_local(call_result), const_i32(1)),
        }],
        terminator: Terminator::Return(Some(copy_local(next_result))),
    });

    let mut program = MirProgram {
        symbols,
        globals: Vec::new(),
        functions: vec![MirFunction {
            symbol: recursive,
            sig: FunctionSig {
                ret: HirType::I32,
                params: Vec::new(),
            },
            locals,
            blocks,
            entry: BasicBlockId::from_raw(0),
        }],
    };

    let mut pass = InlineSelfRecursiveOnce;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    assert!(function.blocks.len() > 4);
    assert!(matches!(
        test_block(function, 0).terminator,
        Terminator::Goto(_)
    ));
    assert_eq!(self_call_count(function, recursive), 1);
}

#[test]
fn inline_self_recursive_once_rejects_memory_writing_seed() {
    let mut symbols = SymbolTable::new();
    let recursive = symbols.alloc(function_symbol(
        "recursive",
        FunctionSig {
            ret: HirType::I32,
            params: Vec::new(),
        },
    ));
    let global = symbols.alloc(Symbol {
        id: SymbolId::from_raw(0),
        name: "recursive_state".to_string(),
        kind: SymbolKind::GlobalObject,
        ty: HirType::I32,
        array: None,
        is_const: false,
        const_value: None,
        signature: None,
        common_c_signature: None,
    });

    let mut locals = Arena::new();
    let call_result = push_temp_i32_local(&mut locals, "call_result");
    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Global(global),
            rvalue: Rvalue::Use(const_i32(1)),
        }],
        terminator: Terminator::Call {
            callee: recursive,
            args: Vec::new(),
            destination: Some(Place::Local(call_result)),
            target: BasicBlockId::from_raw(1),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(call_result))),
    });

    let mut program = MirProgram {
        symbols,
        globals: vec![i32_global(global)],
        functions: vec![MirFunction {
            symbol: recursive,
            sig: FunctionSig {
                ret: HirType::I32,
                params: Vec::new(),
            },
            locals,
            blocks,
            entry: BasicBlockId::from_raw(0),
        }],
    };
    let before = dump_mir(&program);

    let mut pass = InlineSelfRecursiveOnce;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert_eq!(dump_mir(&program), before);
    assert_eq!(self_call_count(&program.functions[0], recursive), 1);
}

#[test]
fn structural_recursion_elim_lowers_single_dividing_self_call() {
    let mut program = match build_mir(
        r#"
        int fold(int seed, int rank) {
            if (rank == 0) {
                return seed;
            }
            int child = fold(seed, rank / 2);
            if (rank % 2 == 0) {
                return child + seed;
            }
            return child - seed;
        }

        int main() {
            int rank = getint();
            return fold(1, rank) + fold(2, rank);
        }
        "#,
    ) {
        Ok(program) => program,
        Err(err) => panic!("{err}"),
    };
    let mut pass = StructuralRecursionElim;
    let mut ctx = MirPassContext::default();

    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    let function = function_named(&program, "fold");
    assert_eq!(self_call_count(function, function.symbol), 0);
    assert_eq!(
        function
            .locals
            .iter()
            .filter(|(_, local)| {
                local
                    .object
                    .as_ref()
                    .is_some_and(|object| object.dims.as_slice() == [32])
            })
            .count(),
        1,
        "only the changing rank should require an explicit frame"
    );
    assert_eq!(
        ctx.stats
            .counter("structural-recursion-elimination", "rewrites"),
        1
    );
    let symbol = function.symbol;
    assert!(
        FunctionEffectAnalysis::new(&program).is_pure(symbol),
        "compiler-owned recursion frames must not make a pure function observable"
    );
    verify_mir_program(&program).unwrap_or_else(|err| panic!("{err}"));
}

#[test]
fn structural_recursion_elim_rejects_missing_nonzero_guard() {
    let mut program = match build_mir(
        r#"
        int fold(int rank) {
            int child = fold(rank / 2);
            return child + rank;
        }

        int main() {
            return fold(getint());
        }
        "#,
    ) {
        Ok(program) => program,
        Err(err) => panic!("{err}"),
    };
    let symbol = function_named(&program, "fold").symbol;
    let mut pass = StructuralRecursionElim;
    let mut ctx = MirPassContext::default();

    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    let function = function_named(&program, "fold");
    assert_eq!(self_call_count(function, symbol), 1);
    assert!(
        function
            .locals
            .iter()
            .all(|(_, local)| local.object.is_none())
    );
    assert_eq!(
        ctx.stats
            .counter("structural-recursion-elimination", "rejected_termination"),
        1
    );
}

#[test]
fn structural_recursion_elim_rejects_excessive_frame_state() {
    let mut program = match build_mir(
        r#"
        int fold(int rank) {
            if (rank == 0) {
                return 0;
            }
            int v0 = rank + 1;
            int v1 = rank + 2;
            int v2 = rank + 3;
            int v3 = rank + 4;
            int v4 = rank + 5;
            int child = fold(rank / 2);
            return child + v0 + v1 + v2 + v3 + v4;
        }

        int main() {
            return fold(getint());
        }
        "#,
    ) {
        Ok(program) => program,
        Err(err) => panic!("{err}"),
    };
    let symbol = function_named(&program, "fold").symbol;
    let mut pass = StructuralRecursionElim;
    let mut ctx = MirPassContext::default();

    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    assert_eq!(self_call_count(function_named(&program, "fold"), symbol), 1);
    assert_eq!(
        ctx.stats
            .counter("structural-recursion-elimination", "rejected_pressure"),
        1
    );
}

#[test]
fn structural_recursion_elim_rejects_non_dividing_rank() {
    let mut program = match build_mir(
        r#"
        int fold(int rank) {
            if (rank == 0) {
                return 0;
            }
            int child = fold(rank - 1);
            return child + rank;
        }

        int main() {
            int rank = getint();
            return fold(rank) + fold(rank);
        }
        "#,
    ) {
        Ok(program) => program,
        Err(err) => panic!("{err}"),
    };
    let symbol = function_named(&program, "fold").symbol;
    let mut pass = StructuralRecursionElim;
    let mut ctx = MirPassContext::default();

    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    assert_eq!(self_call_count(function_named(&program, "fold"), symbol), 1);
    assert_eq!(
        ctx.stats
            .counter("structural-recursion-elimination", "rejected_ranking"),
        1
    );
}

#[test]
fn structural_recursion_elim_rejects_readonly_memory_environment() {
    let mut program = match build_mir(
        r#"
        int value = 7;

        int fold(int rank) {
            if (rank == 0) {
                return value;
            }
            int child = fold(rank / 2);
            return child + value;
        }

        int main() {
            int rank = getint();
            return fold(rank) + fold(rank);
        }
        "#,
    ) {
        Ok(program) => program,
        Err(err) => panic!("{err}"),
    };
    let symbol = function_named(&program, "fold").symbol;
    let mut pass = StructuralRecursionElim;
    let mut ctx = MirPassContext::default();

    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    assert_eq!(self_call_count(function_named(&program, "fold"), symbol), 1);
    assert_eq!(
        ctx.stats
            .counter("structural-recursion-elimination", "rejected_effect"),
        1
    );
}

#[test]
fn structural_recursion_elim_rejects_mutual_reentry() {
    let mut program = match build_mir(
        r#"
        int bounce(int rank) {
            return fold(rank);
        }

        int fold(int rank) {
            if (rank == 0) {
                return 0;
            }
            int child = fold(rank / 2);
            return child + bounce(rank);
        }

        int main() {
            int rank = getint();
            return fold(rank) + fold(rank);
        }
        "#,
    ) {
        Ok(program) => program,
        Err(err) => panic!("{err}"),
    };
    let symbol = function_named(&program, "fold").symbol;
    let mut pass = StructuralRecursionElim;
    let mut ctx = MirPassContext::default();

    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    assert_eq!(self_call_count(function_named(&program, "fold"), symbol), 1);
    assert_eq!(
        ctx.stats
            .counter("structural-recursion-elimination", "rejected_reentry"),
        1
    );
}

#[test]
fn tail_recursion_elim_uses_loop_locals_not_entry_params() {
    let mut symbols = SymbolTable::new();
    let fun = symbols.alloc(function_symbol(
        "fun",
        FunctionSig {
            ret: HirType::I32,
            params: vec![
                ParamSig::scalar(HirType::I32),
                ParamSig::scalar(HirType::I32),
            ],
        },
    ));
    let mut locals = Arena::new();
    let n = push_param_i32_local(&mut locals, "n");
    let acc = push_param_i32_local(&mut locals, "acc");
    let next_acc = push_temp_i32_local(&mut locals, "next_acc");
    let call_result = push_temp_i32_local(&mut locals, "call_result");
    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Call {
            callee: fun,
            args: vec![copy_local(n), copy_local(next_acc)],
            destination: Some(Place::Local(call_result)),
            target: BasicBlockId::from_raw(1),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(call_result))),
    });
    let mut program = MirProgram {
        symbols,
        globals: Vec::new(),
        functions: vec![MirFunction {
            symbol: fun,
            sig: FunctionSig {
                ret: HirType::I32,
                params: vec![
                    ParamSig::scalar(HirType::I32),
                    ParamSig::scalar(HirType::I32),
                ],
            },
            locals,
            blocks,
            entry: BasicBlockId::from_raw(0),
        }],
    };

    let mut pass = TailRecursionElim;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    assert_ne!(function.entry, BasicBlockId::from_raw(0));

    let prologue = test_block(function, function.entry.raw());
    assert_eq!(
        prologue.terminator,
        Terminator::Goto(BasicBlockId::from_raw(0))
    );
    assert!(prologue.statements.iter().any(|statement| matches!(
        statement,
        Statement::Assign {
            place: Place::Local(local),
            rvalue: Rvalue::Use(value),
        } if *local != n && operand_local(value) == Some(n)
    )));
    assert!(prologue.statements.iter().any(|statement| matches!(
        statement,
        Statement::Assign {
            place: Place::Local(local),
            rvalue: Rvalue::Use(value),
        } if *local != acc && operand_local(value) == Some(acc)
    )));

    let block = test_block(function, 0);
    let n_tail = local_named(function, "n.tail");
    assert_eq!(
        block.terminator,
        Terminator::Goto(BasicBlockId::from_raw(0))
    );
    assert!(block.statements.iter().any(|statement| matches!(
        statement,
        Statement::Assign {
            rvalue: Rvalue::Use(value),
            ..
        } if operand_local(value) == Some(n_tail)
    )));
    assert!(!block.statements.iter().any(|statement| matches!(
        statement,
        Statement::Assign {
            rvalue: Rvalue::Use(value),
            ..
        } if operand_local(value) == Some(n)
    )));
    assert!(block.statements.iter().any(|statement| matches!(
        statement,
        Statement::Assign {
            rvalue: Rvalue::Use(value),
            ..
        } if operand_local(value) == Some(next_acc)
    )));
}

#[test]
fn tail_recursion_elim_rejects_observable_tail_destination() {
    for case in [
        TailDestinationCase::Global,
        TailDestinationCase::Index,
        TailDestinationCase::Deref,
        TailDestinationCase::AddressTakenLocal,
    ] {
        let mut program = tail_recursion_destination_program(case);
        let fun = program.functions[0].symbol;
        let mut pass = TailRecursionElim;
        let mut ctx = MirPassContext::default();

        if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
            panic!("{err}");
        }

        assert_eq!(
            self_call_count(&program.functions[0], fun),
            1,
            "tail recursion rewrite must reject {case:?} destination"
        );
        assert_eq!(
            ctx.stats
                .counter("tail-recursion-elimination", "rejected_destination"),
            1,
            "expected a destination rejection for {case:?}"
        );
        verify_mir_program(&program).unwrap_or_else(|err| {
            panic!("invalid MIR after tail destination rejection for {case:?}: {err}")
        });
    }
}

#[test]
fn tail_recursion_elim_rejects_address_exposed_parameter_storage() {
    let mut symbols = SymbolTable::new();
    let signature = FunctionSig {
        ret: HirType::I32,
        params: vec![
            ParamSig::scalar(HirType::I32),
            ParamSig::scalar(HirType::Pointer {
                pointee: ScalarType::I32,
            }),
        ],
    };
    let fun = symbols.alloc(function_symbol("fun", signature.clone()));
    let mut locals = Arena::new();
    let n = push_param_i32_local(&mut locals, "n");
    let pointer = locals.push(LocalDecl {
        name: Some("pointer".to_string()),
        ty: MirType::Pointer {
            pointee: ScalarType::I32,
        },
        object: None,
        kind: LocalKind::Param,
    });
    let cmp = push_temp_i32_local(&mut locals, "cmp");
    let result = push_temp_i32_local(&mut locals, "result");
    let next = push_temp_i32_local(&mut locals, "next");
    let n_address = push_temp_pointer_local(&mut locals, "n.address");
    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(cmp),
            rvalue: binary_i32(MirBinaryOp::Eq, copy_local(n), const_i32(0)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(cmp),
            false_target: BasicBlockId::from_raw(2),
            true_target: BasicBlockId::from_raw(1),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(result),
            rvalue: Rvalue::Use(copy_place(Place::Deref(pointer))),
        }],
        terminator: Terminator::Return(Some(copy_local(result))),
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(n_address),
                rvalue: Rvalue::AddressOf(Place::Local(n)),
            },
            Statement::Assign {
                place: Place::Local(next),
                rvalue: binary_i32(MirBinaryOp::Sub, copy_local(n), const_i32(1)),
            },
        ],
        terminator: Terminator::Call {
            callee: fun,
            args: vec![copy_local(next), copy_local(n_address)],
            destination: Some(Place::Local(result)),
            target: BasicBlockId::from_raw(3),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(result))),
    });
    let mut program = MirProgram {
        symbols,
        globals: Vec::new(),
        functions: vec![MirFunction {
            symbol: fun,
            sig: signature,
            locals,
            blocks,
            entry: BasicBlockId::from_raw(0),
        }],
    };
    if let Err(err) = verify_mir_program(&program) {
        panic!("invalid address-exposed tail recursion fixture: {err}");
    }

    let mut pass = TailRecursionElim;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert_eq!(
        self_call_count(&program.functions[0], fun),
        1,
        "reusing the parameter slot would change what the recursive pointer observes"
    );
}

#[test]
fn tail_recursion_elim_rejects_address_exposed_local_object_storage() {
    let mut program = match build_mir(
        r#"
        int recurse(int n, int values[]) {
            int local[1];
            local[0] = n;
            if (n == 0) {
                return values[0];
            }
            return recurse(n - 1, local);
        }

        int main() {
            int initial[1];
            initial[0] = 99;
            return recurse(2, initial);
        }
        "#,
    ) {
        Ok(program) => program,
        Err(err) => panic!("{err}"),
    };
    let function = function_named(&program, "recurse");
    let recursive = function.symbol;
    assert_eq!(self_call_count(function, recursive), 1);
    let before = dump_mir(&program);

    let mut pass = TailRecursionElim;
    let mut ctx = MirPassContext::default();
    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    assert_eq!(
        self_call_count(function_named(&program, "recurse"), recursive),
        1,
        "reusing a local object would collapse distinct recursive frame identities"
    );
    assert_eq!(
        ctx.stats.counter(
            "tail-recursion-elimination",
            "rejected_address_exposed_frame_locals"
        ),
        1
    );
    assert_eq!(
        ctx.stats
            .counter("tail-recursion-elimination", "changed_functions"),
        0
    );
    assert_eq!(
        dump_mir(&program),
        before,
        "frame-identity rejection must precede mutation"
    );
    verify_mir_program(&program)
        .unwrap_or_else(|err| panic!("invalid MIR after frame-local rejection: {err}"));
}

#[test]
fn licm_keeps_tail_recursion_backedge_param_update_in_loop() {
    let mut program = match build_mir(
        r#"
        int func1(int x, int y, int z) {
            if (z == 0) {
                return x * y;
            } else {
                return func1(x, y - z, 0);
            }
        }

        int main() {
            return func1(2, 5, getint());
        }
        "#,
    ) {
        Ok(program) => program,
        Err(err) => panic!("{err}"),
    };

    let mut tail_recursion = TailRecursionElim;
    if let Err(err) = tail_recursion.run(&mut program) {
        panic!("{err}");
    }

    let mut loop_simplify = LoopSimplify;
    if let Err(err) = loop_simplify.run(&mut program) {
        panic!("{err}");
    }

    let mut licm = LoopInvariantCodeMotion;
    if let Err(err) = licm.run(&mut program) {
        panic!("{err}");
    }

    let function = function_named(&program, "func1");
    let z_tail = local_named(function, "z.tail");
    let cfg = Cfg::new(function);
    let doms = DominatorTree::new(function, &cfg);
    let loops = LoopInfo::new(function, &cfg, &doms);

    let update_stays_in_loop = loops.loops.iter().any(|natural_loop| {
        natural_loop.blocks.iter().any(|block_id| {
            function.blocks.get(*block_id).is_some_and(|block| {
                block.statements.iter().any(|statement| {
                    matches!(
                        statement,
                        Statement::Assign {
                            place: Place::Local(local),
                            ..
                        } if *local == z_tail
                    )
                })
            })
        })
    });

    assert!(
        update_stays_in_loop,
        "LICM hoisted the tail parameter update out of the loop"
    );
}

#[test]
fn o1_inlines_h103_loop_after_tail_recursion_elim() {
    let source = match std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("Test_Cases/performance/h-1-03.sy"),
    ) {
        Ok(source) => source,
        Err(err) => panic!("{err}"),
    };
    let mut program = match build_mir(&source) {
        Ok(program) => program,
        Err(err) => panic!("{err}"),
    };

    if let Err(err) = run_o1_passes(&mut program) {
        panic!("{err}");
    }

    let fun = program
        .symbols
        .iter()
        .find_map(|(symbol_id, symbol)| (symbol.name == "fun").then_some(symbol_id))
        .expect("missing fun symbol");
    assert!(
        program
            .functions
            .iter()
            .all(|function| function.symbol != fun),
        "fun should be inlined into main and removed by FunctionDce"
    );
    assert!(program.functions.iter().all(|function| {
        function.blocks.iter().all(|(_, block)| {
            !matches!(block.terminator, Terminator::Call { callee, .. } if callee == fun)
        })
    }));
}

#[test]
fn function_dce_removes_functions_unreachable_from_main() {
    let mut symbols = SymbolTable::new();
    let main = symbols.alloc(function_symbol(
        "main",
        FunctionSig {
            ret: HirType::I32,
            params: Vec::new(),
        },
    ));
    let used = symbols.alloc(function_symbol(
        "used",
        FunctionSig {
            ret: HirType::I32,
            params: Vec::new(),
        },
    ));
    let unused = symbols.alloc(function_symbol(
        "unused",
        FunctionSig {
            ret: HirType::I32,
            params: Vec::new(),
        },
    ));

    let mut main_blocks = Arena::new();
    main_blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Call {
            callee: used,
            args: Vec::new(),
            destination: None,
            target: BasicBlockId::from_raw(1),
        },
    });
    main_blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(const_i32(0))),
    });

    let mut program = MirProgram {
        symbols,
        globals: Vec::new(),
        functions: vec![
            MirFunction {
                symbol: main,
                sig: FunctionSig {
                    ret: HirType::I32,
                    params: Vec::new(),
                },
                locals: Arena::new(),
                blocks: main_blocks,
                entry: BasicBlockId::from_raw(0),
            },
            function_returning_const(used, 1),
            function_returning_const(unused, 2),
        ],
    };

    let mut pass = FunctionDce;
    let mut ctx = MirPassContext::default();
    let preserved = match pass.run_with_context(&mut program, &mut ctx) {
        Ok(preserved) => preserved,
        Err(err) => panic!("{err}"),
    };

    let remaining = program
        .functions
        .iter()
        .map(|function| function.symbol)
        .collect::<Vec<_>>();
    assert_eq!(remaining, vec![main, used]);
    assert!(preserved.changed());
    assert_eq!(
        ctx.stats
            .counter("function-dead-code-elimination", "functions_removed"),
        1
    );
}

#[test]
fn load_store_forward_reuses_repeated_index_load() {
    let mut locals = Arena::new();
    let index = push_i32_local(&mut locals, "index");
    let first = push_temp_i32_local(&mut locals, "first");
    let second = push_temp_i32_local(&mut locals, "second");
    let indexed = indexed_global_place(index);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(first),
                rvalue: Rvalue::Use(Operand::Copy(Box::new(indexed.clone()))),
            },
            Statement::Assign {
                place: Place::Local(second),
                rvalue: binary_i32(
                    MirBinaryOp::Add,
                    Operand::Copy(Box::new(indexed)),
                    const_i32(1),
                ),
            },
        ],
        terminator: Terminator::Return(Some(copy_local(second))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = LoadStoreForward;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let block = test_block(&program.functions[0], 0);
    assert_eq!(
        block.statements[1],
        Statement::Assign {
            place: Place::Local(second),
            rvalue: binary_i32(MirBinaryOp::Add, copy_local(first), const_i32(1)),
        }
    );
}

#[test]
fn load_store_forward_does_not_reuse_index_load_after_index_redefinition() {
    let mut locals = Arena::new();
    let index = push_i32_local(&mut locals, "index");
    let first = push_temp_i32_local(&mut locals, "first");
    let second = push_temp_i32_local(&mut locals, "second");
    let indexed = indexed_global_place(index);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(first),
                rvalue: Rvalue::Use(Operand::Copy(Box::new(indexed.clone()))),
            },
            Statement::Assign {
                place: Place::Local(index),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(index), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(second),
                rvalue: Rvalue::Use(Operand::Copy(Box::new(indexed.clone()))),
            },
        ],
        terminator: Terminator::Return(Some(copy_local(second))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = LoadStoreForward;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    // Reassigning the address operand changes the loaded element even though
    // the MIR place still names the same LocalId as its dynamic index.
    let block = test_block(&program.functions[0], 0);
    assert_eq!(
        block.statements[2],
        Statement::Assign {
            place: Place::Local(second),
            rvalue: Rvalue::Use(Operand::Copy(Box::new(indexed))),
        }
    );
}

#[test]
fn load_store_forward_does_not_cache_load_into_its_own_index() {
    let mut locals = Arena::new();
    let index = push_i32_local(&mut locals, "index");
    let second = push_temp_i32_local(&mut locals, "second");
    let indexed = indexed_global_place(index);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(index),
                rvalue: Rvalue::Use(Operand::Copy(Box::new(indexed.clone()))),
            },
            Statement::Assign {
                place: Place::Local(second),
                rvalue: Rvalue::Use(Operand::Copy(Box::new(indexed.clone()))),
            },
        ],
        terminator: Terminator::Return(Some(copy_local(second))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = LoadStoreForward;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    // The first load's address used the old `index`; after assigning `index`,
    // the second load names a potentially different element.
    let block = test_block(&program.functions[0], 0);
    assert_eq!(
        block.statements[1],
        Statement::Assign {
            place: Place::Local(second),
            rvalue: Rvalue::Use(Operand::Copy(Box::new(indexed))),
        }
    );
}

#[test]
fn load_store_forward_reuses_index_load_in_unique_branch_successor() {
    let mut locals = Arena::new();
    let flag = push_i32_local(&mut locals, "flag");
    let index = push_i32_local(&mut locals, "index");
    let first = push_temp_i32_local(&mut locals, "first");
    let second = push_temp_i32_local(&mut locals, "second");
    let indexed = indexed_global_place(index);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(first),
            rvalue: Rvalue::Use(Operand::Copy(Box::new(indexed.clone()))),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(flag),
            false_target: BasicBlockId::from_raw(2),
            true_target: BasicBlockId::from_raw(1),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(second),
            rvalue: binary_i32(
                MirBinaryOp::Add,
                Operand::Copy(Box::new(indexed)),
                const_i32(1),
            ),
        }],
        terminator: Terminator::Return(Some(copy_local(second))),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(first))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = LoadStoreForward;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let block = test_block(&program.functions[0], 1);
    assert_eq!(
        block.statements[0],
        Statement::Assign {
            place: Place::Local(second),
            rvalue: binary_i32(MirBinaryOp::Add, copy_local(first), const_i32(1)),
        }
    );
}

#[test]
fn load_store_forward_uses_new_version_after_global_write() {
    let mut locals = Arena::new();
    let first = push_temp_i32_local(&mut locals, "first");
    let second = push_temp_i32_local(&mut locals, "second");
    let global = SymbolId::from_raw(1);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(first),
                rvalue: Rvalue::Use(copy_global(global)),
            },
            Statement::Assign {
                place: Place::Global(global),
                rvalue: Rvalue::Use(const_i32(7)),
            },
            Statement::Assign {
                place: Place::Local(second),
                rvalue: Rvalue::Use(copy_global(global)),
            },
        ],
        terminator: Terminator::Return(Some(copy_local(second))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = LoadStoreForward;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let block = test_block(&program.functions[0], 0);
    assert_eq!(
        block.statements[2],
        Statement::Assign {
            place: Place::Local(second),
            rvalue: Rvalue::Use(const_i32(7)),
        }
    );
}

#[test]
fn load_store_forward_uses_equal_constant_memory_phi() {
    let (mut program, global) = load_store_forward_diamond(7, 7);
    let mut pass = LoadStoreForward;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert_eq!(
        test_block(&program.functions[0], 3).terminator,
        Terminator::Return(Some(const_i32(7)))
    );
    assert_eq!(
        exact_global_access_counts(&program.functions[0], global),
        (0, 2)
    );
}

#[test]
fn load_store_forward_rejects_conflicting_memory_phi_values() {
    let (mut program, global) = load_store_forward_diamond(7, 8);
    let mut pass = LoadStoreForward;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert_eq!(
        test_block(&program.functions[0], 3).terminator,
        Terminator::Return(Some(copy_global(global)))
    );
    assert_eq!(
        exact_global_access_counts(&program.functions[0], global),
        (1, 2)
    );
}

#[test]
fn load_store_forward_does_not_cache_memory_valued_store_as_a_snapshot() {
    let mut blocks = Arena::new();
    let source = SymbolId::from_raw(1);
    let target = SymbolId::from_raw(2);

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Global(target),
                rvalue: Rvalue::Use(copy_global(source)),
            },
            Statement::Assign {
                place: Place::Global(source),
                rvalue: Rvalue::Use(const_i32(7)),
            },
        ],
        terminator: Terminator::Return(Some(copy_global(target))),
    });

    let mut program = program_with_main(Arena::new(), blocks);
    program.globals = vec![i32_global(source), i32_global(target)];
    let mut pass = LoadStoreForward;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    // `target = source` stores the value read before `source` is overwritten.
    // Replacing the later target read with a fresh source read changes that
    // snapshot and is not store-to-load forwarding.
    assert_eq!(
        test_block(&program.functions[0], 0).terminator,
        Terminator::Return(Some(copy_global(target)))
    );
}

#[test]
fn load_store_forward_does_not_cache_address_exposed_local_store_value() {
    let mut locals = Arena::new();
    let source = push_i32_local(&mut locals, "source");
    let source_address = push_temp_pointer_local(&mut locals, "source.address");
    let target = SymbolId::from_raw(1);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            assign_i32(source, 1),
            Statement::Assign {
                place: Place::Local(source_address),
                rvalue: Rvalue::AddressOf(Place::Local(source)),
            },
            Statement::Assign {
                place: Place::Global(target),
                rvalue: Rvalue::Use(copy_local(source)),
            },
            Statement::Store {
                address: copy_local(source_address),
                value: const_i32(7),
                ty: ScalarType::I32,
            },
        ],
        terminator: Terminator::Return(Some(copy_global(target))),
    });

    let mut program = program_with_main(locals, blocks);
    program.globals = vec![i32_global(target)];
    let mut pass = LoadStoreForward;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert_eq!(
        test_block(&program.functions[0], 0).terminator,
        Terminator::Return(Some(copy_global(target)))
    );
}

#[test]
fn load_store_forward_does_not_reuse_address_exposed_loaded_local() {
    let mut locals = Arena::new();
    let loaded = push_temp_i32_local(&mut locals, "loaded");
    let loaded_address = push_temp_pointer_local(&mut locals, "loaded.address");
    let source = SymbolId::from_raw(1);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(loaded),
                rvalue: Rvalue::Use(copy_global(source)),
            },
            Statement::Assign {
                place: Place::Local(loaded_address),
                rvalue: Rvalue::AddressOf(Place::Local(loaded)),
            },
            Statement::Store {
                address: copy_local(loaded_address),
                value: const_i32(7),
                ty: ScalarType::I32,
            },
        ],
        terminator: Terminator::Return(Some(copy_global(source))),
    });

    let mut program = program_with_main(locals, blocks);
    program.globals = vec![i32_global(source)];
    let mut pass = LoadStoreForward;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    // The local originally materialized the global, but an indirect write can
    // change that local without changing the global's MemorySSA version.
    assert_eq!(
        test_block(&program.functions[0], 0).terminator,
        Terminator::Return(Some(copy_global(source)))
    );
}

#[test]
fn load_store_forward_removes_exact_loaded_value_store_back() {
    let mut locals = Arena::new();
    let index = push_i32_local(&mut locals, "index");
    let loaded = push_temp_i32_local(&mut locals, "loaded");
    let indexed = indexed_global_place(index);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(loaded),
                rvalue: Rvalue::Use(Operand::Copy(Box::new(indexed.clone()))),
            },
            Statement::Assign {
                place: indexed,
                rvalue: Rvalue::Use(copy_local(loaded)),
            },
        ],
        terminator: Terminator::Return(Some(copy_local(loaded))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = LoadStoreForward;
    let mut ctx = MirPassContext::default();
    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    assert_eq!(test_block(&program.functions[0], 0).statements.len(), 1);
    assert_eq!(
        ctx.stats.counter("load-store-forwarding", "stores_removed"),
        1
    );
}

#[test]
fn load_store_forward_keeps_loaded_value_store_to_different_index() {
    let mut locals = Arena::new();
    let source_index = push_i32_local(&mut locals, "source_index");
    let target_index = push_i32_local(&mut locals, "target_index");
    let loaded = push_temp_i32_local(&mut locals, "loaded");
    let source = indexed_global_place(source_index);
    let target = indexed_global_place(target_index);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(loaded),
                rvalue: Rvalue::Use(Operand::Copy(Box::new(source))),
            },
            Statement::Assign {
                place: target.clone(),
                rvalue: Rvalue::Use(copy_local(loaded)),
            },
        ],
        terminator: Terminator::Return(Some(copy_local(loaded))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = LoadStoreForward;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert_eq!(
        test_block(&program.functions[0], 0).statements[1],
        Statement::Assign {
            place: target,
            rvalue: Rvalue::Use(copy_local(loaded)),
        }
    );
}

#[test]
fn load_store_forward_keeps_value_live_through_same_value_alias_store() {
    let mut locals = Arena::new();
    let source_index = push_i32_local(&mut locals, "source_index");
    let target_index = push_i32_local(&mut locals, "target_index");
    let loaded = push_temp_i32_local(&mut locals, "loaded");
    let source = indexed_global_place(source_index);
    let target = indexed_global_place(target_index);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(loaded),
                rvalue: Rvalue::Use(Operand::Copy(Box::new(source.clone()))),
            },
            Statement::Assign {
                place: target,
                rvalue: Rvalue::Use(copy_local(loaded)),
            },
            Statement::Assign {
                place: source,
                rvalue: Rvalue::Use(copy_local(loaded)),
            },
        ],
        terminator: Terminator::Return(Some(copy_local(loaded))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = LoadStoreForward;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert_eq!(test_block(&program.functions[0], 0).statements.len(), 2);
}

#[test]
fn load_store_forward_kills_value_on_different_may_alias_store() {
    let mut locals = Arena::new();
    let source_index = push_i32_local(&mut locals, "source_index");
    let target_index = push_i32_local(&mut locals, "target_index");
    let loaded = push_temp_i32_local(&mut locals, "loaded");
    let source = indexed_global_place(source_index);
    let target = indexed_global_place(target_index);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(loaded),
                rvalue: Rvalue::Use(Operand::Copy(Box::new(source.clone()))),
            },
            Statement::Assign {
                place: target,
                rvalue: Rvalue::Use(const_i32(7)),
            },
            Statement::Assign {
                place: source,
                rvalue: Rvalue::Use(copy_local(loaded)),
            },
        ],
        terminator: Terminator::Return(Some(copy_local(loaded))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = LoadStoreForward;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert_eq!(test_block(&program.functions[0], 0).statements.len(), 3);
}

#[test]
fn load_store_forward_preserves_analyses_when_no_rewrite_happens() {
    let mut locals = Arena::new();
    let value = push_temp_i32_local(&mut locals, "value");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![assign_i32(value, 1)],
        terminator: Terminator::Return(Some(copy_local(value))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = LoadStoreForward;
    let mut ctx = MirPassContext::default();
    let preserved = match pass.run_with_context(&mut program, &mut ctx) {
        Ok(preserved) => preserved,
        Err(err) => panic!("{err}"),
    };

    assert!(!preserved.changed());
}

#[test]
fn global_initializer_store_elim_removes_unescaped_zero_array_write() {
    let mut program = match build_mir(
        r#"
        int live[8];
        int dead[8];

        int main() {
            int i = 0;
            starttime();
            while (i < 8) {
                live[i] = 1;
                dead[i] = 0;
                i = i + 1;
            }
            stoptime();
            return live[0];
        }
        "#,
    ) {
        Ok(program) => program,
        Err(err) => panic!("{err}"),
    };
    let live = symbol_named(&program, "live");
    let dead = symbol_named(&program, "dead");
    let mut pass = GlobalInitializerStoreElim;
    let mut ctx = MirPassContext::new(MirPassDebugOptions::default());
    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    assert_eq!(direct_global_write_count(&program, dead), 0);
    assert_eq!(direct_global_write_count(&program, live), 1);
    assert!(program.globals.iter().any(|global| global.symbol == dead));
    assert_eq!(
        ctx.stats
            .counter("global-initializer-store-elimination", "globals_optimized"),
        1
    );
    assert_eq!(
        ctx.stats
            .counter("global-initializer-store-elimination", "stores_removed"),
        1
    );
}

#[test]
fn global_initializer_store_elim_keeps_write_with_memory_valued_index() {
    let mut blocks = Arena::new();
    let target = SymbolId::from_raw(1);
    let index_source = SymbolId::from_raw(2);
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Index {
                base: Box::new(Place::Global(target)),
                index: Operand::Copy(Box::new(Place::Global(index_source))),
                stride: 1,
                element: ScalarType::I32,
            },
            rvalue: Rvalue::Use(const_i32(0)),
        }],
        terminator: Terminator::Return(Some(const_i32(0))),
    });
    let mut program = program_with_main(Arena::new(), blocks);
    program.globals = vec![i32_array_global(target, 4), i32_global(index_source)];
    let mut pass = GlobalInitializerStoreElim;

    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert_eq!(
        direct_global_write_count(&program, target),
        1,
        "removing the write must not discard a memory-valued address input"
    );
}

#[test]
fn global_initializer_store_elim_keeps_zero_write_when_global_is_read() {
    let mut program = match build_mir(
        r#"
        int data[4];

        int main() {
            data[0] = 0;
            return data[0];
        }
        "#,
    ) {
        Ok(program) => program,
        Err(err) => panic!("{err}"),
    };
    let data = symbol_named(&program, "data");
    let mut pass = GlobalInitializerStoreElim;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert_eq!(direct_global_write_count(&program, data), 1);
}

#[test]
fn global_initializer_store_elim_keeps_zero_write_when_address_escapes() {
    let mut program = match build_mir(
        r#"
        int data[4];

        int main() {
            data[0] = 0;
            putarray(1, data);
            return 0;
        }
        "#,
    ) {
        Ok(program) => program,
        Err(err) => panic!("{err}"),
    };
    let data = symbol_named(&program, "data");
    let mut pass = GlobalInitializerStoreElim;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert_eq!(direct_global_write_count(&program, data), 1);
}

#[test]
fn global_initializer_store_elim_rejects_only_global_with_nonzero_write() {
    let mut program = match build_mir(
        r#"
        int removable[4];
        int changed[4];

        int main() {
            removable[0] = 0;
            changed[0] = 0;
            changed[1] = 7;
            return 0;
        }
        "#,
    ) {
        Ok(program) => program,
        Err(err) => panic!("{err}"),
    };
    let removable = symbol_named(&program, "removable");
    let changed = symbol_named(&program, "changed");
    let mut pass = GlobalInitializerStoreElim;
    let mut ctx = MirPassContext::new(MirPassDebugOptions::default());
    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    assert_eq!(direct_global_write_count(&program, removable), 0);
    assert_eq!(direct_global_write_count(&program, changed), 2);
    assert_eq!(program.globals.len(), 2);
    assert_eq!(
        ctx.stats.counter(
            "global-initializer-store-elimination",
            "rejected_nonzero_write"
        ),
        1
    );
}

#[test]
fn global_initializer_store_elim_rejects_unknown_pointer_write() {
    let mut program = match build_mir(
        r#"
        int candidate[4];
        int output[4];

        void overwrite(int data[]) {
            data[0] = 1;
        }

        int main() {
            candidate[0] = 0;
            overwrite(output);
            return 0;
        }
        "#,
    ) {
        Ok(program) => program,
        Err(err) => panic!("{err}"),
    };
    let candidate = symbol_named(&program, "candidate");
    let mut pass = GlobalInitializerStoreElim;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert_eq!(direct_global_write_count(&program, candidate), 1);
}

#[test]
fn dead_store_elim_removes_overwritten_scalar_and_const_index_writes() {
    let mut locals = Arena::new();
    let x = push_i32_local(&mut locals, "x");
    let arr = locals.push(LocalDecl {
        name: Some("arr".to_string()),
        ty: MirType::I32,
        object: Some(starlight_compiler::mir::MirObjectType {
            element: ScalarType::I32,
            dims: vec![2],
            layout: None,
        }),
        kind: LocalKind::Source,
    });
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            assign_i32(x, 1),
            assign_i32(x, 2),
            Statement::Assign {
                place: const_index_local_place(arr, 0),
                rvalue: Rvalue::Use(const_i32(3)),
            },
            Statement::Assign {
                place: const_index_local_place(arr, 0),
                rvalue: Rvalue::Use(const_i32(4)),
            },
        ],
        terminator: Terminator::Return(Some(copy_local(x))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = DeadStoreElim;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let block = test_block(&program.functions[0], 0);
    assert_eq!(block.statements.len(), 2);
    assert_eq!(block.statements[0], assign_i32(x, 2));
    assert_eq!(
        block.statements[1],
        Statement::Assign {
            place: const_index_local_place(arr, 0),
            rvalue: Rvalue::Use(const_i32(4)),
        }
    );
}

#[test]
fn dead_store_elim_removes_overwritten_equal_dynamic_index_write() {
    let mut locals = Arena::new();
    let index = push_i32_local(&mut locals, "index");
    let place = indexed_global_place(index);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            assign_i32(index, 0),
            Statement::Assign {
                place: place.clone(),
                rvalue: Rvalue::Use(const_i32(1)),
            },
            Statement::Assign {
                place: place.clone(),
                rvalue: Rvalue::Use(const_i32(2)),
            },
        ],
        terminator: Terminator::Return(Some(copy_local(index))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = DeadStoreElim;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert_eq!(
        test_block(&program.functions[0], 0).statements,
        vec![
            assign_i32(index, 0),
            Statement::Assign {
                place,
                rvalue: Rvalue::Use(const_i32(2)),
            },
        ]
    );
}

#[test]
fn dead_store_elim_invalidates_dynamic_key_when_index_changes() {
    let mut locals = Arena::new();
    let index = push_i32_local(&mut locals, "index");
    let place = indexed_global_place(index);
    let statements = vec![
        assign_i32(index, 0),
        Statement::Assign {
            place: place.clone(),
            rvalue: Rvalue::Use(const_i32(1)),
        },
        assign_i32(index, 1),
        Statement::Assign {
            place,
            rvalue: Rvalue::Use(const_i32(2)),
        },
    ];
    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements: statements.clone(),
        terminator: Terminator::Return(Some(copy_local(index))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = DeadStoreElim;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert_eq!(test_block(&program.functions[0], 0).statements, statements);
}

#[test]
fn dead_store_elim_invalidates_deref_key_when_pointer_changes() {
    let mut locals = Arena::new();
    let pointer = push_temp_pointer_local(&mut locals, "pointer");
    let first_global = SymbolId::from_raw(1);
    let second_global = SymbolId::from_raw(2);
    let statements = vec![
        Statement::Assign {
            place: Place::Local(pointer),
            rvalue: Rvalue::AddressOf(Place::Global(first_global)),
        },
        Statement::Store {
            address: copy_local(pointer),
            value: const_i32(1),
            ty: ScalarType::I32,
        },
        Statement::Assign {
            place: Place::Local(pointer),
            rvalue: Rvalue::AddressOf(Place::Global(second_global)),
        },
        Statement::Store {
            address: copy_local(pointer),
            value: const_i32(2),
            ty: ScalarType::I32,
        },
    ];
    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements: statements.clone(),
        terminator: Terminator::Return(None),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = DeadStoreElim;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert_eq!(test_block(&program.functions[0], 0).statements, statements);
}

#[test]
fn dead_store_elim_does_not_merge_dynamic_zero_init_ranges() {
    let mut locals = Arena::new();
    let index = push_i32_local(&mut locals, "index");
    let place = indexed_global_place(index);
    let statements = vec![
        assign_i32(index, 0),
        Statement::ZeroInit {
            place: place.clone(),
            elements: 2,
            element: ScalarType::I32,
        },
        Statement::ZeroInit {
            place,
            elements: 1,
            element: ScalarType::I32,
        },
    ];
    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements: statements.clone(),
        terminator: Terminator::Return(Some(copy_local(index))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = DeadStoreElim;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert_eq!(test_block(&program.functions[0], 0).statements, statements);
}

#[test]
fn dead_store_elim_does_not_merge_static_zero_init_ranges() {
    let array = SymbolId::from_raw(1);
    let locals = Arena::new();
    let statements = vec![
        Statement::ZeroInit {
            place: Place::Global(array),
            elements: 4,
            element: ScalarType::I32,
        },
        Statement::ZeroInit {
            place: Place::Global(array),
            elements: 1,
            element: ScalarType::I32,
        },
    ];
    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements: statements.clone(),
        terminator: Terminator::Return(None),
    });

    let mut program = program_with_main(locals, blocks);
    program.globals = vec![i32_array_global(array, 4)];
    let mut pass = DeadStoreElim;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert_eq!(test_block(&program.functions[0], 0).statements, statements);
}

#[test]
fn dead_store_elim_removes_overwritten_range_proven_division() {
    let mut locals = Arena::new();
    let numerator = push_i32_local(&mut locals, "numerator");
    let divisor_value = push_i32_local(&mut locals, "divisor_value");
    let condition = push_i32_local(&mut locals, "condition");
    let result = push_i32_local(&mut locals, "result");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(numerator),
                rvalue: Rvalue::Load(Place::Global(SymbolId::from_raw(1))),
            },
            Statement::Assign {
                place: Place::Local(divisor_value),
                rvalue: Rvalue::Load(Place::Global(SymbolId::from_raw(2))),
            },
            Statement::Assign {
                place: Place::Local(condition),
                rvalue: binary_i32(MirBinaryOp::Gt, copy_local(divisor_value), const_i32(0)),
            },
        ],
        terminator: Terminator::SwitchBool {
            discr: copy_local(condition),
            false_target: BasicBlockId::from_raw(2),
            true_target: BasicBlockId::from_raw(1),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(result),
                rvalue: binary_i32(
                    MirBinaryOp::Div,
                    copy_local(numerator),
                    copy_local(divisor_value),
                ),
            },
            assign_i32(result, 2),
        ],
        terminator: Terminator::Return(Some(copy_local(result))),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(const_i32(0))),
    });

    let mut program = program_with_main(locals, blocks);
    program.globals = vec![
        i32_global(SymbolId::from_raw(1)),
        i32_global(SymbolId::from_raw(2)),
    ];
    let mut pass = DeadStoreElim;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert_eq!(
        test_block(&program.functions[0], 1).statements,
        vec![assign_i32(result, 2)]
    );
}

#[test]
fn dead_store_elim_keeps_overwritten_division_when_divisor_may_be_negative_one() {
    let mut locals = Arena::new();
    let numerator = push_i32_local(&mut locals, "numerator");
    let divisor_value = push_i32_local(&mut locals, "divisor_value");
    let condition = push_i32_local(&mut locals, "condition");
    let result = push_i32_local(&mut locals, "result");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(numerator),
                rvalue: Rvalue::Load(Place::Global(SymbolId::from_raw(1))),
            },
            Statement::Assign {
                place: Place::Local(divisor_value),
                rvalue: Rvalue::Load(Place::Global(SymbolId::from_raw(2))),
            },
            Statement::Assign {
                place: Place::Local(condition),
                rvalue: binary_i32(MirBinaryOp::Lt, copy_local(divisor_value), const_i32(0)),
            },
        ],
        terminator: Terminator::SwitchBool {
            discr: copy_local(condition),
            false_target: BasicBlockId::from_raw(2),
            true_target: BasicBlockId::from_raw(1),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(result),
                rvalue: binary_i32(
                    MirBinaryOp::Div,
                    copy_local(numerator),
                    copy_local(divisor_value),
                ),
            },
            assign_i32(result, 2),
        ],
        terminator: Terminator::Return(Some(copy_local(result))),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(const_i32(0))),
    });

    let mut program = program_with_main(locals, blocks);
    program.globals = vec![
        i32_global(SymbolId::from_raw(1)),
        i32_global(SymbolId::from_raw(2)),
    ];
    let mut pass = DeadStoreElim;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert_eq!(
        test_block(&program.functions[0], 1).statements,
        vec![
            Statement::Assign {
                place: Place::Local(result),
                rvalue: binary_i32(
                    MirBinaryOp::Div,
                    copy_local(numerator),
                    copy_local(divisor_value),
                ),
            },
            assign_i32(result, 2),
        ]
    );
}

#[test]
fn dead_store_elim_keeps_overwritten_assignment_with_explicit_load() {
    let mut locals = Arena::new();
    let x = push_i32_local(&mut locals, "x");
    let source = SymbolId::from_raw(1);
    let statements = vec![
        Statement::Assign {
            place: Place::Local(x),
            rvalue: Rvalue::Load(Place::Global(source)),
        },
        assign_i32(x, 2),
    ];
    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements: statements.clone(),
        terminator: Terminator::Return(Some(copy_local(x))),
    });

    let mut program = program_with_main(locals, blocks);
    program.globals = vec![i32_global(source)];
    let mut pass = DeadStoreElim;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert_eq!(test_block(&program.functions[0], 0).statements, statements);
}

#[test]
fn dead_store_elim_keeps_write_read_before_overwrite() {
    let mut locals = Arena::new();
    let x = push_i32_local(&mut locals, "x");
    let y = push_i32_local(&mut locals, "y");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            assign_i32(x, 1),
            Statement::Assign {
                place: Place::Local(y),
                rvalue: Rvalue::Use(copy_local(x)),
            },
            assign_i32(x, 2),
        ],
        terminator: Terminator::Return(Some(copy_local(y))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = DeadStoreElim;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let block = test_block(&program.functions[0], 0);
    assert_eq!(block.statements.len(), 3);
}

#[test]
fn dead_store_elim_keeps_const_index_write_across_unrelated_const_index_read() {
    let mut locals = Arena::new();
    let loaded = push_temp_i32_local(&mut locals, "loaded");
    let arr = locals.push(LocalDecl {
        name: Some("arr".to_string()),
        ty: MirType::I32,
        object: Some(starlight_compiler::mir::MirObjectType {
            element: ScalarType::I32,
            dims: vec![2],
            layout: None,
        }),
        kind: LocalKind::Source,
    });
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: const_index_local_place(arr, 0),
                rvalue: Rvalue::Use(const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(loaded),
                rvalue: Rvalue::Use(copy_place(const_index_local_place(arr, 1))),
            },
            Statement::Assign {
                place: const_index_local_place(arr, 0),
                rvalue: Rvalue::Use(const_i32(2)),
            },
        ],
        terminator: Terminator::Return(Some(copy_local(loaded))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = DeadStoreElim;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let block = test_block(&program.functions[0], 0);
    assert_eq!(block.statements.len(), 2);
    assert_eq!(
        block.statements[0],
        Statement::Assign {
            place: Place::Local(loaded),
            rvalue: Rvalue::Use(copy_place(const_index_local_place(arr, 1))),
        }
    );
    assert_eq!(
        block.statements[1],
        Statement::Assign {
            place: const_index_local_place(arr, 0),
            rvalue: Rvalue::Use(const_i32(2)),
        }
    );
}

#[test]
fn dead_store_elim_keeps_tracking_unrelated_writes_across_load() {
    let mut locals = Arena::new();
    let x = push_i32_local(&mut locals, "x");
    let loaded = push_temp_i32_local(&mut locals, "loaded");
    let global = SymbolId::from_raw(1);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            assign_i32(x, 1),
            Statement::Assign {
                place: Place::Local(loaded),
                rvalue: Rvalue::Load(Place::Global(global)),
            },
            assign_i32(x, 2),
        ],
        terminator: Terminator::Return(Some(copy_local(x))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = DeadStoreElim;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let block = test_block(&program.functions[0], 0);
    assert_eq!(block.statements.len(), 2);
    assert!(matches!(
        &block.statements[0],
        Statement::Assign {
            place: Place::Local(local),
            rvalue: Rvalue::Load(Place::Global(symbol)),
        } if *local == loaded && *symbol == global
    ));
    assert_eq!(block.statements[1], assign_i32(x, 2));
}

#[test]
fn dead_store_elim_removes_write_overwritten_in_unique_successor() {
    let mut locals = Arena::new();
    let x = push_i32_local(&mut locals, "x");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![assign_i32(x, 1)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![assign_i32(x, 2)],
        terminator: Terminator::Return(Some(copy_local(x))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = DeadStoreElim;
    let mut ctx = MirPassContext::new(MirPassDebugOptions::default());
    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    assert_eq!(
        ctx.stats
            .counter("dead-store-elimination", "stores_removed"),
        1
    );
    assert!(test_block(&program.functions[0], 0).statements.is_empty());
    assert_eq!(
        test_block(&program.functions[0], 1).statements,
        vec![assign_i32(x, 2)]
    );
}

#[test]
fn dead_store_elim_keeps_cross_block_write_read_before_overwrite() {
    let mut locals = Arena::new();
    let x = push_i32_local(&mut locals, "x");
    let y = push_i32_local(&mut locals, "y");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![assign_i32(x, 1)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(y),
                rvalue: Rvalue::Use(copy_local(x)),
            },
            assign_i32(x, 2),
        ],
        terminator: Terminator::Return(Some(copy_local(y))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = DeadStoreElim;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert_eq!(
        test_block(&program.functions[0], 0).statements,
        vec![assign_i32(x, 1)]
    );
    assert_eq!(test_block(&program.functions[0], 1).statements.len(), 2);
}

#[test]
fn dead_store_elim_keeps_write_before_multi_pred_successor_overwrite() {
    let mut locals = Arena::new();
    let flag = push_i32_local(&mut locals, "flag");
    let x = push_i32_local(&mut locals, "x");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::SwitchBool {
            discr: copy_local(flag),
            false_target: BasicBlockId::from_raw(1),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![assign_i32(x, 1)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
    });
    blocks.push(BasicBlock {
        statements: vec![assign_i32(x, 2)],
        terminator: Terminator::Return(Some(copy_local(x))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = DeadStoreElim;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert_eq!(
        test_block(&program.functions[0], 1).statements,
        vec![assign_i32(x, 1)]
    );
    assert_eq!(
        test_block(&program.functions[0], 3).statements,
        vec![assign_i32(x, 2)]
    );
}

#[test]
fn dead_store_elim_removes_equal_constant_store_after_memory_phi() {
    let (mut program, global) = load_store_forward_diamond(7, 7);
    test_block_mut(&mut program.functions[0], 3)
        .statements
        .push(Statement::Assign {
            place: Place::Global(global),
            rvalue: Rvalue::Use(const_i32(7)),
        });
    let mut pass = DeadStoreElim;
    let mut ctx = MirPassContext::default();
    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    assert!(test_block(&program.functions[0], 3).statements.is_empty());
    assert_eq!(
        ctx.stats
            .counter("dead-store-elimination", "stores_removed"),
        1
    );
}

#[test]
fn dead_store_elim_keeps_store_after_conflicting_memory_phi() {
    let (mut program, global) = load_store_forward_diamond(7, 8);
    let join_store = Statement::Assign {
        place: Place::Global(global),
        rvalue: Rvalue::Use(const_i32(7)),
    };
    test_block_mut(&mut program.functions[0], 3)
        .statements
        .push(join_store.clone());
    let mut pass = DeadStoreElim;
    let mut ctx = MirPassContext::default();
    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    assert_eq!(
        test_block(&program.functions[0], 3).statements,
        vec![join_store]
    );
    assert_eq!(
        ctx.stats
            .counter("dead-store-elimination", "stores_removed"),
        0
    );
}

#[test]
fn reuse_update_store_address_introduces_address_temp() {
    let mut locals = Arena::new();
    let index = push_i32_local(&mut locals, "i");
    let value = push_temp_i32_local(&mut locals, "value");
    let indexed = indexed_global_place(index);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(value),
                rvalue: binary_i32(
                    MirBinaryOp::Add,
                    Operand::Copy(Box::new(indexed.clone())),
                    const_i32(1),
                ),
            },
            Statement::Assign {
                place: indexed.clone(),
                rvalue: Rvalue::Use(copy_local(value)),
            },
        ],
        terminator: Terminator::Return(Some(copy_local(value))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = ReuseUpdateStoreAddress;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let addr = LocalId::from_raw(2);
    let block = test_block(&program.functions[0], 0);
    assert_eq!(
        block.statements[0],
        Statement::Assign {
            place: Place::Local(addr),
            rvalue: Rvalue::AddressOf(indexed),
        }
    );
    assert_eq!(
        block.statements[1],
        Statement::Assign {
            place: Place::Local(value),
            rvalue: binary_i32(
                MirBinaryOp::Add,
                Operand::Copy(Box::new(Place::Deref(addr))),
                const_i32(1),
            ),
        }
    );
    assert_eq!(
        block.statements[2],
        Statement::Store {
            address: copy_local(addr),
            value: copy_local(value),
            ty: ScalarType::I32,
        }
    );
}

#[test]
fn reuse_update_store_address_follows_a_short_scalar_update_chain() {
    let mut locals = Arena::new();
    let index = push_i32_local(&mut locals, "i");
    let product = push_temp_i32_local(&mut locals, "product");
    let value = push_temp_i32_local(&mut locals, "value");
    let indexed = indexed_global_place(index);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(product),
                rvalue: binary_i32(
                    MirBinaryOp::Mul,
                    Operand::Copy(Box::new(indexed.clone())),
                    const_i32(2),
                ),
            },
            Statement::Assign {
                place: Place::Local(value),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(product), const_i32(3)),
            },
            Statement::Assign {
                place: indexed.clone(),
                rvalue: Rvalue::Use(copy_local(value)),
            },
        ],
        terminator: Terminator::Return(Some(copy_local(value))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = ReuseUpdateStoreAddress;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let addr = LocalId::from_raw(3);
    let block = test_block(&program.functions[0], 0);
    assert_eq!(block.statements.len(), 4);
    assert_eq!(
        block.statements[0],
        Statement::Assign {
            place: Place::Local(addr),
            rvalue: Rvalue::AddressOf(indexed),
        }
    );
    assert!(matches!(
        &block.statements[1],
        Statement::Assign {
            place: Place::Local(destination),
            rvalue: Rvalue::Binary {
                lhs: Operand::Copy(place),
                ..
            },
        } if *destination == product && place.as_ref() == &Place::Deref(addr)
    ));
    assert!(matches!(
        &block.statements[3],
        Statement::Store {
            address,
            value: stored,
            ty: ScalarType::I32,
        } if *address == copy_local(addr) && *stored == copy_local(value)
    ));
}

#[test]
fn reuse_update_store_address_accepts_address_exposed_index_without_interval_clobber() {
    let mut locals = Arena::new();
    let index = push_i32_local(&mut locals, "i");
    let index_pointer = push_temp_pointer_local(&mut locals, "index_pointer");
    let value = push_temp_i32_local(&mut locals, "value");
    let indexed = indexed_global_place(index);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(index_pointer),
                rvalue: Rvalue::AddressOf(Place::Local(index)),
            },
            Statement::Assign {
                place: Place::Local(value),
                rvalue: binary_i32(
                    MirBinaryOp::Add,
                    Operand::Copy(Box::new(indexed.clone())),
                    const_i32(1),
                ),
            },
            Statement::Assign {
                place: indexed.clone(),
                rvalue: Rvalue::Use(copy_local(value)),
            },
        ],
        terminator: Terminator::Return(Some(copy_local(value))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = ReuseUpdateStoreAddress;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let addr = LocalId::from_raw(3);
    let block = test_block(&program.functions[0], 0);
    assert_eq!(
        block.statements[1],
        Statement::Assign {
            place: Place::Local(addr),
            rvalue: Rvalue::AddressOf(indexed),
        },
        "address exposure alone is not a clobber when stability proves the interval"
    );
    assert_eq!(
        block.statements[3],
        Statement::Store {
            address: copy_local(addr),
            value: copy_local(value),
            ty: ScalarType::I32,
        }
    );
}

#[test]
fn reuse_update_store_address_rejects_changed_index_between_load_and_store() {
    let mut locals = Arena::new();
    let index = push_i32_local(&mut locals, "i");
    let value = push_temp_i32_local(&mut locals, "value");
    let indexed = indexed_global_place(index);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(value),
                rvalue: Rvalue::Use(Operand::Copy(Box::new(indexed.clone()))),
            },
            Statement::Assign {
                place: Place::Local(index),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(index), const_i32(1)),
            },
            Statement::Assign {
                place: indexed,
                rvalue: Rvalue::Use(copy_local(value)),
            },
        ],
        terminator: Terminator::Return(Some(copy_local(value))),
    });

    let mut program = program_with_main(locals, blocks);
    let before = test_block(&program.functions[0], 0).statements.clone();
    let mut pass = ReuseUpdateStoreAddress;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert_eq!(
        test_block(&program.functions[0], 0).statements,
        before,
        "forming the address before an index update would change the stored element"
    );
}

#[test]
fn reuse_update_store_address_rejects_index_written_through_address_between_load_and_store() {
    let mut locals = Arena::new();
    let index = push_i32_local(&mut locals, "i");
    let index_pointer = push_temp_pointer_local(&mut locals, "index_pointer");
    let value = push_temp_i32_local(&mut locals, "value");
    let indexed = indexed_global_place(index);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(index_pointer),
                rvalue: Rvalue::AddressOf(Place::Local(index)),
            },
            Statement::Assign {
                place: Place::Local(value),
                rvalue: Rvalue::Use(Operand::Copy(Box::new(indexed.clone()))),
            },
            Statement::Store {
                address: copy_local(index_pointer),
                value: const_i32(1),
                ty: ScalarType::I32,
            },
            Statement::Assign {
                place: indexed,
                rvalue: Rvalue::Use(copy_local(value)),
            },
        ],
        terminator: Terminator::Return(Some(copy_local(value))),
    });

    let mut program = program_with_main(locals, blocks);
    let before = test_block(&program.functions[0], 0).statements.clone();
    let mut pass = ReuseUpdateStoreAddress;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert_eq!(
        test_block(&program.functions[0], 0).statements,
        before,
        "the address cache must reject an index clobber through an exposed address"
    );
}

#[test]
fn reuse_update_store_address_rejects_load_into_store_index() {
    let mut locals = Arena::new();
    let index = push_i32_local(&mut locals, "i");
    let indexed = indexed_global_place(index);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(index),
                rvalue: Rvalue::Use(Operand::Copy(Box::new(indexed.clone()))),
            },
            Statement::Assign {
                place: indexed,
                rvalue: Rvalue::Use(copy_local(index)),
            },
        ],
        terminator: Terminator::Return(Some(copy_local(index))),
    });

    let mut program = program_with_main(locals, blocks);
    let before = test_block(&program.functions[0], 0).statements.clone();
    let mut pass = ReuseUpdateStoreAddress;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert_eq!(
        test_block(&program.functions[0], 0).statements,
        before,
        "the reused address would be formed with the pre-load value of i"
    );
}

#[test]
fn reuse_update_store_address_rejects_memory_valued_index_changed_through_alias() {
    let mut locals = Arena::new();
    let index = push_i32_local(&mut locals, "i");
    let index_pointer = push_temp_pointer_local(&mut locals, "index_pointer");
    let value = push_temp_i32_local(&mut locals, "value");
    let indexed = Place::Index {
        base: Box::new(Place::Global(SymbolId::from_raw(1))),
        index: Operand::Copy(Box::new(Place::Deref(index_pointer))),
        stride: 1,
        element: ScalarType::I32,
    };
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(index_pointer),
                rvalue: Rvalue::AddressOf(Place::Local(index)),
            },
            Statement::Assign {
                place: Place::Local(value),
                rvalue: Rvalue::Use(Operand::Copy(Box::new(indexed.clone()))),
            },
            Statement::Assign {
                place: Place::Local(index),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(value), const_i32(1)),
            },
            Statement::Assign {
                place: indexed,
                rvalue: Rvalue::Use(copy_local(index)),
            },
        ],
        terminator: Terminator::Return(Some(copy_local(index))),
    });

    let mut program = program_with_main(locals, blocks);
    let before = test_block(&program.functions[0], 0).statements.clone();
    let mut pass = ReuseUpdateStoreAddress;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert_eq!(
        test_block(&program.functions[0], 0).statements,
        before,
        "the address cache must not assume a memory-valued index is unchanged"
    );
}

#[test]
fn o1_folds_const_temp_branch_and_removes_dead_temp_assignment() {
    let mut locals = Arena::new();
    let temp = push_temp_i32_local(&mut locals, "cond");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(temp),
            rvalue: Rvalue::Binary {
                op: MirBinaryOp::Ne,
                lhs: Operand::Const(ConstValue::I32(1)),
                rhs: Operand::Const(ConstValue::I32(0)),
                ty: ScalarType::I32,
            },
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(temp),
            false_target: BasicBlockId::from_raw(1),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(Operand::Const(ConstValue::I32(1)))),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(Operand::Const(ConstValue::I32(2)))),
    });

    let mut program = program_with_main(locals, blocks);
    if let Err(err) = run_o1_passes(&mut program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    assert_eq!(function.blocks.len(), 1);
    let block = test_block(function, 0);
    assert!(block.statements.is_empty());
    assert_eq!(
        block.terminator,
        Terminator::Return(Some(Operand::Const(ConstValue::I32(2))))
    );
}

#[test]
fn dead_temp_elim_removes_transitively_unused_temp_assignments() {
    let mut locals = Arena::new();
    let first = push_temp_i32_local(&mut locals, "first");
    let second = push_temp_i32_local(&mut locals, "second");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            assign_i32(first, 1),
            Statement::Assign {
                place: Place::Local(second),
                rvalue: Rvalue::Use(copy_local(first)),
            },
        ],
        terminator: Terminator::Return(Some(Operand::Const(ConstValue::I32(0)))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = DeadTempElim;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    assert!(test_block(function, 0).statements.is_empty());
}

#[test]
fn dead_temp_elim_removes_unused_range_proven_division() {
    let mut locals = Arena::new();
    let numerator = push_i32_local(&mut locals, "numerator");
    let divisor_value = push_i32_local(&mut locals, "divisor_value");
    let condition = push_i32_local(&mut locals, "condition");
    let quotient = push_temp_i32_local(&mut locals, "quotient");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(numerator),
                rvalue: Rvalue::Load(Place::Global(SymbolId::from_raw(1))),
            },
            Statement::Assign {
                place: Place::Local(divisor_value),
                rvalue: Rvalue::Load(Place::Global(SymbolId::from_raw(2))),
            },
            Statement::Assign {
                place: Place::Local(condition),
                rvalue: binary_i32(MirBinaryOp::Gt, copy_local(divisor_value), const_i32(0)),
            },
        ],
        terminator: Terminator::SwitchBool {
            discr: copy_local(condition),
            false_target: BasicBlockId::from_raw(2),
            true_target: BasicBlockId::from_raw(1),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(quotient),
            rvalue: binary_i32(
                MirBinaryOp::Div,
                copy_local(numerator),
                copy_local(divisor_value),
            ),
        }],
        terminator: Terminator::Return(Some(const_i32(0))),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(const_i32(0))),
    });

    let mut program = program_with_main(locals, blocks);
    program.globals = vec![
        i32_global(SymbolId::from_raw(1)),
        i32_global(SymbolId::from_raw(2)),
    ];
    let mut pass = DeadTempElim;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert!(test_block(&program.functions[0], 1).statements.is_empty());
}

#[test]
fn dead_temp_elim_keeps_unused_division_when_divisor_may_be_zero() {
    let mut locals = Arena::new();
    let numerator = push_i32_local(&mut locals, "numerator");
    let divisor_value = push_i32_local(&mut locals, "divisor_value");
    let condition = push_i32_local(&mut locals, "condition");
    let quotient = push_temp_i32_local(&mut locals, "quotient");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(numerator),
                rvalue: Rvalue::Load(Place::Global(SymbolId::from_raw(1))),
            },
            Statement::Assign {
                place: Place::Local(divisor_value),
                rvalue: Rvalue::Load(Place::Global(SymbolId::from_raw(2))),
            },
            Statement::Assign {
                place: Place::Local(condition),
                rvalue: binary_i32(MirBinaryOp::Ge, copy_local(divisor_value), const_i32(0)),
            },
        ],
        terminator: Terminator::SwitchBool {
            discr: copy_local(condition),
            false_target: BasicBlockId::from_raw(2),
            true_target: BasicBlockId::from_raw(1),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(quotient),
            rvalue: binary_i32(
                MirBinaryOp::Div,
                copy_local(numerator),
                copy_local(divisor_value),
            ),
        }],
        terminator: Terminator::Return(Some(const_i32(0))),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(const_i32(0))),
    });

    let mut program = program_with_main(locals, blocks);
    program.globals = vec![
        i32_global(SymbolId::from_raw(1)),
        i32_global(SymbolId::from_raw(2)),
    ];
    let mut pass = DeadTempElim;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert_eq!(
        test_block(&program.functions[0], 1).statements,
        vec![Statement::Assign {
            place: Place::Local(quotient),
            rvalue: binary_i32(
                MirBinaryOp::Div,
                copy_local(numerator),
                copy_local(divisor_value),
            ),
        }]
    );
}

#[test]
fn dead_temp_elim_keeps_unused_address_with_memory_valued_index() {
    let mut locals = Arena::new();
    let base = push_temp_pointer_local(&mut locals, "base");
    let index_address = push_temp_pointer_local(&mut locals, "index_address");
    let address = push_temp_pointer_local(&mut locals, "address");
    let address_of = Statement::Assign {
        place: Place::Local(address),
        rvalue: Rvalue::AddressOf(Place::Index {
            base: Box::new(Place::Deref(base)),
            index: Operand::Copy(Box::new(Place::Deref(index_address))),
            stride: 1,
            element: ScalarType::I32,
        }),
    };
    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements: vec![address_of.clone()],
        terminator: Terminator::Return(Some(const_i32(0))),
    });

    let mut program = program_with_main(locals, blocks);
    if let Err(err) = verify_mir_program(&program) {
        panic!("invalid test fixture: {err}");
    }
    let mut pass = DeadTempElim;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert_eq!(
        test_block(&program.functions[0], 0).statements,
        [address_of]
    );
}

#[test]
fn dead_temp_elim_removes_self_recursive_unused_temp_assignment() {
    let mut locals = Arena::new();
    let arr = push_i32_array_local(&mut locals, "arr", 8);
    let cursor = push_temp_pointer_local(&mut locals, "cursor");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(cursor),
                rvalue: Rvalue::AddressOf(const_index_local_place(arr, 0)),
            },
            Statement::Assign {
                place: Place::Local(cursor),
                rvalue: Rvalue::AddressOf(Place::Index {
                    base: Box::new(Place::Deref(cursor)),
                    index: const_i32(1),
                    stride: 1,
                    element: ScalarType::I32,
                }),
            },
        ],
        terminator: Terminator::Return(Some(Operand::Const(ConstValue::I32(0)))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = DeadTempElim;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    assert!(test_block(function, 0).statements.is_empty());
}

#[test]
fn dead_temp_elim_driver_records_removed_assignments() {
    let mut locals = Arena::new();
    let first = push_temp_i32_local(&mut locals, "first");
    let second = push_temp_i32_local(&mut locals, "second");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            assign_i32(first, 1),
            Statement::Assign {
                place: Place::Local(second),
                rvalue: Rvalue::Use(copy_local(first)),
            },
        ],
        terminator: Terminator::Return(Some(Operand::Const(ConstValue::I32(0)))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = DeadTempElim;
    let mut ctx = MirPassContext::default();
    let preserved = match pass.run_with_context(&mut program, &mut ctx) {
        Ok(preserved) => preserved,
        Err(err) => panic!("{err}"),
    };

    assert!(matches!(preserved, PassOutcome::Functions(_)));
    assert!(preserved.changed());
    assert_eq!(
        ctx.stats
            .counter("dead-temp-elimination", "removed_assignments"),
        2
    );
}

#[test]
fn defer_zero_init_moves_entry_zeroing_after_early_return_guard() {
    let mut locals = Arena::new();
    let arr = push_i32_local(&mut locals, "arr");
    let cond = push_i32_local(&mut locals, "cond");
    let value = push_i32_local(&mut locals, "value");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![zero_init_i32(arr, 4), assign_i32(cond, 1)],
        terminator: Terminator::SwitchBool {
            discr: copy_local(cond),
            false_target: BasicBlockId::from_raw(2),
            true_target: BasicBlockId::from_raw(1),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(None),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
    });
    blocks.push(BasicBlock {
        statements: vec![assign_i32(value, 7)],
        terminator: Terminator::Return(Some(copy_local(value))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = DeferZeroInit;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    assert_eq!(
        test_block(function, 0).statements,
        vec![assign_i32(cond, 1)]
    );
    assert_eq!(
        test_block(function, 3).statements,
        vec![zero_init_i32(arr, 4), assign_i32(value, 7)]
    );
}

#[test]
fn defer_zero_init_rejects_early_return_that_reads_zeroed_object() {
    let mut locals = Arena::new();
    let arr = push_i32_array_local(&mut locals, "arr", 4);
    let cond = push_i32_local(&mut locals, "cond");
    let value = push_i32_local(&mut locals, "value");
    let first_element = Place::Index {
        base: Box::new(Place::Local(arr)),
        index: const_i32(0),
        stride: 1,
        element: ScalarType::I32,
    };
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![zero_init_i32(arr, 4), assign_i32(cond, 1)],
        terminator: Terminator::SwitchBool {
            discr: copy_local(cond),
            false_target: BasicBlockId::from_raw(2),
            true_target: BasicBlockId::from_raw(1),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_place(first_element))),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
    });
    blocks.push(BasicBlock {
        statements: vec![assign_i32(value, 7)],
        terminator: Terminator::Return(Some(copy_local(value))),
    });

    let mut program = program_with_main(locals, blocks);
    let before = dump_mir(&program);
    let mut pass = DeferZeroInit;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert_eq!(
        dump_mir(&program),
        before,
        "zero-init must dominate every return that reads the object"
    );
}

#[test]
fn defer_zero_init_rejects_reentrant_insertion_block() {
    let mut locals = Arena::new();
    let arr = push_i32_array_local(&mut locals, "arr", 1);
    let early = push_i32_local(&mut locals, "early");
    let induction = push_i32_local(&mut locals, "i");
    let condition = push_temp_i32_local(&mut locals, "condition");
    let loaded = push_temp_i32_local(&mut locals, "loaded");
    let updated = push_temp_i32_local(&mut locals, "updated");
    let next_induction = push_temp_i32_local(&mut locals, "next_i");
    let element = Place::Index {
        base: Box::new(Place::Local(arr)),
        index: const_i32(0),
        stride: 1,
        element: ScalarType::I32,
    };
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            zero_init_i32(arr, 1),
            assign_i32(early, 0),
            assign_i32(induction, 0),
        ],
        terminator: Terminator::SwitchBool {
            discr: copy_local(early),
            false_target: BasicBlockId::from_raw(1),
            true_target: BasicBlockId::from_raw(4),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(condition),
            rvalue: binary_i32(MirBinaryOp::Lt, copy_local(induction), const_i32(2)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(condition),
            false_target: BasicBlockId::from_raw(3),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(loaded),
                rvalue: Rvalue::Use(Operand::Copy(Box::new(element.clone()))),
            },
            Statement::Assign {
                place: Place::Local(updated),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(loaded), const_i32(1)),
            },
            Statement::Assign {
                place: element.clone(),
                rvalue: Rvalue::Use(copy_local(updated)),
            },
            Statement::Assign {
                place: Place::Local(next_induction),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(induction), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(induction),
                rvalue: Rvalue::Use(copy_local(next_induction)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(Operand::Copy(Box::new(element)))),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(const_i32(0))),
    });

    let mut program = program_with_main(locals, blocks);
    let before = dump_mir(&program);
    let mut pass = DeferZeroInit;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert_eq!(
        dump_mir(&program),
        before,
        "moving the initialization into a loop header would execute it once per trip"
    );
}

#[test]
fn large_zero_init_loop_lowers_large_zero_mem_to_counted_store_loop() {
    let mut locals = Arena::new();
    let arr = push_i32_array_local(&mut locals, "arr", 128);
    let value = push_i32_local(&mut locals, "value");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![zero_init_i32(arr, 128), assign_i32(value, 7)],
        terminator: Terminator::Return(Some(copy_local(value))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = LargeZeroInitLoop;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    let zero_ptr = local_named(function, "zero.ptr");
    assert_eq!(function.blocks.len(), 4);
    assert!(!function.blocks.iter().any(|(_, block)| {
        block
            .statements
            .iter()
            .any(|statement| matches!(statement, Statement::ZeroInit { .. }))
    }));

    assert_eq!(test_block(function, 0).statements.len(), 2);
    assert_eq!(
        test_block(function, 0).terminator,
        Terminator::Goto(BasicBlockId::from_raw(1))
    );
    assert!(matches!(
        test_block(function, 1).terminator,
        Terminator::SwitchBool {
            false_target,
            true_target,
            ..
        } if false_target == BasicBlockId::from_raw(3)
            && true_target == BasicBlockId::from_raw(2)
    ));
    assert!(matches!(
        test_block(function, 2).statements.first(),
        Some(Statement::Store {
            address,
            value: Operand::Const(ConstValue::I32(0)),
            ty: ScalarType::I32,
        }) if *address == copy_local(zero_ptr)
    ));
    assert_eq!(
        test_block(function, 3).statements,
        vec![assign_i32(value, 7)]
    );
}

#[test]
fn licm_hoists_loop_invariant_temp_to_preheader() {
    let mut locals = Arena::new();
    let n = push_i32_local(&mut locals, "n");
    let i = push_i32_local(&mut locals, "i");
    let cond = push_i32_local(&mut locals, "cond");
    let invariant = push_temp_i32_local(&mut locals, "invariant");
    let next_i = push_temp_i32_local(&mut locals, "next_i");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![assign_i32(n, 5), assign_i32(i, 0), assign_i32(cond, 1)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::SwitchBool {
            discr: copy_local(cond),
            false_target: BasicBlockId::from_raw(2),
            true_target: BasicBlockId::from_raw(3),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(invariant),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(n), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(next_i),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(i), copy_local(invariant)),
            },
            Statement::Assign {
                place: Place::Local(i),
                rvalue: Rvalue::Use(copy_local(next_i)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(i))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = LoopInvariantCodeMotion;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    assert_eq!(test_block(function, 0).statements.len(), 4);
    assert_eq!(
        test_block(function, 0).statements.last(),
        Some(&Statement::Assign {
            place: Place::Local(invariant),
            rvalue: binary_i32(MirBinaryOp::Add, copy_local(n), const_i32(1)),
        })
    );
    assert_eq!(test_block(function, 2).statements.len(), 2);
}

#[test]
fn licm_keeps_consuming_invariant_inside_loop() {
    let mut locals = Arena::new();
    let source = push_i32_local(&mut locals, "source");
    let condition = push_i32_local(&mut locals, "condition");
    let consumed = push_temp_i32_local(&mut locals, "consumed");
    let mut blocks = Arena::new();
    let consuming_statement = Statement::Assign {
        place: Place::Local(consumed),
        rvalue: Rvalue::Use(Operand::Move(Box::new(Place::Local(source)))),
    };

    blocks.push(BasicBlock {
        statements: vec![assign_i32(source, 7)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::SwitchBool {
            discr: copy_local(condition),
            false_target: BasicBlockId::from_raw(3),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![consuming_statement.clone()],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(const_i32(0))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = LoopInvariantCodeMotion;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert_eq!(test_block(&program.functions[0], 0).statements.len(), 1);
    assert_eq!(
        test_block(&program.functions[0], 2).statements,
        vec![consuming_statement],
        "hoisting a Move would consume the source on the zero-trip path"
    );
}

#[test]
fn licm_rejects_address_exposed_scalar_operand() {
    let mut locals = Arena::new();
    let x = push_i32_local(&mut locals, "x");
    let x_addr = push_temp_pointer_local(&mut locals, "x.addr");
    let i = push_i32_local(&mut locals, "i");
    let cond = push_i32_local(&mut locals, "cond");
    let invariant = push_temp_i32_local(&mut locals, "invariant");
    let next_i = push_temp_i32_local(&mut locals, "next_i");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            assign_i32(x, 5),
            Statement::Assign {
                place: Place::Local(x_addr),
                rvalue: Rvalue::AddressOf(Place::Local(x)),
            },
            assign_i32(i, 0),
            assign_i32(cond, 1),
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::SwitchBool {
            discr: copy_local(cond),
            false_target: BasicBlockId::from_raw(3),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    let invariant_statement = Statement::Assign {
        place: Place::Local(invariant),
        rvalue: binary_i32(MirBinaryOp::Add, copy_local(x), const_i32(1)),
    };
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Store {
                address: copy_local(x_addr),
                value: const_i32(9),
                ty: ScalarType::I32,
            },
            invariant_statement.clone(),
            Statement::Assign {
                place: Place::Local(next_i),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(i), copy_local(invariant)),
            },
            Statement::Assign {
                place: Place::Local(i),
                rvalue: Rvalue::Use(copy_local(next_i)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(i))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = LoopInvariantCodeMotion;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    assert!(
        !test_block(function, 0)
            .statements
            .contains(&invariant_statement)
    );
    assert!(
        test_block(function, 2)
            .statements
            .contains(&invariant_statement)
    );
    assert!(verify_mir_program(&program).is_ok());
}

#[test]
fn licm_hoists_nontrapping_constant_i32_div_rem() {
    let mut locals = Arena::new();
    let n = push_i32_local(&mut locals, "n");
    let i = push_i32_local(&mut locals, "i");
    let cond = push_i32_local(&mut locals, "cond");
    let quotient = push_temp_i32_local(&mut locals, "quotient");
    let remainder = push_temp_i32_local(&mut locals, "remainder");
    let step = push_temp_i32_local(&mut locals, "step");
    let next_i = push_temp_i32_local(&mut locals, "next_i");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![assign_i32(n, 17), assign_i32(i, 0), assign_i32(cond, 1)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::SwitchBool {
            discr: copy_local(cond),
            false_target: BasicBlockId::from_raw(3),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(quotient),
                rvalue: binary_i32(MirBinaryOp::Div, copy_local(n), const_i32(2)),
            },
            Statement::Assign {
                place: Place::Local(remainder),
                rvalue: binary_i32(MirBinaryOp::Rem, copy_local(n), const_i32(3)),
            },
            Statement::Assign {
                place: Place::Local(step),
                rvalue: binary_i32(
                    MirBinaryOp::Add,
                    copy_local(quotient),
                    copy_local(remainder),
                ),
            },
            Statement::Assign {
                place: Place::Local(next_i),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(i), copy_local(step)),
            },
            Statement::Assign {
                place: Place::Local(i),
                rvalue: Rvalue::Use(copy_local(next_i)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(i))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = LoopInvariantCodeMotion;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    let preheader = test_block(function, 0);
    assert_eq!(
        &preheader.statements[3..],
        &[
            Statement::Assign {
                place: Place::Local(quotient),
                rvalue: binary_i32(MirBinaryOp::Div, copy_local(n), const_i32(2)),
            },
            Statement::Assign {
                place: Place::Local(remainder),
                rvalue: binary_i32(MirBinaryOp::Rem, copy_local(n), const_i32(3)),
            },
        ]
    );
    assert_eq!(test_block(function, 2).statements.len(), 3);
}

#[test]
fn licm_keeps_potentially_trapping_or_float_div_rem_in_loop() {
    let mut locals = Arena::new();
    let n = push_i32_local(&mut locals, "n");
    let i = push_i32_local(&mut locals, "i");
    let cond = push_i32_local(&mut locals, "cond");
    let divisor = push_i32_local(&mut locals, "divisor");
    let zero_div = push_temp_i32_local(&mut locals, "zero_div");
    let negative_rem = push_temp_i32_local(&mut locals, "negative_rem");
    let variable_div = push_temp_i32_local(&mut locals, "variable_div");
    let variant_div = push_temp_i32_local(&mut locals, "variant_div");
    let float_div = locals.push(LocalDecl {
        name: Some("float_div".to_string()),
        ty: MirType::F32,
        object: None,
        kind: LocalKind::Temp,
    });
    let next_i = push_temp_i32_local(&mut locals, "next_i");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            assign_i32(n, 17),
            assign_i32(i, 0),
            assign_i32(cond, 1),
            assign_i32(divisor, 2),
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::SwitchBool {
            discr: copy_local(cond),
            false_target: BasicBlockId::from_raw(3),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(zero_div),
                rvalue: binary_i32(MirBinaryOp::Div, copy_local(n), const_i32(0)),
            },
            Statement::Assign {
                place: Place::Local(negative_rem),
                rvalue: binary_i32(MirBinaryOp::Rem, copy_local(n), const_i32(-1)),
            },
            Statement::Assign {
                place: Place::Local(variable_div),
                rvalue: binary_i32(MirBinaryOp::Div, copy_local(n), copy_local(divisor)),
            },
            Statement::Assign {
                place: Place::Local(variant_div),
                rvalue: binary_i32(MirBinaryOp::Div, copy_local(i), const_i32(2)),
            },
            Statement::Assign {
                place: Place::Local(float_div),
                rvalue: Rvalue::Binary {
                    op: MirBinaryOp::Div,
                    lhs: Operand::Const(ConstValue::F32(8.0f32.to_bits())),
                    rhs: Operand::Const(ConstValue::F32(2.0f32.to_bits())),
                    ty: ScalarType::F32,
                },
            },
            Statement::Assign {
                place: Place::Local(next_i),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(i), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(i),
                rvalue: Rvalue::Use(copy_local(next_i)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(i))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = LoopInvariantCodeMotion;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    assert_eq!(test_block(function, 0).statements.len(), 4);
    assert_eq!(test_block(function, 2).statements.len(), 7);
}

#[test]
fn licm_hoists_live_out_invariant_from_loop_header() {
    let mut locals = Arena::new();
    let n = push_i32_local(&mut locals, "n");
    let i = push_i32_local(&mut locals, "i");
    let cond = push_i32_local(&mut locals, "cond");
    let invariant = push_temp_i32_local(&mut locals, "invariant");
    let next_i = push_temp_i32_local(&mut locals, "next_i");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![assign_i32(n, 5), assign_i32(i, 0), assign_i32(cond, 1)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(invariant),
            rvalue: binary_i32(MirBinaryOp::Add, copy_local(n), const_i32(1)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(cond),
            false_target: BasicBlockId::from_raw(3),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(next_i),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(i), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(i),
                rvalue: Rvalue::Use(copy_local(next_i)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(invariant))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = LoopInvariantCodeMotion;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    assert_eq!(
        test_block(function, 0).statements.last(),
        Some(&Statement::Assign {
            place: Place::Local(invariant),
            rvalue: binary_i32(MirBinaryOp::Add, copy_local(n), const_i32(1)),
        })
    );
    assert!(test_block(function, 1).statements.is_empty());
}

#[test]
fn licm_keeps_live_out_invariant_when_body_may_not_execute() {
    let mut locals = Arena::new();
    let n = push_i32_local(&mut locals, "n");
    let i = push_i32_local(&mut locals, "i");
    let cond = push_i32_local(&mut locals, "cond");
    let invariant = push_temp_i32_local(&mut locals, "invariant");
    let next_i = push_temp_i32_local(&mut locals, "next_i");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![assign_i32(n, 5), assign_i32(i, 0), assign_i32(cond, 1)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::SwitchBool {
            discr: copy_local(cond),
            false_target: BasicBlockId::from_raw(3),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(invariant),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(n), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(next_i),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(i), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(i),
                rvalue: Rvalue::Use(copy_local(next_i)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(invariant))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = LoopInvariantCodeMotion;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    assert_eq!(test_block(function, 0).statements.len(), 3);
    assert_eq!(
        test_block(function, 2).statements[0],
        Statement::Assign {
            place: Place::Local(invariant),
            rvalue: binary_i32(MirBinaryOp::Add, copy_local(n), const_i32(1)),
        }
    );
}

#[test]
fn licm_hoists_invariant_load_from_read_only_header() {
    let mut locals = Arena::new();
    let i = push_i32_local(&mut locals, "i");
    let cond = push_i32_local(&mut locals, "cond");
    let loaded = push_temp_i32_local(&mut locals, "loaded");
    let next_i = push_temp_i32_local(&mut locals, "next_i");
    let global = SymbolId::from_raw(1);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![assign_i32(i, 0), assign_i32(cond, 1)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(loaded),
            rvalue: Rvalue::Load(Place::Global(global)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(cond),
            false_target: BasicBlockId::from_raw(3),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(next_i),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(i), copy_local(loaded)),
            },
            Statement::Assign {
                place: Place::Local(i),
                rvalue: Rvalue::Use(copy_local(next_i)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(i))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = LoopInvariantCodeMotion;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    assert_eq!(
        test_block(function, 0).statements.last(),
        Some(&Statement::Assign {
            place: Place::Local(loaded),
            rvalue: Rvalue::Load(Place::Global(global)),
        })
    );
    assert!(test_block(function, 1).statements.is_empty());
}

#[test]
fn licm_keeps_invariant_load_inside_loop_with_call_clobber() {
    let mut locals = Arena::new();
    let i = push_i32_local(&mut locals, "i");
    let cond = push_i32_local(&mut locals, "cond");
    let loaded = push_temp_i32_local(&mut locals, "loaded");
    let next_i = push_temp_i32_local(&mut locals, "next_i");
    let global = SymbolId::from_raw(1);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![assign_i32(i, 0), assign_i32(cond, 1)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(loaded),
            rvalue: Rvalue::Load(Place::Global(global)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(cond),
            false_target: BasicBlockId::from_raw(3),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(next_i),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(i), copy_local(loaded)),
            },
            Statement::Assign {
                place: Place::Local(i),
                rvalue: Rvalue::Use(copy_local(next_i)),
            },
        ],
        terminator: Terminator::Call {
            callee: SymbolId::from_raw(2),
            args: Vec::new(),
            destination: None,
            target: BasicBlockId::from_raw(1),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(i))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = LoopInvariantCodeMotion;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    assert_eq!(test_block(function, 0).statements.len(), 2);
    assert_eq!(
        test_block(function, 1).statements[0],
        Statement::Assign {
            place: Place::Local(loaded),
            rvalue: Rvalue::Load(Place::Global(global)),
        }
    );
}

#[test]
fn licm_keeps_load_inside_loop_with_memory_write() {
    let mut locals = Arena::new();
    let i = push_i32_local(&mut locals, "i");
    let cond = push_i32_local(&mut locals, "cond");
    let loaded = push_temp_i32_local(&mut locals, "loaded");
    let next_i = push_temp_i32_local(&mut locals, "next_i");
    let global = SymbolId::from_raw(1);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![assign_i32(i, 0), assign_i32(cond, 1)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(loaded),
            rvalue: Rvalue::Load(Place::Global(global)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(cond),
            false_target: BasicBlockId::from_raw(3),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Global(global),
                rvalue: Rvalue::Use(copy_local(i)),
            },
            Statement::Assign {
                place: Place::Local(next_i),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(i), copy_local(loaded)),
            },
            Statement::Assign {
                place: Place::Local(i),
                rvalue: Rvalue::Use(copy_local(next_i)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(i))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = LoopInvariantCodeMotion;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    assert_eq!(test_block(function, 0).statements.len(), 2);
    assert_eq!(
        test_block(function, 1).statements[0],
        Statement::Assign {
            place: Place::Local(loaded),
            rvalue: Rvalue::Load(Place::Global(global)),
        }
    );
}

#[test]
fn licm_hoists_loop_invariant_logical_and_or() {
    let mut locals = Arena::new();
    let n = push_i32_local(&mut locals, "n");
    let flag = push_i32_local(&mut locals, "flag");
    let i = push_i32_local(&mut locals, "i");
    let cond = push_i32_local(&mut locals, "cond");
    let and_value = push_temp_i32_local(&mut locals, "and_value");
    let or_value = push_temp_i32_local(&mut locals, "or_value");
    let next_i = push_temp_i32_local(&mut locals, "next_i");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            assign_i32(n, 5),
            assign_i32(flag, 1),
            assign_i32(i, 0),
            assign_i32(cond, 1),
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::SwitchBool {
            discr: copy_local(cond),
            false_target: BasicBlockId::from_raw(3),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(and_value),
                rvalue: binary_i32(MirBinaryOp::And, copy_local(n), copy_local(flag)),
            },
            Statement::Assign {
                place: Place::Local(or_value),
                rvalue: binary_i32(MirBinaryOp::Or, copy_local(n), copy_local(flag)),
            },
            Statement::Assign {
                place: Place::Local(next_i),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(i), copy_local(and_value)),
            },
            Statement::Assign {
                place: Place::Local(i),
                rvalue: Rvalue::Use(copy_local(next_i)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(i))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = LoopInvariantCodeMotion;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    let preheader = test_block(function, 0);
    assert!(preheader.statements.contains(&Statement::Assign {
        place: Place::Local(and_value),
        rvalue: binary_i32(MirBinaryOp::And, copy_local(n), copy_local(flag)),
    }));
    assert!(preheader.statements.contains(&Statement::Assign {
        place: Place::Local(or_value),
        rvalue: binary_i32(MirBinaryOp::Or, copy_local(n), copy_local(flag)),
    }));
    assert_eq!(test_block(function, 2).statements.len(), 2);
}

#[test]
fn licm_does_not_hoist_global_reads() {
    let mut locals = Arena::new();
    let cond = push_i32_local(&mut locals, "cond");
    let temp = push_temp_i32_local(&mut locals, "global_plus_one");
    let global = SymbolId::from_raw(1);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![assign_i32(cond, 1)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::SwitchBool {
            discr: copy_local(cond),
            false_target: BasicBlockId::from_raw(3),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(temp),
                rvalue: binary_i32(MirBinaryOp::Add, copy_global(global), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Global(global),
                rvalue: Rvalue::Use(copy_local(temp)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(Operand::Const(ConstValue::I32(0)))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = LoopInvariantCodeMotion;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    assert_eq!(test_block(function, 0).statements.len(), 1);
    assert_eq!(
        test_block(function, 2).statements[0],
        Statement::Assign {
            place: Place::Local(temp),
            rvalue: binary_i32(MirBinaryOp::Add, copy_global(global), const_i32(1)),
        }
    );
}

#[test]
fn materialize_repeated_loads_rejects_memory_valued_index() {
    let mut program = match build_mir(
        r#"
        int data[2];
        int index;

        int main() {
            int first = data[index];
            index = 1;
            int second = data[index];
            return first + second;
        }
        "#,
    ) {
        Ok(program) => program,
        Err(err) => panic!("{err}"),
    };
    let before = dump_mir(&program);
    let mut pass = DominatedLoadCse;
    let mut ctx = MirPassContext::default();
    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    assert_eq!(
        ctx.stats.counter("dominated-load-cse", "load_reuses"),
        0,
        "a memory-valued index is not a stable address input:\n{before}\n--- after ---\n{}",
        dump_mir(&program)
    );
    assert_eq!(dump_mir(&program), before);
    if let Err(err) = verify_mir_program(&program) {
        panic!("invalid MIR after rejecting memory-valued index: {err}");
    }
}

#[test]
fn materialize_repeated_loads_reuses_direct_deref_in_one_expression() {
    let mut locals = Arena::new();
    let pointer = push_temp_pointer_local(&mut locals, "pointer");
    let product = push_temp_i32_local(&mut locals, "product");
    let global = SymbolId::from_raw(1);
    let load = Place::Deref(pointer);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(pointer),
                rvalue: Rvalue::AddressOf(Place::Global(global)),
            },
            Statement::Assign {
                place: Place::Local(product),
                rvalue: binary_i32(
                    MirBinaryOp::Mul,
                    copy_place(load.clone()),
                    copy_place(load.clone()),
                ),
            },
        ],
        terminator: Terminator::Return(Some(copy_local(product))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = DominatedLoadCse;
    let mut ctx = MirPassContext::default();
    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    assert_eq!(ctx.stats.counter("dominated-load-cse", "load_reuses"), 1);
    let block = test_block(&program.functions[0], 0);
    let materialized = block
        .statements
        .iter()
        .find_map(|statement| match statement {
            Statement::Assign {
                place: Place::Local(local),
                rvalue: Rvalue::Use(Operand::Copy(place)),
            } if place.as_ref() == &load => Some(*local),
            _ => None,
        })
        .unwrap_or_else(|| panic!("missing materialized direct dereference"));
    assert!(matches!(
        block.statements.last(),
        Some(Statement::Assign {
            place: Place::Local(local),
            rvalue: Rvalue::Binary { lhs, rhs, .. },
        }) if *local == product
            && lhs == &copy_local(materialized)
            && rhs == &copy_local(materialized)
    ));
}

#[test]
fn materialize_repeated_loads_reuses_direct_deref_in_dominated_branch() {
    let mut locals = Arena::new();
    let pointer = push_temp_pointer_local(&mut locals, "pointer");
    let condition = push_temp_i32_local(&mut locals, "condition");
    let value = push_temp_i32_local(&mut locals, "value");
    let global = SymbolId::from_raw(1);
    let load = Place::Deref(pointer);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(pointer),
                rvalue: Rvalue::AddressOf(Place::Global(global)),
            },
            Statement::Assign {
                place: Place::Local(condition),
                rvalue: binary_i32(MirBinaryOp::Lt, copy_place(load.clone()), const_i32(10)),
            },
        ],
        terminator: Terminator::SwitchBool {
            discr: copy_local(condition),
            false_target: BasicBlockId::from_raw(2),
            true_target: BasicBlockId::from_raw(1),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(value),
            rvalue: Rvalue::Use(copy_place(load.clone())),
        }],
        terminator: Terminator::Return(Some(copy_local(value))),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(const_i32(0))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = DominatedLoadCse;
    let mut ctx = MirPassContext::default();
    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    assert_eq!(ctx.stats.counter("dominated-load-cse", "load_reuses"), 1);
    let entry = test_block(&program.functions[0], 0);
    let materialized = entry
        .statements
        .iter()
        .find_map(|statement| match statement {
            Statement::Assign {
                place: Place::Local(local),
                rvalue: Rvalue::Use(Operand::Copy(place)),
            } if place.as_ref() == &load => Some(*local),
            _ => None,
        })
        .unwrap_or_else(|| panic!("missing materialized direct dereference"));
    assert!(matches!(
        &test_block(&program.functions[0], 1).statements[0],
        Statement::Assign {
            place: Place::Local(local),
            rvalue: Rvalue::Use(operand),
        } if *local == value && operand == &copy_local(materialized)
    ));
}

#[test]
fn materialize_repeated_loads_does_not_reuse_direct_deref_across_may_alias_store() {
    let mut locals = Arena::new();
    let pointer = push_temp_pointer_local(&mut locals, "pointer");
    let first = push_temp_i32_local(&mut locals, "first");
    let second = push_temp_i32_local(&mut locals, "second");
    let global = SymbolId::from_raw(1);
    let load = Place::Deref(pointer);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(pointer),
                rvalue: Rvalue::AddressOf(Place::Global(global)),
            },
            Statement::Assign {
                place: Place::Local(first),
                rvalue: Rvalue::Use(copy_place(load.clone())),
            },
            Statement::Store {
                address: copy_local(pointer),
                value: const_i32(9),
                ty: ScalarType::I32,
            },
            Statement::Assign {
                place: Place::Local(second),
                rvalue: Rvalue::Use(copy_place(load)),
            },
        ],
        terminator: Terminator::Return(Some(copy_local(second))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = DominatedLoadCse;
    let mut ctx = MirPassContext::default();
    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    assert_eq!(ctx.stats.counter("dominated-load-cse", "load_reuses"), 0);
}

#[test]
fn materialize_repeated_loads_does_not_reuse_direct_deref_after_pointer_redefinition() {
    let mut locals = Arena::new();
    let pointer = push_temp_pointer_local(&mut locals, "pointer");
    let first = push_temp_i32_local(&mut locals, "first");
    let second = push_temp_i32_local(&mut locals, "second");
    let global_a = SymbolId::from_raw(1);
    let global_b = SymbolId::from_raw(2);
    let load = Place::Deref(pointer);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(pointer),
                rvalue: Rvalue::AddressOf(Place::Global(global_a)),
            },
            Statement::Assign {
                place: Place::Local(first),
                rvalue: Rvalue::Use(copy_place(load.clone())),
            },
            Statement::Assign {
                place: Place::Local(pointer),
                rvalue: Rvalue::AddressOf(Place::Global(global_b)),
            },
            Statement::Assign {
                place: Place::Local(second),
                rvalue: Rvalue::Use(copy_place(load)),
            },
        ],
        terminator: Terminator::Return(Some(copy_local(second))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = DominatedLoadCse;
    let mut ctx = MirPassContext::default();
    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    assert_eq!(ctx.stats.counter("dominated-load-cse", "load_reuses"), 0);
}

#[test]
fn materialize_repeated_loads_reuses_stable_pointer_origin_across_noalias_store() {
    let mut locals = Arena::new();
    let a = push_temp_pointer_local(&mut locals, "a");
    let c = push_temp_pointer_local(&mut locals, "c");
    let c_row = push_temp_pointer_local(&mut locals, "c_row");
    let c_addr = push_temp_pointer_local(&mut locals, "c_addr");
    let first = push_temp_i32_local(&mut locals, "first");
    let second = push_temp_i32_local(&mut locals, "second");
    let global_a = SymbolId::from_raw(1);
    let global_c = SymbolId::from_raw(2);
    let load_a = Place::Index {
        base: Box::new(Place::Deref(a)),
        index: const_i32(0),
        stride: 1,
        element: ScalarType::I32,
    };
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(a),
                rvalue: Rvalue::AddressOf(Place::Global(global_a)),
            },
            Statement::Assign {
                place: Place::Local(c),
                rvalue: Rvalue::AddressOf(Place::Global(global_c)),
            },
            Statement::Assign {
                place: Place::Local(c_row),
                rvalue: Rvalue::AddressOf(Place::Index {
                    base: Box::new(Place::Deref(c)),
                    index: const_i32(0),
                    stride: 1,
                    element: ScalarType::I32,
                }),
            },
            Statement::Assign {
                place: Place::Local(c_addr),
                rvalue: Rvalue::AddressOf(Place::Deref(c_row)),
            },
            Statement::Assign {
                place: Place::Local(first),
                rvalue: binary_i32(MirBinaryOp::Mul, copy_place(load_a.clone()), const_i32(2)),
            },
            Statement::Store {
                address: copy_local(c_addr),
                value: copy_local(first),
                ty: ScalarType::I32,
            },
            Statement::Assign {
                place: Place::Local(c_row),
                rvalue: Rvalue::AddressOf(Place::Index {
                    base: Box::new(Place::Deref(c_row)),
                    index: const_i32(1),
                    stride: 1,
                    element: ScalarType::I32,
                }),
            },
            Statement::Assign {
                place: Place::Local(second),
                rvalue: binary_i32(MirBinaryOp::Add, copy_place(load_a.clone()), const_i32(3)),
            },
        ],
        terminator: Terminator::Return(Some(copy_local(second))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = DominatedLoadCse;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let block = test_block(&program.functions[0], 0);
    let materialized = block
        .statements
        .iter()
        .filter_map(|statement| match statement {
            Statement::Assign {
                place: Place::Local(local),
                rvalue: Rvalue::Use(Operand::Copy(place)),
            } if place.as_ref() == &load_a => Some(*local),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(materialized.len(), 1);
    assert!(matches!(
        &block.statements.last(),
        Some(Statement::Assign {
            place: Place::Local(local),
            rvalue: Rvalue::Binary { lhs, .. },
        }) if *local == second && lhs == &copy_local(materialized[0])
    ));
}

#[test]
fn materialize_repeated_loads_does_not_reuse_across_may_alias_store() {
    let mut locals = Arena::new();
    let a = push_temp_pointer_local(&mut locals, "a");
    let a_addr = push_temp_pointer_local(&mut locals, "a_addr");
    let first = push_temp_i32_local(&mut locals, "first");
    let second = push_temp_i32_local(&mut locals, "second");
    let global_a = SymbolId::from_raw(1);
    let load_a = Place::Index {
        base: Box::new(Place::Deref(a)),
        index: const_i32(0),
        stride: 1,
        element: ScalarType::I32,
    };
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(a),
                rvalue: Rvalue::AddressOf(Place::Global(global_a)),
            },
            Statement::Assign {
                place: Place::Local(a_addr),
                rvalue: Rvalue::AddressOf(load_a.clone()),
            },
            Statement::Assign {
                place: Place::Local(first),
                rvalue: binary_i32(MirBinaryOp::Mul, copy_place(load_a.clone()), const_i32(2)),
            },
            Statement::Store {
                address: copy_local(a_addr),
                value: const_i32(9),
                ty: ScalarType::I32,
            },
            Statement::Assign {
                place: Place::Local(second),
                rvalue: binary_i32(MirBinaryOp::Add, copy_place(load_a.clone()), const_i32(3)),
            },
        ],
        terminator: Terminator::Return(Some(copy_local(second))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = DominatedLoadCse;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let block = test_block(&program.functions[0], 0);
    assert!(matches!(
        &block.statements[2],
        Statement::Assign {
            place: Place::Local(local),
            rvalue: Rvalue::Binary { lhs, .. },
        } if *local == first && lhs == &copy_place(load_a.clone())
    ));
    assert!(matches!(
        &block.statements[4],
        Statement::Assign {
            place: Place::Local(local),
            rvalue: Rvalue::Binary { lhs, .. },
        } if *local == second && lhs == &copy_place(load_a)
    ));
}

#[test]
fn materialize_repeated_loads_reuses_across_unique_goto_successor() {
    let mut locals = Arena::new();
    let a = push_temp_pointer_local(&mut locals, "a");
    let first = push_temp_i32_local(&mut locals, "first");
    let second = push_temp_i32_local(&mut locals, "second");
    let global_a = SymbolId::from_raw(1);
    let load_a = Place::Index {
        base: Box::new(Place::Deref(a)),
        index: const_i32(0),
        stride: 1,
        element: ScalarType::I32,
    };
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(a),
                rvalue: Rvalue::AddressOf(Place::Global(global_a)),
            },
            Statement::Assign {
                place: Place::Local(first),
                rvalue: binary_i32(MirBinaryOp::Mul, copy_place(load_a.clone()), const_i32(2)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(second),
            rvalue: binary_i32(MirBinaryOp::Add, copy_place(load_a.clone()), const_i32(3)),
        }],
        terminator: Terminator::Return(Some(copy_local(second))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = DominatedLoadCse;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let first_block = test_block(&program.functions[0], 0);
    let second_block = test_block(&program.functions[0], 1);
    let materialized = first_block
        .statements
        .iter()
        .filter_map(|statement| match statement {
            Statement::Assign {
                place: Place::Local(local),
                rvalue: Rvalue::Use(Operand::Copy(place)),
            } if place.as_ref() == &load_a => Some(*local),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(materialized.len(), 1);
    assert!(matches!(
        &first_block.statements.last(),
        Some(Statement::Assign {
            place: Place::Local(local),
            rvalue: Rvalue::Binary { lhs, .. },
        }) if *local == first && lhs == &copy_local(materialized[0])
    ));
    assert!(matches!(
        &second_block.statements[0],
        Statement::Assign {
            place: Place::Local(local),
            rvalue: Rvalue::Binary { lhs, .. },
        } if *local == second && lhs == &copy_local(materialized[0])
    ));
}

#[test]
fn materialize_repeated_loads_reuses_across_unique_goto_chain() {
    let mut locals = Arena::new();
    let a = push_temp_pointer_local(&mut locals, "a");
    let first = push_temp_i32_local(&mut locals, "first");
    let second = push_temp_i32_local(&mut locals, "second");
    let global_a = SymbolId::from_raw(1);
    let load_a = Place::Index {
        base: Box::new(Place::Deref(a)),
        index: const_i32(0),
        stride: 1,
        element: ScalarType::I32,
    };
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(a),
                rvalue: Rvalue::AddressOf(Place::Global(global_a)),
            },
            Statement::Assign {
                place: Place::Local(first),
                rvalue: binary_i32(MirBinaryOp::Mul, copy_place(load_a.clone()), const_i32(2)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Goto(BasicBlockId::from_raw(2)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(second),
            rvalue: binary_i32(MirBinaryOp::Add, copy_place(load_a.clone()), const_i32(3)),
        }],
        terminator: Terminator::Return(Some(copy_local(second))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = DominatedLoadCse;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let first_block = test_block(&program.functions[0], 0);
    let last_block = test_block(&program.functions[0], 2);
    let materialized = first_block
        .statements
        .iter()
        .filter_map(|statement| match statement {
            Statement::Assign {
                place: Place::Local(local),
                rvalue: Rvalue::Use(Operand::Copy(place)),
            } if place.as_ref() == &load_a => Some(*local),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(materialized.len(), 1);
    assert!(matches!(
        &first_block.statements.last(),
        Some(Statement::Assign {
            place: Place::Local(local),
            rvalue: Rvalue::Binary { lhs, .. },
        }) if *local == first && lhs == &copy_local(materialized[0])
    ));
    assert!(matches!(
        &last_block.statements[0],
        Statement::Assign {
            place: Place::Local(local),
            rvalue: Rvalue::Binary { lhs, .. },
        } if *local == second && lhs == &copy_local(materialized[0])
    ));
}

#[test]
fn materialize_repeated_loads_reuses_guard_load_through_loop_preheader() {
    let mut locals = Arena::new();
    let a = push_temp_pointer_local(&mut locals, "a");
    let j = push_i32_local(&mut locals, "j");
    let guard = push_temp_i32_local(&mut locals, "guard");
    let loop_cond = push_temp_i32_local(&mut locals, "loop_cond");
    let second = push_temp_i32_local(&mut locals, "second");
    let next = push_temp_i32_local(&mut locals, "next");
    let global_a = SymbolId::from_raw(1);
    let load_a = Place::Index {
        base: Box::new(Place::Deref(a)),
        index: const_i32(0),
        stride: 1,
        element: ScalarType::I32,
    };
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(a),
                rvalue: Rvalue::AddressOf(Place::Global(global_a)),
            },
            assign_i32(j, 0),
            Statement::Assign {
                place: Place::Local(guard),
                rvalue: binary_i32(MirBinaryOp::Eq, copy_place(load_a.clone()), const_i32(1)),
            },
        ],
        terminator: Terminator::SwitchBool {
            discr: copy_local(guard),
            false_target: BasicBlockId::from_raw(1),
            true_target: BasicBlockId::from_raw(4),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Goto(BasicBlockId::from_raw(2)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(loop_cond),
            rvalue: binary_i32(MirBinaryOp::Lt, copy_local(j), const_i32(4)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(loop_cond),
            false_target: BasicBlockId::from_raw(4),
            true_target: BasicBlockId::from_raw(3),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(second),
                rvalue: binary_i32(MirBinaryOp::Add, copy_place(load_a.clone()), const_i32(3)),
            },
            Statement::Assign {
                place: Place::Local(next),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(j), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(j),
                rvalue: Rvalue::Use(copy_local(next)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(2)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(const_i32(0))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = DominatedLoadCse;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let entry = test_block(&program.functions[0], 0);
    let body = test_block(&program.functions[0], 3);
    let materialized = entry
        .statements
        .iter()
        .filter_map(|statement| match statement {
            Statement::Assign {
                place: Place::Local(local),
                rvalue: Rvalue::Use(Operand::Copy(place)),
            } if place.as_ref() == &load_a => Some(*local),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(materialized.len(), 1);
    assert!(matches!(
        entry.statements.last(),
        Some(Statement::Assign {
            place: Place::Local(local),
            rvalue: Rvalue::Binary { lhs, .. },
        }) if *local == guard && lhs == &copy_local(materialized[0])
    ));
    assert!(matches!(
        &body.statements[0],
        Statement::Assign {
            place: Place::Local(local),
            rvalue: Rvalue::Binary { lhs, .. },
        } if *local == second && lhs == &copy_local(materialized[0])
    ));
}

#[test]
fn materialize_repeated_loads_does_not_carry_load_across_backedge_call() {
    let mut program = match build_mir(
        r#"
        int data[1];

        int clobber() {
            data[0] = data[0] + 1;
            return 0;
        }

        int main() {
            int first = data[0];
            int i = 0;
            int sum = first;
            while (i < 4) {
                sum = sum + data[0];
                clobber();
                i = i + 1;
            }
            return sum;
        }
        "#,
    ) {
        Ok(program) => program,
        Err(err) => panic!("{err}"),
    };

    let mut pass = DominatedLoadCse;
    let mut ctx = MirPassContext::default();
    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    // The call executes after the load and before the backedge. Reusing the
    // entry value in the loop would therefore observe stale memory beginning
    // with the second iteration.
    assert_eq!(ctx.stats.counter("dominated-load-cse", "load_reuses"), 0);
    if let Err(err) = verify_mir_program(&program) {
        panic!("invalid MIR after repeated-load materialization: {err}");
    }
}

#[test]
fn materialize_repeated_loads_does_not_carry_load_across_backedge_may_alias_store() {
    let mut program = match build_mir(
        r#"
        int data[1];

        int worker(int output[]) {
            int first = data[0];
            int i = 0;
            int sum = first;
            while (i < 4) {
                sum = sum + data[0];
                output[0] = i;
                i = i + 1;
            }
            return sum;
        }

        int main() {
            int output[1];
            return worker(output);
        }
        "#,
    ) {
        Ok(program) => program,
        Err(err) => panic!("{err}"),
    };

    let mut pass = DominatedLoadCse;
    let mut ctx = MirPassContext::default();
    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    assert_eq!(ctx.stats.counter("dominated-load-cse", "load_reuses"), 0);
}

#[test]
fn materialize_repeated_loads_carries_load_across_backedge_noalias_store() {
    let mut program = match build_mir(
        r#"
        int source[1];
        int output[1];

        int main() {
            int first = source[0];
            int i = 0;
            int sum = first;
            while (i < 4) {
                sum = sum + source[0];
                output[0] = i;
                i = i + 1;
            }
            return sum;
        }
        "#,
    ) {
        Ok(program) => program,
        Err(err) => panic!("{err}"),
    };

    let mut pass = DominatedLoadCse;
    let mut ctx = MirPassContext::default();
    if let Err(err) = pass.run_with_context(&mut program, &mut ctx) {
        panic!("{err}");
    }

    // A write to a distinct global object does not invalidate source[0], so
    // the loop-entry reuse remains legal and profitable.
    assert_eq!(ctx.stats.counter("dominated-load-cse", "load_reuses"), 1);
}

#[test]
fn materialize_repeated_loads_does_not_carry_loop_variant_address_through_header() {
    let mut locals = Arena::new();
    let a = push_temp_pointer_local(&mut locals, "a");
    let j = push_i32_local(&mut locals, "j");
    let guard = push_temp_i32_local(&mut locals, "guard");
    let loop_cond = push_temp_i32_local(&mut locals, "loop_cond");
    let second = push_temp_i32_local(&mut locals, "second");
    let next = push_temp_i32_local(&mut locals, "next");
    let global_a = SymbolId::from_raw(1);
    let load_a = Place::Index {
        base: Box::new(Place::Deref(a)),
        index: copy_local(j),
        stride: 1,
        element: ScalarType::I32,
    };
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(a),
                rvalue: Rvalue::AddressOf(Place::Global(global_a)),
            },
            assign_i32(j, 0),
            Statement::Assign {
                place: Place::Local(guard),
                rvalue: binary_i32(MirBinaryOp::Eq, copy_place(load_a.clone()), const_i32(1)),
            },
        ],
        terminator: Terminator::SwitchBool {
            discr: copy_local(guard),
            false_target: BasicBlockId::from_raw(1),
            true_target: BasicBlockId::from_raw(4),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Goto(BasicBlockId::from_raw(2)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(loop_cond),
            rvalue: binary_i32(MirBinaryOp::Lt, copy_local(j), const_i32(4)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(loop_cond),
            false_target: BasicBlockId::from_raw(4),
            true_target: BasicBlockId::from_raw(3),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(second),
                rvalue: binary_i32(MirBinaryOp::Add, copy_place(load_a.clone()), const_i32(3)),
            },
            Statement::Assign {
                place: Place::Local(next),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(j), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(j),
                rvalue: Rvalue::Use(copy_local(next)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(2)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(const_i32(0))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = DominatedLoadCse;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let entry = test_block(&program.functions[0], 0);
    let body = test_block(&program.functions[0], 3);
    assert!(matches!(
        entry.statements.last(),
        Some(Statement::Assign {
            place: Place::Local(local),
            rvalue: Rvalue::Binary { lhs, .. },
        }) if *local == guard && lhs == &copy_place(load_a.clone())
    ));
    assert!(matches!(
        &body.statements[0],
        Statement::Assign {
            place: Place::Local(local),
            rvalue: Rvalue::Binary { lhs, .. },
        } if *local == second && lhs == &copy_place(load_a)
    ));
}

#[test]
fn materialize_repeated_loads_does_not_reuse_across_goto_chain_may_alias_store() {
    let mut locals = Arena::new();
    let a = push_temp_pointer_local(&mut locals, "a");
    let a_addr = push_temp_pointer_local(&mut locals, "a_addr");
    let first = push_temp_i32_local(&mut locals, "first");
    let second = push_temp_i32_local(&mut locals, "second");
    let global_a = SymbolId::from_raw(1);
    let load_a = Place::Index {
        base: Box::new(Place::Deref(a)),
        index: const_i32(0),
        stride: 1,
        element: ScalarType::I32,
    };
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(a),
                rvalue: Rvalue::AddressOf(Place::Global(global_a)),
            },
            Statement::Assign {
                place: Place::Local(a_addr),
                rvalue: Rvalue::AddressOf(load_a.clone()),
            },
            Statement::Assign {
                place: Place::Local(first),
                rvalue: binary_i32(MirBinaryOp::Mul, copy_place(load_a.clone()), const_i32(2)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Store {
            address: copy_local(a_addr),
            value: const_i32(9),
            ty: ScalarType::I32,
        }],
        terminator: Terminator::Goto(BasicBlockId::from_raw(2)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(second),
            rvalue: binary_i32(MirBinaryOp::Add, copy_place(load_a.clone()), const_i32(3)),
        }],
        terminator: Terminator::Return(Some(copy_local(second))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = DominatedLoadCse;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let first_block = test_block(&program.functions[0], 0);
    let last_block = test_block(&program.functions[0], 2);
    assert_eq!(first_block.statements.len(), 3);
    assert!(matches!(
        &first_block.statements[2],
        Statement::Assign {
            place: Place::Local(local),
            rvalue: Rvalue::Binary { lhs, .. },
        } if *local == first && lhs == &copy_place(load_a.clone())
    ));
    assert!(matches!(
        &last_block.statements[0],
        Statement::Assign {
            place: Place::Local(local),
            rvalue: Rvalue::Binary { lhs, .. },
        } if *local == second && lhs == &copy_place(load_a)
    ));
}

#[test]
fn materialize_repeated_loads_does_not_reuse_into_multi_pred_successor() {
    let mut locals = Arena::new();
    let flag = push_i32_local(&mut locals, "flag");
    let a = push_temp_pointer_local(&mut locals, "a");
    let first = push_temp_i32_local(&mut locals, "first");
    let second = push_temp_i32_local(&mut locals, "second");
    let global_a = SymbolId::from_raw(1);
    let load_a = Place::Index {
        base: Box::new(Place::Deref(a)),
        index: const_i32(0),
        stride: 1,
        element: ScalarType::I32,
    };
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(a),
            rvalue: Rvalue::AddressOf(Place::Global(global_a)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(flag),
            false_target: BasicBlockId::from_raw(1),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(first),
            rvalue: binary_i32(MirBinaryOp::Mul, copy_place(load_a.clone()), const_i32(2)),
        }],
        terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(second),
            rvalue: binary_i32(MirBinaryOp::Add, copy_place(load_a.clone()), const_i32(3)),
        }],
        terminator: Terminator::Return(Some(copy_local(second))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = DominatedLoadCse;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let first_block = test_block(&program.functions[0], 1);
    let join_block = test_block(&program.functions[0], 3);
    assert_eq!(first_block.statements.len(), 1);
    assert!(matches!(
        &first_block.statements[0],
        Statement::Assign {
            place: Place::Local(local),
            rvalue: Rvalue::Binary { lhs, .. },
        } if *local == first && lhs == &copy_place(load_a.clone())
    ));
    assert!(matches!(
        &join_block.statements[0],
        Statement::Assign {
            place: Place::Local(local),
            rvalue: Rvalue::Binary { lhs, .. },
        } if *local == second && lhs == &copy_place(load_a)
    ));
}

#[test]
fn o1_reuses_dominating_scalar_global_load_across_cfg_join() {
    let mut program = match build_mir(
        r#"
        int value;
        int condition;

        int main() {
            int cached = value;
            if (condition) {
                cached = cached + 1;
            } else {
                cached = cached + 2;
            }
            return cached + value;
        }
        "#,
    ) {
        Ok(program) => program,
        Err(error) => panic!("failed to build dominated-load fixture: {error}"),
    };
    if let Err(error) = run_o1_passes(&mut program) {
        panic!("O1 failed for dominated-load fixture: {error}");
    }

    let value = program
        .symbols
        .iter()
        .find_map(|(symbol, declaration)| (declaration.name == "value").then_some(symbol))
        .unwrap_or_else(|| panic!("missing value global"));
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

    assert_eq!(exact_global_access_counts(main, value), (1, 0));
    if let Err(error) = verify_mir_program(&program) {
        panic!("invalid MIR after dominated scalar-global load CSE: {error}");
    }
}

#[test]
fn o1_keeps_scalar_global_reload_after_join_clobber() {
    let mut program = match build_mir(
        r#"
        int value;
        int condition;

        int main() {
            int cached = value;
            if (condition) {
                value = cached + 1;
            }
            return cached + value;
        }
        "#,
    ) {
        Ok(program) => program,
        Err(error) => panic!("failed to build clobbered-load fixture: {error}"),
    };
    if let Err(error) = run_o1_passes(&mut program) {
        panic!("O1 failed for clobbered-load fixture: {error}");
    }

    let value = program
        .symbols
        .iter()
        .find_map(|(symbol, declaration)| (declaration.name == "value").then_some(symbol))
        .unwrap_or_else(|| panic!("missing value global"));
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

    assert_eq!(exact_global_access_counts(main, value), (2, 1));
    if let Err(error) = verify_mir_program(&program) {
        panic!("invalid MIR after clobbered scalar-global load: {error}");
    }
}

fn program_with_const_branch() -> MirProgram {
    let (symbols, function_symbol) = symbol_table_with_main();
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::SwitchBool {
            discr: Operand::Const(ConstValue::I32(1)),
            false_target: BasicBlockId::from_raw(1),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(Operand::Const(ConstValue::I32(1)))),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(Operand::Const(ConstValue::I32(2)))),
    });

    program_with_symbol_table(symbols, function_symbol, Arena::new(), blocks)
}

fn run_simplify_cfg(program: &mut MirProgram) {
    let mut pass = SimplifyCfg;
    if let Err(err) = pass.run(program) {
        panic!("{err}");
    }
}

fn exact_global_access_counts(function: &MirFunction, symbol: SymbolId) -> (usize, usize) {
    let alias = AliasFacts::new(function);
    let memory = MemorySsaLite::new(function, &alias);
    assert!(
        memory.is_complete(),
        "test fixture exceeded MemorySSA bounds"
    );
    let target = MemoryKey::Global(symbol.raw());
    memory
        .accesses()
        .iter()
        .fold((0, 0), |(uses, defs), access| match &access.kind {
            MemoryAccessKind::Use { key: Some(key), .. } if *key == target => (uses + 1, defs),
            MemoryAccessKind::Def { clobber } if clobber.exact_key() == Some(&target) => {
                (uses, defs + 1)
            }
            MemoryAccessKind::Use { .. } | MemoryAccessKind::Def { .. } => (uses, defs),
        })
}

#[derive(Clone, Copy)]
struct LoopCarriedForwardingIds {
    pointer: LocalId,
    stored_value: LocalId,
    read_offset: i32,
}

fn loop_carried_store_forwarding_program(
    add_may_alias_write: bool,
    pressure_local_count: usize,
    stream_step: i32,
) -> (MirProgram, LoopCarriedForwardingIds) {
    let mut locals = Arena::new();
    let index = push_i32_local(&mut locals, "index");
    let bound = push_i32_local(&mut locals, "bound");
    let pointer = push_temp_pointer_local(&mut locals, "cursor");
    let condition = push_temp_i32_local(&mut locals, "condition");
    let previous = push_temp_i32_local(&mut locals, "previous");
    let stored_value = push_temp_i32_local(&mut locals, "stored_value");
    let next_index = push_temp_i32_local(&mut locals, "next_index");
    let pressure_accumulator = push_temp_i32_local(&mut locals, "pressure_accumulator");
    let pressure_locals = (0..pressure_local_count)
        .map(|number| push_temp_i32_local(&mut locals, &format!("pressure{number}")))
        .collect::<Vec<_>>();
    let global = SymbolId::from_raw(1);
    let predecessor = Place::Index {
        base: Box::new(Place::Deref(pointer)),
        index: const_i32(-stream_step),
        stride: 1,
        element: ScalarType::I32,
    };
    let mut blocks = Arena::new();

    let mut preheader = vec![
        assign_i32(index, 0),
        assign_i32(bound, 4),
        Statement::Assign {
            place: Place::Local(pointer),
            rvalue: Rvalue::AddressOf(Place::Index {
                base: Box::new(Place::Global(global)),
                index: const_i32(stream_step),
                stride: 1,
                element: ScalarType::I32,
            }),
        },
    ];
    preheader.extend(
        pressure_locals
            .iter()
            .copied()
            .enumerate()
            .map(|(value, local)| assign_i32(local, value as i32)),
    );
    blocks.push(BasicBlock {
        statements: preheader,
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(condition),
            rvalue: binary_i32(MirBinaryOp::Lt, copy_local(index), copy_local(bound)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(condition),
            false_target: BasicBlockId::from_raw(3),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    let mut body = vec![
        Statement::Assign {
            place: Place::Local(previous),
            rvalue: Rvalue::Use(copy_place(predecessor)),
        },
        Statement::Assign {
            place: Place::Local(stored_value),
            rvalue: binary_i32(MirBinaryOp::Add, copy_local(previous), const_i32(1)),
        },
        Statement::Assign {
            place: Place::Deref(pointer),
            rvalue: Rvalue::Use(copy_local(stored_value)),
        },
    ];
    if add_may_alias_write {
        body.push(Statement::Assign {
            place: Place::Index {
                base: Box::new(Place::Deref(pointer)),
                index: const_i32(2),
                stride: 1,
                element: ScalarType::I32,
            },
            rvalue: Rvalue::Use(const_i32(0)),
        });
    }
    body.extend([
        Statement::Assign {
            place: Place::Local(next_index),
            rvalue: binary_i32(MirBinaryOp::Add, copy_local(index), const_i32(1)),
        },
        Statement::Assign {
            place: Place::Local(index),
            rvalue: Rvalue::Use(copy_local(next_index)),
        },
        Statement::Assign {
            place: Place::Local(pointer),
            rvalue: Rvalue::AddressOf(Place::Index {
                base: Box::new(Place::Deref(pointer)),
                index: const_i32(stream_step),
                stride: 1,
                element: ScalarType::I32,
            }),
        },
    ]);
    blocks.push(BasicBlock {
        statements: body,
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    let mut exit = vec![Statement::Assign {
        place: Place::Local(pressure_accumulator),
        rvalue: Rvalue::Use(copy_local(index)),
    }];
    exit.extend(
        pressure_locals
            .iter()
            .copied()
            .map(|local| Statement::Assign {
                place: Place::Local(pressure_accumulator),
                rvalue: binary_i32(
                    MirBinaryOp::Add,
                    copy_local(pressure_accumulator),
                    copy_local(local),
                ),
            }),
    );
    blocks.push(BasicBlock {
        statements: exit,
        terminator: Terminator::Return(Some(copy_local(pressure_accumulator))),
    });

    let mut program = program_with_main(locals, blocks);
    program.globals = vec![i32_array_global(global, 16)];
    (
        program,
        LoopCarriedForwardingIds {
            pointer,
            stored_value,
            read_offset: -stream_step,
        },
    )
}

fn program_with_main(locals: Arena<LocalDecl>, blocks: Arena<BasicBlock>) -> MirProgram {
    let (symbols, function_symbol) = symbol_table_with_main();
    program_with_symbol_table(symbols, function_symbol, locals, blocks)
}

fn load_store_forward_diamond(left: i32, right: i32) -> (MirProgram, SymbolId) {
    let global = SymbolId::from_raw(1);
    let mut locals = Arena::new();
    let condition = push_i32_local(&mut locals, "condition");
    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::SwitchBool {
            discr: copy_local(condition),
            false_target: BasicBlockId::from_raw(1),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    for value in [left, right] {
        blocks.push(BasicBlock {
            statements: vec![Statement::Assign {
                place: Place::Global(global),
                rvalue: Rvalue::Use(const_i32(value)),
            }],
            terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
        });
    }
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_global(global))),
    });
    let mut program = program_with_main(locals, blocks);
    program.globals = vec![i32_global(global)];
    (program, global)
}

fn mir_from_source(source: &str) -> MirProgram {
    match build_mir(source) {
        Ok(program) => program,
        Err(err) => panic!("{err}"),
    }
}

fn program_binary_op_count(program: &MirProgram, expected: MirBinaryOp) -> usize {
    program
        .functions
        .iter()
        .flat_map(|function| function.blocks.iter().map(|(_, block)| block))
        .flat_map(|block| &block.statements)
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

fn run_loop_tail_exit(program: &mut MirProgram, ctx: &mut MirPassContext) {
    let mut simplify = LoopSimplify;
    simplify
        .run_with_context(program, ctx)
        .unwrap_or_else(|err| panic!("{err}"));
    let mut tail_exit = LoopTailExit;
    tail_exit
        .run_with_context(program, ctx)
        .unwrap_or_else(|err| panic!("{err}"));
}

fn tail_exit_candidate_program(exit_reads_induction: bool) -> MirProgram {
    let mut locals = Arena::new();
    let i = push_i32_local(&mut locals, "i");
    let j = push_i32_local(&mut locals, "j");
    let n = push_i32_local(&mut locals, "n");
    let sum = push_i32_local(&mut locals, "sum");
    let loop_cmp = push_temp_i32_local(&mut locals, "loop_cmp");
    let tail_cmp = push_temp_i32_local(&mut locals, "tail_cmp");
    let useful_sum = push_temp_i32_local(&mut locals, "useful_sum");
    let useful_next = push_temp_i32_local(&mut locals, "useful_next");
    let skip_next = push_temp_i32_local(&mut locals, "skip_next");
    let skip_copies = (0..6)
        .map(|index| push_temp_i32_local(&mut locals, &format!("skip_copy{index}")))
        .collect::<Vec<_>>();
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            assign_i32(i, 0),
            assign_i32(j, 0),
            assign_i32(n, 100),
            assign_i32(sum, 0),
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Goto(BasicBlockId::from_raw(2)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(loop_cmp),
            rvalue: binary_i32(MirBinaryOp::Lt, copy_local(j), copy_local(n)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(loop_cmp),
            false_target: BasicBlockId::from_raw(6),
            true_target: BasicBlockId::from_raw(3),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(tail_cmp),
            rvalue: binary_i32(MirBinaryOp::Lt, copy_local(i), copy_local(j)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(tail_cmp),
            false_target: BasicBlockId::from_raw(4),
            true_target: BasicBlockId::from_raw(5),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(useful_sum),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(sum), copy_local(j)),
            },
            Statement::Assign {
                place: Place::Local(sum),
                rvalue: Rvalue::Use(copy_local(useful_sum)),
            },
            Statement::Assign {
                place: Place::Local(useful_next),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(j), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(j),
                rvalue: Rvalue::Use(copy_local(useful_next)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(7)),
    });
    let mut skip_statements = vec![Statement::Assign {
        place: Place::Local(skip_next),
        rvalue: binary_i32(MirBinaryOp::Add, copy_local(j), const_i32(1)),
    }];
    let mut copied_next = skip_next;
    for skip_copy in skip_copies {
        skip_statements.push(Statement::Assign {
            place: Place::Local(skip_copy),
            rvalue: Rvalue::Use(copy_local(copied_next)),
        });
        copied_next = skip_copy;
    }
    skip_statements.push(Statement::Assign {
        place: Place::Local(j),
        rvalue: Rvalue::Use(copy_local(copied_next)),
    });
    blocks.push(BasicBlock {
        statements: skip_statements,
        terminator: Terminator::Goto(BasicBlockId::from_raw(7)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(if exit_reads_induction {
            copy_local(j)
        } else {
            copy_local(sum)
        })),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Goto(BasicBlockId::from_raw(2)),
    });

    program_with_main(locals, blocks)
}

fn program_with_symbol_table(
    symbols: SymbolTable,
    function_symbol: SymbolId,
    locals: Arena<LocalDecl>,
    blocks: Arena<BasicBlock>,
) -> MirProgram {
    MirProgram {
        symbols,
        globals: Vec::new(),
        functions: vec![MirFunction {
            symbol: function_symbol,
            sig: FunctionSig {
                ret: HirType::I32,
                params: Vec::new(),
            },
            locals,
            blocks,
            entry: BasicBlockId::from_raw(0),
        }],
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StreamingLoopGuard {
    HeaderTested,
    Rotated,
}

fn dynamic_streaming_store_program(
    trip_count: i32,
    pressure_local_count: usize,
    guard: StreamingLoopGuard,
    store_after_induction_update: bool,
) -> MirProgram {
    // This two-level loop isolates the crypto buffer-fill shape. Every
    // pressure local is consumed only after the outer loop, so it remains live
    // through the inner loop without adding operations to the measured body.
    let mut locals = Arena::new();
    let outer = push_i32_local(&mut locals, "outer");
    let inner = push_i32_local(&mut locals, "inner");
    let value = push_i32_local(&mut locals, "value");
    let outer_cmp = push_temp_i32_local(&mut locals, "outer_cmp");
    let inner_cmp = push_temp_i32_local(&mut locals, "inner_cmp");
    let next_inner = push_temp_i32_local(&mut locals, "next_inner");
    let next_outer = push_temp_i32_local(&mut locals, "next_outer");
    let pressure_locals = (0..pressure_local_count)
        .map(|index| push_temp_i32_local(&mut locals, &format!("pressure{index}")))
        .collect::<Vec<_>>();
    let mut blocks = Arena::new();

    let mut entry = vec![assign_i32(outer, 0), assign_i32(value, 1)];
    entry.extend(
        pressure_locals
            .iter()
            .copied()
            .enumerate()
            .map(|(value, local)| assign_i32(local, value as i32)),
    );
    blocks.push(BasicBlock {
        statements: entry,
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(outer_cmp),
            rvalue: binary_i32(MirBinaryOp::Lt, copy_local(outer), const_i32(4)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(outer_cmp),
            false_target: BasicBlockId::from_raw(6),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![assign_i32(inner, 0)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
    });

    let dynamic_store = Statement::Assign {
        place: Place::Index {
            base: Box::new(Place::Global(SymbolId::from_raw(1))),
            index: copy_local(inner),
            stride: 1,
            element: ScalarType::I32,
        },
        rvalue: Rvalue::Use(copy_local(value)),
    };
    let mut body = vec![Statement::Assign {
        place: Place::Local(value),
        rvalue: binary_i32(MirBinaryOp::Add, copy_local(value), copy_local(inner)),
    }];
    if !store_after_induction_update {
        body.push(dynamic_store.clone());
    }
    body.extend([
        Statement::Assign {
            place: Place::Local(next_inner),
            rvalue: binary_i32(MirBinaryOp::Add, copy_local(inner), const_i32(1)),
        },
        Statement::Assign {
            place: Place::Local(inner),
            rvalue: Rvalue::Use(copy_local(next_inner)),
        },
    ]);
    if store_after_induction_update {
        body.push(dynamic_store);
    }
    match guard {
        StreamingLoopGuard::HeaderTested => {
            blocks.push(BasicBlock {
                statements: vec![Statement::Assign {
                    place: Place::Local(inner_cmp),
                    rvalue: binary_i32(MirBinaryOp::Lt, copy_local(inner), const_i32(trip_count)),
                }],
                terminator: Terminator::SwitchBool {
                    discr: copy_local(inner_cmp),
                    false_target: BasicBlockId::from_raw(5),
                    true_target: BasicBlockId::from_raw(4),
                },
            });
            blocks.push(BasicBlock {
                statements: body,
                terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
            });
        }
        StreamingLoopGuard::Rotated => {
            // Match the post-cleanup crypto loop: the first body iteration is
            // unconditional and the latch compares the already computed i+1.
            body.push(Statement::Assign {
                place: Place::Local(inner_cmp),
                rvalue: binary_i32(
                    MirBinaryOp::Lt,
                    copy_local(next_inner),
                    const_i32(trip_count),
                ),
            });
            blocks.push(BasicBlock {
                statements: body,
                terminator: Terminator::SwitchBool {
                    discr: copy_local(inner_cmp),
                    false_target: BasicBlockId::from_raw(5),
                    true_target: BasicBlockId::from_raw(3),
                },
            });
            // Keep the common block numbering used by the header-tested
            // pressure fixtures; this unreachable slot is never a loop node.
            blocks.push(BasicBlock {
                statements: Vec::new(),
                terminator: Terminator::Unreachable,
            });
        }
    }
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(next_outer),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(outer), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(outer),
                rvalue: Rvalue::Use(copy_local(next_outer)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: pressure_locals
            .iter()
            .copied()
            .map(|pressure| Statement::Assign {
                place: Place::Local(value),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(value), copy_local(pressure)),
            })
            .collect(),
        terminator: Terminator::Return(Some(copy_local(value))),
    });

    let mut program = program_with_main(locals, blocks);
    // The post-update rejection fixture writes index 64 on its last trip; keep
    // that source program defined independently of whether the pass fires.
    program.globals = vec![i32_array_global(SymbolId::from_raw(1), 128)];
    program
}

fn pointer_nested_cowalk_program(stream_count: usize) -> MirProgram {
    pointer_nested_cowalk_program_with_pressure(stream_count, 0)
}

fn pointer_nested_address_result_cowalk_program() -> (MirProgram, LocalId) {
    let mut program = pointer_nested_cowalk_program(4);
    let function = &mut program.functions[0];
    let i = local_named(function, "i");
    let j = local_named(function, "j");
    let sum = local_named(function, "sum");
    let bases = (0..4)
        .map(|index| local_named(function, &format!("base{index}")))
        .collect::<Vec<_>>();
    let addresses = (0..4)
        .map(|index| push_temp_pointer_local(&mut function.locals, &format!("address{index}")))
        .collect::<Vec<_>>();
    let induction_updates = test_block(function, 4).statements[4..].to_vec();
    let mut body = Vec::with_capacity(10);
    for (base, address) in bases.into_iter().zip(addresses.iter().copied()) {
        body.push(Statement::Assign {
            place: Place::Local(address),
            rvalue: Rvalue::AddressOf(indexed_pointer_row_place(base, i, j)),
        });
        body.push(Statement::Assign {
            place: Place::Local(sum),
            rvalue: binary_i32(
                MirBinaryOp::Add,
                copy_local(sum),
                copy_place(Place::Deref(address)),
            ),
        });
    }
    body.extend(induction_updates);
    test_block_mut(function, 4).statements = body;
    test_block_mut(function, 6)
        .statements
        .push(Statement::Store {
            address: copy_local(addresses[0]),
            value: const_i32(0),
            ty: ScalarType::I32,
        });
    (program, addresses[0])
}

fn pointer_nested_interleaved_address_result_cowalk_program(
    pressure_local_count: usize,
) -> MirProgram {
    let mut program = pointer_nested_cowalk_program_with_pressure(4, pressure_local_count);
    let function = &mut program.functions[0];
    let i = local_named(function, "i");
    let j = local_named(function, "j");
    let sum = local_named(function, "sum");
    let bases = (0..4)
        .map(|index| local_named(function, &format!("base{index}")))
        .collect::<Vec<_>>();
    let addresses = (0..4)
        .map(|index| push_temp_pointer_local(&mut function.locals, &format!("address{index}")))
        .collect::<Vec<_>>();
    let induction_updates = test_block(function, 4).statements[4..].to_vec();
    let mut body = bases
        .into_iter()
        .zip(addresses.iter().copied())
        .map(|(base, address)| Statement::Assign {
            place: Place::Local(address),
            rvalue: Rvalue::AddressOf(indexed_pointer_row_place(base, i, j)),
        })
        .collect::<Vec<_>>();
    body.extend(addresses.into_iter().map(|address| Statement::Assign {
        place: Place::Local(sum),
        rvalue: binary_i32(
            MirBinaryOp::Add,
            copy_local(sum),
            copy_place(Place::Deref(address)),
        ),
    }));
    body.extend(induction_updates);
    test_block_mut(function, 4).statements = body;
    program
}

fn pointer_nested_cowalk_program_with_pressure(
    stream_count: usize,
    pressure_local_count: usize,
) -> MirProgram {
    // Build a re-entered inner loop where each pointer-backed matrix stream is
    // read exactly once per column. Varying only the stream count isolates the
    // paired-cursor profitability gate; optional exit-live locals exercise its
    // register-pressure boundary without changing the address shape.
    let mut locals = Arena::new();
    let i = push_i32_local(&mut locals, "i");
    let j = push_i32_local(&mut locals, "j");
    let sum = push_i32_local(&mut locals, "sum");
    let outer_cmp = push_temp_i32_local(&mut locals, "outer_cmp");
    let inner_cmp = push_temp_i32_local(&mut locals, "inner_cmp");
    let next_j = push_temp_i32_local(&mut locals, "next_j");
    let next_i = push_temp_i32_local(&mut locals, "next_i");
    let bases = (0..stream_count)
        .map(|index| push_temp_pointer_local(&mut locals, &format!("base{index}")))
        .collect::<Vec<_>>();
    let pressure_locals = (0..pressure_local_count)
        .map(|index| push_temp_i32_local(&mut locals, &format!("pressure{index}")))
        .collect::<Vec<_>>();
    let mut blocks = Arena::new();

    let mut entry = vec![assign_i32(i, 0), assign_i32(sum, 0)];
    for (index, base) in bases.iter().copied().enumerate() {
        entry.push(Statement::Assign {
            place: Place::Local(base),
            rvalue: Rvalue::AddressOf(Place::Global(SymbolId::from_raw((index + 1) as u32))),
        });
    }
    for (value, local) in pressure_locals.iter().copied().enumerate() {
        entry.push(assign_i32(local, value as i32));
    }
    blocks.push(BasicBlock {
        statements: entry,
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(outer_cmp),
            rvalue: binary_i32(MirBinaryOp::Lt, copy_local(i), const_i32(4)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(outer_cmp),
            false_target: BasicBlockId::from_raw(6),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![assign_i32(j, 0)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(inner_cmp),
            rvalue: binary_i32(MirBinaryOp::Lt, copy_local(j), const_i32(9)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(inner_cmp),
            false_target: BasicBlockId::from_raw(5),
            true_target: BasicBlockId::from_raw(4),
        },
    });
    let mut body = bases
        .iter()
        .copied()
        .map(|base| Statement::Assign {
            place: Place::Local(sum),
            rvalue: binary_i32(
                MirBinaryOp::Add,
                copy_local(sum),
                copy_place(indexed_pointer_row_place(base, i, j)),
            ),
        })
        .collect::<Vec<_>>();
    body.extend([
        Statement::Assign {
            place: Place::Local(next_j),
            rvalue: binary_i32(MirBinaryOp::Add, copy_local(j), const_i32(1)),
        },
        Statement::Assign {
            place: Place::Local(j),
            rvalue: Rvalue::Use(copy_local(next_j)),
        },
    ]);
    blocks.push(BasicBlock {
        statements: body,
        terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(next_i),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(i), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(i),
                rvalue: Rvalue::Use(copy_local(next_i)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    let pressure_uses = pressure_locals
        .iter()
        .copied()
        .map(|local| Statement::Assign {
            place: Place::Local(sum),
            rvalue: binary_i32(MirBinaryOp::Add, copy_local(sum), copy_local(local)),
        })
        .collect();
    blocks.push(BasicBlock {
        statements: pressure_uses,
        terminator: Terminator::Return(Some(copy_local(sum))),
    });

    let mut program = program_with_main(locals, blocks);
    program.globals = (0..stream_count)
        .map(|index| i32_array_global(SymbolId::from_raw((index + 1) as u32), 4096))
        .collect();
    program
}

fn add_repeated_nested_cowalk_anchor(program: &mut MirProgram) {
    let function = &mut program.functions[0];
    let i = local_named(function, "i");
    let j = local_named(function, "j");
    let sum = local_named(function, "sum");
    let base = local_named(function, "base0");
    test_block_mut(function, 4).statements.insert(
        1,
        Statement::Assign {
            place: Place::Local(sum),
            rvalue: binary_i32(
                MirBinaryOp::Add,
                copy_local(sum),
                copy_place(indexed_pointer_row_place(base, i, j)),
            ),
        },
    );
}

fn i32_global(symbol: SymbolId) -> MirGlobal {
    MirGlobal {
        symbol,
        ty: MirType::I32,
        object: None,
        layout: None,
        init: GlobalInit::Zero,
        compiler_internal: false,
    }
}

fn i32_array_global(symbol: SymbolId, elements: usize) -> MirGlobal {
    MirGlobal {
        symbol,
        ty: MirType::I32,
        object: Some(MirObjectType {
            element: ScalarType::I32,
            dims: vec![elements],
            layout: None,
        }),
        layout: None,
        init: GlobalInit::Zero,
        compiler_internal: false,
    }
}

fn push_i32_local(locals: &mut Arena<LocalDecl>, name: &str) -> LocalId {
    locals.push(LocalDecl {
        name: Some(name.to_string()),
        ty: MirType::I32,
        object: None,
        kind: LocalKind::Source,
    })
}

fn push_i32_array_local(locals: &mut Arena<LocalDecl>, name: &str, elements: usize) -> LocalId {
    locals.push(LocalDecl {
        name: Some(name.to_string()),
        ty: MirType::I32,
        object: Some(MirObjectType {
            element: ScalarType::I32,
            dims: vec![elements],
            layout: None,
        }),
        kind: LocalKind::Source,
    })
}

fn push_param_i32_local(locals: &mut Arena<LocalDecl>, name: &str) -> LocalId {
    locals.push(LocalDecl {
        name: Some(name.to_string()),
        ty: MirType::I32,
        object: None,
        kind: LocalKind::Param,
    })
}

fn push_temp_i32_local(locals: &mut Arena<LocalDecl>, name: &str) -> LocalId {
    locals.push(LocalDecl {
        name: Some(name.to_string()),
        ty: MirType::I32,
        object: None,
        kind: LocalKind::Temp,
    })
}

fn push_temp_pointer_local(locals: &mut Arena<LocalDecl>, name: &str) -> LocalId {
    locals.push(LocalDecl {
        name: Some(name.to_string()),
        ty: MirType::Pointer {
            pointee: ScalarType::I32,
        },
        object: None,
        kind: LocalKind::Temp,
    })
}

#[derive(Debug, Clone, Copy)]
enum TailDestinationCase {
    Global,
    Index,
    Deref,
    AddressTakenLocal,
}

fn tail_recursion_destination_program(case: TailDestinationCase) -> MirProgram {
    let mut symbols = SymbolTable::new();
    let fun = symbols.alloc(function_symbol(
        "fun",
        FunctionSig {
            ret: HirType::I32,
            params: vec![ParamSig::scalar(HirType::I32)],
        },
    ));
    let global = symbols.alloc(Symbol {
        id: SymbolId::from_raw(0),
        name: "g".to_string(),
        kind: SymbolKind::GlobalObject,
        ty: HirType::I32,
        array: None,
        is_const: false,
        const_value: None,
        signature: None,
        common_c_signature: None,
    });

    let mut locals = Arena::new();
    let n = push_param_i32_local(&mut locals, "n");
    let result = push_temp_i32_local(&mut locals, "result");
    let array = push_i32_array_local(&mut locals, "array", 4);
    let pointer = push_temp_pointer_local(&mut locals, "pointer");
    let escaped = push_temp_pointer_local(&mut locals, "escaped");

    let destination = match case {
        TailDestinationCase::Global => Place::Global(global),
        TailDestinationCase::Index => Place::Index {
            base: Box::new(Place::Local(array)),
            index: const_i32(0),
            stride: 1,
            element: ScalarType::I32,
        },
        TailDestinationCase::Deref => Place::Deref(pointer),
        TailDestinationCase::AddressTakenLocal => Place::Local(result),
    };

    let mut prefix = Vec::new();
    if matches!(case, TailDestinationCase::AddressTakenLocal) {
        prefix.push(Statement::Assign {
            place: Place::Local(escaped),
            rvalue: Rvalue::AddressOf(Place::Local(result)),
        });
    }

    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements: prefix,
        terminator: Terminator::Call {
            callee: fun,
            args: vec![copy_local(n)],
            destination: Some(destination.clone()),
            target: BasicBlockId::from_raw(1),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_place(destination))),
    });

    MirProgram {
        symbols,
        globals: vec![i32_global(global)],
        functions: vec![MirFunction {
            symbol: fun,
            sig: FunctionSig {
                ret: HirType::I32,
                params: vec![ParamSig::scalar(HirType::I32)],
            },
            locals,
            blocks,
            entry: BasicBlockId::from_raw(0),
        }],
    }
}

fn assign_i32(local: LocalId, value: i32) -> Statement {
    Statement::Assign {
        place: Place::Local(local),
        rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(value))),
    }
}

fn zero_init_i32(local: LocalId, elements: usize) -> Statement {
    Statement::ZeroInit {
        place: Place::Local(local),
        elements,
        element: ScalarType::I32,
    }
}

fn binary_i32(op: MirBinaryOp, lhs: Operand, rhs: Operand) -> Rvalue {
    Rvalue::Binary {
        op,
        lhs,
        rhs,
        ty: ScalarType::I32,
    }
}

fn const_i32(value: i32) -> Operand {
    Operand::Const(ConstValue::I32(value))
}

fn copy_local(local: LocalId) -> Operand {
    Operand::Copy(Box::new(Place::Local(local)))
}

fn operand_is_local(operand: &Operand, local: LocalId) -> bool {
    matches!(operand, Operand::Copy(place) if place.as_ref() == &Place::Local(local))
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

fn copy_place(place: Place) -> Operand {
    Operand::Copy(Box::new(place))
}

fn operand_is_index_from_deref(operand: &Operand, local: LocalId, offset: i32) -> bool {
    operand_is_index_from_deref_with_stride(operand, local, offset, 1)
}

fn operand_is_index_from_deref_with_stride(
    operand: &Operand,
    local: LocalId,
    offset: i32,
    expected_stride: usize,
) -> bool {
    matches!(
        operand,
        Operand::Copy(place) | Operand::Move(place)
            if matches!(
                place.as_ref(),
                Place::Index {
                    base,
                    index: Operand::Const(ConstValue::I32(actual)),
                    stride,
                    ..
                } if base.as_ref() == &Place::Deref(local)
                    && *actual == offset
                    && *stride == expected_stride
            )
    )
}

fn operand_is_deref(operand: &Operand, local: LocalId) -> bool {
    matches!(
        operand,
        Operand::Copy(place) | Operand::Move(place) if place.as_ref() == &Place::Deref(local)
    )
}

fn statement_multiplies_direct_deref(statement: &Statement, local: LocalId) -> bool {
    matches!(
        statement,
        Statement::Assign {
            rvalue: Rvalue::Binary {
                op: MirBinaryOp::Mul,
                lhs,
                rhs,
                ..
            },
            ..
        } if operand_is_deref(lhs, local) || operand_is_deref(rhs, local)
    )
}

fn statement_advances_cursor_by_stride(
    statement: &Statement,
    local: LocalId,
    expected_stride: usize,
) -> bool {
    matches!(
        statement,
        Statement::Assign {
            place: Place::Local(dst),
            rvalue: Rvalue::AddressOf(Place::Index {
                base,
                index: Operand::Const(ConstValue::I32(step)),
                stride,
                ..
            }),
        } if *dst == local
            && base.as_ref() == &Place::Deref(local)
            && *step == 1
            && *stride == expected_stride
    )
}

fn statement_uses_deref(statement: &Statement, local: LocalId) -> bool {
    match statement {
        Statement::Assign { place, rvalue } => {
            place_uses_deref(place, local) || rvalue_uses_deref(rvalue, local)
        }
        Statement::Store { address, value, .. } => {
            operand_uses_deref(address, local) || operand_uses_deref(value, local)
        }
        Statement::StorePointer { place, value, .. } => {
            place_uses_deref(place, local) || operand_uses_deref(value, local)
        }
        Statement::ZeroInit { place, .. } => place_uses_deref(place, local),
    }
}

fn statement_uses_exact_deref_offset(statement: &Statement, pointer: LocalId, offset: i32) -> bool {
    match statement {
        Statement::Assign { rvalue, .. } => match rvalue {
            Rvalue::Use(operand)
            | Rvalue::Unary { arg: operand, .. }
            | Rvalue::Cast { arg: operand, .. } => {
                operand_is_index_from_deref(operand, pointer, offset)
            }
            Rvalue::Binary { lhs, rhs, .. } => {
                operand_is_index_from_deref(lhs, pointer, offset)
                    || operand_is_index_from_deref(rhs, pointer, offset)
            }
            Rvalue::Load(place) | Rvalue::LoadPointer { place, .. } => {
                operand_is_index_from_deref(&copy_place(place.clone()), pointer, offset)
            }
            Rvalue::AddressOf(_) => false,
        },
        Statement::Store { address, value, .. } => {
            operand_is_index_from_deref(address, pointer, offset)
                || operand_is_index_from_deref(value, pointer, offset)
        }
        Statement::StorePointer { place, value, .. } => {
            operand_is_index_from_deref(&copy_place(place.clone()), pointer, offset)
                || operand_is_index_from_deref(value, pointer, offset)
        }
        Statement::ZeroInit { .. } => false,
    }
}

fn rvalue_uses_deref(rvalue: &Rvalue, local: LocalId) -> bool {
    match rvalue {
        Rvalue::Use(operand) => operand_uses_deref(operand, local),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => operand_uses_deref(arg, local),
        Rvalue::Binary { lhs, rhs, .. } => {
            operand_uses_deref(lhs, local) || operand_uses_deref(rhs, local)
        }
        Rvalue::AddressOf(place) | Rvalue::Load(place) | Rvalue::LoadPointer { place, .. } => {
            place_uses_deref(place, local)
        }
    }
}

fn operand_uses_deref(operand: &Operand, local: LocalId) -> bool {
    match operand {
        Operand::Copy(place) | Operand::Move(place) => place_uses_deref(place, local),
        Operand::Const(_) => false,
    }
}

fn place_uses_deref(place: &Place, local: LocalId) -> bool {
    match place {
        Place::Deref(actual) => *actual == local,
        Place::Index { base, index, .. } | Place::PointerIndex { base, index, .. } => {
            place_uses_deref(base, local) || operand_uses_deref(index, local)
        }
        Place::Local(_) | Place::Global(_) => false,
    }
}

fn copy_global(symbol: SymbolId) -> Operand {
    Operand::Copy(Box::new(Place::Global(symbol)))
}

fn direct_global_write_count(program: &MirProgram, symbol: SymbolId) -> usize {
    program
        .functions
        .iter()
        .flat_map(|function| function.blocks.iter().map(|(_, block)| block))
        .flat_map(|block| &block.statements)
        .filter(|statement| match statement {
            Statement::Assign { place, .. }
            | Statement::StorePointer { place, .. }
            | Statement::ZeroInit { place, .. } => place_is_rooted_at_global(place, symbol),
            Statement::Store { .. } => false,
        })
        .count()
}

fn place_is_rooted_at_global(place: &Place, symbol: SymbolId) -> bool {
    match place {
        Place::Global(current) => *current == symbol,
        Place::Index { base, .. } | Place::PointerIndex { base, .. } => {
            place_is_rooted_at_global(base, symbol)
        }
        Place::Local(_) | Place::Deref(_) => false,
    }
}

fn indexed_global_place(index: LocalId) -> Place {
    indexed_global_stride_place(index, 1)
}

fn indexed_global_stride_place(index: LocalId, stride: usize) -> Place {
    Place::Index {
        base: Box::new(Place::Global(SymbolId::from_raw(1))),
        index: copy_local(index),
        stride,
        element: ScalarType::I32,
    }
}

fn indexed_global_row_place(symbol: SymbolId, row: LocalId, col: LocalId) -> Place {
    indexed_global_row_stride_place(symbol, row, col, 16)
}

// Inlined array parameters lower through an invariant pointer dereference,
// unlike direct global arrays. Keep this helper separate so loop-reduction
// tests can cover the exact MIR shape produced by matrix helper inlining.
fn indexed_pointer_row_place(base: LocalId, row: LocalId, col: LocalId) -> Place {
    Place::Index {
        base: Box::new(Place::Index {
            base: Box::new(Place::Deref(base)),
            index: copy_local(row),
            stride: 16,
            element: ScalarType::I32,
        }),
        index: copy_local(col),
        stride: 1,
        element: ScalarType::I32,
    }
}

fn indexed_global_row_stride_place(
    symbol: SymbolId,
    row: LocalId,
    col: LocalId,
    row_stride: usize,
) -> Place {
    Place::Index {
        base: Box::new(Place::Index {
            base: Box::new(Place::Global(symbol)),
            index: copy_local(row),
            stride: row_stride,
            element: ScalarType::I32,
        }),
        index: copy_local(col),
        stride: 1,
        element: ScalarType::I32,
    }
}

fn const_index_local_place(base: LocalId, index: i32) -> Place {
    Place::Index {
        base: Box::new(Place::Local(base)),
        index: const_i32(index),
        stride: 1,
        element: ScalarType::I32,
    }
}

fn test_block(function: &MirFunction, raw: u32) -> &BasicBlock {
    let block_id = BasicBlockId::from_raw(raw);
    let Some(block) = function.blocks.get(block_id) else {
        panic!("missing test block bb{raw}");
    };
    block
}

fn test_block_mut(function: &mut MirFunction, raw: u32) -> &mut BasicBlock {
    let block_id = BasicBlockId::from_raw(raw);
    let Some(block) = function.blocks.get_mut(block_id) else {
        panic!("missing test block bb{raw}");
    };
    block
}

fn pure_call_loop_program() -> MirProgram {
    match build_mir(
        r#"
        int guard[1];

        int helper(int x) {
            return x * x + 1;
        }

        int main() {
            int n = getint();
            int i = 0;
            int acc = 0;
            while (i < n) {
                acc = acc + helper(n);
                i = i + 1;
            }
            return acc;
        }
        "#,
    ) {
        Ok(program) => program,
        Err(err) => panic!("{err}"),
    }
}

fn helper_call_site(function: &MirFunction, helper: SymbolId) -> (BasicBlockId, BasicBlockId) {
    function
        .blocks
        .iter()
        .find_map(|(block_id, block)| match block.terminator {
            Terminator::Call { callee, target, .. } if callee == helper => Some((block_id, target)),
            _ => None,
        })
        .unwrap_or_else(|| panic!("missing helper call"))
}

fn block_is_in_natural_loop(function: &MirFunction, block: BasicBlockId) -> bool {
    let cfg = Cfg::new(function);
    let doms = DominatorTree::new(function, &cfg);
    LoopInfo::new(function, &cfg, &doms)
        .loops
        .iter()
        .any(|natural_loop| natural_loop.blocks.contains(&block))
}

fn symbol_named(program: &MirProgram, name: &str) -> SymbolId {
    program
        .symbols
        .iter()
        .find_map(|(symbol_id, symbol)| (symbol.name == name).then_some(symbol_id))
        .unwrap_or_else(|| panic!("missing symbol {name}"))
}

fn function_named<'a>(program: &'a MirProgram, name: &str) -> &'a MirFunction {
    let symbol = symbol_named(program, name);
    program
        .functions
        .iter()
        .find(|function| function.symbol == symbol)
        .unwrap_or_else(|| panic!("missing function {name}"))
}

fn call_count(program: &MirProgram, function: &str, callee: &str) -> usize {
    let callee = symbol_named(program, callee);
    function_named(program, function)
        .blocks
        .iter()
        .filter(|(_, block)| {
            matches!(block.terminator, Terminator::Call { callee: actual, .. } if actual == callee)
        })
        .count()
}

fn local_named(function: &MirFunction, name: &str) -> LocalId {
    for (local, decl) in function.locals.iter() {
        if decl.name.as_deref() == Some(name) {
            return local;
        }
    }
    panic!("missing local {name}");
}

fn self_call_count(function: &MirFunction, symbol: SymbolId) -> usize {
    function
        .blocks
        .iter()
        .filter(|(_, block)| {
            matches!(
                block.terminator,
                Terminator::Call { callee, .. } if callee == symbol
            )
        })
        .count()
}

fn symbol_table_with_main() -> (SymbolTable, SymbolId) {
    let mut symbols = SymbolTable::new();
    let function_symbol = symbols.alloc(function_symbol(
        "main",
        FunctionSig {
            ret: HirType::I32,
            params: Vec::new(),
        },
    ));
    (symbols, function_symbol)
}

fn function_symbol(name: &str, signature: FunctionSig) -> Symbol {
    Symbol {
        id: SymbolId::from_raw(0),
        name: name.to_string(),
        kind: SymbolKind::Function,
        ty: signature.ret,
        array: None,
        is_const: false,
        const_value: None,
        signature: Some(signature),
        common_c_signature: None,
    }
}

fn runtime_function_symbol(name: &str, signature: FunctionSig) -> Symbol {
    Symbol {
        id: SymbolId::from_raw(0),
        name: name.to_string(),
        kind: SymbolKind::RuntimeFunction,
        ty: signature.ret,
        array: None,
        is_const: false,
        const_value: None,
        signature: Some(signature),
        common_c_signature: None,
    }
}

fn function_returning_const(symbol: SymbolId, value: i32) -> MirFunction {
    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(const_i32(value))),
    });
    MirFunction {
        symbol,
        sig: FunctionSig {
            ret: HirType::I32,
            params: Vec::new(),
        },
        locals: Arena::new(),
        blocks,
        entry: BasicBlockId::from_raw(0),
    }
}
