#![allow(clippy::expect_used, clippy::unwrap_used)]

use starlight_compiler::build_mir;
use starlight_compiler::collection::Arena;
use starlight_compiler::hir::{
    ConstValue, FunctionSig, HirType, ParamSig, ScalarType, Symbol, SymbolId, SymbolKind,
    SymbolTable,
};
use starlight_compiler::mir::passes::bit_pack::BitPackSimplify;
use starlight_compiler::mir::passes::bool_branch::BoolBranchSimplify;
use starlight_compiler::mir::passes::bool_canonical::BoolCfgCanonicalize;
use starlight_compiler::mir::passes::cfg::SimplifyCfg;
use starlight_compiler::mir::passes::const_fold::ConstFold;
use starlight_compiler::mir::passes::copy_prop::CopyProp;
use starlight_compiler::mir::passes::cse_local::CseLocal;
use starlight_compiler::mir::passes::dead_store::DeadStoreElim;
use starlight_compiler::mir::passes::dead_temp::DeadTempElim;
use starlight_compiler::mir::passes::defer_zero_init::DeferZeroInit;
use starlight_compiler::mir::passes::digit_extract::DigitExtract;
use starlight_compiler::mir::passes::function_dce::FunctionDce;
use starlight_compiler::mir::passes::inline_small::InlineSmall;
use starlight_compiler::mir::passes::inst_simplify::InstSimplify;
use starlight_compiler::mir::passes::licm::LicmLite;
use starlight_compiler::mir::passes::load_materialize::MaterializeRepeatedLoads;
use starlight_compiler::mir::passes::load_store::LoadStoreForward;
use starlight_compiler::mir::passes::loop_address::LoopAddressStrengthReduce;
use starlight_compiler::mir::passes::loop_unroll::LoopUnroll;
use starlight_compiler::mir::passes::reduction_expand::ReductionExpand;
use starlight_compiler::mir::passes::rem_abs::AbsRem2ToBitAnd;
use starlight_compiler::mir::passes::rem_eq_zero_to_bitand::RemEqZeroToBitAnd;
use starlight_compiler::mir::passes::sccp_lite::SccpLite;
use starlight_compiler::mir::passes::tail_recursion::TailRecursionElim;
use starlight_compiler::mir::passes::update_store::ReuseUpdateStoreAddress;
use starlight_compiler::mir::passes::zero_init_loop::LargeZeroInitLoop;
use starlight_compiler::mir::{
    BasicBlock, BasicBlockId, LocalDecl, LocalId, LocalKind, MirBinaryOp, MirFunction,
    MirObjectType, MirPass, MirProgram, MirType, Operand, Place, Rvalue, Statement, Terminator,
    run_o1_passes,
};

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

    let mut pass = LoopAddressStrengthReduce;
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

    let mut pass = LoopAddressStrengthReduce;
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

    let mut pass = LoopAddressStrengthReduce;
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

    let mut pass = LoopAddressStrengthReduce;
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

    let mut pass = LoopAddressStrengthReduce;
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

    let mut pass = LoopAddressStrengthReduce;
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

    let mut pass = LoopAddressStrengthReduce;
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
fn reduction_expand_splits_i32_accumulator_after_unroll() {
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

    let mut pass = ReductionExpand;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    let split_acc = function
        .locals
        .iter()
        .find_map(|(id, local)| (local.name.as_deref() == Some("sum.red")).then_some(id))
        .expect("missing split accumulator");
    let merge = function
        .blocks
        .iter()
        .find_map(|(_, block)| {
            block.statements.iter().find(|statement| {
                matches!(
                    statement,
                    Statement::Assign {
                        place: Place::Local(dst),
                        rvalue: Rvalue::Binary {
                            op: MirBinaryOp::Add,
                            lhs,
                            rhs,
                            ty: ScalarType::I32,
                        },
                    } if *dst == sum
                        && operand_is_local(lhs, sum)
                        && operand_is_local(rhs, split_acc)
                )
            })
        })
        .expect("missing reduction merge");
    assert_eq!(
        merge,
        &Statement::Assign {
            place: Place::Local(sum),
            rvalue: binary_i32(MirBinaryOp::Add, copy_local(sum), copy_local(split_acc)),
        }
    );
}

#[test]
fn loop_unroll_accepts_header_tested_while_loop() {
    let mut locals = Arena::new();
    let i = push_i32_local(&mut locals, "i");
    let cmp = push_temp_i32_local(&mut locals, "cmp");
    let doubled = push_temp_i32_local(&mut locals, "doubled");
    let next = push_temp_i32_local(&mut locals, "next");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![assign_i32(i, 0)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(cmp),
            rvalue: binary_i32(MirBinaryOp::Lt, copy_local(i), const_i32(8)),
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
                place: Place::Local(doubled),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(i), copy_local(i)),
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

    let mut pass = LoopUnroll;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    assert_eq!(
        test_block(function, 1).terminator,
        Terminator::SwitchBool {
            discr: copy_local(LocalId::from_raw(7)),
            false_target: BasicBlockId::from_raw(5),
            true_target: BasicBlockId::from_raw(2),
        }
    );
    assert_binary_assign(
        &test_block(function, 1).statements[0],
        LocalId::from_raw(4),
        MirBinaryOp::Lt,
        copy_local(i),
        const_i32(8),
    );
    assert_binary_assign(
        &test_block(function, 1).statements[1],
        LocalId::from_raw(5),
        MirBinaryOp::Add,
        copy_local(i),
        const_i32(1),
    );
    assert_binary_assign(
        &test_block(function, 1).statements[2],
        LocalId::from_raw(6),
        MirBinaryOp::Lt,
        copy_local(LocalId::from_raw(5)),
        const_i32(8),
    );
    assert_binary_assign(
        &test_block(function, 1).statements[3],
        LocalId::from_raw(7),
        MirBinaryOp::BitAnd,
        copy_local(LocalId::from_raw(4)),
        copy_local(LocalId::from_raw(6)),
    );
    assert_eq!(
        test_block(function, 2).terminator,
        Terminator::Goto(BasicBlockId::from_raw(4))
    );
    assert_eq!(
        test_block(function, 4).terminator,
        Terminator::Goto(BasicBlockId::from_raw(1))
    );
    assert!(matches!(
        test_block(function, 5).terminator,
        Terminator::SwitchBool {
            false_target,
            true_target,
            ..
        } if false_target == BasicBlockId::from_raw(3)
            && true_target == BasicBlockId::from_raw(6)
    ));
    assert_eq!(
        test_block(function, 6).terminator,
        Terminator::Goto(BasicBlockId::from_raw(3))
    );
    assert_eq!(function.locals.len(), 9);
}

#[test]
fn reduction_expand_rejects_f32_accumulator() {
    let mut locals = Arena::new();
    let i = push_i32_local(&mut locals, "i");
    let sum = push_f32_local(&mut locals, "sum");
    let cmp = push_temp_i32_local(&mut locals, "cmp");
    let value = push_temp_f32_local(&mut locals, "value");
    let next = push_temp_i32_local(&mut locals, "next");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            assign_i32(i, 0),
            Statement::Assign {
                place: Place::Local(sum),
                rvalue: Rvalue::Use(Operand::Const(ConstValue::F32(0))),
            },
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
            Statement::Assign {
                place: Place::Local(value),
                rvalue: Rvalue::Binary {
                    op: MirBinaryOp::Add,
                    lhs: copy_local(sum),
                    rhs: Operand::Const(ConstValue::F32(0x3f800000)),
                    ty: ScalarType::F32,
                },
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
        terminator: Terminator::Return(Some(copy_local(i))),
    });
    let mut program = program_with_main(locals, blocks);

    let mut pass = ReductionExpand;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    assert!(
        !function
            .locals
            .iter()
            .any(|(_, local)| local.name.as_deref() == Some("sum.red"))
    );
}

#[test]
fn reduction_expand_rejects_accumulator_used_in_header_condition() {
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
            rvalue: binary_i32(MirBinaryOp::Lt, copy_local(sum), const_i32(16)),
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

    let mut pass = ReductionExpand;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    assert!(
        !function
            .locals
            .iter()
            .any(|(_, local)| local.name.as_deref() == Some("sum.red"))
    );
}

#[test]
fn reduction_expand_rejects_extra_accumulator_assignment() {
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
            assign_i32(sum, 1),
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

    let mut pass = ReductionExpand;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    assert!(
        !function
            .locals
            .iter()
            .any(|(_, local)| local.name.as_deref() == Some("sum.red"))
    );
}

#[test]
fn reduction_expand_rejects_header_condition_using_loop_state() {
    let mut locals = Arena::new();
    let i = push_i32_local(&mut locals, "i");
    let sum = push_i32_local(&mut locals, "sum");
    let limit = push_i32_local(&mut locals, "limit");
    let cmp = push_temp_i32_local(&mut locals, "cmp");
    let value = push_temp_i32_local(&mut locals, "value");
    let next = push_temp_i32_local(&mut locals, "next");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![assign_i32(i, 0), assign_i32(sum, 0), assign_i32(limit, 16)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(cmp),
            rvalue: binary_i32(MirBinaryOp::Lt, copy_local(i), copy_local(limit)),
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
                place: Place::Local(limit),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(limit), const_i32(1)),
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

    let mut pass = ReductionExpand;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    assert!(
        !function
            .locals
            .iter()
            .any(|(_, local)| local.name.as_deref() == Some("sum.red"))
    );
}

#[test]
fn reduction_expand_keeps_non_accumulator_temps_uncloned() {
    let mut locals = Arena::new();
    let i = push_i32_local(&mut locals, "i");
    let sum = push_i32_local(&mut locals, "sum");
    let ptr = push_temp_pointer_local(&mut locals, "ptr");
    let cmp = push_temp_i32_local(&mut locals, "cmp");
    let value = push_temp_i32_local(&mut locals, "value");
    let next = push_temp_i32_local(&mut locals, "next");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            assign_i32(i, 0),
            assign_i32(sum, 0),
            Statement::Assign {
                place: Place::Local(ptr),
                rvalue: Rvalue::AddressOf(indexed_global_place(i)),
            },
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
            Statement::Assign {
                place: Place::Local(value),
                rvalue: binary_i32(
                    MirBinaryOp::Add,
                    copy_local(sum),
                    copy_place(Place::Deref(ptr)),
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

    let mut pass = ReductionExpand;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    assert!(
        function
            .locals
            .iter()
            .any(|(_, local)| local.name.as_deref() == Some("sum.red"))
    );
    assert!(
        !function
            .locals
            .iter()
            .any(|(_, local)| local.name.as_deref() == Some("ptr.red"))
    );
}

#[test]
fn inst_simplify_rewrites_basic_i32_identities() {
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
    let mut pass = InstSimplify;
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
fn inst_simplify_rewrites_i32_mul_by_power_of_two_to_shift() {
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
    let mut pass = InstSimplify;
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
fn inst_simplify_rewrites_logical_and_or_constant_gates() {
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
    let mut pass = InstSimplify;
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
fn inst_simplify_removes_redundant_bool_ne_zero() {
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
    let mut pass = InstSimplify;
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
fn digit_extract_rewrites_get_num_pos_call() {
    let mut symbols = SymbolTable::new();
    let get_num_pos = symbols.alloc(function_symbol(
        "getNumPos",
        FunctionSig {
            ret: HirType::I32,
            params: vec![
                ParamSig::scalar(HirType::I32),
                ParamSig::scalar(HirType::I32),
            ],
        },
    ));
    let main = symbols.alloc(function_symbol(
        "main",
        FunctionSig {
            ret: HirType::I32,
            params: Vec::new(),
        },
    ));

    let mut main_locals = Arena::new();
    let num = push_i32_local(&mut main_locals, "num");
    let pos = push_i32_local(&mut main_locals, "pos");
    let digit = push_temp_i32_local(&mut main_locals, "digit");
    let mut main_blocks = Arena::new();
    main_blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Call {
            callee: get_num_pos,
            args: vec![copy_local(num), copy_local(pos)],
            destination: Some(Place::Local(digit)),
            target: BasicBlockId::from_raw(1),
        },
    });
    main_blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(digit))),
    });

    let mut callee_locals = Arena::new();
    let callee_num = push_param_i32_local(&mut callee_locals, "num");
    let div = push_temp_i32_local(&mut callee_locals, "div");
    let rem = push_temp_i32_local(&mut callee_locals, "rem");
    let mut callee_blocks = Arena::new();
    callee_blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(div),
                rvalue: binary_i32(MirBinaryOp::Div, copy_local(callee_num), const_i32(16)),
            },
            Statement::Assign {
                place: Place::Local(rem),
                rvalue: binary_i32(MirBinaryOp::Rem, copy_local(div), const_i32(16)),
            },
        ],
        terminator: Terminator::Return(Some(copy_local(rem))),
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
                symbol: get_num_pos,
                sig: FunctionSig {
                    ret: HirType::I32,
                    params: vec![
                        ParamSig::scalar(HirType::I32),
                        ParamSig::scalar(HirType::I32),
                    ],
                },
                locals: callee_locals,
                blocks: callee_blocks,
                entry: BasicBlockId::from_raw(0),
            },
        ],
    };

    let mut pass = DigitExtract;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let block = test_block(&program.functions[0], 0);
    assert!(matches!(block.terminator, Terminator::SwitchBool { .. }));
    let statements = program.functions[0]
        .blocks
        .iter()
        .flat_map(|(_, block)| block.statements.iter())
        .collect::<Vec<_>>();
    assert!(statements.iter().any(|statement| {
        matches!(
            statement,
            Statement::Assign {
                rvalue: Rvalue::Binary {
                    op: MirBinaryOp::BitAnd,
                    ..
                },
                ..
            }
        )
    }));
    assert!(statements.iter().any(|statement| {
        matches!(
            statement,
            Statement::Assign {
                rvalue: Rvalue::Binary {
                    op: MirBinaryOp::Shl | MirBinaryOp::Shr,
                    ..
                },
                ..
            }
        )
    }));
    assert!(
        program.functions[0]
            .blocks
            .iter()
            .all(|(_, block)| !matches!(block.terminator, Terminator::Call { .. }))
    );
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
    let next_n = push_temp_i32_local(&mut locals, "next_n");
    let next_acc = push_temp_i32_local(&mut locals, "next_acc");
    let call_result = push_temp_i32_local(&mut locals, "call_result");
    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Call {
            callee: fun,
            args: vec![copy_local(next_n), copy_local(next_acc)],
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
    assert_eq!(
        block.terminator,
        Terminator::Goto(BasicBlockId::from_raw(0))
    );
    assert!(block.statements.iter().any(|statement| matches!(
        statement,
        Statement::Assign {
            rvalue: Rvalue::Use(value),
            ..
        } if operand_local(value) == Some(next_n)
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
fn o1_inlines_h103_loop_after_tail_recursion_elim() {
    let source = match std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("Test_Cases/RISCV-1/h-1-03.sy"),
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
fn tail_recursion_elim_turns_h901_second_recursive_call_into_loop() {
    let source = match std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("Test_Cases/RISCV-1/h-9-01.sy"),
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

    let fib = program
        .symbols
        .iter()
        .find_map(|(symbol_id, symbol)| (symbol.name == "fib").then_some(symbol_id))
        .expect("missing fib symbol");
    let function = program
        .functions
        .iter()
        .find(|function| function.symbol == fib)
        .expect("missing fib function");
    let self_calls = function
        .blocks
        .iter()
        .filter(|(_, block)| {
            matches!(block.terminator, Terminator::Call { callee, .. } if callee == fib)
        })
        .count();
    assert_eq!(self_calls, 1);
    assert!(function.locals.iter().any(|(_, local)| {
        local.name.as_deref() == Some(".tail.acc") && local.ty == MirType::I32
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
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let remaining = program
        .functions
        .iter()
        .map(|function| function.symbol)
        .collect::<Vec<_>>();
    assert_eq!(remaining, vec![main, used]);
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
fn dead_store_elim_removes_overwritten_scalar_and_const_index_writes() {
    let mut locals = Arena::new();
    let x = push_i32_local(&mut locals, "x");
    let arr = locals.push(LocalDecl {
        name: Some("arr".to_string()),
        ty: MirType::I32,
        object: Some(starlight_compiler::mir::MirObjectType {
            element: ScalarType::I32,
            dims: vec![2],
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
fn bool_branch_simplify_rewrites_one_zero_join_to_value() {
    let mut locals = Arena::new();
    let flag = push_i32_local(&mut locals, "flag");
    let out = push_i32_local(&mut locals, "out");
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
        statements: vec![assign_i32(out, 0)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
    });
    blocks.push(BasicBlock {
        statements: vec![assign_i32(out, 1)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(out))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = BoolBranchSimplify;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let block = test_block(&program.functions[0], 0);
    assert_eq!(block.statements.len(), 1);
    assert!(matches!(
        block.statements[0],
        Statement::Assign {
            place: Place::Local(local),
            rvalue: Rvalue::Binary {
                op: MirBinaryOp::Ne,
                ..
            },
        } if local == out
    ));
    assert_eq!(
        block.terminator,
        Terminator::Goto(BasicBlockId::from_raw(3))
    );
}

#[test]
fn bool_branch_output_is_simplified_after_o1() {
    let mut locals = Arena::new();
    let flag = push_i32_local(&mut locals, "flag");
    let cond = push_temp_i32_local(&mut locals, "cond");
    let out = push_temp_i32_local(&mut locals, "out");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(cond),
            rvalue: binary_i32(MirBinaryOp::Ne, copy_local(flag), const_i32(0)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(cond),
            false_target: BasicBlockId::from_raw(1),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![assign_i32(out, 0)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
    });
    blocks.push(BasicBlock {
        statements: vec![assign_i32(out, 1)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(out))),
    });

    let mut program = program_with_main(locals, blocks);
    if let Err(err) = run_o1_passes(&mut program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    assert_eq!(function.blocks.len(), 1);
    assert_eq!(test_block(function, 0).statements.len(), 1);
    assert_eq!(
        test_block(function, 0).terminator,
        Terminator::Return(Some(copy_local(cond)))
    );
}

#[test]
fn bool_cfg_canonicalize_rewrites_or_value_cfg_to_bitor() {
    let mut locals = Arena::new();
    let lhs = push_i32_local(&mut locals, "lhs");
    let rhs = push_i32_local(&mut locals, "rhs");
    let out = push_temp_i32_local(&mut locals, "out");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::SwitchBool {
            discr: copy_local(lhs),
            false_target: BasicBlockId::from_raw(4),
            true_target: BasicBlockId::from_raw(1),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![assign_i32(out, 1)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
    });
    blocks.push(BasicBlock {
        statements: vec![assign_i32(out, 0)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(out))),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::SwitchBool {
            discr: copy_local(rhs),
            false_target: BasicBlockId::from_raw(2),
            true_target: BasicBlockId::from_raw(1),
        },
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = BoolCfgCanonicalize;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let block = test_block(&program.functions[0], 0);
    assert_eq!(
        block.terminator,
        Terminator::Goto(BasicBlockId::from_raw(3))
    );
    assert_eq!(block.statements.len(), 3);
    assert_bool_norm(&block.statements[0], lhs);
    assert_bool_norm(&block.statements[1], rhs);
    let (lhs_norm, rhs_norm) = match (&block.statements[0], &block.statements[1]) {
        (
            Statement::Assign {
                place: Place::Local(lhs_norm),
                ..
            },
            Statement::Assign {
                place: Place::Local(rhs_norm),
                ..
            },
        ) => (*lhs_norm, *rhs_norm),
        _ => panic!("expected bool normalization assignments"),
    };
    assert_binary_assign(
        &block.statements[2],
        out,
        MirBinaryOp::BitOr,
        copy_local(lhs_norm),
        copy_local(rhs_norm),
    );
}

#[test]
fn bool_cfg_canonicalize_rewrites_and_value_cfg_to_bitand() {
    let mut locals = Arena::new();
    let lhs = push_i32_local(&mut locals, "lhs");
    let rhs = push_i32_local(&mut locals, "rhs");
    let out = push_temp_i32_local(&mut locals, "out");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::SwitchBool {
            discr: copy_local(lhs),
            false_target: BasicBlockId::from_raw(2),
            true_target: BasicBlockId::from_raw(4),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![assign_i32(out, 1)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
    });
    blocks.push(BasicBlock {
        statements: vec![assign_i32(out, 0)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(out))),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::SwitchBool {
            discr: copy_local(rhs),
            false_target: BasicBlockId::from_raw(2),
            true_target: BasicBlockId::from_raw(1),
        },
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = BoolCfgCanonicalize;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let block = test_block(&program.functions[0], 0);
    assert_eq!(
        block.terminator,
        Terminator::Goto(BasicBlockId::from_raw(3))
    );
    assert_eq!(block.statements.len(), 3);
    assert!(matches!(
        block.statements[2],
        Statement::Assign {
            place: Place::Local(local),
            rvalue: Rvalue::Binary {
                op: MirBinaryOp::BitAnd,
                ..
            },
        } if local == out
    ));
}

#[test]
fn bool_cfg_canonicalize_rejects_shared_false_arm() {
    let mut locals = Arena::new();
    let lhs = push_i32_local(&mut locals, "lhs");
    let rhs = push_i32_local(&mut locals, "rhs");
    let out = push_temp_i32_local(&mut locals, "out");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::SwitchBool {
            discr: copy_local(lhs),
            false_target: BasicBlockId::from_raw(4),
            true_target: BasicBlockId::from_raw(1),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![assign_i32(out, 1)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
    });
    blocks.push(BasicBlock {
        statements: vec![assign_i32(out, 0)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(out))),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::SwitchBool {
            discr: copy_local(rhs),
            false_target: BasicBlockId::from_raw(2),
            true_target: BasicBlockId::from_raw(1),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Goto(BasicBlockId::from_raw(2)),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = BoolCfgCanonicalize;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert!(matches!(
        test_block(&program.functions[0], 0).terminator,
        Terminator::SwitchBool { .. }
    ));
}

#[test]
fn abs_rem2_to_bitand_removes_negative_remainder_arm() {
    let mut locals = Arena::new();
    let input = push_i32_local(&mut locals, "input");
    let rem = push_temp_i32_local(&mut locals, "rem");
    let out = push_i32_local(&mut locals, "out");
    let cond = push_temp_i32_local(&mut locals, "cond");
    let neg = push_temp_i32_local(&mut locals, "neg");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(rem),
                rvalue: binary_i32(MirBinaryOp::Rem, copy_local(input), const_i32(2)),
            },
            Statement::Assign {
                place: Place::Local(out),
                rvalue: Rvalue::Use(copy_local(rem)),
            },
            Statement::Assign {
                place: Place::Local(cond),
                rvalue: binary_i32(MirBinaryOp::Lt, copy_local(rem), const_i32(0)),
            },
        ],
        terminator: Terminator::SwitchBool {
            discr: copy_local(cond),
            false_target: BasicBlockId::from_raw(1),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(out))),
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(neg),
                rvalue: Rvalue::Unary {
                    op: starlight_compiler::mir::MirUnaryOp::Neg,
                    arg: copy_local(out),
                    ty: ScalarType::I32,
                },
            },
            Statement::Assign {
                place: Place::Local(out),
                rvalue: Rvalue::Use(copy_local(neg)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = AbsRem2ToBitAnd;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let block = test_block(&program.functions[0], 0);
    assert_eq!(
        block.statements[0],
        Statement::Assign {
            place: Place::Local(rem),
            rvalue: binary_i32(MirBinaryOp::BitAnd, copy_local(input), const_i32(1)),
        }
    );
    assert_eq!(
        block.terminator,
        Terminator::Goto(BasicBlockId::from_raw(1))
    );
}

#[test]
fn rem_eq_zero_to_bitand_rewrites_power_of_two_remainder_guard() {
    let mut locals = Arena::new();
    let input = push_i32_local(&mut locals, "input");
    let rem = push_temp_i32_local(&mut locals, "rem");
    let cond = push_temp_i32_local(&mut locals, "cond");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(rem),
                rvalue: binary_i32(MirBinaryOp::Rem, copy_local(input), const_i32(8)),
            },
            Statement::Assign {
                place: Place::Local(cond),
                rvalue: binary_i32(MirBinaryOp::Eq, copy_local(rem), const_i32(0)),
            },
        ],
        terminator: Terminator::SwitchBool {
            discr: copy_local(cond),
            false_target: BasicBlockId::from_raw(2),
            true_target: BasicBlockId::from_raw(1),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(const_i32(1))),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(const_i32(0))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = RemEqZeroToBitAnd;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let block = test_block(&program.functions[0], 0);
    assert_eq!(
        block.statements[0],
        Statement::Assign {
            place: Place::Local(rem),
            rvalue: binary_i32(MirBinaryOp::BitAnd, copy_local(input), const_i32(7)),
        }
    );
    assert_eq!(
        block.statements[1],
        Statement::Assign {
            place: Place::Local(cond),
            rvalue: binary_i32(MirBinaryOp::Eq, copy_local(rem), const_i32(0)),
        }
    );
}

#[test]
fn rem_eq_zero_to_bitand_keeps_non_power_of_two_remainder_guard() {
    let mut locals = Arena::new();
    let input = push_i32_local(&mut locals, "input");
    let rem = push_temp_i32_local(&mut locals, "rem");
    let cond = push_temp_i32_local(&mut locals, "cond");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(rem),
                rvalue: binary_i32(MirBinaryOp::Rem, copy_local(input), const_i32(10)),
            },
            Statement::Assign {
                place: Place::Local(cond),
                rvalue: binary_i32(MirBinaryOp::Eq, copy_local(rem), const_i32(0)),
            },
        ],
        terminator: Terminator::SwitchBool {
            discr: copy_local(cond),
            false_target: BasicBlockId::from_raw(2),
            true_target: BasicBlockId::from_raw(1),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(const_i32(1))),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(const_i32(0))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = RemEqZeroToBitAnd;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let block = test_block(&program.functions[0], 0);
    assert_eq!(
        block.statements[0],
        Statement::Assign {
            place: Place::Local(rem),
            rvalue: binary_i32(MirBinaryOp::Rem, copy_local(input), const_i32(10)),
        }
    );
}

#[test]
fn rem_eq_zero_to_bitand_rewrites_other_power_of_two_remainder_guards() {
    assert_rem_guard_rewrites_to_mask(16, 15, MirBinaryOp::Ne);
    assert_rem_guard_rewrites_to_mask(1024, 1023, MirBinaryOp::Eq);
}

#[test]
fn rem_eq_zero_to_bitand_rewrites_nonzero_const_guard_for_nonnegative_value() {
    let mut locals = Arena::new();
    let input = push_i32_local(&mut locals, "input");
    let rem = push_temp_i32_local(&mut locals, "rem");
    let cond = push_temp_i32_local(&mut locals, "cond");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            assign_i32(input, 32000),
            Statement::Assign {
                place: Place::Local(rem),
                rvalue: binary_i32(MirBinaryOp::Rem, copy_local(input), const_i32(64)),
            },
            Statement::Assign {
                place: Place::Local(cond),
                rvalue: binary_i32(MirBinaryOp::Ne, copy_local(rem), const_i32(60)),
            },
        ],
        terminator: Terminator::SwitchBool {
            discr: copy_local(cond),
            false_target: BasicBlockId::from_raw(2),
            true_target: BasicBlockId::from_raw(1),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(const_i32(1))),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(const_i32(0))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = RemEqZeroToBitAnd;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let block = test_block(&program.functions[0], 0);
    assert_eq!(
        block.statements[1],
        Statement::Assign {
            place: Place::Local(rem),
            rvalue: binary_i32(MirBinaryOp::BitAnd, copy_local(input), const_i32(63)),
        }
    );
}

#[test]
fn rem_eq_zero_to_bitand_keeps_nonzero_const_guard_for_unknown_value() {
    let mut locals = Arena::new();
    let input = push_param_i32_local(&mut locals, "input");
    let rem = push_temp_i32_local(&mut locals, "rem");
    let cond = push_temp_i32_local(&mut locals, "cond");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(rem),
                rvalue: binary_i32(MirBinaryOp::Rem, copy_local(input), const_i32(64)),
            },
            Statement::Assign {
                place: Place::Local(cond),
                rvalue: binary_i32(MirBinaryOp::Ne, copy_local(rem), const_i32(60)),
            },
        ],
        terminator: Terminator::SwitchBool {
            discr: copy_local(cond),
            false_target: BasicBlockId::from_raw(2),
            true_target: BasicBlockId::from_raw(1),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(const_i32(1))),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(const_i32(0))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = RemEqZeroToBitAnd;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let block = test_block(&program.functions[0], 0);
    assert_eq!(
        block.statements[0],
        Statement::Assign {
            place: Place::Local(rem),
            rvalue: binary_i32(MirBinaryOp::Rem, copy_local(input), const_i32(64)),
        }
    );
}

#[test]
fn rem_eq_zero_to_bitand_rewrites_value_remainder_for_nonnegative_value() {
    let mut locals = Arena::new();
    let input = push_i32_local(&mut locals, "input");
    let div = push_temp_i32_local(&mut locals, "div");
    let rem = push_temp_i32_local(&mut locals, "rem");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            assign_i32(input, 32000),
            Statement::Assign {
                place: Place::Local(div),
                rvalue: binary_i32(MirBinaryOp::Div, copy_local(input), const_i32(256)),
            },
            Statement::Assign {
                place: Place::Local(rem),
                rvalue: binary_i32(MirBinaryOp::Rem, copy_local(div), const_i32(256)),
            },
        ],
        terminator: Terminator::Return(Some(copy_local(rem))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = RemEqZeroToBitAnd;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let block = test_block(&program.functions[0], 0);
    assert_eq!(
        block.statements[2],
        Statement::Assign {
            place: Place::Local(rem),
            rvalue: binary_i32(MirBinaryOp::BitAnd, copy_local(div), const_i32(255)),
        }
    );
}

#[test]
fn rem_eq_zero_to_bitand_rewrites_nonnegative_div_pow2_to_shift_across_blocks() {
    let mut locals = Arena::new();
    let input = push_i32_local(&mut locals, "input");
    let div = push_temp_i32_local(&mut locals, "div");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![assign_i32(input, 32000)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(div),
            rvalue: binary_i32(MirBinaryOp::Div, copy_local(input), const_i32(256)),
        }],
        terminator: Terminator::Return(Some(copy_local(div))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = RemEqZeroToBitAnd;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let block = test_block(&program.functions[0], 1);
    assert_eq!(
        block.statements[0],
        Statement::Assign {
            place: Place::Local(div),
            rvalue: binary_i32(MirBinaryOp::Shr, copy_local(input), const_i32(8)),
        }
    );
}

#[test]
fn rem_eq_zero_to_bitand_keeps_div_pow2_for_unknown_value() {
    let mut locals = Arena::new();
    let input = push_param_i32_local(&mut locals, "input");
    let div = push_temp_i32_local(&mut locals, "div");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(div),
            rvalue: binary_i32(MirBinaryOp::Div, copy_local(input), const_i32(256)),
        }],
        terminator: Terminator::Return(Some(copy_local(div))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = RemEqZeroToBitAnd;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let block = test_block(&program.functions[0], 0);
    assert_eq!(
        block.statements[0],
        Statement::Assign {
            place: Place::Local(div),
            rvalue: binary_i32(MirBinaryOp::Div, copy_local(input), const_i32(256)),
        }
    );
}

#[test]
fn rem_eq_zero_to_bitand_proves_nonnegative_callee_param_from_calls() {
    let mut symbols = SymbolTable::new();
    let main = symbols.alloc(function_symbol(
        "main",
        FunctionSig {
            ret: HirType::I32,
            params: Vec::new(),
        },
    ));
    let hash = symbols.alloc(function_symbol(
        "hash",
        FunctionSig {
            ret: HirType::I32,
            params: vec![ParamSig::scalar(HirType::I32)],
        },
    ));

    let mut main_locals = Arena::new();
    let len = push_i32_local(&mut main_locals, "len");
    let result = push_temp_i32_local(&mut main_locals, "result");
    let mut main_blocks = Arena::new();
    main_blocks.push(BasicBlock {
        statements: vec![assign_i32(len, 32000)],
        terminator: Terminator::Call {
            callee: hash,
            args: vec![copy_local(len)],
            destination: Some(Place::Local(result)),
            target: BasicBlockId::from_raw(1),
        },
    });
    main_blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(result))),
    });

    let mut hash_locals = Arena::new();
    let input_len = push_param_i32_local(&mut hash_locals, "input_len");
    let rem = push_temp_i32_local(&mut hash_locals, "rem");
    let cond = push_temp_i32_local(&mut hash_locals, "cond");
    let mut hash_blocks = Arena::new();
    hash_blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(rem),
                rvalue: binary_i32(MirBinaryOp::Rem, copy_local(input_len), const_i32(64)),
            },
            Statement::Assign {
                place: Place::Local(cond),
                rvalue: binary_i32(MirBinaryOp::Ne, copy_local(rem), const_i32(60)),
            },
        ],
        terminator: Terminator::Return(Some(copy_local(cond))),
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
                symbol: hash,
                sig: FunctionSig {
                    ret: HirType::I32,
                    params: vec![ParamSig::scalar(HirType::I32)],
                },
                locals: hash_locals,
                blocks: hash_blocks,
                entry: BasicBlockId::from_raw(0),
            },
        ],
    };

    let mut pass = RemEqZeroToBitAnd;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let block = test_block(&program.functions[1], 0);
    assert_eq!(
        block.statements[0],
        Statement::Assign {
            place: Place::Local(rem),
            rvalue: binary_i32(MirBinaryOp::BitAnd, copy_local(input_len), const_i32(63)),
        }
    );
}

#[test]
fn rem_eq_zero_to_bitand_keeps_remainder_when_value_is_reused() {
    let mut locals = Arena::new();
    let input = push_i32_local(&mut locals, "input");
    let rem = push_temp_i32_local(&mut locals, "rem");
    let saved = push_temp_i32_local(&mut locals, "saved");
    let cond = push_temp_i32_local(&mut locals, "cond");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(rem),
                rvalue: binary_i32(MirBinaryOp::Rem, copy_local(input), const_i32(16)),
            },
            Statement::Assign {
                place: Place::Local(saved),
                rvalue: Rvalue::Use(copy_local(rem)),
            },
            Statement::Assign {
                place: Place::Local(cond),
                rvalue: binary_i32(MirBinaryOp::Eq, copy_local(rem), const_i32(0)),
            },
        ],
        terminator: Terminator::SwitchBool {
            discr: copy_local(cond),
            false_target: BasicBlockId::from_raw(2),
            true_target: BasicBlockId::from_raw(1),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(saved))),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(saved))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = RemEqZeroToBitAnd;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let block = test_block(&program.functions[0], 0);
    assert_eq!(
        block.statements[0],
        Statement::Assign {
            place: Place::Local(rem),
            rvalue: binary_i32(MirBinaryOp::Rem, copy_local(input), const_i32(16)),
        }
    );
}

#[test]
fn bit_pack_simplify_rewrites_shifted_bool_add_to_or() {
    let mut locals = Arena::new();
    let input = push_i32_local(&mut locals, "input");
    let acc = push_i32_local(&mut locals, "acc");
    let bit = push_temp_i32_local(&mut locals, "bit");
    let shifted = push_temp_i32_local(&mut locals, "shifted");
    let packed = push_temp_i32_local(&mut locals, "packed");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(bit),
                rvalue: binary_i32(MirBinaryOp::BitAnd, copy_local(input), const_i32(1)),
            },
            Statement::Assign {
                place: Place::Local(shifted),
                rvalue: binary_i32(MirBinaryOp::Mul, copy_local(acc), const_i32(2)),
            },
            Statement::Assign {
                place: Place::Local(packed),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(shifted), copy_local(bit)),
            },
        ],
        terminator: Terminator::Return(Some(copy_local(packed))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = BitPackSimplify;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let block = test_block(&program.functions[0], 0);
    assert_eq!(
        block.statements[1],
        Statement::Assign {
            place: Place::Local(shifted),
            rvalue: binary_i32(MirBinaryOp::Shl, copy_local(acc), const_i32(1)),
        }
    );
    assert_eq!(
        block.statements[2],
        Statement::Assign {
            place: Place::Local(packed),
            rvalue: binary_i32(MirBinaryOp::BitOr, copy_local(shifted), copy_local(bit)),
        }
    );
}

#[test]
fn bit_pack_simplify_rewrites_nonnegative_div2_to_shift() {
    let mut locals = Arena::new();
    let input = push_i32_local(&mut locals, "input");
    let masked = push_temp_i32_local(&mut locals, "masked");
    let half = push_temp_i32_local(&mut locals, "half");
    let unknown_half = push_temp_i32_local(&mut locals, "unknown_half");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(masked),
                rvalue: binary_i32(MirBinaryOp::BitAnd, copy_local(input), const_i32(1023)),
            },
            Statement::Assign {
                place: Place::Local(half),
                rvalue: binary_i32(MirBinaryOp::Div, copy_local(masked), const_i32(2)),
            },
            Statement::Assign {
                place: Place::Local(unknown_half),
                rvalue: binary_i32(MirBinaryOp::Div, copy_local(input), const_i32(2)),
            },
        ],
        terminator: Terminator::Return(Some(copy_local(half))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = BitPackSimplify;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let block = test_block(&program.functions[0], 0);
    assert_eq!(
        block.statements[1],
        Statement::Assign {
            place: Place::Local(half),
            rvalue: binary_i32(MirBinaryOp::Shr, copy_local(masked), const_i32(1)),
        }
    );
    assert_eq!(
        block.statements[2],
        Statement::Assign {
            place: Place::Local(unknown_half),
            rvalue: binary_i32(MirBinaryOp::Div, copy_local(input), const_i32(2)),
        }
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
fn sccp_lite_rewrites_constant_switch_to_goto() {
    let mut locals = Arena::new();
    let cond = push_temp_i32_local(&mut locals, "cond");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![assign_i32(cond, 0)],
        terminator: Terminator::SwitchBool {
            discr: copy_local(cond),
            false_target: BasicBlockId::from_raw(1),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(const_i32(1))),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(const_i32(2))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = SccpLite;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    assert_eq!(
        test_block(&program.functions[0], 0).terminator,
        Terminator::Goto(BasicBlockId::from_raw(1))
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
fn licm_lite_hoists_loop_invariant_temp_to_preheader() {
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
    let mut pass = LicmLite;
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
fn licm_lite_hoists_live_out_invariant_from_loop_header() {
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
    let mut pass = LicmLite;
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
fn licm_lite_keeps_live_out_invariant_when_body_may_not_execute() {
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
    let mut pass = LicmLite;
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
fn licm_lite_hoists_invariant_load_from_read_only_header() {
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
    let mut pass = LicmLite;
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
fn licm_lite_keeps_load_inside_loop_with_memory_write() {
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
    let mut pass = LicmLite;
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
fn licm_lite_hoists_loop_invariant_logical_and_or() {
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
    let mut pass = LicmLite;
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
fn licm_lite_does_not_hoist_global_reads() {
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
    let mut pass = LicmLite;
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
    let mut pass = MaterializeRepeatedLoads;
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
    let mut pass = MaterializeRepeatedLoads;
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

fn assert_rem_guard_rewrites_to_mask(divisor: i32, mask: i32, cmp_op: MirBinaryOp) {
    let mut locals = Arena::new();
    let input = push_i32_local(&mut locals, "input");
    let rem = push_temp_i32_local(&mut locals, "rem");
    let cond = push_temp_i32_local(&mut locals, "cond");
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(rem),
                rvalue: binary_i32(MirBinaryOp::Rem, copy_local(input), const_i32(divisor)),
            },
            Statement::Assign {
                place: Place::Local(cond),
                rvalue: binary_i32(cmp_op, copy_local(rem), const_i32(0)),
            },
        ],
        terminator: Terminator::SwitchBool {
            discr: copy_local(cond),
            false_target: BasicBlockId::from_raw(2),
            true_target: BasicBlockId::from_raw(1),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(const_i32(1))),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(const_i32(0))),
    });

    let mut program = program_with_main(locals, blocks);
    let mut pass = RemEqZeroToBitAnd;
    if let Err(err) = pass.run(&mut program) {
        panic!("{err}");
    }

    let block = test_block(&program.functions[0], 0);
    assert_eq!(
        block.statements[0],
        Statement::Assign {
            place: Place::Local(rem),
            rvalue: binary_i32(MirBinaryOp::BitAnd, copy_local(input), const_i32(mask)),
        }
    );
    assert_eq!(
        block.statements[1],
        Statement::Assign {
            place: Place::Local(cond),
            rvalue: binary_i32(cmp_op, copy_local(rem), const_i32(0)),
        }
    );
}

fn run_simplify_cfg(program: &mut MirProgram) {
    let mut pass = SimplifyCfg;
    if let Err(err) = pass.run(program) {
        panic!("{err}");
    }
}

fn program_with_main(locals: Arena<LocalDecl>, blocks: Arena<BasicBlock>) -> MirProgram {
    let (symbols, function_symbol) = symbol_table_with_main();
    program_with_symbol_table(symbols, function_symbol, locals, blocks)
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
        }),
        kind: LocalKind::Source,
    })
}

fn push_f32_local(locals: &mut Arena<LocalDecl>, name: &str) -> LocalId {
    locals.push(LocalDecl {
        name: Some(name.to_string()),
        ty: MirType::F32,
        object: None,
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

fn push_temp_f32_local(locals: &mut Arena<LocalDecl>, name: &str) -> LocalId {
    locals.push(LocalDecl {
        name: Some(name.to_string()),
        ty: MirType::F32,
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

fn assert_bool_norm(statement: &Statement, local: LocalId) {
    let Statement::Assign {
        place: Place::Local(_),
        rvalue: Rvalue::Binary { op, lhs, rhs, ty },
    } = statement
    else {
        panic!("expected bool normalization assignment");
    };
    assert_eq!(*op, MirBinaryOp::Ne);
    assert_eq!(lhs, &copy_local(local));
    assert_eq!(rhs, &const_i32(0));
    assert_eq!(*ty, ScalarType::I32);
}

fn assert_binary_assign(
    statement: &Statement,
    local: LocalId,
    op: MirBinaryOp,
    lhs: Operand,
    rhs: Operand,
) {
    assert_eq!(
        statement,
        &Statement::Assign {
            place: Place::Local(local),
            rvalue: binary_i32(op, lhs, rhs),
        }
    );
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
            Place::Global(_) | Place::Deref(_) | Place::Index { .. } => None,
        },
        Operand::Const(_) => None,
    }
}

fn copy_place(place: Place) -> Operand {
    Operand::Copy(Box::new(place))
}

fn operand_is_index_from_deref(operand: &Operand, local: LocalId, offset: i32) -> bool {
    matches!(
        operand,
        Operand::Copy(place) | Operand::Move(place)
            if matches!(
                place.as_ref(),
                Place::Index {
                    base,
                    index: Operand::Const(ConstValue::I32(actual)),
                    stride: 1,
                    ..
                } if base.as_ref() == &Place::Deref(local) && *actual == offset
            )
    )
}

fn operand_is_deref(operand: &Operand, local: LocalId) -> bool {
    matches!(
        operand,
        Operand::Copy(place) | Operand::Move(place) if place.as_ref() == &Place::Deref(local)
    )
}

fn copy_global(symbol: SymbolId) -> Operand {
    Operand::Copy(Box::new(Place::Global(symbol)))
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

fn local_named(function: &MirFunction, name: &str) -> LocalId {
    for (local, decl) in function.locals.iter() {
        if decl.name.as_deref() == Some(name) {
            return local;
        }
    }
    panic!("missing local {name}");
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
