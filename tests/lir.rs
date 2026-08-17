#![allow(clippy::expect_used, clippy::unwrap_used)]

use starlight_compiler::collection::Arena;
use starlight_compiler::hir::{
    ConstValue, FunctionSig, HirType, ScalarType, SymbolId, SymbolTable,
};
use starlight_compiler::lir::{
    LirBlock, LirBlockId, LirFunction, LirOperand, LirPlace, LirProgram, LirRvalue, LirStatement,
    LirTerminator, VRegDecl, run_lir_cleanup, verify_lir_program,
};
use starlight_compiler::mir::{BasicBlockId, LocalKind, MirBinaryOp, MirType};
use starlight_compiler::{CompileOptions, build_lir, compile_to_lir_dump};

fn lir_dump(source: &str) -> String {
    match compile_to_lir_dump(source, CompileOptions::default()) {
        Ok(dump) => dump,
        Err(err) => panic!("{err}"),
    }
}

fn optimized_lir_dump(source: &str) -> String {
    match compile_to_lir_dump(source, CompileOptions { optimize: true }) {
        Ok(dump) => dump,
        Err(err) => panic!("{err}"),
    }
}

#[test]
fn dumps_minimal_lir() {
    let dump = lir_dump("int main(){ return 0; }");
    assert!(dump.contains("lir module"));
    assert!(dump.contains("lir fn main() -> i32"));
    assert!(dump.contains("vregs:"));
    assert!(dump.contains("return i32:0"));
}

#[test]
fn lir_verifier_rejects_invalid_block_target() {
    let mut program = match build_lir("int main(){ return 0; }", CompileOptions::default()) {
        Ok(program) => program,
        Err(err) => panic!("{err}"),
    };
    let function = &mut program.functions[0];
    let entry = function.entry;
    let block = function.blocks.get_mut(entry).expect("entry block");
    block.terminator = LirTerminator::Goto(LirBlockId::from_raw(99));

    let err = verify_lir_program(&program).expect_err("invalid target must fail");
    assert!(err.to_string().contains("target bb99 is invalid"));
}

#[test]
fn lowers_scalars_to_vregs_and_arrays_to_frame_objects() {
    let dump = lir_dump(
        r#"
        int main() {
            int x = 1;
            int a[4] = {1, 2};
            putarray(4, a);
            return x + a[1];
        }
        "#,
    );
    assert!(dump.contains("%v"));
    assert!(dump.contains("frame_objects:"));
    assert!(dump.contains("%fo"));
    assert!(dump.contains("[i32; 4]"));
    assert!(dump.contains("zero_mem.i32"));
    assert!(dump.contains("call putarray"));
}

#[test]
fn lir_cleanup_propagates_block_local_vreg_copies_and_removes_dead_copy() {
    let mut vregs = Arena::new();
    let a = vregs.push(vreg("a"));
    let b = vregs.push(vreg("b"));
    let c = vregs.push(vreg("c"));
    let mut blocks = Arena::new();
    blocks.push(LirBlock {
        source: BasicBlockId::from_raw(0),
        statements: vec![
            LirStatement::Assign {
                place: LirPlace::VReg(b),
                rvalue: LirRvalue::Use(copy_vreg(a)),
            },
            LirStatement::Assign {
                place: LirPlace::VReg(c),
                rvalue: LirRvalue::Binary {
                    op: MirBinaryOp::Add,
                    lhs: copy_vreg(b),
                    rhs: LirOperand::Const(ConstValue::I32(1)),
                    ty: ScalarType::I32,
                },
            },
        ],
        terminator: LirTerminator::Return(Some(copy_vreg(c))),
    });
    let mut program = LirProgram {
        symbols: SymbolTable::new(),
        globals: Vec::new(),
        functions: vec![LirFunction {
            symbol: SymbolId::from_raw(0),
            sig: FunctionSig {
                ret: HirType::I32,
                params: Vec::new(),
            },
            vregs,
            frame_objects: Arena::new(),
            blocks,
            entry: starlight_compiler::lir::LirBlockId::from_raw(0),
        }],
    };

    if let Err(err) = run_lir_cleanup(&mut program) {
        panic!("{err}");
    }

    let block = program.functions[0]
        .blocks
        .get(starlight_compiler::lir::LirBlockId::from_raw(0));
    let Some(block) = block else {
        panic!("missing block");
    };
    assert_eq!(block.statements.len(), 1);
    assert_eq!(
        block.statements[0],
        LirStatement::Assign {
            place: LirPlace::VReg(c),
            rvalue: LirRvalue::Binary {
                op: MirBinaryOp::Add,
                lhs: copy_vreg(a),
                rhs: LirOperand::Const(ConstValue::I32(1)),
                ty: ScalarType::I32,
            },
        }
    );
}

#[test]
fn lir_cleanup_leaves_scalar_identities_to_ssa() {
    let mut vregs = Arena::new();
    let a = vregs.push(vreg("a"));
    let b = vregs.push(vreg("b"));
    let c = vregs.push(vreg("c"));
    let mut blocks = Arena::new();
    blocks.push(LirBlock {
        source: BasicBlockId::from_raw(0),
        statements: vec![
            LirStatement::Assign {
                place: LirPlace::VReg(b),
                rvalue: LirRvalue::Binary {
                    op: MirBinaryOp::Add,
                    lhs: copy_vreg(a),
                    rhs: LirOperand::Const(ConstValue::I32(0)),
                    ty: ScalarType::I32,
                },
            },
            LirStatement::Assign {
                place: LirPlace::VReg(c),
                rvalue: LirRvalue::Binary {
                    op: MirBinaryOp::Mul,
                    lhs: copy_vreg(b),
                    rhs: LirOperand::Const(ConstValue::I32(1)),
                    ty: ScalarType::I32,
                },
            },
        ],
        terminator: LirTerminator::Return(Some(copy_vreg(c))),
    });
    let mut program = one_block_program(vregs, blocks);

    if let Err(err) = run_lir_cleanup(&mut program) {
        panic!("{err}");
    }

    let block = program.functions[0]
        .blocks
        .get(starlight_compiler::lir::LirBlockId::from_raw(0));
    let Some(block) = block else {
        panic!("missing block");
    };
    assert_eq!(block.statements.len(), 2);
    assert_eq!(block.terminator, LirTerminator::Return(Some(copy_vreg(c))));
}

#[test]
fn lir_cleanup_removes_self_vreg_copy() {
    let mut vregs = Arena::new();
    let a = vregs.push(vreg("a"));
    let mut blocks = Arena::new();
    blocks.push(LirBlock {
        source: BasicBlockId::from_raw(0),
        statements: vec![LirStatement::Assign {
            place: LirPlace::VReg(a),
            rvalue: LirRvalue::Use(copy_vreg(a)),
        }],
        terminator: LirTerminator::Return(Some(copy_vreg(a))),
    });
    let mut program = one_block_program(vregs, blocks);

    if let Err(err) = run_lir_cleanup(&mut program) {
        panic!("{err}");
    }

    let block = program.functions[0]
        .blocks
        .get(starlight_compiler::lir::LirBlockId::from_raw(0));
    let Some(block) = block else {
        panic!("missing block");
    };
    assert!(block.statements.is_empty());
    assert_eq!(block.terminator, LirTerminator::Return(Some(copy_vreg(a))));
}

#[test]
fn lir_cleanup_keeps_unused_consuming_move() {
    let mut vregs = Arena::new();
    let source = vregs.push(vreg("source"));
    let consumed = vregs.push(vreg("consumed"));
    let consuming_assignment = LirStatement::Assign {
        place: LirPlace::VReg(consumed),
        rvalue: LirRvalue::Use(move_vreg(source)),
    };
    let mut blocks = Arena::new();
    blocks.push(LirBlock {
        source: BasicBlockId::from_raw(0),
        statements: vec![consuming_assignment.clone()],
        terminator: LirTerminator::Return(Some(LirOperand::Const(ConstValue::I32(0)))),
    });
    let mut program = one_block_program(vregs, blocks);

    if let Err(err) = run_lir_cleanup(&mut program) {
        panic!("{err}");
    }

    let block = program.functions[0]
        .blocks
        .get(LirBlockId::from_raw(0))
        .expect("entry block");
    assert_eq!(block.statements, [consuming_assignment]);
}

#[test]
fn lir_cleanup_does_not_retarget_consuming_move_through_copy() {
    let mut vregs = Arena::new();
    let source = vregs.push(vreg("source"));
    let copied = vregs.push(vreg("copied"));
    let consumed = vregs.push(vreg("consumed"));
    let copy = LirStatement::Assign {
        place: LirPlace::VReg(copied),
        rvalue: LirRvalue::Use(copy_vreg(source)),
    };
    let consume_copy = LirStatement::Assign {
        place: LirPlace::VReg(consumed),
        rvalue: LirRvalue::Use(move_vreg(copied)),
    };
    let mut blocks = Arena::new();
    blocks.push(LirBlock {
        source: BasicBlockId::from_raw(0),
        statements: vec![copy.clone(), consume_copy.clone()],
        terminator: LirTerminator::Return(Some(copy_vreg(consumed))),
    });
    let mut program = one_block_program(vregs, blocks);

    if let Err(err) = run_lir_cleanup(&mut program) {
        panic!("{err}");
    }

    let block = program.functions[0]
        .blocks
        .get(LirBlockId::from_raw(0))
        .expect("entry block");
    assert_eq!(block.statements, [copy, consume_copy]);
}

#[test]
fn lir_cleanup_keeps_unused_potentially_trapping_division() {
    let mut vregs = Arena::new();
    let divisor = vregs.push(vreg("divisor"));
    let quotient = vregs.push(vreg("quotient"));
    let division = LirStatement::Assign {
        place: LirPlace::VReg(quotient),
        rvalue: LirRvalue::Binary {
            op: MirBinaryOp::Div,
            lhs: LirOperand::Const(ConstValue::I32(1)),
            rhs: copy_vreg(divisor),
            ty: ScalarType::I32,
        },
    };
    let mut blocks = Arena::new();
    blocks.push(LirBlock {
        source: BasicBlockId::from_raw(0),
        statements: vec![division.clone()],
        terminator: LirTerminator::Return(Some(LirOperand::Const(ConstValue::I32(0)))),
    });
    let mut program = one_block_program(vregs, blocks);

    if let Err(err) = verify_lir_program(&program) {
        panic!("invalid test fixture: {err}");
    }

    if let Err(err) = run_lir_cleanup(&mut program) {
        panic!("{err}");
    }

    let block = program.functions[0]
        .blocks
        .get(LirBlockId::from_raw(0))
        .expect("entry block");
    assert_eq!(block.statements, [division]);
}

#[test]
fn lir_cleanup_keeps_unused_potentially_trapping_remainder() {
    let mut vregs = Arena::new();
    let divisor = vregs.push(vreg("divisor"));
    let remainder = vregs.push(vreg("remainder"));
    let operation = LirStatement::Assign {
        place: LirPlace::VReg(remainder),
        rvalue: LirRvalue::Binary {
            op: MirBinaryOp::Rem,
            lhs: LirOperand::Const(ConstValue::I32(1)),
            rhs: copy_vreg(divisor),
            ty: ScalarType::I32,
        },
    };
    let mut blocks = Arena::new();
    blocks.push(LirBlock {
        source: BasicBlockId::from_raw(0),
        statements: vec![operation.clone()],
        terminator: LirTerminator::Return(Some(LirOperand::Const(ConstValue::I32(0)))),
    });
    let mut program = one_block_program(vregs, blocks);

    if let Err(err) = verify_lir_program(&program) {
        panic!("invalid test fixture: {err}");
    }
    if let Err(err) = run_lir_cleanup(&mut program) {
        panic!("{err}");
    }

    let block = program.functions[0]
        .blocks
        .get(LirBlockId::from_raw(0))
        .expect("entry block");
    assert_eq!(block.statements, [operation]);
}

#[test]
fn lir_cleanup_removes_unused_proven_total_division() {
    let mut vregs = Arena::new();
    let quotient = vregs.push(vreg("quotient"));
    let mut blocks = Arena::new();
    blocks.push(LirBlock {
        source: BasicBlockId::from_raw(0),
        statements: vec![LirStatement::Assign {
            place: LirPlace::VReg(quotient),
            rvalue: LirRvalue::Binary {
                op: MirBinaryOp::Div,
                lhs: LirOperand::Const(ConstValue::I32(1)),
                rhs: LirOperand::Const(ConstValue::I32(3)),
                ty: ScalarType::I32,
            },
        }],
        terminator: LirTerminator::Return(Some(LirOperand::Const(ConstValue::I32(0)))),
    });
    let mut program = one_block_program(vregs, blocks);

    if let Err(err) = verify_lir_program(&program) {
        panic!("invalid test fixture: {err}");
    }
    if let Err(err) = run_lir_cleanup(&mut program) {
        panic!("{err}");
    }

    let block = program.functions[0]
        .blocks
        .get(LirBlockId::from_raw(0))
        .expect("entry block");
    assert!(block.statements.is_empty());
}

#[test]
fn lir_cleanup_requires_a_proven_shift_range() {
    for (op, rhs, should_remain) in [
        (MirBinaryOp::Shl, None, true),
        (MirBinaryOp::Shr, Some(32), true),
        (MirBinaryOp::Shl, Some(31), false),
    ] {
        let mut vregs = Arena::new();
        let dynamic_amount = vregs.push(vreg("dynamic_amount"));
        let result = vregs.push(vreg("result"));
        let rhs = rhs.map_or_else(
            || copy_vreg(dynamic_amount),
            |amount| LirOperand::Const(ConstValue::I32(amount)),
        );
        let mut blocks = Arena::new();
        blocks.push(LirBlock {
            source: BasicBlockId::from_raw(0),
            statements: vec![LirStatement::Assign {
                place: LirPlace::VReg(result),
                rvalue: LirRvalue::Binary {
                    op,
                    lhs: LirOperand::Const(ConstValue::I32(1)),
                    rhs,
                    ty: ScalarType::I32,
                },
            }],
            terminator: LirTerminator::Return(Some(LirOperand::Const(ConstValue::I32(0)))),
        });
        let mut program = one_block_program(vregs, blocks);

        if let Err(err) = verify_lir_program(&program) {
            panic!("invalid test fixture: {err}");
        }
        if let Err(err) = run_lir_cleanup(&mut program) {
            panic!("{err}");
        }

        let block = program.functions[0]
            .blocks
            .get(LirBlockId::from_raw(0))
            .expect("entry block");
        assert_eq!(
            !block.statements.is_empty(),
            should_remain,
            "unexpected DCE result for {op:?}"
        );
    }
}

#[test]
fn lir_cleanup_keeps_unused_address_with_memory_valued_index() {
    let mut vregs = Arena::new();
    let base = vregs.push(vreg_ty(
        "base",
        MirType::Pointer {
            pointee: ScalarType::I32,
        },
    ));
    let index_address = vregs.push(vreg_ty(
        "index_address",
        MirType::Pointer {
            pointee: ScalarType::I32,
        },
    ));
    let address = vregs.push(vreg_ty(
        "address",
        MirType::Pointer {
            pointee: ScalarType::I32,
        },
    ));
    let address_of = LirStatement::Assign {
        place: LirPlace::VReg(address),
        rvalue: LirRvalue::AddressOf(LirPlace::Index {
            base: Box::new(LirPlace::Deref(Box::new(copy_vreg(base)))),
            index: copy_place(LirPlace::Deref(Box::new(copy_vreg(index_address)))),
            stride: 1,
            element: ScalarType::I32,
        }),
    };
    let mut blocks = Arena::new();
    blocks.push(LirBlock {
        source: BasicBlockId::from_raw(0),
        statements: vec![address_of.clone()],
        terminator: LirTerminator::Return(Some(LirOperand::Const(ConstValue::I32(0)))),
    });
    let mut program = one_block_program(vregs, blocks);

    if let Err(err) = verify_lir_program(&program) {
        panic!("invalid test fixture: {err}");
    }

    if let Err(err) = run_lir_cleanup(&mut program) {
        panic!("{err}");
    }

    let block = program.functions[0]
        .blocks
        .get(LirBlockId::from_raw(0))
        .expect("entry block");
    assert_eq!(block.statements, [address_of]);
}

#[test]
fn lir_cleanup_keeps_unused_address_with_nested_memory_valued_base() {
    let mut vregs = Arena::new();
    let base = vregs.push(vreg_ty(
        "base",
        MirType::Pointer {
            pointee: ScalarType::I32,
        },
    ));
    let row_address = vregs.push(vreg_ty(
        "row_address",
        MirType::Pointer {
            pointee: ScalarType::I32,
        },
    ));
    let address = vregs.push(vreg_ty(
        "address",
        MirType::Pointer {
            pointee: ScalarType::I32,
        },
    ));
    let nested_base = LirPlace::Index {
        base: Box::new(LirPlace::Deref(Box::new(copy_vreg(base)))),
        index: copy_place(LirPlace::Deref(Box::new(copy_vreg(row_address)))),
        stride: 16,
        element: ScalarType::I32,
    };
    let address_of = LirStatement::Assign {
        place: LirPlace::VReg(address),
        rvalue: LirRvalue::AddressOf(LirPlace::Index {
            base: Box::new(nested_base),
            index: LirOperand::Const(ConstValue::I32(1)),
            stride: 1,
            element: ScalarType::I32,
        }),
    };
    let mut blocks = Arena::new();
    blocks.push(LirBlock {
        source: BasicBlockId::from_raw(0),
        statements: vec![address_of.clone()],
        terminator: LirTerminator::Return(Some(LirOperand::Const(ConstValue::I32(0)))),
    });
    let mut program = one_block_program(vregs, blocks);

    if let Err(err) = verify_lir_program(&program) {
        panic!("invalid test fixture: {err}");
    }
    if let Err(err) = run_lir_cleanup(&mut program) {
        panic!("{err}");
    }

    let block = program.functions[0]
        .blocks
        .get(LirBlockId::from_raw(0))
        .expect("entry block");
    assert_eq!(block.statements, [address_of]);
}

#[test]
fn lir_cleanup_does_not_reuse_row_base_across_index_redefinition() {
    let mut vregs = Arena::new();
    let base = vregs.push(vreg_ty(
        "base",
        MirType::Pointer {
            pointee: ScalarType::I32,
        },
    ));
    let row_index = vregs.push(vreg("row"));
    let col_a = vregs.push(vreg("col_a"));
    let col_b = vregs.push(vreg("col_b"));
    let first = vregs.push(vreg("first"));
    let out = vregs.push(vreg("out"));
    let row = LirPlace::Index {
        base: Box::new(LirPlace::Deref(Box::new(copy_vreg(base)))),
        index: copy_vreg(row_index),
        stride: 500,
        element: ScalarType::I32,
    };
    let mut blocks = Arena::new();
    blocks.push(LirBlock {
        source: BasicBlockId::from_raw(0),
        statements: vec![
            LirStatement::Assign {
                place: LirPlace::VReg(first),
                rvalue: LirRvalue::Binary {
                    op: MirBinaryOp::Add,
                    lhs: copy_place(LirPlace::Index {
                        base: Box::new(row.clone()),
                        index: copy_vreg(col_a),
                        stride: 1,
                        element: ScalarType::I32,
                    }),
                    rhs: LirOperand::Const(ConstValue::I32(1)),
                    ty: ScalarType::I32,
                },
            },
            LirStatement::Assign {
                place: LirPlace::VReg(row_index),
                rvalue: LirRvalue::Binary {
                    op: MirBinaryOp::Add,
                    lhs: copy_vreg(row_index),
                    rhs: LirOperand::Const(ConstValue::I32(1)),
                    ty: ScalarType::I32,
                },
            },
            LirStatement::Assign {
                place: LirPlace::VReg(out),
                rvalue: LirRvalue::Binary {
                    op: MirBinaryOp::Add,
                    lhs: copy_vreg(first),
                    rhs: copy_place(LirPlace::Index {
                        base: Box::new(row.clone()),
                        index: copy_vreg(col_b),
                        stride: 1,
                        element: ScalarType::I32,
                    }),
                    ty: ScalarType::I32,
                },
            },
        ],
        terminator: LirTerminator::Return(Some(copy_vreg(out))),
    });
    let mut program = one_block_program(vregs, blocks);

    if let Err(err) = run_lir_cleanup(&mut program) {
        panic!("{err}");
    }

    let block = program.functions[0]
        .blocks
        .get(starlight_compiler::lir::LirBlockId::from_raw(0));
    let Some(block) = block else {
        panic!("missing block");
    };
    assert!(!block.statements.iter().any(|statement| matches!(
        statement,
        LirStatement::Assign {
            rvalue: LirRvalue::AddressOf(_),
            ..
        }
    )));
}

#[test]
fn lir_cleanup_keeps_loop_variant_row_base_inside_loop() {
    let mut vregs = Arena::new();
    let base = vregs.push(vreg_ty(
        "base",
        MirType::Pointer {
            pointee: ScalarType::I32,
        },
    ));
    let row_index = vregs.push(vreg("row"));
    let column = vregs.push(vreg("column"));
    let condition = vregs.push(vreg("condition"));
    let first = vregs.push(vreg("first"));
    let out = vregs.push(vreg("out"));
    let row = LirPlace::Index {
        base: Box::new(LirPlace::Deref(Box::new(copy_vreg(base)))),
        index: copy_vreg(row_index),
        stride: 500,
        element: ScalarType::I32,
    };
    let element = || LirPlace::Index {
        base: Box::new(row.clone()),
        index: copy_vreg(column),
        stride: 1,
        element: ScalarType::I32,
    };
    let mut blocks = Arena::new();
    blocks.push(LirBlock {
        source: BasicBlockId::from_raw(0),
        statements: Vec::new(),
        terminator: LirTerminator::Goto(LirBlockId::from_raw(1)),
    });
    blocks.push(LirBlock {
        source: BasicBlockId::from_raw(1),
        statements: Vec::new(),
        terminator: LirTerminator::SwitchBool {
            discr: copy_vreg(condition),
            false_target: LirBlockId::from_raw(4),
            true_target: LirBlockId::from_raw(2),
        },
    });
    blocks.push(LirBlock {
        source: BasicBlockId::from_raw(2),
        statements: vec![LirStatement::Assign {
            place: LirPlace::VReg(first),
            rvalue: LirRvalue::Use(copy_place(element())),
        }],
        terminator: LirTerminator::Goto(LirBlockId::from_raw(3)),
    });
    blocks.push(LirBlock {
        source: BasicBlockId::from_raw(3),
        statements: vec![
            LirStatement::Assign {
                place: LirPlace::VReg(row_index),
                rvalue: LirRvalue::Binary {
                    op: MirBinaryOp::Add,
                    lhs: copy_vreg(row_index),
                    rhs: LirOperand::Const(ConstValue::I32(1)),
                    ty: ScalarType::I32,
                },
            },
            LirStatement::Assign {
                place: LirPlace::VReg(out),
                rvalue: LirRvalue::Binary {
                    op: MirBinaryOp::Add,
                    lhs: copy_vreg(first),
                    rhs: copy_place(element()),
                    ty: ScalarType::I32,
                },
            },
        ],
        terminator: LirTerminator::Goto(LirBlockId::from_raw(1)),
    });
    blocks.push(LirBlock {
        source: BasicBlockId::from_raw(4),
        statements: Vec::new(),
        terminator: LirTerminator::Return(Some(copy_vreg(out))),
    });
    let mut program = one_block_program(vregs, blocks);

    if let Err(err) = run_lir_cleanup(&mut program) {
        panic!("{err}");
    }

    let preheader = program.functions[0]
        .blocks
        .get(LirBlockId::from_raw(0))
        .expect("preheader");
    assert!(preheader.statements.is_empty());
}

#[test]
fn lir_cleanup_does_not_hoist_row_base_across_loop_call() {
    let mut vregs = Arena::new();
    let base = vregs.push(vreg_ty(
        "base",
        MirType::Pointer {
            pointee: ScalarType::I32,
        },
    ));
    let row_index = vregs.push(vreg("row"));
    let column = vregs.push(vreg("column"));
    let condition = vregs.push(vreg("condition"));
    let first = vregs.push(vreg("first"));
    let out = vregs.push(vreg("out"));
    let row = LirPlace::Index {
        base: Box::new(LirPlace::Deref(Box::new(copy_vreg(base)))),
        index: copy_vreg(row_index),
        stride: 500,
        element: ScalarType::I32,
    };
    let element = || LirPlace::Index {
        base: Box::new(row.clone()),
        index: copy_vreg(column),
        stride: 1,
        element: ScalarType::I32,
    };
    let mut blocks = Arena::new();
    blocks.push(LirBlock {
        source: BasicBlockId::from_raw(0),
        statements: Vec::new(),
        terminator: LirTerminator::Goto(LirBlockId::from_raw(1)),
    });
    blocks.push(LirBlock {
        source: BasicBlockId::from_raw(1),
        statements: Vec::new(),
        terminator: LirTerminator::SwitchBool {
            discr: copy_vreg(condition),
            false_target: LirBlockId::from_raw(4),
            true_target: LirBlockId::from_raw(2),
        },
    });
    blocks.push(LirBlock {
        source: BasicBlockId::from_raw(2),
        statements: vec![LirStatement::Assign {
            place: LirPlace::VReg(first),
            rvalue: LirRvalue::Use(copy_place(element())),
        }],
        terminator: LirTerminator::Call {
            callee: SymbolId::from_raw(1),
            args: Vec::new(),
            destination: None,
            target: LirBlockId::from_raw(3),
        },
    });
    blocks.push(LirBlock {
        source: BasicBlockId::from_raw(3),
        statements: vec![LirStatement::Assign {
            place: LirPlace::VReg(out),
            rvalue: LirRvalue::Binary {
                op: MirBinaryOp::Add,
                lhs: copy_vreg(first),
                rhs: copy_place(element()),
                ty: ScalarType::I32,
            },
        }],
        terminator: LirTerminator::Goto(LirBlockId::from_raw(1)),
    });
    blocks.push(LirBlock {
        source: BasicBlockId::from_raw(4),
        statements: Vec::new(),
        terminator: LirTerminator::Return(Some(copy_vreg(out))),
    });
    let mut program = one_block_program(vregs, blocks);

    if let Err(err) = run_lir_cleanup(&mut program) {
        panic!("{err}");
    }

    let preheader = program.functions[0]
        .blocks
        .get(LirBlockId::from_raw(0))
        .expect("preheader");
    assert!(preheader.statements.is_empty());
}

#[test]
fn lir_cleanup_does_not_hoist_mutually_exclusive_row_uses() {
    let mut vregs = Arena::new();
    let base = vregs.push(vreg_ty(
        "base",
        MirType::Pointer {
            pointee: ScalarType::I32,
        },
    ));
    let row_index = vregs.push(vreg("row"));
    let column = vregs.push(vreg("column"));
    let loop_condition = vregs.push(vreg("loop_condition"));
    let arm_condition = vregs.push(vreg("arm_condition"));
    let value = vregs.push(vreg("value"));
    let out = vregs.push(vreg("out"));
    let row = LirPlace::Index {
        base: Box::new(LirPlace::Deref(Box::new(copy_vreg(base)))),
        index: copy_vreg(row_index),
        stride: 500,
        element: ScalarType::I32,
    };
    let element = || LirPlace::Index {
        base: Box::new(row.clone()),
        index: copy_vreg(column),
        stride: 1,
        element: ScalarType::I32,
    };
    let mut blocks = Arena::new();
    blocks.push(LirBlock {
        source: BasicBlockId::from_raw(0),
        statements: Vec::new(),
        terminator: LirTerminator::Goto(LirBlockId::from_raw(1)),
    });
    blocks.push(LirBlock {
        source: BasicBlockId::from_raw(1),
        statements: Vec::new(),
        terminator: LirTerminator::SwitchBool {
            discr: copy_vreg(loop_condition),
            false_target: LirBlockId::from_raw(6),
            true_target: LirBlockId::from_raw(2),
        },
    });
    blocks.push(LirBlock {
        source: BasicBlockId::from_raw(2),
        statements: Vec::new(),
        terminator: LirTerminator::SwitchBool {
            discr: copy_vreg(arm_condition),
            false_target: LirBlockId::from_raw(3),
            true_target: LirBlockId::from_raw(4),
        },
    });
    for source in [3, 4] {
        blocks.push(LirBlock {
            source: BasicBlockId::from_raw(source),
            statements: vec![LirStatement::Assign {
                place: LirPlace::VReg(value),
                rvalue: LirRvalue::Use(copy_place(element())),
            }],
            terminator: LirTerminator::Goto(LirBlockId::from_raw(5)),
        });
    }
    blocks.push(LirBlock {
        source: BasicBlockId::from_raw(5),
        statements: vec![LirStatement::Assign {
            place: LirPlace::VReg(out),
            rvalue: LirRvalue::Binary {
                op: MirBinaryOp::Add,
                lhs: copy_vreg(value),
                rhs: LirOperand::Const(ConstValue::I32(1)),
                ty: ScalarType::I32,
            },
        }],
        terminator: LirTerminator::Goto(LirBlockId::from_raw(1)),
    });
    blocks.push(LirBlock {
        source: BasicBlockId::from_raw(6),
        statements: Vec::new(),
        terminator: LirTerminator::Return(Some(copy_vreg(out))),
    });
    let mut program = one_block_program(vregs, blocks);

    if let Err(err) = run_lir_cleanup(&mut program) {
        panic!("{err}");
    }

    let preheader = program.functions[0]
        .blocks
        .get(LirBlockId::from_raw(0))
        .expect("preheader");
    assert!(preheader.statements.is_empty());
}

#[test]
fn lir_cleanup_does_not_synthesize_loop_row_bases() {
    let mut vregs = Arena::new();
    let base = vregs.push(vreg_ty(
        "base",
        MirType::Pointer {
            pointee: ScalarType::I32,
        },
    ));
    let row_a = vregs.push(vreg("row_a"));
    let row_b = vregs.push(vreg("row_b"));
    let row_c = vregs.push(vreg("row_c"));
    let column = vregs.push(vreg("column"));
    let condition = vregs.push(vreg("condition"));
    let first = vregs.push(vreg("first"));
    let second = vregs.push(vreg("second"));
    let out = vregs.push(vreg("out"));
    let precomputed = vregs.push(vreg_ty(
        "precomputed",
        MirType::Pointer {
            pointee: ScalarType::I32,
        },
    ));
    let row = |row_index| LirPlace::Index {
        base: Box::new(LirPlace::Deref(Box::new(copy_vreg(base)))),
        index: copy_vreg(row_index),
        stride: 500,
        element: ScalarType::I32,
    };
    let element = |row_index| {
        let row = row(row_index);
        LirPlace::Index {
            base: Box::new(row),
            index: copy_vreg(column),
            stride: 1,
            element: ScalarType::I32,
        }
    };
    let mut blocks = Arena::new();
    blocks.push(LirBlock {
        source: BasicBlockId::from_raw(0),
        // Force the block-local pass to fold one newly marked AddressOf into
        // an existing preheader address. The marker must still count against
        // the loop pressure budget after its rvalue becomes a Use.
        statements: vec![LirStatement::Assign {
            place: LirPlace::VReg(precomputed),
            rvalue: LirRvalue::AddressOf(row(row_a)),
        }],
        terminator: LirTerminator::Goto(LirBlockId::from_raw(1)),
    });
    blocks.push(LirBlock {
        source: BasicBlockId::from_raw(1),
        statements: Vec::new(),
        terminator: LirTerminator::SwitchBool {
            discr: copy_vreg(condition),
            false_target: LirBlockId::from_raw(3),
            true_target: LirBlockId::from_raw(2),
        },
    });
    blocks.push(LirBlock {
        source: BasicBlockId::from_raw(2),
        statements: vec![
            LirStatement::Assign {
                place: LirPlace::VReg(first),
                rvalue: LirRvalue::Use(copy_place(element(row_a))),
            },
            LirStatement::Assign {
                place: LirPlace::VReg(second),
                rvalue: LirRvalue::Binary {
                    op: MirBinaryOp::Add,
                    lhs: copy_vreg(first),
                    rhs: copy_place(element(row_b)),
                    ty: ScalarType::I32,
                },
            },
            LirStatement::Assign {
                place: LirPlace::VReg(out),
                rvalue: LirRvalue::Binary {
                    op: MirBinaryOp::Add,
                    lhs: copy_vreg(second),
                    rhs: copy_place(element(row_c)),
                    ty: ScalarType::I32,
                },
            },
        ],
        terminator: LirTerminator::Goto(LirBlockId::from_raw(1)),
    });
    blocks.push(LirBlock {
        source: BasicBlockId::from_raw(3),
        statements: Vec::new(),
        terminator: LirTerminator::Return(Some(copy_vreg(out))),
    });
    let mut program = one_block_program(vregs, blocks);

    if let Err(err) = run_lir_cleanup(&mut program) {
        panic!("{err}");
    }
    let first_vreg_count = program.functions[0].vregs.len();
    assert_eq!(
        count_named_vreg_definitions(&program.functions[0], "loop.index.base"),
        0
    );
    let preheader = program.functions[0]
        .blocks
        .get(LirBlockId::from_raw(0))
        .expect("preheader");
    assert!(!preheader.statements.iter().any(|statement| {
        let LirStatement::Assign {
            place: LirPlace::VReg(vreg),
            rvalue: LirRvalue::Use(_),
        } = statement
        else {
            return false;
        };
        program.functions[0]
            .vregs
            .get(*vreg)
            .and_then(|decl| decl.name.as_deref())
            == Some("loop.index.base")
    }));

    if let Err(err) = run_lir_cleanup(&mut program) {
        panic!("second cleanup failed: {err}");
    }

    assert_eq!(program.functions[0].vregs.len(), first_vreg_count);
    assert_eq!(
        count_named_vreg_definitions(&program.functions[0], "loop.index.base"),
        0
    );
}

#[test]
fn lir_cleanup_keeps_nested_loop_addresses_explicit() {
    let mut vregs = Arena::new();
    let base = vregs.push(vreg_ty(
        "base",
        MirType::Pointer {
            pointee: ScalarType::I32,
        },
    ));
    let outer_row_a = vregs.push(vreg("outer_row_a"));
    let outer_row_b = vregs.push(vreg("outer_row_b"));
    let inner_row = vregs.push(vreg("inner_row"));
    let row_tmp_a = vregs.push(vreg("row_tmp_a"));
    let row_tmp_b = vregs.push(vreg("row_tmp_b"));
    let column = vregs.push(vreg("column"));
    let outer_condition = vregs.push(vreg("outer_condition"));
    let inner_condition = vregs.push(vreg("inner_condition"));
    let inner_value = vregs.push(vreg("inner_value"));
    let first = vregs.push(vreg("first"));
    let combined = vregs.push(vreg("combined"));
    let out = vregs.push(vreg("out"));
    let element = |row_index| {
        let row = LirPlace::Index {
            base: Box::new(LirPlace::Deref(Box::new(copy_vreg(base)))),
            index: copy_vreg(row_index),
            stride: 500,
            element: ScalarType::I32,
        };
        LirPlace::Index {
            base: Box::new(row),
            index: copy_vreg(column),
            stride: 1,
            element: ScalarType::I32,
        }
    };
    let mut blocks = Arena::new();
    blocks.push(LirBlock {
        source: BasicBlockId::from_raw(0),
        statements: Vec::new(),
        terminator: LirTerminator::Goto(LirBlockId::from_raw(1)),
    });
    blocks.push(LirBlock {
        source: BasicBlockId::from_raw(1),
        statements: Vec::new(),
        terminator: LirTerminator::SwitchBool {
            discr: copy_vreg(outer_condition),
            false_target: LirBlockId::from_raw(6),
            true_target: LirBlockId::from_raw(2),
        },
    });
    blocks.push(LirBlock {
        source: BasicBlockId::from_raw(2),
        statements: Vec::new(),
        terminator: LirTerminator::Goto(LirBlockId::from_raw(3)),
    });
    blocks.push(LirBlock {
        source: BasicBlockId::from_raw(3),
        statements: Vec::new(),
        terminator: LirTerminator::SwitchBool {
            discr: copy_vreg(inner_condition),
            false_target: LirBlockId::from_raw(5),
            true_target: LirBlockId::from_raw(4),
        },
    });
    blocks.push(LirBlock {
        source: BasicBlockId::from_raw(4),
        statements: vec![LirStatement::Assign {
            place: LirPlace::VReg(inner_value),
            rvalue: LirRvalue::Use(copy_place(element(inner_row))),
        }],
        terminator: LirTerminator::Goto(LirBlockId::from_raw(3)),
    });
    blocks.push(LirBlock {
        source: BasicBlockId::from_raw(5),
        statements: vec![
            // The first loop-wide scan must reject these copy-defined bases.
            // Block cleanup then exposes two outer-loop candidates, so a
            // second cleanup call exercises the descendant pressure reserve.
            LirStatement::Assign {
                place: LirPlace::VReg(row_tmp_a),
                rvalue: LirRvalue::Use(copy_vreg(outer_row_a)),
            },
            LirStatement::Assign {
                place: LirPlace::VReg(row_tmp_b),
                rvalue: LirRvalue::Use(copy_vreg(outer_row_b)),
            },
            LirStatement::Assign {
                place: LirPlace::VReg(first),
                rvalue: LirRvalue::Use(copy_place(element(row_tmp_a))),
            },
            LirStatement::Assign {
                place: LirPlace::VReg(combined),
                rvalue: LirRvalue::Binary {
                    op: MirBinaryOp::Add,
                    lhs: copy_vreg(first),
                    rhs: copy_vreg(inner_value),
                    ty: ScalarType::I32,
                },
            },
            LirStatement::Assign {
                place: LirPlace::VReg(out),
                rvalue: LirRvalue::Binary {
                    op: MirBinaryOp::Add,
                    lhs: copy_vreg(combined),
                    rhs: copy_place(element(row_tmp_b)),
                    ty: ScalarType::I32,
                },
            },
        ],
        terminator: LirTerminator::Goto(LirBlockId::from_raw(1)),
    });
    blocks.push(LirBlock {
        source: BasicBlockId::from_raw(6),
        statements: Vec::new(),
        terminator: LirTerminator::Return(Some(copy_vreg(out))),
    });
    let mut program = one_block_program(vregs, blocks);

    if let Err(err) = run_lir_cleanup(&mut program) {
        panic!("{err}");
    }
    assert_eq!(
        count_named_vreg_definitions(&program.functions[0], "loop.index.base"),
        0,
        "cleanup must not synthesize hidden loop address temporaries"
    );

    if let Err(err) = run_lir_cleanup(&mut program) {
        panic!("second cleanup failed: {err}");
    }
    assert_eq!(
        count_named_vreg_definitions(&program.functions[0], "loop.index.base"),
        0,
        "repeated cleanup must keep loop addresses explicit"
    );
}

#[test]
fn lir_cleanup_does_not_cache_memory_loaded_row_index() {
    let mut vregs = Arena::new();
    let base = vregs.push(vreg_ty(
        "base",
        MirType::Pointer {
            pointee: ScalarType::I32,
        },
    ));
    let index_address = vregs.push(vreg_ty(
        "index_address",
        MirType::Pointer {
            pointee: ScalarType::I32,
        },
    ));
    let first = vregs.push(vreg("first"));
    let out = vregs.push(vreg("out"));
    let row = LirPlace::Index {
        base: Box::new(LirPlace::Deref(Box::new(copy_vreg(base)))),
        index: copy_place(LirPlace::Deref(Box::new(copy_vreg(index_address)))),
        stride: 500,
        element: ScalarType::I32,
    };
    let element = |column| LirPlace::Index {
        base: Box::new(row.clone()),
        index: LirOperand::Const(ConstValue::I32(column)),
        stride: 1,
        element: ScalarType::I32,
    };
    let mut blocks = Arena::new();
    blocks.push(LirBlock {
        source: BasicBlockId::from_raw(0),
        statements: vec![
            LirStatement::Assign {
                place: LirPlace::VReg(first),
                rvalue: LirRvalue::Use(copy_place(element(0))),
            },
            LirStatement::Store {
                address: copy_vreg(index_address),
                value: LirOperand::Const(ConstValue::I32(1)),
                ty: ScalarType::I32,
            },
            LirStatement::Assign {
                place: LirPlace::VReg(out),
                rvalue: LirRvalue::Binary {
                    op: MirBinaryOp::Add,
                    lhs: copy_vreg(first),
                    rhs: copy_place(element(1)),
                    ty: ScalarType::I32,
                },
            },
        ],
        terminator: LirTerminator::Return(Some(copy_vreg(out))),
    });
    let mut program = one_block_program(vregs, blocks);

    if let Err(err) = run_lir_cleanup(&mut program) {
        panic!("{err}");
    }

    let block = program.functions[0]
        .blocks
        .get(LirBlockId::from_raw(0))
        .expect("entry block");
    assert!(!block.statements.iter().any(|statement| matches!(
        statement,
        LirStatement::Assign {
            rvalue: LirRvalue::AddressOf(_),
            ..
        }
    )));
}

#[test]
fn lir_cleanup_schedules_independent_load_before_alu_use() {
    let mut vregs = Arena::new();
    let addr_a = vregs.push(vreg("addr_a"));
    let addr_b = vregs.push(vreg("addr_b"));
    let loaded_a = vregs.push(vreg("loaded_a"));
    let loaded_b = vregs.push(vreg("loaded_b"));
    let sum = vregs.push(vreg("sum"));
    let out = vregs.push(vreg("out"));
    let mut blocks = Arena::new();
    blocks.push(LirBlock {
        source: BasicBlockId::from_raw(0),
        statements: vec![
            LirStatement::Assign {
                place: LirPlace::VReg(loaded_a),
                rvalue: LirRvalue::Load(LirPlace::Deref(Box::new(copy_vreg(addr_a)))),
            },
            LirStatement::Assign {
                place: LirPlace::VReg(sum),
                rvalue: LirRvalue::Binary {
                    op: MirBinaryOp::Add,
                    lhs: copy_vreg(loaded_a),
                    rhs: LirOperand::Const(ConstValue::I32(1)),
                    ty: ScalarType::I32,
                },
            },
            LirStatement::Assign {
                place: LirPlace::VReg(loaded_b),
                rvalue: LirRvalue::Load(LirPlace::Deref(Box::new(copy_vreg(addr_b)))),
            },
            LirStatement::Assign {
                place: LirPlace::VReg(out),
                rvalue: LirRvalue::Binary {
                    op: MirBinaryOp::Add,
                    lhs: copy_vreg(sum),
                    rhs: copy_vreg(loaded_b),
                    ty: ScalarType::I32,
                },
            },
        ],
        terminator: LirTerminator::Return(Some(copy_vreg(out))),
    });
    let mut program = one_block_program(vregs, blocks);

    if let Err(err) = run_lir_cleanup(&mut program) {
        panic!("{err}");
    }

    let block = program.functions[0]
        .blocks
        .get(starlight_compiler::lir::LirBlockId::from_raw(0))
        .expect("missing block");
    assert_eq!(load_destination(&block.statements[0]), Some(loaded_a));
    assert_eq!(load_destination(&block.statements[1]), Some(loaded_b));
    assert_eq!(assign_destination(&block.statements[2]), Some(sum));
}

#[test]
fn lir_cleanup_does_not_schedule_load_across_consumed_address() {
    let pointer_ty = MirType::Pointer {
        pointee: ScalarType::I32,
    };
    let mut vregs = Arena::new();
    let address = vregs.push(vreg_ty("address", pointer_ty.clone()));
    let consumed = vregs.push(vreg_ty("consumed", pointer_ty));
    let loaded = vregs.push(vreg("loaded"));
    let consume_address = LirStatement::Assign {
        place: LirPlace::VReg(consumed),
        rvalue: LirRvalue::Use(move_vreg(address)),
    };
    let load_after_move = LirStatement::Assign {
        place: LirPlace::VReg(loaded),
        rvalue: LirRvalue::Load(LirPlace::Deref(Box::new(copy_vreg(address)))),
    };
    let mut blocks = Arena::new();
    blocks.push(LirBlock {
        source: BasicBlockId::from_raw(0),
        statements: vec![consume_address.clone(), load_after_move.clone()],
        terminator: LirTerminator::Return(Some(copy_vreg(loaded))),
    });
    let mut program = one_block_program(vregs, blocks);

    if let Err(err) = run_lir_cleanup(&mut program) {
        panic!("{err}");
    }

    let block = program.functions[0]
        .blocks
        .get(LirBlockId::from_raw(0))
        .expect("entry block");
    assert_eq!(block.statements, [consume_address, load_after_move]);
}

#[test]
fn lir_cleanup_does_not_schedule_load_across_partial_binary_operation() {
    for op in [MirBinaryOp::Div, MirBinaryOp::Rem, MirBinaryOp::Shl] {
        let mut vregs = Arena::new();
        let load_address = vregs.push(vreg_ty(
            "load_address",
            MirType::Pointer {
                pointee: ScalarType::I32,
            },
        ));
        let rhs = vregs.push(vreg("rhs"));
        let partial_result = vregs.push(vreg("partial_result"));
        let loaded = vregs.push(vreg("loaded"));
        let mut blocks = Arena::new();
        blocks.push(LirBlock {
            source: BasicBlockId::from_raw(0),
            statements: vec![
                LirStatement::Assign {
                    place: LirPlace::VReg(partial_result),
                    rvalue: LirRvalue::Binary {
                        op,
                        lhs: LirOperand::Const(ConstValue::I32(1)),
                        rhs: copy_vreg(rhs),
                        ty: ScalarType::I32,
                    },
                },
                LirStatement::Assign {
                    place: LirPlace::VReg(loaded),
                    rvalue: LirRvalue::Load(LirPlace::Deref(Box::new(copy_vreg(load_address)))),
                },
            ],
            terminator: LirTerminator::Return(Some(copy_vreg(loaded))),
        });
        let mut program = one_block_program(vregs, blocks);

        if let Err(err) = verify_lir_program(&program) {
            panic!("invalid test fixture: {err}");
        }
        if let Err(err) = run_lir_cleanup(&mut program) {
            panic!("{err}");
        }

        let block = program.functions[0]
            .blocks
            .get(LirBlockId::from_raw(0))
            .expect("entry block");
        assert_eq!(
            assign_destination(&block.statements[0]),
            Some(partial_result),
            "load crossed {op:?}"
        );
        assert_eq!(load_destination(&block.statements[1]), Some(loaded));
    }
}

#[test]
fn lir_cleanup_does_not_schedule_load_across_memory_valued_address() {
    let mut vregs = Arena::new();
    let base = vregs.push(vreg_ty(
        "base",
        MirType::Pointer {
            pointee: ScalarType::I32,
        },
    ));
    let index_address = vregs.push(vreg_ty(
        "index_address",
        MirType::Pointer {
            pointee: ScalarType::I32,
        },
    ));
    let load_address = vregs.push(vreg_ty(
        "load_address",
        MirType::Pointer {
            pointee: ScalarType::I32,
        },
    ));
    let computed_address = vregs.push(vreg_ty(
        "computed_address",
        MirType::Pointer {
            pointee: ScalarType::I32,
        },
    ));
    let loaded = vregs.push(vreg("loaded"));
    let mut blocks = Arena::new();
    blocks.push(LirBlock {
        source: BasicBlockId::from_raw(0),
        statements: vec![
            LirStatement::Assign {
                place: LirPlace::VReg(computed_address),
                rvalue: LirRvalue::AddressOf(LirPlace::Index {
                    base: Box::new(LirPlace::Deref(Box::new(copy_vreg(base)))),
                    index: copy_place(LirPlace::Deref(Box::new(copy_vreg(index_address)))),
                    stride: 1,
                    element: ScalarType::I32,
                }),
            },
            LirStatement::Assign {
                place: LirPlace::VReg(loaded),
                rvalue: LirRvalue::Load(LirPlace::Deref(Box::new(copy_vreg(load_address)))),
            },
        ],
        terminator: LirTerminator::Return(Some(copy_vreg(loaded))),
    });
    let mut program = one_block_program(vregs, blocks);

    if let Err(err) = verify_lir_program(&program) {
        panic!("invalid test fixture: {err}");
    }
    if let Err(err) = run_lir_cleanup(&mut program) {
        panic!("{err}");
    }

    let block = program.functions[0]
        .blocks
        .get(LirBlockId::from_raw(0))
        .expect("entry block");
    assert_eq!(
        assign_destination(&block.statements[0]),
        Some(computed_address)
    );
    assert_eq!(load_destination(&block.statements[1]), Some(loaded));
}

#[test]
fn lir_cleanup_keeps_load_after_address_definition() {
    let mut vregs = Arena::new();
    let base = vregs.push(vreg("base"));
    let addr = vregs.push(vreg("addr"));
    let loaded = vregs.push(vreg("loaded"));
    let out = vregs.push(vreg("out"));
    let mut blocks = Arena::new();
    blocks.push(LirBlock {
        source: BasicBlockId::from_raw(0),
        statements: vec![
            LirStatement::Assign {
                place: LirPlace::VReg(addr),
                rvalue: LirRvalue::AddressOf(LirPlace::Deref(Box::new(copy_vreg(base)))),
            },
            LirStatement::Assign {
                place: LirPlace::VReg(loaded),
                rvalue: LirRvalue::Load(LirPlace::Deref(Box::new(copy_vreg(addr)))),
            },
            LirStatement::Assign {
                place: LirPlace::VReg(out),
                rvalue: LirRvalue::Binary {
                    op: MirBinaryOp::Add,
                    lhs: copy_vreg(loaded),
                    rhs: LirOperand::Const(ConstValue::I32(1)),
                    ty: ScalarType::I32,
                },
            },
        ],
        terminator: LirTerminator::Return(Some(copy_vreg(out))),
    });
    let mut program = one_block_program(vregs, blocks);

    if let Err(err) = run_lir_cleanup(&mut program) {
        panic!("{err}");
    }

    let block = program.functions[0]
        .blocks
        .get(starlight_compiler::lir::LirBlockId::from_raw(0))
        .expect("missing block");
    assert_eq!(assign_destination(&block.statements[0]), Some(addr));
    assert_eq!(load_destination(&block.statements[1]), Some(loaded));
}

#[test]
fn lir_cleanup_keeps_load_after_same_destination_definition() {
    let mut vregs = Arena::new();
    let addr = vregs.push(vreg("addr"));
    let value = vregs.push(vreg("value"));
    let out = vregs.push(vreg("out"));
    let mut blocks = Arena::new();
    blocks.push(LirBlock {
        source: BasicBlockId::from_raw(0),
        statements: vec![
            LirStatement::Assign {
                place: LirPlace::VReg(value),
                rvalue: LirRvalue::Binary {
                    op: MirBinaryOp::Add,
                    lhs: LirOperand::Const(ConstValue::I32(1)),
                    rhs: LirOperand::Const(ConstValue::I32(2)),
                    ty: ScalarType::I32,
                },
            },
            LirStatement::Assign {
                place: LirPlace::VReg(value),
                rvalue: LirRvalue::Load(LirPlace::Deref(Box::new(copy_vreg(addr)))),
            },
            LirStatement::Assign {
                place: LirPlace::VReg(out),
                rvalue: LirRvalue::Binary {
                    op: MirBinaryOp::Add,
                    lhs: copy_vreg(value),
                    rhs: LirOperand::Const(ConstValue::I32(1)),
                    ty: ScalarType::I32,
                },
            },
        ],
        terminator: LirTerminator::Return(Some(copy_vreg(out))),
    });
    let mut program = one_block_program(vregs, blocks);

    if let Err(err) = run_lir_cleanup(&mut program) {
        panic!("{err}");
    }

    let block = program.functions[0]
        .blocks
        .get(starlight_compiler::lir::LirBlockId::from_raw(0))
        .expect("missing block");
    assert_eq!(assign_destination(&block.statements[0]), Some(value));
    assert_eq!(load_destination(&block.statements[1]), Some(value));
}

#[test]
fn optimized_lir_lowers_ssa_phi_constants_on_critical_edges() {
    let dump = optimized_lir_dump(
        r#"
        int main() {
            int x = 0;
            if (getint()) {
                x = 1;
            }
            return x;
        }
        "#,
    );

    assert!(dump.contains("branch "));
    assert!(dump.contains(" = i32:0"));
    assert!(dump.contains(" = i32:1"));
    assert_eq!(dump.matches(" = copy %v").count(), 2);
}

#[test]
fn optimized_lir_lowers_ssa_phi_after_call_edges() {
    let dump = optimized_lir_dump(
        r#"
        int main() {
            int x = 0;
            if (getint()) {
                x = getint();
            }
            return x;
        }
        "#,
    );

    assert!(dump.matches("call getint()").count() >= 2);
    assert!(dump.contains(" = i32:0"));
    assert!(dump.contains(" = copy %v"));
}

#[test]
fn optimized_lir_lowers_loop_phi_swaps_as_parallel_copies() {
    let program = match build_lir(
        r#"
        int main() {
            int a = 1;
            int b = 2;
            int i = 0;
            while (i < 3) {
                int t = a;
                a = b;
                b = t;
                putint(i);
                i = i + 1;
            }
            return a * 10 + b;
        }
        "#,
        CompileOptions { optimize: true },
    ) {
        Ok(program) => program,
        Err(err) => panic!("{err}"),
    };
    let function = &program.functions[0];
    let has_phi_temp = function.blocks.iter().any(|(_, block)| {
        block.statements.iter().any(|statement| {
            let LirStatement::Assign {
                place: LirPlace::VReg(vreg),
                rvalue: LirRvalue::Use(LirOperand::Copy(_)),
            } = statement
            else {
                return false;
            };
            function
                .vregs
                .get(*vreg)
                .map(|decl| decl.source.is_none())
                .unwrap_or(false)
        })
    });

    assert!(has_phi_temp);
}

#[test]
fn optimized_lir_uses_ssa_for_profitable_dominated_cse() {
    let dump = match compile_to_lir_dump(
        r#"
        int main() {
            int a = getint();
            int b = getint();
            int x = a + b;
            if (a) {
                int y = b + a;
                return x + y;
            }
            return x;
        }
        "#,
        CompileOptions { optimize: true },
    ) {
        Ok(dump) => dump,
        Err(err) => panic!("{err}"),
    };
    let add_count = dump.matches("add.i32").count();

    assert_eq!(add_count, 2);
}

#[test]
fn optimized_lir_keeps_distinct_ssa_versions_for_reused_source_local() {
    let dump = match compile_to_lir_dump(
        r#"
        int a[1024];
        int b[1024];

        int main() {
            int n = getint();
            int i = 0;
            while (i < n) {
                a[i] = b[i];
                i = i + 1;
            }
            i = 0;
            while (i < n) {
                a[i] = a[i] + a[i] + 1;
                i = i + 1;
            }
            putarray(n, a);
            return 0;
        }
        "#,
        CompileOptions { optimize: true },
    ) {
        Ok(dump) => dump,
        Err(err) => panic!("{err}"),
    };

    let a_base = dump
        .lines()
        .find(|line| line.contains(" = addr @a[i32:0 * 1].i32"))
        .and_then(|line| line.trim().split(" = ").next())
        .unwrap_or("");
    assert_eq!(dump.matches(" = addr @a[i32:0 * 1].i32").count(), 1);
    assert!(!a_base.is_empty());
    assert!(dump.contains(&format!(" = copy {a_base}")));
}

#[test]
fn optimized_lir_does_not_apply_generic_unroll_to_memory_loops() {
    let dump = match compile_to_lir_dump(
        r#"
        int a[16];

        int main() {
            int n = getint();
            int i = 0;
            while (i < n) {
                a[i] = i;
                i = i + 1;
            }
            return a[0];
        }
        "#,
        CompileOptions { optimize: true },
    ) {
        Ok(dump) => dump,
        Err(err) => panic!("{err}"),
    };

    assert!(!dump.contains(".unroll."));
}

#[test]
fn builds_lir_for_all_functional_cases() {
    let handle = match std::thread::Builder::new()
        .name("lir-functional-cases".to_string())
        .stack_size(64 * 1024 * 1024)
        .spawn(builds_lir_for_all_functional_cases_inner)
    {
        Ok(handle) => handle,
        Err(err) => panic!("failed to spawn LIR functional test thread: {err}"),
    };
    match handle.join() {
        Ok(()) => {}
        Err(_) => panic!("LIR functional test thread panicked"),
    }
}

fn vreg(name: &str) -> VRegDecl {
    vreg_ty(name, MirType::I32)
}

fn vreg_ty(name: &str, ty: MirType) -> VRegDecl {
    VRegDecl {
        name: Some(name.to_string()),
        ty,
        kind: LocalKind::Temp,
        source: None,
        memory_object: None,
    }
}

fn copy_vreg(vreg: starlight_compiler::lir::VRegId) -> LirOperand {
    LirOperand::Copy(Box::new(LirPlace::VReg(vreg)))
}

fn move_vreg(vreg: starlight_compiler::lir::VRegId) -> LirOperand {
    LirOperand::Move(Box::new(LirPlace::VReg(vreg)))
}

fn copy_place(place: LirPlace) -> LirOperand {
    LirOperand::Copy(Box::new(place))
}

fn count_named_vreg_definitions(function: &LirFunction, name: &str) -> usize {
    function
        .blocks
        .iter()
        .flat_map(|(_, block)| &block.statements)
        .filter(|statement| {
            let LirStatement::Assign {
                place: LirPlace::VReg(vreg),
                ..
            } = statement
            else {
                return false;
            };
            function
                .vregs
                .get(*vreg)
                .and_then(|decl| decl.name.as_deref())
                == Some(name)
        })
        .count()
}

fn assign_destination(statement: &LirStatement) -> Option<starlight_compiler::lir::VRegId> {
    match statement {
        LirStatement::Assign {
            place: LirPlace::VReg(vreg),
            ..
        } => Some(*vreg),
        LirStatement::Assign { .. }
        | LirStatement::Store { .. }
        | LirStatement::StorePointer { .. }
        | LirStatement::ZeroInit { .. } => None,
    }
}

fn load_destination(statement: &LirStatement) -> Option<starlight_compiler::lir::VRegId> {
    match statement {
        LirStatement::Assign {
            place: LirPlace::VReg(vreg),
            rvalue: LirRvalue::Load(_),
        } => Some(*vreg),
        LirStatement::Assign { .. }
        | LirStatement::Store { .. }
        | LirStatement::StorePointer { .. }
        | LirStatement::ZeroInit { .. } => None,
    }
}

fn one_block_program(vregs: Arena<VRegDecl>, blocks: Arena<LirBlock>) -> LirProgram {
    LirProgram {
        symbols: SymbolTable::new(),
        globals: Vec::new(),
        functions: vec![LirFunction {
            symbol: SymbolId::from_raw(0),
            sig: FunctionSig {
                ret: HirType::I32,
                params: Vec::new(),
            },
            vregs,
            frame_objects: Arena::new(),
            blocks,
            entry: starlight_compiler::lir::LirBlockId::from_raw(0),
        }],
    }
}

fn builds_lir_for_all_functional_cases_inner() {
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
        if let Err(err) = build_lir(&source, CompileOptions { optimize: true }) {
            panic!("LIR build failed for '{}': {err}", path.display());
        }
        checked += 1;
    }
    assert!(checked > 0);
}
