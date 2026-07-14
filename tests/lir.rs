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
fn lir_cleanup_hoists_repeated_index_row_bases() {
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
    let dst = vregs.push(vreg("dst"));
    let row = LirPlace::Index {
        base: Box::new(LirPlace::Deref(Box::new(copy_vreg(base)))),
        index: copy_vreg(row_index),
        stride: 500,
        element: ScalarType::I32,
    };
    let lhs = LirPlace::Index {
        base: Box::new(row.clone()),
        index: copy_vreg(col_a),
        stride: 1,
        element: ScalarType::I32,
    };
    let rhs = LirPlace::Index {
        base: Box::new(row.clone()),
        index: copy_vreg(col_b),
        stride: 1,
        element: ScalarType::I32,
    };
    let mut blocks = Arena::new();
    blocks.push(LirBlock {
        source: BasicBlockId::from_raw(0),
        statements: vec![LirStatement::Assign {
            place: LirPlace::VReg(dst),
            rvalue: LirRvalue::Binary {
                op: MirBinaryOp::Add,
                lhs: copy_place(lhs),
                rhs: copy_place(rhs),
                ty: ScalarType::I32,
            },
        }],
        terminator: LirTerminator::Return(Some(copy_vreg(dst))),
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
    let LirStatement::Assign {
        place: LirPlace::VReg(row_addr),
        rvalue: LirRvalue::AddressOf(hoisted_row),
    } = &block.statements[0]
    else {
        panic!("expected hoisted row address");
    };
    assert_eq!(hoisted_row, &row);
    assert_eq!(
        program.functions[0]
            .vregs
            .get(*row_addr)
            .map(|vreg| vreg.ty),
        Some(MirType::Pointer {
            pointee: ScalarType::I32,
        })
    );
    let LirStatement::Assign {
        rvalue: LirRvalue::Binary { lhs, rhs, .. },
        ..
    } = &block.statements[1]
    else {
        panic!("expected rewritten binary");
    };
    assert_index_uses_row_addr(lhs, *row_addr);
    assert_index_uses_row_addr(rhs, *row_addr);
}

#[test]
fn lir_cleanup_reuses_index_row_base_across_block_statements() {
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
    let col_c = vregs.push(vreg("col_c"));
    let first = vregs.push(vreg("first"));
    let second = vregs.push(vreg("second"));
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
                place: LirPlace::VReg(second),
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
            LirStatement::Assign {
                place: LirPlace::VReg(out),
                rvalue: LirRvalue::Binary {
                    op: MirBinaryOp::Add,
                    lhs: copy_vreg(second),
                    rhs: copy_place(LirPlace::Index {
                        base: Box::new(row.clone()),
                        index: copy_vreg(col_c),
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
    assert_eq!(block.statements.len(), 4);
    let LirStatement::Assign {
        place: LirPlace::VReg(row_addr),
        rvalue: LirRvalue::AddressOf(hoisted_row),
    } = &block.statements[0]
    else {
        panic!("expected hoisted row address");
    };
    assert_eq!(hoisted_row, &row);
    for statement in &block.statements[1..] {
        let LirStatement::Assign {
            rvalue: LirRvalue::Binary { lhs, rhs, .. },
            ..
        } = statement
        else {
            panic!("expected rewritten binary");
        };
        if matches!(lhs, LirOperand::Copy(place) if matches!(place.as_ref(), LirPlace::Index { .. }))
        {
            assert_index_uses_row_addr(lhs, *row_addr);
        }
        if matches!(rhs, LirOperand::Copy(place) if matches!(place.as_ref(), LirPlace::Index { .. }))
        {
            assert_index_uses_row_addr(rhs, *row_addr);
        }
    }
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
fn lir_cleanup_hoists_loop_invariant_row_base_to_preheader() {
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
    if let Err(err) = verify_lir_program(&program) {
        panic!("{err}");
    }

    let function = &program.functions[0];
    let preheader = function.blocks.get(LirBlockId::from_raw(0));
    let Some(preheader) = preheader else {
        panic!("missing preheader");
    };
    let [
        LirStatement::Assign {
            place: LirPlace::VReg(row_addr),
            rvalue: LirRvalue::AddressOf(hoisted),
        },
    ] = preheader.statements.as_slice()
    else {
        panic!("expected one preheader row address");
    };
    assert_eq!(hoisted, &row);

    let first_block = function
        .blocks
        .get(LirBlockId::from_raw(2))
        .expect("first use block");
    let LirStatement::Assign {
        rvalue: LirRvalue::Use(first_operand),
        ..
    } = &first_block.statements[0]
    else {
        panic!("expected first indexed use");
    };
    assert_index_uses_row_addr(first_operand, *row_addr);

    let latch = function.blocks.get(LirBlockId::from_raw(3)).expect("latch");
    let LirStatement::Assign {
        rvalue: LirRvalue::Binary { rhs, .. },
        ..
    } = &latch.statements[0]
    else {
        panic!("expected second indexed use");
    };
    assert_index_uses_row_addr(rhs, *row_addr);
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
fn lir_cleanup_caps_simultaneous_loop_row_bases() {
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
        2
    );
    let preheader = program.functions[0]
        .blocks
        .get(LirBlockId::from_raw(0))
        .expect("preheader");
    assert!(preheader.statements.iter().any(|statement| {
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
        2
    );
}

#[test]
fn lir_cleanup_reserves_existing_nested_loop_base_pressure() {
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
        1,
        "the first cleanup should only hoist the already-visible inner base"
    );

    if let Err(err) = run_lir_cleanup(&mut program) {
        panic!("second cleanup failed: {err}");
    }
    assert_eq!(
        count_named_vreg_definitions(&program.functions[0], "loop.index.base"),
        2,
        "the outer loop must reserve pressure for the existing nested base"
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
    }
}

fn copy_vreg(vreg: starlight_compiler::lir::VRegId) -> LirOperand {
    LirOperand::Copy(Box::new(LirPlace::VReg(vreg)))
}

fn copy_place(place: LirPlace) -> LirOperand {
    LirOperand::Copy(Box::new(place))
}

fn assert_index_uses_row_addr(operand: &LirOperand, row_addr: starlight_compiler::lir::VRegId) {
    let LirOperand::Copy(place) = operand else {
        panic!("expected copy operand");
    };
    let LirPlace::Index { base, .. } = place.as_ref() else {
        panic!("expected index place");
    };
    let LirPlace::Deref(address) = base.as_ref() else {
        panic!("expected cached row address deref");
    };
    assert_eq!(address.as_ref(), &copy_vreg(row_addr));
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
