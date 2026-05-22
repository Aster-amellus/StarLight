#![allow(clippy::expect_used, clippy::unwrap_used)]

use starlight_compiler::collection::Arena;
use starlight_compiler::hir::{
    ConstValue, FunctionSig, HirType, ScalarType, SymbolId, SymbolTable,
};
use starlight_compiler::lir::{
    LirBlock, LirFunction, LirOperand, LirPlace, LirProgram, LirRvalue, LirStatement,
    LirTerminator, SsaLirProfitability, SsaLirSelectionKind, VRegDecl,
    estimate_ssa_lir_profitability, run_lir_cleanup,
};
use starlight_compiler::mir::{BasicBlockId, LocalKind, MirBinaryOp, MirType};
use starlight_compiler::{
    CompileOptions, build_lir, build_lir_via_ssa, build_ssa_with_options, compile_to_lir_dump,
    compile_to_lir_dump_via_ssa,
};

fn lir_dump(source: &str) -> String {
    match compile_to_lir_dump(source, CompileOptions::default()) {
        Ok(dump) => dump,
        Err(err) => panic!("{err}"),
    }
}

fn optimized_lir_dump(source: &str) -> String {
    match compile_to_lir_dump_via_ssa(source, CompileOptions { optimize: true }) {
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
fn lir_cleanup_simplifies_i32_identity_chains() {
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
    assert!(block.statements.is_empty());
    assert_eq!(block.terminator, LirTerminator::Return(Some(copy_vreg(a))));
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
fn lir_cleanup_eliminates_repeated_commutative_binary() {
    let mut vregs = Arena::new();
    let a = vregs.push(vreg("a"));
    let b = vregs.push(vreg("b"));
    let c = vregs.push(vreg("c"));
    let d = vregs.push(vreg("d"));
    let mut blocks = Arena::new();
    blocks.push(LirBlock {
        source: BasicBlockId::from_raw(0),
        statements: vec![
            LirStatement::Assign {
                place: LirPlace::VReg(c),
                rvalue: LirRvalue::Binary {
                    op: MirBinaryOp::Add,
                    lhs: copy_vreg(a),
                    rhs: copy_vreg(b),
                    ty: ScalarType::I32,
                },
            },
            LirStatement::Assign {
                place: LirPlace::VReg(d),
                rvalue: LirRvalue::Binary {
                    op: MirBinaryOp::Add,
                    lhs: copy_vreg(b),
                    rhs: copy_vreg(a),
                    ty: ScalarType::I32,
                },
            },
        ],
        terminator: LirTerminator::Return(Some(copy_vreg(d))),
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
    assert_eq!(block.statements.len(), 1);
    assert_eq!(block.terminator, LirTerminator::Return(Some(copy_vreg(c))));
}

#[test]
fn lir_cleanup_kills_global_dependent_cse_after_global_write() {
    let mut vregs = Arena::new();
    let first = vregs.push(vreg("first"));
    let second = vregs.push(vreg("second"));
    let global = SymbolId::from_raw(1);
    let mut blocks = Arena::new();
    blocks.push(LirBlock {
        source: BasicBlockId::from_raw(0),
        statements: vec![
            LirStatement::Assign {
                place: LirPlace::VReg(first),
                rvalue: LirRvalue::Binary {
                    op: MirBinaryOp::Add,
                    lhs: copy_place(LirPlace::Global(global)),
                    rhs: LirOperand::Const(ConstValue::I32(1)),
                    ty: ScalarType::I32,
                },
            },
            LirStatement::Assign {
                place: LirPlace::Global(global),
                rvalue: LirRvalue::Use(LirOperand::Const(ConstValue::I32(5))),
            },
            LirStatement::Assign {
                place: LirPlace::VReg(second),
                rvalue: LirRvalue::Binary {
                    op: MirBinaryOp::Add,
                    lhs: copy_place(LirPlace::Global(global)),
                    rhs: LirOperand::Const(ConstValue::I32(1)),
                    ty: ScalarType::I32,
                },
            },
        ],
        terminator: LirTerminator::Return(Some(copy_vreg(second))),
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
    assert_eq!(
        block.terminator,
        LirTerminator::Return(Some(copy_vreg(second)))
    );
    assert!(matches!(
        block.statements[1],
        LirStatement::Assign {
            place: LirPlace::VReg(vreg),
            rvalue: LirRvalue::Binary { .. },
        } if vreg == second
    ));
}

#[test]
fn lir_cleanup_keeps_vreg_cse_across_memory_store() {
    let mut vregs = Arena::new();
    let a = vregs.push(vreg("a"));
    let b = vregs.push(vreg("b"));
    let c = vregs.push(vreg("c"));
    let d = vregs.push(vreg("d"));
    let ptr = vregs.push(vreg_ty(
        "ptr",
        MirType::Pointer {
            pointee: ScalarType::I32,
        },
    ));
    let mut blocks = Arena::new();
    blocks.push(LirBlock {
        source: BasicBlockId::from_raw(0),
        statements: vec![
            LirStatement::Assign {
                place: LirPlace::VReg(c),
                rvalue: LirRvalue::Binary {
                    op: MirBinaryOp::Add,
                    lhs: copy_vreg(a),
                    rhs: copy_vreg(b),
                    ty: ScalarType::I32,
                },
            },
            LirStatement::Store {
                address: copy_vreg(ptr),
                value: copy_vreg(a),
                ty: ScalarType::I32,
            },
            LirStatement::Assign {
                place: LirPlace::VReg(d),
                rvalue: LirRvalue::Binary {
                    op: MirBinaryOp::Add,
                    lhs: copy_vreg(b),
                    rhs: copy_vreg(a),
                    ty: ScalarType::I32,
                },
            },
        ],
        terminator: LirTerminator::Return(Some(copy_vreg(d))),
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
    assert!(matches!(block.statements[1], LirStatement::Store { .. }));
    assert_eq!(block.terminator, LirTerminator::Return(Some(copy_vreg(c))));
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
    let program = match build_lir_via_ssa(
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
fn ssa_lir_profitability_accepts_low_phi_functions() {
    let program = match build_ssa_with_options(
        "int main(){ int a = 1; int b = 2; return a + b; }",
        CompileOptions { optimize: true },
    ) {
        Ok(program) => program,
        Err(err) => panic!("{err}"),
    };
    let estimate = estimate_ssa_lir_profitability(&program.functions[0]);

    assert_eq!(estimate.phi_copy_count, 0);
    assert!(estimate.should_lower_via_ssa());
}

#[test]
fn ssa_lir_profitability_rejects_loop_phi_copy_pressure() {
    let program = match build_ssa_with_options(
        r#"
        int main() {
            int n = getint();
            int a = 1;
            int b = 2;
            int c = 3;
            int d = 4;
            int e = 5;
            int i = 0;
            while (i < n) {
                int t = a;
                a = b;
                b = c;
                c = d;
                d = e;
                e = t;
                i = i + 1;
            }
            return a + b + c + d + e;
        }
        "#,
        CompileOptions { optimize: true },
    ) {
        Ok(program) => program,
        Err(err) => panic!("{err}"),
    };
    let estimate = estimate_ssa_lir_profitability(&program.functions[0]);

    assert!(estimate.loop_phi_copy_count > 4);
    assert!(!estimate.should_lower_via_ssa());
}

#[test]
fn ssa_lir_profitability_accepts_clear_cost_win_after_phi_pressure() {
    let direct = many_statement_lir(MirBinaryOp::Add, 64);
    let ssa = empty_lir();
    let estimate = SsaLirProfitability {
        block_count: 3,
        phi_count: 8,
        phi_copy_count: 24,
        loop_phi_copy_count: 12,
        estimated_edge_copy_cost: 40,
    };

    assert!(estimate.should_lower_via_ssa_with_lir_cost(&direct, &ssa));
}

#[test]
fn ssa_lir_profitability_rejects_expensive_ssa_path() {
    let direct = empty_lir();
    let ssa = one_statement_lir(MirBinaryOp::Add);
    let estimate = SsaLirProfitability {
        block_count: 3,
        phi_count: 8,
        phi_copy_count: 24,
        loop_phi_copy_count: 12,
        estimated_edge_copy_cost: 40,
    };

    assert!(!estimate.should_lower_via_ssa_with_lir_cost(&direct, &ssa));
}

#[test]
fn ssa_lir_selection_reports_costs_and_decision() {
    let direct = many_statement_lir(MirBinaryOp::Add, 8);
    let ssa = empty_lir();
    let estimate = SsaLirProfitability {
        block_count: 2,
        phi_count: 1,
        phi_copy_count: 4,
        loop_phi_copy_count: 2,
        estimated_edge_copy_cost: 6,
    };

    let selection = estimate.select_with_lir_cost(&direct, &ssa);

    assert_eq!(
        selection.direct_cost,
        starlight_compiler::lir::lower_ssa::estimate_lir_function_cost(&direct)
    );
    assert_eq!(
        selection.ssa_cost,
        starlight_compiler::lir::lower_ssa::estimate_lir_function_cost(&ssa)
    );
    assert_eq!(selection.pressure_penalty, 10);
    assert_eq!(selection.selected, SsaLirSelectionKind::Ssa);
    assert!(selection.uses_ssa());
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
    let dump = match compile_to_lir_dump_via_ssa(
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

fn empty_lir() -> LirFunction {
    let mut blocks = Arena::new();
    blocks.push(LirBlock {
        source: BasicBlockId::from_raw(0),
        statements: Vec::new(),
        terminator: LirTerminator::Return(Some(LirOperand::Const(ConstValue::I32(0)))),
    });
    LirFunction {
        symbol: SymbolId::from_raw(0),
        sig: FunctionSig {
            ret: HirType::I32,
            params: Vec::new(),
        },
        vregs: Arena::new(),
        frame_objects: Arena::new(),
        blocks,
        entry: starlight_compiler::lir::LirBlockId::from_raw(0),
    }
}

fn one_statement_lir(op: MirBinaryOp) -> LirFunction {
    many_statement_lir(op, 1)
}

fn many_statement_lir(op: MirBinaryOp, count: usize) -> LirFunction {
    let mut vregs = Arena::new();
    let a = vregs.push(vreg("a"));
    let b = vregs.push(vreg("b"));
    let out = vregs.push(vreg("out"));
    let mut blocks = Arena::new();
    blocks.push(LirBlock {
        source: BasicBlockId::from_raw(0),
        statements: (0..count)
            .map(|_| LirStatement::Assign {
                place: LirPlace::VReg(out),
                rvalue: LirRvalue::Binary {
                    op,
                    lhs: copy_vreg(a),
                    rhs: copy_vreg(b),
                    ty: ScalarType::I32,
                },
            })
            .collect(),
        terminator: LirTerminator::Return(Some(copy_vreg(out))),
    });
    one_block_program(vregs, blocks).functions.remove(0)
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
