use starlight_compiler::collection::Arena;
use starlight_compiler::hir::{
    ConstValue, FunctionSig, HirType, ScalarType, SymbolId, SymbolTable,
};
use starlight_compiler::lir::{
    LirBlock, LirFunction, LirOperand, LirPlace, LirProgram, LirRvalue, LirStatement,
    LirTerminator, VRegDecl, estimate_ssa_lir_profitability, run_lir_cleanup,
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
    assert!(dump.matches(" ; from bb1:").count() >= 2);
    assert!(dump.contains(" = i32:0"));
    assert!(dump.contains(" = i32:1"));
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
    VRegDecl {
        name: Some(name.to_string()),
        ty: MirType::I32,
        kind: LocalKind::Temp,
        source: None,
    }
}

fn copy_vreg(vreg: starlight_compiler::lir::VRegId) -> LirOperand {
    LirOperand::Copy(Box::new(LirPlace::VReg(vreg)))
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
