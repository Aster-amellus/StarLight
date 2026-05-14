use starlight_compiler::collection::Arena;
use starlight_compiler::hir::{
    ConstValue, FunctionSig, HirType, ScalarType, SymbolId, SymbolTable,
};
use starlight_compiler::mir::{
    BasicBlock, BasicBlockId, LocalDecl, LocalKind, MirFunction, MirProgram, MirType, Operand,
    Place, Rvalue, Statement, Terminator,
};
use starlight_compiler::ssa::{build_ssa as build_ssa_program, dump_ssa, optimize_ssa};
use starlight_compiler::{CompileOptions, build_ssa, compile_to_ssa_dump_with_options};

fn ssa_dump(source: &str) -> String {
    match compile_to_ssa_dump_with_options(source, CompileOptions::default()) {
        Ok(dump) => dump,
        Err(err) => panic!("{err}"),
    }
}

fn optimized_ssa_dump(source: &str) -> String {
    match compile_to_ssa_dump_with_options(source, CompileOptions { optimize: true }) {
        Ok(dump) => dump,
        Err(err) => panic!("{err}"),
    }
}

fn ssa_optimized_without_mir_o1_dump(source: &str) -> String {
    let mut program = match build_ssa(source) {
        Ok(program) => program,
        Err(err) => panic!("{err}"),
    };
    optimize_ssa(&mut program);
    dump_ssa(&program)
}

#[test]
fn dumps_minimal_main_ssa() {
    let dump = ssa_dump("int main(){ return 0; }");
    assert!(dump.contains("ssa module"));
    assert!(dump.contains("ssa fn main() -> i32"));
    assert!(dump.contains("return i32:0"));
}

#[test]
fn inserts_phi_for_scalar_join() {
    let dump = ssa_dump(
        r#"
        int main() {
            int x = 0;
            if (getint()) {
                x = 1;
            } else {
                x = 2;
            }
            return x;
        }
        "#,
    );
    assert!(dump.contains(" = phi "));
    assert!(dump.contains("return $"));
}

#[test]
fn keeps_arrays_as_places_and_promotes_scalar_index() {
    let dump = ssa_dump(
        r#"
        int main() {
            int a[4] = {1, 2};
            int i = 1;
            return a[i];
        }
        "#,
    );
    assert!(dump.contains("zero_init.i32 %"));
    assert!(dump.contains("[$"));
}

#[test]
fn optimized_ssa_eliminates_trivial_phi_and_folds_return() {
    let dump = optimized_ssa_dump(
        r#"
        int main() {
            int x = 0;
            if (getint()) {
                x = 7;
            } else {
                x = 7;
            }
            return x;
        }
        "#,
    );
    assert!(!dump.contains(" = phi "));
    assert!(dump.contains("return i32:7"));
}

#[test]
fn optimized_ssa_reuses_repeated_scalar_expression() {
    let dump = optimized_ssa_dump(
        r#"
        int main() {
            int a = getint();
            int b = getint();
            int x = a + b;
            int y = b + a;
            return x + y;
        }
        "#,
    );
    let add_count = dump.matches("add.i32").count();
    assert_eq!(add_count, 2);
}

#[test]
fn optimized_ssa_reuses_dominated_scalar_expression() {
    let dump = ssa_optimized_without_mir_o1_dump(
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
    );
    let add_count = dump.matches("add.i32").count();

    assert_eq!(add_count, 2);
}

#[test]
fn optimized_ssa_keeps_block_local_place_cse() {
    let dump = ssa_optimized_without_mir_o1_dump(
        r#"
        int g;
        int main() {
            int x = g + 1;
            int y = g + 1;
            return x + y;
        }
        "#,
    );
    let add_count = dump.matches("add.i32").count();

    assert_eq!(add_count, 2);
}

#[test]
fn optimized_ssa_does_not_reuse_global_expression_across_global_write() {
    let dump = ssa_optimized_without_mir_o1_dump(
        r#"
        int g;
        int main() {
            g = 1;
            int x = g + 1;
            g = 5;
            int y = g + 1;
            return x * 10 + y;
        }
        "#,
    );
    let global_add_count = dump.matches("add.i32 copy @g, i32:1").count();

    assert_eq!(global_add_count, 2);
}

#[test]
fn optimized_ssa_promotes_non_escaping_scalar_address_store() {
    let mut locals = Arena::new();
    let x = locals.push(LocalDecl {
        name: Some("x".to_string()),
        ty: MirType::I32,
        object: None,
        kind: LocalKind::Source,
    });
    let p = locals.push(LocalDecl {
        name: Some("p".to_string()),
        ty: MirType::Pointer {
            pointee: ScalarType::I32,
        },
        object: None,
        kind: LocalKind::Temp,
    });
    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(p),
                rvalue: Rvalue::AddressOf(Place::Local(x)),
            },
            Statement::Store {
                address: Operand::Copy(Box::new(Place::Local(p))),
                value: Operand::Const(ConstValue::I32(7)),
                ty: ScalarType::I32,
            },
        ],
        terminator: Terminator::Return(Some(Operand::Copy(Box::new(Place::Local(x))))),
    });
    let mut program = match build_ssa_program(&MirProgram {
        symbols: SymbolTable::new(),
        globals: Vec::new(),
        functions: vec![MirFunction {
            symbol: SymbolId::from_raw(0),
            sig: FunctionSig {
                params: Vec::new(),
                ret: HirType::I32,
            },
            locals,
            blocks,
            entry: BasicBlockId::from_raw(0),
        }],
    }) {
        Ok(program) => program,
        Err(err) => panic!("{err}"),
    };

    optimize_ssa(&mut program);
    let dump = dump_ssa(&program);

    assert!(!dump.contains("store.i32"));
    assert!(dump.contains("return i32:7"));
}

#[test]
fn optimized_ssa_removes_dead_scalar_assignments() {
    let dump = ssa_optimized_without_mir_o1_dump(
        r#"
        int main() {
            int a = getint();
            int y = (a + 1) * (a + 2);
            return a;
        }
        "#,
    );

    assert!(!dump.contains("mul.i32"));
    assert!(!dump.contains("add.i32"));
}

#[test]
fn builds_ssa_for_all_functional_cases() {
    let handle = match std::thread::Builder::new()
        .name("ssa-functional-cases".to_string())
        .stack_size(64 * 1024 * 1024)
        .spawn(builds_ssa_for_all_functional_cases_inner)
    {
        Ok(handle) => handle,
        Err(err) => panic!("failed to spawn SSA functional test thread: {err}"),
    };
    match handle.join() {
        Ok(()) => {}
        Err(_) => panic!("SSA functional test thread panicked"),
    }
}

fn builds_ssa_for_all_functional_cases_inner() {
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
        if let Err(err) = build_ssa(&source) {
            panic!("SSA build failed for '{}': {err}", path.display());
        }
        checked += 1;
    }
    assert!(checked > 0);
}
