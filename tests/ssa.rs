use starlight_compiler::collection::Arena;
use starlight_compiler::hir::{
    ConstValue, FunctionSig, GlobalInit, HirType, ParamSig, ScalarType, SymbolId, SymbolTable,
};
use starlight_compiler::mir::ssa::{
    MAX_SSA_OPT_ROUNDS, MirSsaBlockId, MirSsaOperand, MirSsaPassDebugOptions, MirSsaPhiKind,
    MirSsaProgram, MirSsaRvalue, MirSsaStatement, MirSsaTerminator, build_ssa as build_ssa_program,
    dump_ssa, optimize_ssa, optimize_ssa_with_debug, verify_mir_ssa_lcssa, verify_mir_ssa_program,
};
use starlight_compiler::mir::{
    BasicBlock, BasicBlockId, LocalDecl, LocalKind, MirFunction, MirGlobal, MirProgram, MirType,
    Operand, Place, Rvalue, Statement, SwitchIntCase, Terminator,
};
use starlight_compiler::{
    CompileOptions, CompilerDebugOptions, build_ssa, build_ssa_with_debug,
    compile_to_ssa_dump_with_options,
};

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
fn ssa_verifier_rejects_invalid_block_target() {
    let mut program = match build_ssa("int main(){ return 0; }") {
        Ok(program) => program,
        Err(err) => panic!("{err}"),
    };
    let function = &mut program.functions[0];
    let entry = function.entry;
    let block = function.blocks.get_mut(entry).expect("entry block");
    block.terminator = MirSsaTerminator::Goto(MirSsaBlockId::from_raw(99));

    let err = verify_mir_ssa_program(&program).expect_err("invalid target must fail");
    assert!(err.to_string().contains("target bb99 is invalid"));
}

#[test]
fn ssa_verifier_rejects_non_dominating_branch_definition() {
    let mut program = match build_ssa(
        r#"
        int main() {
            int x;
            if (getint()) {
                x = 1;
            } else {
                x = 2;
            }
            return x;
        }
        "#,
    ) {
        Ok(program) => program,
        Err(err) => panic!("{err}"),
    };
    let branch_value = {
        let function = &program.functions[0];
        function
            .blocks
            .iter()
            .flat_map(|(_, block)| &block.statements)
            .find_map(|statement| match statement {
                MirSsaStatement::Assign { dst, .. }
                    if function
                        .values
                        .get(*dst)
                        .and_then(|value| value.name.as_deref())
                        == Some("x") =>
                {
                    Some(*dst)
                }
                _ => None,
            })
            .unwrap_or_else(|| panic!("missing branch definition of x"))
    };
    let return_block = program.functions[0]
        .blocks
        .iter_mut()
        .find_map(|(_, block)| {
            matches!(block.terminator, MirSsaTerminator::Return(_)).then_some(block)
        })
        .unwrap_or_else(|| panic!("missing return block"));
    return_block.terminator = MirSsaTerminator::Return(Some(MirSsaOperand::Value(branch_value)));

    let error =
        verify_mir_ssa_program(&program).expect_err("branch-local definition must not reach merge");
    assert!(error.to_string().contains("does not dominate its use"));
}

#[test]
fn ssa_verifier_rejects_same_block_use_before_definition() {
    let mut program = match build_ssa(
        r#"
        int main() {
            int x = 1;
            int y = x + 1;
            return y;
        }
        "#,
    ) {
        Ok(program) => program,
        Err(err) => panic!("{err}"),
    };
    let function = &mut program.functions[0];
    let entry = function
        .blocks
        .get_mut(function.entry)
        .unwrap_or_else(|| panic!("missing entry block"));
    let [x_index, y_index] = ["x", "y"].map(|name| {
        entry
            .statements
            .iter()
            .position(|statement| match statement {
                MirSsaStatement::Assign { dst, .. } => {
                    function
                        .values
                        .get(*dst)
                        .and_then(|value| value.name.as_deref())
                        == Some(name)
                }
                _ => false,
            })
            .unwrap_or_else(|| panic!("missing definition of {name}"))
    });
    entry.statements.swap(x_index, y_index);

    let error =
        verify_mir_ssa_program(&program).expect_err("same-block use must follow its definition");
    assert!(error.to_string().contains("does not dominate its use"));
}

#[test]
fn ssa_verifier_rejects_phi_value_from_the_wrong_incoming_edge() {
    let mut program = match build_ssa(
        r#"
        int main() {
            int x;
            if (getint()) {
                x = 1;
            } else {
                x = 2;
            }
            return x;
        }
        "#,
    ) {
        Ok(program) => program,
        Err(err) => panic!("{err}"),
    };
    let (merge, first_predecessor, other_value) = {
        let function = &program.functions[0];
        let (merge, phi) = function
            .blocks
            .iter()
            .find_map(|(block_id, block)| block.phis.first().map(|phi| (block_id, phi)))
            .unwrap_or_else(|| panic!("missing merge phi"));
        let [first, second] = phi.incomings.as_slice() else {
            panic!("merge phi must have two incomings");
        };
        let other_value = function
            .blocks
            .get(second.block)
            .and_then(|block| {
                block
                    .statements
                    .iter()
                    .find_map(|statement| match statement {
                        MirSsaStatement::Assign { dst, .. }
                            if function
                                .values
                                .get(*dst)
                                .and_then(|value| value.name.as_deref())
                                == Some("x") =>
                        {
                            Some(*dst)
                        }
                        _ => None,
                    })
            })
            .unwrap_or_else(|| panic!("missing other-branch definition"));
        (merge, first.block, other_value)
    };
    let phi = program.functions[0]
        .blocks
        .get_mut(merge)
        .and_then(|block| block.phis.first_mut())
        .unwrap_or_else(|| panic!("missing mutable merge phi"));
    let incoming = phi
        .incomings
        .iter_mut()
        .find(|incoming| incoming.block == first_predecessor)
        .unwrap_or_else(|| panic!("missing first phi incoming"));
    incoming.value = other_value;

    let error =
        verify_mir_ssa_program(&program).expect_err("phi value must dominate its incoming edge");
    assert!(error.to_string().contains("does not dominate its use"));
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
fn inserts_loop_exit_phi_for_loop_defined_live_out() {
    let program = match build_ssa(
        r#"
        int main() {
            int i = 0;
            int result = 0;
            while (i < 4) {
                result = i + 1;
                i = i + 1;
            }
            return result;
        }
        "#,
    ) {
        Ok(program) => program,
        Err(err) => panic!("{err}"),
    };

    let exit_phis = program.functions[0]
        .blocks
        .iter()
        .flat_map(|(_, block)| &block.phis)
        .filter(|phi| phi.kind == MirSsaPhiKind::LoopExit)
        .collect::<Vec<_>>();
    assert_eq!(exit_phis.len(), 1);
    assert_eq!(
        program.functions[0]
            .values
            .get(exit_phis[0].dst)
            .and_then(|value| value.name.as_deref()),
        Some("result")
    );
}

#[test]
fn ssa_builder_does_not_create_dead_loop_exit_merges() {
    let program = match build_ssa(
        r#"
        int main() {
            int i = 0;
            int dead = 0;
            while (i < 4) {
                dead = i + 1;
                i = i + 1;
            }
            return i;
        }
        "#,
    ) {
        Ok(program) => program,
        Err(err) => panic!("{err}"),
    };

    assert!(program.functions[0].blocks.iter().all(|(_, block)| {
        block.phis.iter().all(|phi| {
            program.functions[0]
                .values
                .get(phi.dst)
                .and_then(|value| value.name.as_deref())
                != Some("dead")
        })
    }));
}

#[test]
fn ssa_builder_rejects_loop_without_simplified_boundary() {
    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::SwitchBool {
            discr: Operand::Const(ConstValue::I32(1)),
            false_target: BasicBlockId::from_raw(3),
            true_target: BasicBlockId::from_raw(1),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::SwitchBool {
            discr: Operand::Const(ConstValue::I32(1)),
            false_target: BasicBlockId::from_raw(3),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(Operand::Const(ConstValue::I32(0)))),
    });
    let program = MirProgram {
        symbols: SymbolTable::new(),
        globals: Vec::new(),
        functions: vec![MirFunction {
            symbol: SymbolId::from_raw(0),
            sig: FunctionSig {
                params: Vec::new(),
                ret: HirType::I32,
            },
            locals: Arena::new(),
            blocks,
            entry: BasicBlockId::from_raw(0),
        }],
    };

    let error = build_ssa_program(&program)
        .expect_err("SSA construction requires loop-simplify boundaries");
    assert!(
        error
            .to_string()
            .contains("loop header bb1 is not in loop-simplify form")
    );
}

#[test]
fn optimized_ssa_keeps_loop_preheader_values_outside_natural_loops() {
    let source = include_str!("../Test_Cases/performance/many_mat_cal-1.sy");
    let debug = CompilerDebugOptions {
        mir: starlight_compiler::mir::MirPassDebugOptions {
            verify_each: true,
            ..Default::default()
        },
        verify_ssa: true,
        ..Default::default()
    };

    if let Err(error) = build_ssa_with_debug(source, CompileOptions { optimize: true }, &debug) {
        panic!("{error}");
    }
}

#[test]
fn ssa_verifier_rejects_loop_value_bypassing_exit_phi() {
    let mut program = match build_ssa(
        r#"
        int main() {
            int i = 0;
            int result = 0;
            while (i < 4) {
                result = i + 1;
                i = i + 1;
            }
            return result;
        }
        "#,
    ) {
        Ok(program) => program,
        Err(err) => panic!("{err}"),
    };
    let exit_phi = program.functions[0]
        .blocks
        .iter_mut()
        .flat_map(|(_, block)| &mut block.phis)
        .find(|phi| phi.kind == MirSsaPhiKind::LoopExit)
        .unwrap_or_else(|| panic!("expected loop-exit phi"));
    exit_phi.kind = MirSsaPhiKind::Merge;

    let error = verify_mir_ssa_lcssa(&program)
        .expect_err("loop-defined value must leave through a loop-exit phi");
    assert!(error.to_string().contains("non-exit phi"));
}

#[test]
fn optimized_ssa_preserves_loop_closed_exit_values() {
    let mut program = match build_ssa(
        r#"
        int main() {
            int n = getint();
            int i = 0;
            int result = 0;
            while (i < n) {
                result = i + 1;
                i = i + 1;
            }
            return result;
        }
        "#,
    ) {
        Ok(program) => program,
        Err(err) => panic!("{err}"),
    };

    optimize_ssa(&mut program);
    if let Err(error) = verify_mir_ssa_lcssa(&program) {
        panic!("{error}");
    }
}

#[test]
fn ssa_global_cse_does_not_export_loop_expression_without_exit_phi() {
    let mut program = match build_ssa(
        r#"
        int main() {
            int i = 0;
            int n = getint();
            int x = getint();
            while (x + 1 > 0 && i < n) {
                i = i + 1;
            }
            return x + 1;
        }
        "#,
    ) {
        Ok(program) => program,
        Err(err) => panic!("{err}"),
    };

    optimize_ssa(&mut program);
    if let Err(error) = verify_mir_ssa_lcssa(&program) {
        panic!("{error}");
    }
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
fn ssa_pass_manager_records_stats_and_verifies_each_pass() {
    let mut program = match build_ssa("int main(){ int x = 1; return x + 2; }") {
        Ok(program) => program,
        Err(err) => panic!("{err}"),
    };

    let stats = match optimize_ssa_with_debug(
        &mut program,
        MirSsaPassDebugOptions {
            verify_each: true,
            ..MirSsaPassDebugOptions::default()
        },
    ) {
        Ok(stats) => stats,
        Err(err) => panic!("{err}"),
    };

    assert_eq!(MAX_SSA_OPT_ROUNDS, 4);
    assert_eq!(stats.pass_count("ssa-fixed-point"), 1);
    assert!(stats.pass_count("ssa-sccp") >= 1);
    assert!(stats.counter("ssa-fixed-point", "rounds") <= MAX_SSA_OPT_ROUNDS);
    assert!(stats.counter("ssa-fixed-point", "child.ssa-inst-simplify.changed") >= 1);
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
fn optimized_ssa_folds_constant_branch_and_removes_unreachable_blocks() {
    let dump = ssa_optimized_without_mir_o1_dump(
        r#"
        int main() {
            int x = 0;
            int c = 1 < 2;
            if (c) {
                x = 7;
            } else {
                x = getint();
            }
            return x;
        }
        "#,
    );

    assert!(!dump.contains("switch"));
    assert!(!dump.contains("call getint"));
    assert!(!dump.contains(" = phi "));
    assert!(dump.contains("return i32:7"));
}

#[test]
fn optimized_ssa_sccp_ignores_unexecuted_loop_backedge_phi() {
    let dump = ssa_optimized_without_mir_o1_dump(
        r#"
        int main() {
            int i = 0;
            while (i) {
                i = getint();
            }
            return i;
        }
        "#,
    );

    assert!(!dump.contains("switch"));
    assert!(!dump.contains("call getint"));
    assert!(!dump.contains(" = phi "));
    assert!(dump.contains("return i32:0"));
}

#[test]
fn optimized_ssa_sccp_preserves_phi_incoming_definition() {
    let mut program = match build_ssa(
        r#"
        int main() {
            int x;
            if (getint()) {
                if (getint()) {
                    x = 0;
                } else {
                    x = 0;
                }
            } else {
                x = getint();
            }
            return x;
        }
        "#,
    ) {
        Ok(program) => program,
        Err(err) => panic!("{err}"),
    };

    if let Err(err) = optimize_ssa_with_debug(
        &mut program,
        MirSsaPassDebugOptions {
            verify_each: true,
            ..MirSsaPassDebugOptions::default()
        },
    ) {
        panic!("{err}");
    }
}

#[test]
fn optimized_ssa_prunes_phi_incoming_when_constant_fold_removes_live_edge() {
    let mut locals = Arena::new();
    let first = locals.push(LocalDecl {
        name: Some("first".to_string()),
        ty: MirType::I32,
        object: None,
        kind: LocalKind::Param,
    });
    let second = locals.push(LocalDecl {
        name: Some("second".to_string()),
        ty: MirType::I32,
        object: None,
        kind: LocalKind::Param,
    });
    let merged = locals.push(LocalDecl {
        name: Some("merged".to_string()),
        ty: MirType::I32,
        object: None,
        kind: LocalKind::Source,
    });
    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(merged),
            rvalue: Rvalue::Use(Operand::Copy(Box::new(Place::Local(first)))),
        }],
        terminator: Terminator::SwitchBool {
            discr: Operand::Const(ConstValue::I32(1)),
            false_target: BasicBlockId::from_raw(2),
            true_target: BasicBlockId::from_raw(1),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(merged),
            rvalue: Rvalue::Use(Operand::Copy(Box::new(Place::Local(second)))),
        }],
        terminator: Terminator::Goto(BasicBlockId::from_raw(2)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(Operand::Copy(Box::new(Place::Local(merged))))),
    });
    let mut program = match build_ssa_program(&MirProgram {
        symbols: SymbolTable::new(),
        globals: Vec::new(),
        functions: vec![MirFunction {
            symbol: SymbolId::from_raw(0),
            sig: FunctionSig {
                params: vec![
                    ParamSig::scalar(HirType::I32),
                    ParamSig::scalar(HirType::I32),
                ],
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

    if let Err(err) = optimize_ssa_with_debug(
        &mut program,
        MirSsaPassDebugOptions {
            verify_each: true,
            ..MirSsaPassDebugOptions::default()
        },
    ) {
        panic!("{err}");
    }
    if let Err(err) = verify_mir_ssa_lcssa(&program) {
        panic!("{err}");
    }
    let dump = dump_ssa(&program);
    assert!(!dump.contains("switch"), "{dump}");
    assert!(!dump.contains(" = phi "), "{dump}");
}

fn build_loop_shrink_ssa(exit_terminator: Terminator) -> MirSsaProgram {
    let mut locals = Arena::new();
    let take_alternate = locals.push(LocalDecl {
        name: Some("take_alternate".to_string()),
        ty: MirType::I32,
        object: None,
        kind: LocalKind::Param,
    });
    let result = locals.push(LocalDecl {
        name: Some("result".to_string()),
        ty: MirType::I32,
        object: None,
        kind: LocalKind::Param,
    });
    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::SwitchBool {
            discr: Operand::Const(ConstValue::I32(1)),
            false_target: BasicBlockId::from_raw(8),
            true_target: BasicBlockId::from_raw(1),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Goto(BasicBlockId::from_raw(2)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(result),
            rvalue: Rvalue::Binary {
                op: starlight_compiler::mir::MirBinaryOp::Add,
                lhs: Operand::Copy(Box::new(Place::Local(result))),
                rhs: Operand::Const(ConstValue::I32(1)),
                ty: ScalarType::I32,
            },
        }],
        terminator: Terminator::SwitchBool {
            discr: Operand::Copy(Box::new(Place::Local(take_alternate))),
            false_target: BasicBlockId::from_raw(3),
            true_target: BasicBlockId::from_raw(5),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: exit_terminator,
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Goto(BasicBlockId::from_raw(6)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Goto(BasicBlockId::from_raw(6)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Goto(BasicBlockId::from_raw(2)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(Operand::Copy(Box::new(Place::Local(result))))),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(Operand::Const(ConstValue::I32(0)))),
    });
    match build_ssa_program(&MirProgram {
        symbols: SymbolTable::new(),
        globals: Vec::new(),
        functions: vec![MirFunction {
            symbol: SymbolId::from_raw(0),
            sig: FunctionSig {
                params: vec![
                    ParamSig::scalar(HirType::I32),
                    ParamSig::scalar(HirType::I32),
                ],
                ret: HirType::I32,
            },
            locals,
            blocks,
            entry: BasicBlockId::from_raw(0),
        }],
    }) {
        Ok(program) => program,
        Err(err) => panic!("{err}"),
    }
}

#[test]
fn optimized_ssa_does_not_fold_branch_that_shrinks_live_loop() {
    let cases = [
        (
            "bool",
            Terminator::SwitchBool {
                discr: Operand::Const(ConstValue::I32(1)),
                false_target: BasicBlockId::from_raw(4),
                true_target: BasicBlockId::from_raw(7),
            },
        ),
        (
            "int",
            Terminator::SwitchInt {
                discr: Operand::Const(ConstValue::I32(7)),
                cases: vec![SwitchIntCase {
                    value: 7,
                    target: BasicBlockId::from_raw(7),
                }],
                default_target: BasicBlockId::from_raw(4),
            },
        ),
    ];

    for (kind, exit_terminator) in cases {
        let mut program = build_loop_shrink_ssa(exit_terminator);
        if let Err(err) = optimize_ssa_with_debug(
            &mut program,
            MirSsaPassDebugOptions {
                verify_each: true,
                ..MirSsaPassDebugOptions::default()
            },
        ) {
            panic!("{kind}: {err}");
        }
        if let Err(err) = verify_mir_ssa_lcssa(&program) {
            panic!("{kind}: {err}");
        }
        let dump = dump_ssa(&program);
        let constant_switches = program.functions[0]
            .blocks
            .iter()
            .filter(|(_, block)| {
                matches!(
                    block.terminator,
                    MirSsaTerminator::SwitchBool {
                        discr: MirSsaOperand::Const(_),
                        ..
                    } | MirSsaTerminator::SwitchInt {
                        discr: MirSsaOperand::Const(_),
                        ..
                    }
                )
            })
            .count();
        assert_eq!(constant_switches, 1, "{kind}: {dump}");
        assert!(
            program.functions[0]
                .blocks
                .iter()
                .flat_map(|(_, block)| &block.phis)
                .any(|phi| phi.kind == MirSsaPhiKind::LoopExit),
            "{kind}: {dump}"
        );
    }
}

#[test]
fn optimized_ssa_does_not_create_natural_loop_without_exit_phi() {
    let mut locals = Arena::new();
    let keep_looping = locals.push(LocalDecl {
        name: Some("keep_looping".to_string()),
        ty: MirType::I32,
        object: None,
        kind: LocalKind::Param,
    });
    let result = locals.push(LocalDecl {
        name: Some("result".to_string()),
        ty: MirType::I32,
        object: None,
        kind: LocalKind::Param,
    });
    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::SwitchBool {
            discr: Operand::Const(ConstValue::I32(1)),
            false_target: BasicBlockId::from_raw(2),
            true_target: BasicBlockId::from_raw(1),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::SwitchBool {
            discr: Operand::Copy(Box::new(Place::Local(keep_looping))),
            false_target: BasicBlockId::from_raw(3),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(result),
            rvalue: Rvalue::Binary {
                op: starlight_compiler::mir::MirBinaryOp::Add,
                lhs: Operand::Copy(Box::new(Place::Local(result))),
                rhs: Operand::Const(ConstValue::I32(1)),
                ty: ScalarType::I32,
            },
        }],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(Operand::Copy(Box::new(Place::Local(result))))),
    });
    let mut program = match build_ssa_program(&MirProgram {
        symbols: SymbolTable::new(),
        globals: Vec::new(),
        functions: vec![MirFunction {
            symbol: SymbolId::from_raw(0),
            sig: FunctionSig {
                params: vec![
                    ParamSig::scalar(HirType::I32),
                    ParamSig::scalar(HirType::I32),
                ],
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

    if let Err(err) = optimize_ssa_with_debug(
        &mut program,
        MirSsaPassDebugOptions {
            verify_each: true,
            ..MirSsaPassDebugOptions::default()
        },
    ) {
        panic!("{err}");
    }
    if let Err(err) = verify_mir_ssa_lcssa(&program) {
        panic!("{err}");
    }
    let dump = dump_ssa(&program);
    assert!(dump.contains("switch i32:1"), "{dump}");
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
fn optimized_ssa_promotes_sequential_same_target_scalar_address_stores() {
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
                value: Operand::Const(ConstValue::I32(3)),
                ty: ScalarType::I32,
            },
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
fn optimized_ssa_inserts_phi_for_branching_scalar_address_stores() {
    let dump = optimized_branching_alias_store_dump();

    assert!(!dump.contains("store.i32"));
    assert_eq!(dump.matches(" = phi ").count(), 1);
    assert!(dump.contains("return $"));
}

#[test]
fn optimized_ssa_reuses_repeated_global_load_without_write() {
    let dump = optimized_manual_load_dump(false);

    assert_eq!(dump.matches("load @").count(), 1);
}

#[test]
fn optimized_ssa_keeps_global_load_after_global_write() {
    let dump = optimized_manual_load_dump(true);

    assert_eq!(dump.matches("load @").count(), 2);
}

#[test]
fn optimized_ssa_keeps_global_load_after_branch_write() {
    let dump = optimized_branch_write_load_dump();

    assert_eq!(dump.matches("load @").count(), 2);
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
fn optimized_ssa_keeps_dead_consuming_place_move() {
    let mut program = match build_ssa("int g; int main(){ int x = g; return 0; }") {
        Ok(program) => program,
        Err(err) => panic!("{err}"),
    };
    let mut converted = false;
    for (_, block) in program.functions[0].blocks.iter_mut() {
        for statement in &mut block.statements {
            let MirSsaStatement::Assign {
                rvalue: MirSsaRvalue::Use(operand),
                ..
            } = statement
            else {
                continue;
            };
            let MirSsaOperand::CopyPlace(place) = operand else {
                continue;
            };
            if matches!(
                place.as_ref(),
                starlight_compiler::mir::ssa::MirSsaPlace::Global(_)
            ) {
                *operand = MirSsaOperand::MovePlace(place.clone());
                converted = true;
            }
        }
    }
    assert!(converted, "test fixture must contain a global place read");

    optimize_ssa(&mut program);

    assert!(program.functions[0].blocks.iter().any(|(_, block)| {
        block.statements.iter().any(|statement| {
            matches!(
                statement,
                MirSsaStatement::Assign {
                    rvalue: MirSsaRvalue::Use(MirSsaOperand::MovePlace(_)),
                    ..
                }
            )
        })
    }));
}

#[test]
fn optimized_ssa_keeps_consuming_discriminator_when_targets_match() {
    let mut program = match build_ssa("int g; int main(){ if (g) return 1; return 0; }") {
        Ok(program) => program,
        Err(err) => panic!("{err}"),
    };
    let global = program.globals[0].symbol;
    let mut converted = false;
    for (_, block) in program.functions[0].blocks.iter_mut() {
        let MirSsaTerminator::SwitchBool {
            discr,
            false_target,
            true_target,
        } = &mut block.terminator
        else {
            continue;
        };
        *discr = MirSsaOperand::MovePlace(Box::new(
            starlight_compiler::mir::ssa::MirSsaPlace::Global(global),
        ));
        *false_target = *true_target;
        converted = true;
        break;
    }
    assert!(converted, "test fixture must contain a global switch read");

    optimize_ssa(&mut program);

    assert!(program.functions[0].blocks.iter().any(|(_, block)| {
        matches!(
            block.terminator,
            MirSsaTerminator::SwitchBool {
                discr: MirSsaOperand::MovePlace(_),
                false_target,
                true_target,
            } if false_target == true_target
        )
    }));
}

#[test]
fn optimized_ssa_does_not_common_consuming_place_moves() {
    let mut program =
        match build_ssa("int g; int main(){ int x = g + 1; int y = g + 1; return x + y; }") {
            Ok(program) => program,
            Err(err) => panic!("{err}"),
        };
    let mut converted = 0usize;
    for (_, block) in program.functions[0].blocks.iter_mut() {
        for statement in &mut block.statements {
            let MirSsaStatement::Assign {
                rvalue: MirSsaRvalue::Binary { lhs, rhs, .. },
                ..
            } = statement
            else {
                continue;
            };
            for operand in [lhs, rhs] {
                let MirSsaOperand::CopyPlace(place) = operand else {
                    continue;
                };
                if matches!(
                    place.as_ref(),
                    starlight_compiler::mir::ssa::MirSsaPlace::Global(_)
                ) {
                    *operand = MirSsaOperand::MovePlace(place.clone());
                    converted += 1;
                }
            }
        }
    }
    assert_eq!(converted, 2, "test fixture must contain two global reads");

    optimize_ssa(&mut program);

    let moves = program.functions[0]
        .blocks
        .iter()
        .flat_map(|(_, block)| &block.statements)
        .filter(|statement| {
            matches!(
                statement,
                MirSsaStatement::Assign {
                    rvalue: MirSsaRvalue::Binary {
                        lhs: MirSsaOperand::MovePlace(_),
                        ..
                    },
                    ..
                }
            )
        })
        .count();
    assert_eq!(moves, 2);
}

#[test]
fn optimized_ssa_keeps_unused_potentially_trapping_division() {
    let dump = ssa_optimized_without_mir_o1_dump(
        r#"
        int main() {
            int divisor = getint();
            int quotient = 1 / divisor;
            return 0;
        }
        "#,
    );

    assert!(dump.contains("div.i32"), "{dump}");
}

#[test]
fn optimized_ssa_keeps_unused_division_by_negative_one() {
    let dump = ssa_optimized_without_mir_o1_dump(
        r#"
        int main() {
            int value = getint();
            int quotient = value / -1;
            return 0;
        }
        "#,
    );

    assert!(dump.contains("div.i32"), "{dump}");
}

#[test]
fn optimized_ssa_removes_unused_proven_total_division() {
    let dump = ssa_optimized_without_mir_o1_dump(
        r#"
        int main() {
            int value = getint();
            int quotient = value / 3;
            return 0;
        }
        "#,
    );

    assert!(!dump.contains("div.i32"), "{dump}");
}

#[test]
fn optimized_ssa_keeps_unused_address_with_memory_valued_index() {
    let pointer_ty = MirType::Pointer {
        pointee: ScalarType::I32,
    };
    let mut locals = Arena::new();
    let base = locals.push(LocalDecl {
        name: Some("base".to_string()),
        ty: pointer_ty,
        object: None,
        kind: LocalKind::Param,
    });
    let index_address = locals.push(LocalDecl {
        name: Some("index_address".to_string()),
        ty: pointer_ty,
        object: None,
        kind: LocalKind::Param,
    });
    let address = locals.push(LocalDecl {
        name: Some("address".to_string()),
        ty: pointer_ty,
        object: None,
        kind: LocalKind::Temp,
    });
    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(address),
            rvalue: Rvalue::AddressOf(Place::Index {
                base: Box::new(Place::Deref(base)),
                index: Operand::Copy(Box::new(Place::Deref(index_address))),
                stride: 1,
                element: ScalarType::I32,
            }),
        }],
        terminator: Terminator::Return(Some(Operand::Const(ConstValue::I32(0)))),
    });
    let mut program = match build_ssa_program(&MirProgram {
        symbols: SymbolTable::new(),
        globals: Vec::new(),
        functions: vec![MirFunction {
            symbol: SymbolId::from_raw(0),
            sig: FunctionSig {
                params: vec![
                    ParamSig::scalar(HirType::Pointer {
                        pointee: ScalarType::I32,
                    }),
                    ParamSig::scalar(HirType::Pointer {
                        pointee: ScalarType::I32,
                    }),
                ],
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

    if let Err(err) = verify_mir_ssa_program(&program) {
        panic!("invalid SSA test fixture: {err}");
    }
    optimize_ssa(&mut program);
    let dump = dump_ssa(&program);

    assert!(dump.contains(" = addr_of "), "{dump}");
}

#[test]
fn optimized_ssa_adce_removes_dead_phi_tree() {
    let dump = ssa_optimized_without_mir_o1_dump(
        r#"
        int main() {
            int a = getint();
            int x = 0;
            if (a) {
                x = a + 1;
            } else {
                x = a + 2;
            }
            int y = x + 3;
            return a;
        }
        "#,
    );

    assert!(dump.contains("call getint"));
    assert!(!dump.contains(" = phi "));
    assert!(!dump.contains("add.i32"));
}

fn optimized_manual_load_dump(with_write: bool) -> String {
    let global = SymbolId::from_raw(1);
    let mut locals = Arena::new();
    let first = locals.push(LocalDecl {
        name: Some("first".to_string()),
        ty: MirType::I32,
        object: None,
        kind: LocalKind::Temp,
    });
    let second = locals.push(LocalDecl {
        name: Some("second".to_string()),
        ty: MirType::I32,
        object: None,
        kind: LocalKind::Temp,
    });
    let sum = locals.push(LocalDecl {
        name: Some("sum".to_string()),
        ty: MirType::I32,
        object: None,
        kind: LocalKind::Temp,
    });
    let mut statements = vec![Statement::Assign {
        place: Place::Local(first),
        rvalue: Rvalue::Load(Place::Global(global)),
    }];
    if with_write {
        statements.push(Statement::Assign {
            place: Place::Global(global),
            rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(5))),
        });
    }
    statements.extend([
        Statement::Assign {
            place: Place::Local(second),
            rvalue: Rvalue::Load(Place::Global(global)),
        },
        Statement::Assign {
            place: Place::Local(sum),
            rvalue: Rvalue::Binary {
                op: starlight_compiler::mir::MirBinaryOp::Add,
                lhs: Operand::Copy(Box::new(Place::Local(first))),
                rhs: Operand::Copy(Box::new(Place::Local(second))),
                ty: ScalarType::I32,
            },
        },
    ]);
    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements,
        terminator: Terminator::Return(Some(Operand::Copy(Box::new(Place::Local(sum))))),
    });
    let mut program = match build_ssa_program(&MirProgram {
        symbols: SymbolTable::new(),
        globals: vec![MirGlobal {
            symbol: global,
            ty: MirType::I32,
            object: None,
            layout: None,
            init: GlobalInit::Zero,
            compiler_internal: false,
        }],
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
    dump_ssa(&program)
}

fn optimized_branching_alias_store_dump() -> String {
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
    let cond = locals.push(LocalDecl {
        name: Some("cond".to_string()),
        ty: MirType::I32,
        object: None,
        kind: LocalKind::Param,
    });
    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(p),
            rvalue: Rvalue::AddressOf(Place::Local(x)),
        }],
        terminator: Terminator::SwitchBool {
            discr: Operand::Copy(Box::new(Place::Local(cond))),
            true_target: BasicBlockId::from_raw(1),
            false_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Store {
            address: Operand::Copy(Box::new(Place::Local(p))),
            value: Operand::Const(ConstValue::I32(7)),
            ty: ScalarType::I32,
        }],
        terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Store {
            address: Operand::Copy(Box::new(Place::Local(p))),
            value: Operand::Const(ConstValue::I32(9)),
            ty: ScalarType::I32,
        }],
        terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(Operand::Copy(Box::new(Place::Local(x))))),
    });
    let mut program = match build_ssa_program(&MirProgram {
        symbols: SymbolTable::new(),
        globals: Vec::new(),
        functions: vec![MirFunction {
            symbol: SymbolId::from_raw(0),
            sig: FunctionSig {
                params: vec![ParamSig::scalar(HirType::I32)],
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
    dump_ssa(&program)
}

fn optimized_branch_write_load_dump() -> String {
    let global = SymbolId::from_raw(1);
    let mut locals = Arena::new();
    let first = locals.push(LocalDecl {
        name: Some("first".to_string()),
        ty: MirType::I32,
        object: None,
        kind: LocalKind::Temp,
    });
    let second = locals.push(LocalDecl {
        name: Some("second".to_string()),
        ty: MirType::I32,
        object: None,
        kind: LocalKind::Temp,
    });
    let sum = locals.push(LocalDecl {
        name: Some("sum".to_string()),
        ty: MirType::I32,
        object: None,
        kind: LocalKind::Temp,
    });
    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(first),
            rvalue: Rvalue::Load(Place::Global(global)),
        }],
        terminator: Terminator::SwitchBool {
            discr: Operand::Const(ConstValue::I32(1)),
            true_target: BasicBlockId::from_raw(1),
            false_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Global(global),
            rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(5))),
        }],
        terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(second),
                rvalue: Rvalue::Load(Place::Global(global)),
            },
            Statement::Assign {
                place: Place::Local(sum),
                rvalue: Rvalue::Binary {
                    op: starlight_compiler::mir::MirBinaryOp::Add,
                    lhs: Operand::Copy(Box::new(Place::Local(first))),
                    rhs: Operand::Copy(Box::new(Place::Local(second))),
                    ty: ScalarType::I32,
                },
            },
        ],
        terminator: Terminator::Return(Some(Operand::Copy(Box::new(Place::Local(sum))))),
    });
    let mut program = match build_ssa_program(&MirProgram {
        symbols: SymbolTable::new(),
        globals: vec![MirGlobal {
            symbol: global,
            ty: MirType::I32,
            object: None,
            layout: None,
            init: GlobalInit::Zero,
            compiler_internal: false,
        }],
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
    dump_ssa(&program)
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
