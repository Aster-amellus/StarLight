#![allow(clippy::expect_used, clippy::unwrap_used)]

use starlight_compiler::build_mir;
use starlight_compiler::hir::ScalarType;
use starlight_compiler::mir::analysis::{Cfg, DominatorTree, LoopInfo};
use starlight_compiler::mir::core::loop_shape::LoopSimplifyForm;
use starlight_compiler::mir::passes::region_scalar_promotion::RegionScalarPromotion;
use starlight_compiler::mir::{
    LocalDecl, LocalKind, MirPass, MirType, Operand, Place, Rvalue, Statement, Terminator,
    verify_mir_program,
};

fn promotable_source() -> &'static str {
    r#"
int state;

int main() {
    state = getint();
    int i = 0;
    while (i < 8) {
        state = state + i;
        i = i + 1;
    }
    if (state > 0) {
        return state;
    }
    state = state + 1;
    return state;
}
"#
}

#[test]
fn region_scalar_promotion_flushes_dirty_state_at_multiple_returns() {
    let mut program = build_mir(promotable_source()).unwrap();
    let state = program.globals[0].symbol;
    RegionScalarPromotion.run(&mut program).unwrap();
    verify_mir_program(&program).unwrap();

    let function = &program.functions[0];
    assert!(function.locals.iter().any(|(_, declaration)| {
        declaration
            .name
            .as_deref()
            .is_some_and(|name| name.starts_with(".region.global."))
    }));
    for (_, block) in function
        .blocks
        .iter()
        .filter(|(_, block)| matches!(block.terminator, Terminator::Return(_)))
    {
        assert!(block.statements.iter().any(|statement| {
            matches!(
                statement,
                Statement::Assign {
                    place: Place::Global(symbol),
                    ..
                } if *symbol == state
            )
        }));
    }
}

#[test]
fn region_scalar_promotion_rewrites_global_reads_inside_index_places() {
    let mut program = build_mir(
        r#"
int state;
int data[8];

int main() {
    state = 1;
    state = state + 1;
    state = state + 1;
    return state;
}
"#,
    )
    .unwrap();
    let state = program.globals[0].symbol;
    let data = program.globals[1].symbol;
    let function = &mut program.functions[0];
    let loaded = function.locals.push(LocalDecl {
        name: Some("indexed.read".to_string()),
        ty: MirType::I32,
        object: None,
        kind: LocalKind::Temp,
    });
    function
        .blocks
        .get_mut(function.entry)
        .expect("missing entry")
        .statements
        .push(Statement::Assign {
            place: Place::Local(loaded),
            rvalue: Rvalue::Use(Operand::Copy(Box::new(Place::Index {
                base: Box::new(Place::Global(data)),
                index: Operand::Copy(Box::new(Place::Global(state))),
                stride: 1,
                element: ScalarType::I32,
            }))),
        });

    RegionScalarPromotion.run(&mut program).unwrap();
    verify_mir_program(&program).unwrap();

    let function = &program.functions[0];
    let promoted = function
        .locals
        .iter()
        .find_map(|(local, declaration)| {
            declaration
                .name
                .as_deref()
                .is_some_and(|name| name.starts_with(".region.global."))
                .then_some(local)
        })
        .expect("state was not promoted");
    assert!(function.blocks.iter().any(|(_, block)| {
        block.statements.iter().any(|statement| {
            matches!(
                statement,
                Statement::Assign {
                    rvalue: Rvalue::Use(Operand::Copy(place)),
                    ..
                } if matches!(
                    place.as_ref(),
                    Place::Index {
                        index: Operand::Copy(index),
                        ..
                    } if index.as_ref() == &Place::Local(promoted)
                )
            )
        })
    }));
}

#[test]
fn region_scalar_promotion_loads_once_when_function_entry_has_a_backedge() {
    let mut program = build_mir(promotable_source()).unwrap();
    let state = program.globals[0].symbol;
    let function = &mut program.functions[0];
    let original_entry = function.entry;
    let backedge = function
        .blocks
        .iter()
        .find_map(|(block, data)| {
            (block != original_entry && matches!(data.terminator, Terminator::Return(_)))
                .then_some(block)
        })
        .expect("missing non-entry return block");
    function.blocks.get_mut(backedge).unwrap().terminator = Terminator::Goto(original_entry);

    RegionScalarPromotion.run(&mut program).unwrap();
    verify_mir_program(&program).unwrap();

    let function = &program.functions[0];
    assert_ne!(function.entry, original_entry);
    let dedicated_entry = function.blocks.get(function.entry).unwrap();
    assert!(matches!(
        dedicated_entry.terminator,
        Terminator::Goto(target) if target == original_entry
    ));
    assert!(dedicated_entry.statements.iter().any(|statement| {
        matches!(
            statement,
            Statement::Assign {
                rvalue: Rvalue::Use(Operand::Copy(place)),
                ..
            } if place.as_ref() == &Place::Global(state)
        )
    }));
}

#[test]
fn region_scalar_promotion_splits_runtime_call_return_with_reload() {
    let mut program = build_mir(promotable_source()).unwrap();
    let state = program.globals[0].symbol;
    RegionScalarPromotion.run(&mut program).unwrap();
    verify_mir_program(&program).unwrap();

    let function = &program.functions[0];
    let target = function
        .blocks
        .iter()
        .find_map(|(_, block)| match block.terminator {
            Terminator::Call { target, .. } => Some(target),
            _ => None,
        })
        .expect("expected runtime call");
    let reload = function.blocks.get(target).expect("missing reload block");
    assert!(reload.statements.iter().any(|statement| {
        matches!(
            statement,
            Statement::Assign {
                rvalue: Rvalue::Use(Operand::Copy(place)),
                ..
            } if place.as_ref() == &Place::Global(state)
        )
    }));
}

#[test]
fn region_scalar_promotion_rejects_address_exposed_global() {
    let mut program = build_mir(promotable_source()).unwrap();
    let state = program.globals[0].symbol;
    let function = &mut program.functions[0];
    let pointer = function.locals.push(LocalDecl {
        name: Some("escaped".to_string()),
        ty: MirType::Pointer {
            pointee: ScalarType::I32,
        },
        object: None,
        kind: LocalKind::Temp,
    });
    function
        .blocks
        .get_mut(function.entry)
        .expect("missing entry")
        .statements
        .push(Statement::Assign {
            place: Place::Local(pointer),
            rvalue: Rvalue::AddressOf(Place::Global(state)),
        });

    RegionScalarPromotion.run(&mut program).unwrap();
    assert!(!program.functions[0].locals.iter().any(|(_, declaration)| {
        declaration
            .name
            .as_deref()
            .is_some_and(|name| name.starts_with(".region."))
    }));
}

#[test]
fn region_scalar_promotion_flushes_before_readonly_source_call_without_reload() {
    let mut program = build_mir(
        r#"
int state;

void observe() {
    putint(state);
}

int main() {
    state = 1;
    state = state + 2;
    observe();
    state = state + 3;
    return state;
}
"#,
    )
    .unwrap();

    RegionScalarPromotion.run(&mut program).unwrap();
    verify_mir_program(&program).unwrap();
    let observe = program
        .functions
        .iter()
        .find(|function| {
            program
                .symbols
                .get(function.symbol)
                .is_some_and(|symbol| symbol.name == "observe")
        })
        .expect("missing observe")
        .symbol;
    let main = program
        .functions
        .iter()
        .find(|function| {
            program
                .symbols
                .get(function.symbol)
                .is_some_and(|symbol| symbol.name == "main")
        })
        .expect("missing main");
    assert!(main.locals.iter().any(|(_, declaration)| {
        declaration
            .name
            .as_deref()
            .is_some_and(|name| name.starts_with(".region.global."))
    }));
    let (_, call) = main
        .blocks
        .iter()
        .find(|(_, block)| matches!(block.terminator, Terminator::Call { callee, .. } if callee == observe))
        .expect("missing observe call");
    assert!(call.statements.iter().any(|statement| {
        matches!(
            statement,
            Statement::Assign {
                place: Place::Global(symbol),
                ..
            } if *symbol == program.globals[0].symbol
        )
    }));
    let Terminator::Call { target, .. } = call.terminator else {
        unreachable!()
    };
    assert!(
        !main
            .blocks
            .get(target)
            .unwrap()
            .statements
            .iter()
            .any(|statement| {
                matches!(
                    statement,
                    Statement::Assign {
                        rvalue: Rvalue::Use(Operand::Copy(place)),
                        ..
                    } if place.as_ref() == &Place::Global(program.globals[0].symbol)
                )
            })
    );
}

#[test]
fn region_scalar_promotion_crosses_source_call_that_touches_another_global() {
    let mut program = build_mir(
        r#"
int state;
int other;

void touch_other() {
    other = other + 1;
}

int main() {
    state = 1;
    state = state + 2;
    touch_other();
    state = state + 3;
    return state;
}
"#,
    )
    .unwrap();
    let state = program.globals[0].symbol;
    let touch_other = program
        .functions
        .iter()
        .find(|function| {
            program
                .symbols
                .get(function.symbol)
                .is_some_and(|symbol| symbol.name == "touch_other")
        })
        .expect("missing touch_other")
        .symbol;

    RegionScalarPromotion.run(&mut program).unwrap();
    verify_mir_program(&program).unwrap();

    let main = program
        .functions
        .iter()
        .find(|function| {
            program
                .symbols
                .get(function.symbol)
                .is_some_and(|symbol| symbol.name == "main")
        })
        .expect("missing main");
    let (_, call) = main
        .blocks
        .iter()
        .find(|(_, block)| matches!(block.terminator, Terminator::Call { callee, .. } if callee == touch_other))
        .expect("missing touch_other call");
    assert!(!call.statements.iter().any(|statement| {
        matches!(
            statement,
            Statement::Assign {
                place: Place::Global(symbol),
                ..
            } if *symbol == state
        )
    }));
    let Terminator::Call { target, .. } = call.terminator else {
        unreachable!()
    };
    assert!(
        !main
            .blocks
            .get(target)
            .unwrap()
            .statements
            .iter()
            .any(|statement| {
                matches!(
                    statement,
                    Statement::Assign {
                        rvalue: Rvalue::Use(Operand::Copy(place)),
                        ..
                    } if place.as_ref() == &Place::Global(state)
                )
            })
    );
}

#[test]
fn region_scalar_promotion_reloads_after_source_call_that_writes_global() {
    let mut program = build_mir(
        r#"
int state;

void overwrite() {
    state = 9;
}

int main() {
    state = 1;
    state = state + 2;
    overwrite();
    state = state + 3;
    return state;
}
"#,
    )
    .unwrap();
    let state = program.globals[0].symbol;
    let overwrite = program
        .functions
        .iter()
        .find(|function| {
            program
                .symbols
                .get(function.symbol)
                .is_some_and(|symbol| symbol.name == "overwrite")
        })
        .expect("missing overwrite")
        .symbol;

    RegionScalarPromotion.run(&mut program).unwrap();
    verify_mir_program(&program).unwrap();

    let main = program
        .functions
        .iter()
        .find(|function| {
            program
                .symbols
                .get(function.symbol)
                .is_some_and(|symbol| symbol.name == "main")
        })
        .expect("missing main");
    let (_, call) = main
        .blocks
        .iter()
        .find(|(_, block)| matches!(block.terminator, Terminator::Call { callee, .. } if callee == overwrite))
        .expect("missing overwrite call");
    let Terminator::Call { target, .. } = call.terminator else {
        unreachable!()
    };
    assert!(
        main.blocks
            .get(target)
            .unwrap()
            .statements
            .iter()
            .any(|statement| {
                matches!(
                    statement,
                    Statement::Assign {
                        rvalue: Rvalue::Use(Operand::Copy(place)),
                        ..
                    } if place.as_ref() == &Place::Global(state)
                )
            })
    );
}

#[test]
fn region_scalar_promotion_flushes_and_reloads_recursive_reentry() {
    let mut program = build_mir(
        r#"
int state;

int recur(int depth) {
    state = state + 1;
    state = state + 2;
    if (depth > 0) {
        recur(depth - 1);
    }
    return state;
}

int main() {
    return recur(3);
}
"#,
    )
    .unwrap();
    let state = program.globals[0].symbol;
    let recur_symbol = program
        .functions
        .iter()
        .find(|function| {
            program
                .symbols
                .get(function.symbol)
                .is_some_and(|symbol| symbol.name == "recur")
        })
        .expect("missing recur")
        .symbol;

    RegionScalarPromotion.run(&mut program).unwrap();
    verify_mir_program(&program).unwrap();

    let recur = program
        .functions
        .iter()
        .find(|function| function.symbol == recur_symbol)
        .expect("missing recur after promotion");
    let (_, call) = recur
        .blocks
        .iter()
        .find(|(_, block)| matches!(block.terminator, Terminator::Call { callee, .. } if callee == recur_symbol))
        .expect("missing recursive call");
    assert!(call.statements.iter().any(|statement| {
        matches!(
            statement,
            Statement::Assign {
                place: Place::Global(symbol),
                ..
            } if *symbol == state
        )
    }));
    let Terminator::Call { target, .. } = call.terminator else {
        unreachable!()
    };
    assert!(
        recur
            .blocks
            .get(target)
            .unwrap()
            .statements
            .iter()
            .any(|statement| {
                matches!(
                    statement,
                    Statement::Assign {
                        rvalue: Rvalue::Use(Operand::Copy(place)),
                        ..
                    } if place.as_ref() == &Place::Global(state)
                )
            })
    );
}

#[test]
fn region_scalar_promotion_promotes_one_read_one_write_loop_region() {
    let mut program = build_mir(
        r#"
int state;

int main() {
    state = getint();
    int i = 0;
    while (i < 64) {
        state = state + i;
        i = i + 1;
    }
    return 0;
}
"#,
    )
    .unwrap();
    let state = program.globals[0].symbol;

    RegionScalarPromotion.run(&mut program).unwrap();
    verify_mir_program(&program).unwrap();

    let function = &program.functions[0];
    assert!(function.locals.iter().any(|(_, declaration)| {
        declaration
            .name
            .as_deref()
            .is_some_and(|name| name.starts_with(".region.loop.global."))
    }));
    assert!(function.blocks.iter().any(|(_, block)| {
        block.statements.iter().any(|statement| {
            matches!(
                statement,
                Statement::Assign {
                    rvalue: Rvalue::Use(Operand::Copy(place)),
                    ..
                } if place.as_ref() == &Place::Global(state)
            )
        })
    }));
    assert!(function.blocks.iter().any(|(_, block)| {
        block.statements.iter().any(|statement| {
            matches!(
                statement,
                Statement::Assign {
                    place: Place::Global(symbol),
                    ..
                } if *symbol == state
            )
        })
    }));
}

#[test]
fn region_scalar_promotion_rejects_loop_observed_by_call() {
    let mut program = build_mir(
        r#"
int state;

void observe() {
    putint(state);
}

int main() {
    state = 1;
    int i = 0;
    while (i < 64) {
        state = state + i;
        observe();
        i = i + 1;
    }
    return 0;
}
"#,
    )
    .unwrap();

    RegionScalarPromotion.run(&mut program).unwrap();
    verify_mir_program(&program).unwrap();

    let main = program
        .functions
        .iter()
        .find(|function| {
            program
                .symbols
                .get(function.symbol)
                .is_some_and(|symbol| symbol.name == "main")
        })
        .expect("missing main");
    assert!(!main.locals.iter().any(|(_, declaration)| {
        declaration
            .name
            .as_deref()
            .is_some_and(|name| name.starts_with(".region.loop.global."))
    }));
}

#[test]
fn region_scalar_promotion_rejects_preheader_call_that_writes_global() {
    let mut program = build_mir(
        r#"
int state;

void reset_state() {
    state = 7;
}

int main() {
    state = 1;
    int i = 0;
    while (i < 64) {
        state = state + i;
        i = i + 1;
    }
    return 0;
}
"#,
    )
    .unwrap();

    let reset_state = program
        .functions
        .iter()
        .find(|function| {
            program
                .symbols
                .get(function.symbol)
                .is_some_and(|symbol| symbol.name == "reset_state")
        })
        .expect("missing reset_state")
        .symbol;
    let main_index = program
        .functions
        .iter()
        .position(|function| {
            program
                .symbols
                .get(function.symbol)
                .is_some_and(|symbol| symbol.name == "main")
        })
        .expect("missing main");
    let main = &mut program.functions[main_index];
    let cfg = Cfg::new(main);
    let dominators = DominatorTree::new(main, &cfg);
    let loops = LoopInfo::new(main, &cfg, &dominators);
    let form = loops
        .loops
        .iter()
        .find_map(|natural_loop| LoopSimplifyForm::analyze(main, &cfg, natural_loop))
        .expect("missing simplified loop");
    let preheader = main
        .blocks
        .get_mut(form.preheader())
        .expect("missing preheader");
    let Terminator::Goto(target) = preheader.terminator else {
        panic!("expected goto preheader");
    };
    preheader.terminator = Terminator::Call {
        callee: reset_state,
        args: Vec::new(),
        destination: None,
        target,
    };

    RegionScalarPromotion.run(&mut program).unwrap();
    verify_mir_program(&program).unwrap();

    let main = program
        .functions
        .iter()
        .find(|function| {
            program
                .symbols
                .get(function.symbol)
                .is_some_and(|symbol| symbol.name == "main")
        })
        .expect("missing main");
    assert!(!main.locals.iter().any(|(_, declaration)| {
        declaration
            .name
            .as_deref()
            .is_some_and(|name| name.starts_with(".region.loop.global."))
    }));
}

#[test]
fn region_scalar_promotion_rejects_short_loop_region() {
    let mut program = build_mir(
        r#"
int state;

int main() {
    state = 1;
    int i = 0;
    while (i < 1) {
        state = state + i;
        i = i + 1;
    }
    return 0;
}
"#,
    )
    .unwrap();

    RegionScalarPromotion.run(&mut program).unwrap();
    verify_mir_program(&program).unwrap();

    let function = &program.functions[0];
    assert!(!function.locals.iter().any(|(_, declaration)| {
        declaration
            .name
            .as_deref()
            .is_some_and(|name| name.starts_with(".region.loop.global."))
    }));
}

#[test]
fn region_scalar_promotion_rejects_loop_region_over_pressure_limit() {
    let mut program = build_mir(
        r#"
int state;

int main() {
    state = 1;
    int a00 = getint(); int a01 = getint(); int a02 = getint();
    int a03 = getint(); int a04 = getint(); int a05 = getint();
    int a06 = getint(); int a07 = getint(); int a08 = getint();
    int a09 = getint(); int a10 = getint(); int a11 = getint();
    int a12 = getint(); int a13 = getint(); int a14 = getint();
    int a15 = getint(); int a16 = getint(); int a17 = getint();
    int a18 = getint(); int a19 = getint(); int a20 = getint();
    int i = 0;
    while (i < 64) {
        state = state + i;
        i = i + 1;
    }
    return state + a00 + a01 + a02 + a03 + a04 + a05 + a06
        + a07 + a08 + a09 + a10 + a11 + a12 + a13 + a14
        + a15 + a16 + a17 + a18 + a19 + a20;
}
"#,
    )
    .unwrap();

    RegionScalarPromotion.run(&mut program).unwrap();
    verify_mir_program(&program).unwrap();

    let function = &program.functions[0];
    assert!(!function.locals.iter().any(|(_, declaration)| {
        declaration
            .name
            .as_deref()
            .is_some_and(|name| name.starts_with(".region.loop.global."))
    }));
}
