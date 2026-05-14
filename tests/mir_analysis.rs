use starlight_compiler::collection::Arena;
use starlight_compiler::hir::{FunctionSig, HirType, ScalarType, SymbolId};
use starlight_compiler::mir::analysis::{Cfg, DominatorTree, LoopInfo, SsaLitePlan};
use starlight_compiler::mir::{
    BasicBlock, BasicBlockId, LocalDecl, LocalId, LocalKind, MirFunction, MirObjectType, MirType,
    Operand, Place, Rvalue, Statement, Terminator,
};

#[test]
fn dominators_and_frontier_handle_join_blocks() {
    let function = branch_join_function();
    let cfg = Cfg::new(&function);
    let doms = DominatorTree::new(&function, &cfg);

    let bb0 = BasicBlockId::from_raw(0);
    let bb1 = BasicBlockId::from_raw(1);
    let bb2 = BasicBlockId::from_raw(2);
    let bb3 = BasicBlockId::from_raw(3);

    assert_eq!(doms.entry(), bb0);
    assert!(doms.dominates(bb0, bb3));
    assert_eq!(doms.immediate_dominator(bb3), Some(bb0));

    let frontier = doms.dominance_frontier(&cfg);
    assert!(frontier[bb1.raw() as usize].contains(&bb3));
    assert!(frontier[bb2.raw() as usize].contains(&bb3));
}

#[test]
fn loop_info_finds_natural_backedge_loop() {
    let function = loop_function();
    let cfg = Cfg::new(&function);
    let doms = DominatorTree::new(&function, &cfg);
    let loops = LoopInfo::new(&function, &cfg, &doms);

    let header = BasicBlockId::from_raw(1);
    let latch = BasicBlockId::from_raw(2);
    let Some(natural_loop) = loops
        .loops
        .iter()
        .find(|natural_loop| natural_loop.header == header && natural_loop.latch == latch)
    else {
        panic!("expected loop header bb1 latch bb2, got {:?}", loops.loops);
    };

    assert_eq!(natural_loop.blocks, vec![header, latch]);
}

#[test]
fn ssa_lite_plan_promotes_only_non_address_taken_scalars() {
    let mut locals = Arena::new();
    let x = push_local(&mut locals, "x", MirType::I32, None);
    let y = push_local(&mut locals, "y", MirType::I32, None);
    let arr = push_local(
        &mut locals,
        "arr",
        MirType::I32,
        Some(MirObjectType {
            element: ScalarType::I32,
            dims: vec![4],
        }),
    );

    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(x),
            rvalue: Rvalue::AddressOf(Place::Local(y)),
        }],
        terminator: Terminator::Return(None),
    });

    let function = MirFunction {
        symbol: SymbolId::from_raw(0),
        sig: FunctionSig {
            params: Vec::new(),
            ret: HirType::Void,
        },
        locals,
        blocks,
        entry: BasicBlockId::from_raw(0),
    };

    let plan = SsaLitePlan::new(&function);
    assert!(plan.is_promotable(x));
    assert!(!plan.is_promotable(y));
    assert!(!plan.is_promotable(arr));
}

#[test]
fn ssa_lite_plan_promotes_non_escaping_scalar_address_alias() {
    let mut locals = Arena::new();
    let x = push_local(&mut locals, "x", MirType::I32, None);
    let p = push_local(
        &mut locals,
        "p",
        MirType::Pointer {
            pointee: ScalarType::I32,
        },
        None,
    );

    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(p),
                rvalue: Rvalue::AddressOf(Place::Local(x)),
            },
            Statement::Store {
                address: Operand::Copy(Box::new(Place::Local(p))),
                value: Operand::Const(starlight_compiler::hir::ConstValue::I32(7)),
                ty: ScalarType::I32,
            },
        ],
        terminator: Terminator::Return(Some(Operand::Copy(Box::new(Place::Local(x))))),
    });

    let function = MirFunction {
        symbol: SymbolId::from_raw(0),
        sig: FunctionSig {
            params: Vec::new(),
            ret: HirType::I32,
        },
        locals,
        blocks,
        entry: BasicBlockId::from_raw(0),
    };

    let plan = SsaLitePlan::new(&function);
    assert!(plan.is_promotable(x));
    assert_eq!(plan.scalar_address_alias(p), Some(x));
}

#[test]
fn ssa_lite_plan_rejects_escaping_scalar_address_alias() {
    let mut locals = Arena::new();
    let x = push_local(&mut locals, "x", MirType::I32, None);
    let p = push_local(
        &mut locals,
        "p",
        MirType::Pointer {
            pointee: ScalarType::I32,
        },
        None,
    );

    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(p),
            rvalue: Rvalue::AddressOf(Place::Local(x)),
        }],
        terminator: Terminator::Call {
            callee: SymbolId::from_raw(1),
            args: vec![Operand::Copy(Box::new(Place::Local(p)))],
            destination: None,
            target: BasicBlockId::from_raw(1),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(Operand::Copy(Box::new(Place::Local(x))))),
    });

    let function = MirFunction {
        symbol: SymbolId::from_raw(0),
        sig: FunctionSig {
            params: Vec::new(),
            ret: HirType::I32,
        },
        locals,
        blocks,
        entry: BasicBlockId::from_raw(0),
    };

    let plan = SsaLitePlan::new(&function);
    assert!(!plan.is_promotable(x));
    assert_eq!(plan.scalar_address_alias(p), None);
}

fn branch_join_function() -> MirFunction {
    let mut locals = Arena::new();
    let cond = push_local(&mut locals, "cond", MirType::I32, None);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::SwitchBool {
            discr: Operand::Copy(Box::new(Place::Local(cond))),
            false_target: BasicBlockId::from_raw(1),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(None),
    });

    MirFunction {
        symbol: SymbolId::from_raw(0),
        sig: FunctionSig {
            params: Vec::new(),
            ret: HirType::Void,
        },
        locals,
        blocks,
        entry: BasicBlockId::from_raw(0),
    }
}

fn loop_function() -> MirFunction {
    let mut locals = Arena::new();
    let cond = push_local(&mut locals, "cond", MirType::I32, None);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::SwitchBool {
            discr: Operand::Copy(Box::new(Place::Local(cond))),
            false_target: BasicBlockId::from_raw(2),
            true_target: BasicBlockId::from_raw(3),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(None),
    });

    MirFunction {
        symbol: SymbolId::from_raw(0),
        sig: FunctionSig {
            params: Vec::new(),
            ret: HirType::Void,
        },
        locals,
        blocks,
        entry: BasicBlockId::from_raw(0),
    }
}

fn push_local(
    locals: &mut Arena<LocalDecl>,
    name: &str,
    ty: MirType,
    object: Option<MirObjectType>,
) -> LocalId {
    locals.push(LocalDecl {
        name: Some(name.to_string()),
        ty,
        object,
        kind: LocalKind::Source,
    })
}
