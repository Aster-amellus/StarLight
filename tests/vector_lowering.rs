use starlight_compiler::collection::Arena;
use starlight_compiler::hir::{ConstValue, FunctionSig, HirType, ParamSig, ScalarType, SymbolId};
use starlight_compiler::mir::analysis::alias::AliasFacts;
use starlight_compiler::mir::analysis::memory_ssa::MemorySsaLite;
use starlight_compiler::mir::analysis::scev::ScevAnalysis;
use starlight_compiler::mir::analysis::{
    Cfg, DominatorTree, LoopInfo, LoopNestAnalysis, VectorBinaryOp, VectorLoweringNodeKind,
    VectorLoweringRejectReason, VectorPlan, VectorPlanAnalysis, VectorPlanDecision,
    build_vector_lowering_plan,
};
use starlight_compiler::mir::{
    BasicBlock, BasicBlockId, LocalDecl, LocalId, LocalKind, MirBinaryOp, MirFunction, MirType,
    Operand, Place, Rvalue, Statement, Terminator,
};

struct MapFixture {
    function: MirFunction,
    bound: LocalId,
    induction: LocalId,
    input: SymbolId,
    output: SymbolId,
}

#[test]
fn vector_lowering_builds_owned_load_binary_splat_store_recipe() {
    let fixture = map_fixture();
    let analysis = analyze(&fixture.function);
    let plan = planned_loop(&analysis);
    let recipe = build_vector_lowering_plan(&fixture.function, plan)
        .unwrap_or_else(|reason| panic!("expected vector lowering recipe: {reason:?}"));

    assert_eq!(recipe.function(), fixture.function.symbol);
    assert_eq!(recipe.loop_id(), 0);
    assert_eq!(recipe.trip_start(), 0);
    assert_eq!(recipe.trip_bound(), &copy_local(fixture.bound));
    assert_eq!(recipe.induction(), fixture.induction);
    assert_eq!(recipe.region().latch(), BasicBlockId::from_raw(2));
    assert_eq!(recipe.nodes().len(), 3);
    assert_eq!(recipe.stores().len(), 1);
    assert!(recipe.nodes().iter().any(|node| matches!(
        node.kind(),
        VectorLoweringNodeKind::UnitStrideLoadI32 { .. }
    )));
    assert!(matches!(
        recipe.nodes()[1].kind(),
        VectorLoweringNodeKind::ScalarSplatI32 {
            operand: Operand::Const(ConstValue::I32(7))
        }
    ));
    assert!(matches!(
        recipe.nodes()[2].kind(),
        VectorLoweringNodeKind::BinaryI32 {
            op: VectorBinaryOp::Add,
            ..
        }
    ));
    assert_eq!(
        recipe.stores()[0].place(),
        &indexed(fixture.output, fixture.induction)
    );
}

#[test]
fn vector_lowering_keeps_multistatement_dag_and_marks_temps_consumed() {
    let mut fixture = map_fixture();
    let temp = push_local(
        &mut fixture.function.locals,
        "temp",
        MirType::I32,
        LocalKind::Temp,
    );
    if let Some(latch) = fixture.function.blocks.get_mut(BasicBlockId::from_raw(2)) {
        latch.statements = vec![
            Statement::Assign {
                place: Place::Local(temp),
                rvalue: binary_i32(
                    MirBinaryOp::BitXor,
                    Operand::Copy(Box::new(indexed(fixture.input, fixture.induction))),
                    const_i32(3),
                ),
            },
            Statement::Assign {
                place: indexed(fixture.output, fixture.induction),
                rvalue: binary_i32(MirBinaryOp::Mul, copy_local(temp), const_i32(2)),
            },
            induction_update(fixture.induction),
        ];
    }

    let analysis = analyze(&fixture.function);
    let plan = planned_loop(&analysis);
    let recipe = build_vector_lowering_plan(&fixture.function, plan)
        .unwrap_or_else(|reason| panic!("expected vector lowering recipe: {reason:?}"));

    assert_eq!(recipe.nodes().len(), 5);
    assert_eq!(recipe.stores().len(), 1);
    assert!(matches!(
        recipe.nodes()[2].kind(),
        VectorLoweringNodeKind::BinaryI32 {
            op: VectorBinaryOp::BitXor,
            ..
        }
    ));
    assert!(matches!(
        recipe.nodes()[4].kind(),
        VectorLoweringNodeKind::BinaryI32 {
            op: VectorBinaryOp::Mul,
            ..
        }
    ));
}

#[test]
fn vector_lowering_recipe_is_owned_after_construction() {
    let mut fixture = map_fixture();
    let analysis = analyze(&fixture.function);
    let plan = planned_loop(&analysis);
    let recipe = build_vector_lowering_plan(&fixture.function, plan)
        .unwrap_or_else(|reason| panic!("expected vector lowering recipe: {reason:?}"));

    if let Some(latch) = fixture.function.blocks.get_mut(BasicBlockId::from_raw(2)) {
        latch.statements.clear();
    }

    assert_eq!(recipe.nodes().len(), 3);
    assert_eq!(recipe.stores().len(), 1);
    assert_eq!(recipe.trip_bound(), &copy_local(fixture.bound));
}

#[test]
fn vector_lowering_rejects_unsupported_unary_recipe() {
    let mut fixture = map_fixture();
    if let Some(latch) = fixture.function.blocks.get_mut(BasicBlockId::from_raw(2)) {
        latch.statements[0] = Statement::Assign {
            place: indexed(fixture.output, fixture.induction),
            rvalue: Rvalue::Unary {
                op: starlight_compiler::mir::MirUnaryOp::Neg,
                arg: Operand::Copy(Box::new(indexed(fixture.input, fixture.induction))),
                ty: ScalarType::I32,
            },
        };
    }

    let analysis = analyze(&fixture.function);
    let plan = planned_loop(&analysis);
    assert!(matches!(
        build_vector_lowering_plan(&fixture.function, plan),
        Err(VectorLoweringRejectReason::UnsupportedRvalue { .. })
    ));
}

#[test]
fn vector_lowering_rejects_cast_recipe() {
    let mut fixture = map_fixture();
    let planned_function = fixture.function.clone();
    let analysis = analyze(&planned_function);
    let plan = planned_loop(&analysis);
    if let Some(latch) = fixture.function.blocks.get_mut(BasicBlockId::from_raw(2)) {
        if let Statement::Assign { rvalue, .. } = &mut latch.statements[0] {
            *rvalue = Rvalue::Cast {
                arg: const_i32(1),
                from: ScalarType::I32,
                to: ScalarType::I32,
            };
        }
    }

    assert!(matches!(
        build_vector_lowering_plan(&fixture.function, plan),
        Err(VectorLoweringRejectReason::UnsupportedRvalue { .. })
    ));
}

#[test]
fn vector_lowering_rejects_explicit_load_rvalue() {
    let mut fixture = map_fixture();
    if let Some(latch) = fixture.function.blocks.get_mut(BasicBlockId::from_raw(2)) {
        if let Statement::Assign { rvalue, .. } = &mut latch.statements[0] {
            *rvalue = Rvalue::Load(indexed(fixture.input, fixture.induction));
        }
    }

    let analysis = analyze(&fixture.function);
    let plan = planned_loop(&analysis);
    assert!(matches!(
        build_vector_lowering_plan(&fixture.function, plan),
        Err(VectorLoweringRejectReason::UnsupportedRvalue { .. })
    ));
}

#[test]
fn vector_lowering_rejects_unsupported_binary_op() {
    let mut fixture = map_fixture();
    if let Some(latch) = fixture.function.blocks.get_mut(BasicBlockId::from_raw(2)) {
        if let Statement::Assign { rvalue, .. } = &mut latch.statements[0] {
            *rvalue = binary_i32(
                MirBinaryOp::Div,
                Operand::Copy(Box::new(indexed(fixture.input, fixture.induction))),
                const_i32(2),
            );
        }
    }

    let analysis = analyze(&fixture.function);
    let plan = planned_loop(&analysis);
    assert!(matches!(
        build_vector_lowering_plan(&fixture.function, plan),
        Err(VectorLoweringRejectReason::UnsupportedBinaryOp {
            op: MirBinaryOp::Div,
            ..
        })
    ));
}

#[test]
fn vector_lowering_rejects_address_of_in_stale_snapshot() {
    let mut fixture = map_fixture();
    let planned_function = fixture.function.clone();
    let analysis = analyze(&planned_function);
    let plan = planned_loop(&analysis);
    if let Some(latch) = fixture.function.blocks.get_mut(BasicBlockId::from_raw(2)) {
        if let Statement::Assign { rvalue, .. } = &mut latch.statements[0] {
            *rvalue = Rvalue::AddressOf(indexed(fixture.input, fixture.induction));
        }
    }

    assert!(matches!(
        build_vector_lowering_plan(&fixture.function, plan),
        Err(VectorLoweringRejectReason::UnsupportedRvalue { .. })
    ));
}

#[test]
fn vector_lowering_rejects_move_operand() {
    let mut fixture = map_fixture();
    let planned_function = fixture.function.clone();
    let analysis = analyze(&planned_function);
    let plan = planned_loop(&analysis);
    if let Some(latch) = fixture.function.blocks.get_mut(BasicBlockId::from_raw(2)) {
        if let Statement::Assign { rvalue, .. } = &mut latch.statements[0] {
            *rvalue = Rvalue::Use(Operand::Move(Box::new(indexed(
                fixture.input,
                fixture.induction,
            ))));
        }
    }

    assert!(matches!(
        build_vector_lowering_plan(&fixture.function, plan),
        Err(VectorLoweringRejectReason::UnsupportedOperand { .. })
    ));
}

#[test]
fn vector_lowering_rejects_undefined_temp_operand_in_stale_snapshot() {
    let mut fixture = map_fixture();
    let planned_function = fixture.function.clone();
    let analysis = analyze(&planned_function);
    let plan = planned_loop(&analysis);
    let orphan = push_local(
        &mut fixture.function.locals,
        "orphan",
        MirType::I32,
        LocalKind::Temp,
    );
    if let Some(latch) = fixture.function.blocks.get_mut(BasicBlockId::from_raw(2)) {
        if let Statement::Assign { rvalue, .. } = &mut latch.statements[0] {
            *rvalue = Rvalue::Use(copy_local(orphan));
        }
    }

    assert!(matches!(
        build_vector_lowering_plan(&fixture.function, plan),
        Err(VectorLoweringRejectReason::UndefinedTemp { local, .. }) if local == orphan
    ));
}

#[test]
fn vector_lowering_rejects_cyclic_temp_definition_in_stale_snapshot() {
    let mut fixture = map_fixture();
    let planned_function = fixture.function.clone();
    let analysis = analyze(&planned_function);
    let plan = planned_loop(&analysis);
    let self_ref = push_local(
        &mut fixture.function.locals,
        "self_ref",
        MirType::I32,
        LocalKind::Temp,
    );
    if let Some(latch) = fixture.function.blocks.get_mut(BasicBlockId::from_raw(2)) {
        latch.statements[0] = Statement::Assign {
            place: Place::Local(self_ref),
            rvalue: Rvalue::Use(copy_local(self_ref)),
        };
    }

    assert!(matches!(
        build_vector_lowering_plan(&fixture.function, plan),
        Err(VectorLoweringRejectReason::CyclicTemp { local, .. }) if local == self_ref
    ));
}

#[test]
fn vector_lowering_rejects_non_indexed_output_in_stale_snapshot() {
    let mut fixture = map_fixture();
    let planned_function = fixture.function.clone();
    let analysis = analyze(&planned_function);
    let plan = planned_loop(&analysis);
    if let Some(latch) = fixture.function.blocks.get_mut(BasicBlockId::from_raw(2)) {
        if let Statement::Assign { place, .. } = &mut latch.statements[0] {
            *place = Place::Global(fixture.output);
        }
    }

    assert!(matches!(
        build_vector_lowering_plan(&fixture.function, plan),
        Err(VectorLoweringRejectReason::UnsupportedOutput { .. })
    ));
}

#[test]
fn vector_lowering_rejects_unconsumed_temp_statement() {
    let mut fixture = map_fixture();
    let dead = push_local(
        &mut fixture.function.locals,
        "dead",
        MirType::I32,
        LocalKind::Temp,
    );
    if let Some(latch) = fixture.function.blocks.get_mut(BasicBlockId::from_raw(2)) {
        latch.statements.insert(
            0,
            Statement::Assign {
                place: Place::Local(dead),
                rvalue: Rvalue::Use(const_i32(1)),
            },
        );
    }

    let analysis = analyze(&fixture.function);
    let plan = planned_loop(&analysis);
    assert!(matches!(
        build_vector_lowering_plan(&fixture.function, plan),
        Err(VectorLoweringRejectReason::UnconsumedWorkStatement { .. })
    ));
}

#[test]
fn vector_lowering_rejects_memory_access_mismatch_in_stale_snapshot() {
    let mut fixture = map_fixture();
    let planned_function = fixture.function.clone();
    let analysis = analyze(&planned_function);
    let plan = planned_loop(&analysis);
    if let Some(latch) = fixture.function.blocks.get_mut(BasicBlockId::from_raw(2)) {
        if let Statement::Assign { rvalue, .. } = &mut latch.statements[0] {
            *rvalue = Rvalue::Use(const_i32(9));
        }
    }

    assert!(matches!(
        build_vector_lowering_plan(&fixture.function, plan),
        Err(VectorLoweringRejectReason::UnconsumedMemoryAccess { .. })
            | Err(VectorLoweringRejectReason::MemoryAccessMismatch { .. })
    ));
}

fn planned_loop(analysis: &VectorPlanAnalysis) -> &VectorPlan {
    match analysis.decision(0) {
        Some(VectorPlanDecision::Planned(plan)) => plan,
        other => panic!("expected legal vector plan, got {other:?}"),
    }
}

fn analyze(function: &MirFunction) -> VectorPlanAnalysis {
    let cfg = Cfg::new(function);
    let doms = DominatorTree::new(function, &cfg);
    let loops = LoopInfo::new(function, &cfg, &doms);
    let nest = LoopNestAnalysis::new(&loops);
    let scev = ScevAnalysis::new_with_loop_info(function, &cfg, &loops);
    let alias = AliasFacts::new(function);
    let memory = MemorySsaLite::new(function, &alias);
    VectorPlanAnalysis::new(function, &cfg, &loops, &nest, &scev, &alias, &memory)
}

fn map_fixture() -> MapFixture {
    let mut locals = Arena::new();
    let bound = push_local(&mut locals, "bound", MirType::I32, LocalKind::Param);
    let induction = push_local(&mut locals, "i", MirType::I32, LocalKind::Source);
    let condition = push_local(&mut locals, "condition", MirType::I32, LocalKind::Temp);
    let input = SymbolId::from_raw(10);
    let output = SymbolId::from_raw(11);

    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements: vec![assign_i32_const(induction, 0)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(condition),
            rvalue: binary_i32(MirBinaryOp::Lt, copy_local(induction), copy_local(bound)),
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
                place: indexed(output, induction),
                rvalue: binary_i32(
                    MirBinaryOp::Add,
                    Operand::Copy(Box::new(indexed(input, induction))),
                    const_i32(7),
                ),
            },
            induction_update(induction),
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(None),
    });

    MapFixture {
        function: MirFunction {
            symbol: SymbolId::from_raw(0),
            sig: FunctionSig {
                params: vec![ParamSig::scalar(HirType::I32)],
                ret: HirType::Void,
            },
            locals,
            blocks,
            entry: BasicBlockId::from_raw(0),
        },
        bound,
        induction,
        input,
        output,
    }
}

fn push_local(locals: &mut Arena<LocalDecl>, name: &str, ty: MirType, kind: LocalKind) -> LocalId {
    locals.push(LocalDecl {
        name: Some(name.to_string()),
        ty,
        object: None,
        kind,
    })
}

fn indexed(symbol: SymbolId, induction: LocalId) -> Place {
    Place::Index {
        base: Box::new(Place::Global(symbol)),
        index: copy_local(induction),
        stride: 1,
        element: ScalarType::I32,
    }
}

fn induction_update(induction: LocalId) -> Statement {
    Statement::Assign {
        place: Place::Local(induction),
        rvalue: binary_i32(MirBinaryOp::Add, copy_local(induction), const_i32(1)),
    }
}

fn assign_i32_const(local: LocalId, value: i32) -> Statement {
    Statement::Assign {
        place: Place::Local(local),
        rvalue: Rvalue::Use(const_i32(value)),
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

fn copy_local(local: LocalId) -> Operand {
    Operand::Copy(Box::new(Place::Local(local)))
}

fn const_i32(value: i32) -> Operand {
    Operand::Const(ConstValue::I32(value))
}
