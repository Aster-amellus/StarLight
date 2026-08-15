use starlight_compiler::collection::Arena;
use starlight_compiler::hir::{ConstValue, FunctionSig, HirType, ParamSig, ScalarType, SymbolId};
use starlight_compiler::mir::analysis::alias::AliasFacts;
use starlight_compiler::mir::analysis::memory_ssa::MemorySsaLite;
use starlight_compiler::mir::analysis::scev::ScevAnalysis;
use starlight_compiler::mir::analysis::{
    ActiveLaneCount, Cfg, DominatorTree, LoopInfo, LoopNestAnalysis, ScalarStatementRef,
    VectorAccessKind, VectorLengthContract, VectorNoWrapObligation, VectorNoWrapProof,
    VectorPlanAnalysis, VectorPlanDecision, VectorPlanRejectReason, VectorTailContract,
};
use starlight_compiler::mir::{
    BasicBlock, BasicBlockId, LocalDecl, LocalId, LocalKind, MirBinaryOp, MirFunction, MirType,
    Operand, Place, Rvalue, Statement, Terminator,
};

struct MapFixture {
    function: MirFunction,
    bound: LocalId,
    induction: LocalId,
    condition: LocalId,
    output: SymbolId,
}

#[test]
fn vector_plan_records_target_neutral_legality_evidence_without_mutating_mir() {
    let fixture = map_fixture(ScalarType::I32, 1, false);
    let before = format!("{:?}", fixture.function);
    let analysis = analyze(&fixture.function);
    let after = format!("{:?}", fixture.function);
    assert_eq!(before, after, "sidecar analysis must not rewrite MIR");

    let Some(VectorPlanDecision::Planned(plan)) = analysis.decision(0) else {
        assert!(false, "expected one legal vector plan: {analysis:?}");
        return;
    };
    assert_eq!(plan.loop_id(), 0);
    assert_eq!(
        plan.scalar_region().blocks(),
        &[BasicBlockId::from_raw(1), BasicBlockId::from_raw(2)]
    );
    assert_eq!(
        plan.scalar_region().work(),
        &[ScalarStatementRef {
            block: BasicBlockId::from_raw(2),
            statement: 0,
        }]
    );
    assert_eq!(
        plan.scalar_region().induction_update(),
        &[ScalarStatementRef {
            block: BasicBlockId::from_raw(2),
            statement: 1,
        }]
    );
    assert_eq!(plan.iteration_space().trip().start(), 0);
    assert_eq!(
        plan.iteration_space().trip().exclusive_bound(),
        &copy_local(fixture.bound)
    );
    assert!(plan.iteration_space().trip().is_zero_clamped());
    assert_eq!(
        plan.iteration_space().vector_length(),
        VectorLengthContract::LoweringSelectedNonZeroI32
    );
    assert_eq!(
        plan.iteration_space().tail(),
        VectorTailContract::ActiveLanes(ActiveLaneCount::MinimumOfRemainingAndVectorLength)
    );
    assert_eq!(plan.scev_proof().induction(), fixture.induction);
    assert_eq!(plan.scev_proof().step(), 1);
    assert_eq!(
        plan.no_wrap_proof(),
        VectorNoWrapProof::ZeroBasedUnitStepSignedLt
    );
    assert_eq!(plan.scalar_boundary_proof().carried(), &[fixture.induction]);
    assert_eq!(plan.accesses().len(), 2);
    assert!(
        plan.accesses()
            .iter()
            .all(|access| access.lane_stride() == 1)
    );
    assert!(
        plan.accesses()
            .iter()
            .any(|access| access.kind() == VectorAccessKind::Read)
    );
    assert!(
        plan.accesses()
            .iter()
            .any(|access| access.kind() == VectorAccessKind::Write)
    );
    assert_eq!(plan.alias_proofs().len(), 1);
}

#[test]
fn vector_plan_rejects_inconsistent_analysis_inputs() {
    let fixture = map_fixture(ScalarType::I32, 1, false);
    let cfg = Cfg::new(&fixture.function);
    let doms = DominatorTree::new(&fixture.function, &cfg);
    let loops = LoopInfo::new(&fixture.function, &cfg, &doms);
    let empty_nest = LoopNestAnalysis::new(&LoopInfo { loops: Vec::new() });
    let scev = ScevAnalysis::new_with_loop_info(&fixture.function, &cfg, &loops);
    let alias = AliasFacts::new(&fixture.function);
    let memory = MemorySsaLite::new(&fixture.function, &alias);
    let analysis = VectorPlanAnalysis::new(
        &fixture.function,
        &cfg,
        &loops,
        &empty_nest,
        &scev,
        &alias,
        &memory,
    );
    assert_eq!(
        rejection_reason(&analysis, 0),
        Some(VectorPlanRejectReason::IncompleteAnalysisEvidence)
    );
}

#[test]
fn vector_plan_rejects_non_innermost_loop() {
    let function = nested_map_function();
    let analysis = analyze(&function);
    assert!(analysis.decisions().iter().any(|decision| {
        matches!(
            decision,
            VectorPlanDecision::Rejected(rejection)
                if rejection.reason() == &VectorPlanRejectReason::NotInnermost
        )
    }));
}

#[test]
fn vector_plan_rejects_noncanonical_counted_control() {
    let mut fixture = map_fixture(ScalarType::I32, 1, false);
    let copied_condition = fixture.function.locals.push(LocalDecl {
        name: Some("copied_condition".to_string()),
        ty: MirType::I32,
        object: None,
        kind: LocalKind::Temp,
    });
    if let Some(header) = fixture.function.blocks.get_mut(BasicBlockId::from_raw(1)) {
        header.statements.push(Statement::Assign {
            place: Place::Local(copied_condition),
            rvalue: Rvalue::Use(copy_local(fixture.condition)),
        });
        if let Terminator::SwitchBool { discr, .. } = &mut header.terminator {
            *discr = copy_local(copied_condition);
        }
    }
    assert_eq!(
        rejection_reason(&analyze(&fixture.function), 0),
        Some(VectorPlanRejectReason::NotCanonicalCountedLoop)
    );
}

#[test]
fn vector_plan_rejects_non_unit_induction_step() {
    let mut fixture = map_fixture(ScalarType::I32, 1, false);
    replace_induction_update(&mut fixture.function, fixture.induction, 2);
    assert_eq!(
        rejection_reason(&analyze(&fixture.function), 0),
        Some(VectorPlanRejectReason::UnsupportedInductionStep { step: 2 })
    );
}

#[test]
fn vector_plan_rejects_early_exit() {
    let mut fixture = map_fixture(ScalarType::I32, 1, false);
    if let Some(latch) = fixture.function.blocks.get_mut(BasicBlockId::from_raw(2)) {
        latch.terminator = Terminator::SwitchBool {
            discr: copy_local(fixture.condition),
            false_target: BasicBlockId::from_raw(3),
            true_target: BasicBlockId::from_raw(1),
        };
    }
    assert_eq!(
        rejection_reason(&analyze(&fixture.function), 0),
        Some(VectorPlanRejectReason::HasEarlyExit)
    );
}

#[test]
fn vector_plan_rejects_call_in_loop() {
    let mut fixture = map_fixture(ScalarType::I32, 1, false);
    if let Some(latch) = fixture.function.blocks.get_mut(BasicBlockId::from_raw(2)) {
        latch.terminator = Terminator::Call {
            callee: SymbolId::from_raw(90),
            args: Vec::new(),
            destination: None,
            target: BasicBlockId::from_raw(1),
        };
    }
    assert_eq!(
        rejection_reason(&analyze(&fixture.function), 0),
        Some(VectorPlanRejectReason::ContainsCall)
    );
}

#[test]
fn vector_plan_rejects_missing_zero_start_proof() {
    let mut fixture = map_fixture(ScalarType::I32, 1, false);
    if let Some(preheader) = fixture.function.blocks.get_mut(BasicBlockId::from_raw(0)) {
        preheader.statements[0] = assign_i32_const(fixture.induction, 1);
    }
    assert_eq!(
        rejection_reason(&analyze(&fixture.function), 0),
        Some(VectorPlanRejectReason::MissingNoWrapProof(
            VectorNoWrapObligation::ZeroStart
        ))
    );
}

#[test]
fn vector_plan_rejects_a_stale_zero_definition_for_the_start_local() {
    let mut fixture = map_fixture(ScalarType::I32, 1, false);
    let start = fixture.function.locals.push(LocalDecl {
        name: Some("start".to_string()),
        ty: MirType::I32,
        object: None,
        kind: LocalKind::Temp,
    });
    if let Some(preheader) = fixture.function.blocks.get_mut(BasicBlockId::from_raw(0)) {
        preheader.statements = vec![
            assign_i32_const(start, 0),
            assign_i32_const(start, 5),
            Statement::Assign {
                place: Place::Local(fixture.induction),
                rvalue: Rvalue::Use(copy_local(start)),
            },
        ];
    }

    assert_eq!(
        rejection_reason(&analyze(&fixture.function), 0),
        Some(VectorPlanRejectReason::MissingNoWrapProof(
            VectorNoWrapObligation::ZeroStart
        ))
    );
}

#[test]
fn vector_plan_rejects_loop_variant_trip_bound() {
    let mut fixture = map_fixture(ScalarType::I32, 1, false);
    if let Some(latch) = fixture.function.blocks.get_mut(BasicBlockId::from_raw(2)) {
        latch.statements.insert(
            1,
            Statement::Assign {
                place: Place::Local(fixture.bound),
                rvalue: binary_i32(MirBinaryOp::Mul, copy_local(fixture.bound), const_i32(1)),
            },
        );
    }
    assert_eq!(
        rejection_reason(&analyze(&fixture.function), 0),
        Some(VectorPlanRejectReason::MissingNoWrapProof(
            VectorNoWrapObligation::StableI32ExclusiveBound
        ))
    );
}

#[test]
fn vector_plan_rejects_loop_carried_scalar() {
    let mut fixture = map_fixture(ScalarType::I32, 1, false);
    let carried = fixture.function.locals.push(LocalDecl {
        name: Some("carried".to_string()),
        ty: MirType::I32,
        object: None,
        kind: LocalKind::Source,
    });
    if let Some(preheader) = fixture.function.blocks.get_mut(BasicBlockId::from_raw(0)) {
        preheader.statements.push(assign_i32_const(carried, 0));
    }
    if let Some(latch) = fixture.function.blocks.get_mut(BasicBlockId::from_raw(2)) {
        latch.statements.insert(
            0,
            Statement::Assign {
                place: Place::Local(carried),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(carried), const_i32(1)),
            },
        );
    }
    assert_eq!(
        rejection_reason(&analyze(&fixture.function), 0),
        Some(VectorPlanRejectReason::LoopCarriedScalar { local: carried })
    );
}

#[test]
fn vector_plan_rejects_address_exposed_scalar_input() {
    let mut fixture = map_fixture(ScalarType::I32, 1, false);
    let scalar = fixture.function.locals.push(LocalDecl {
        name: Some("scalar".to_string()),
        ty: MirType::I32,
        object: None,
        kind: LocalKind::Source,
    });
    let pointer = fixture.function.locals.push(LocalDecl {
        name: Some("pointer".to_string()),
        ty: MirType::Pointer {
            pointee: ScalarType::I32,
        },
        object: None,
        kind: LocalKind::Temp,
    });
    if let Some(preheader) = fixture.function.blocks.get_mut(BasicBlockId::from_raw(0)) {
        preheader.statements.extend([
            assign_i32_const(scalar, 1),
            Statement::Assign {
                place: Place::Local(pointer),
                rvalue: Rvalue::AddressOf(Place::Local(scalar)),
            },
        ]);
    }
    if let Some(latch) = fixture.function.blocks.get_mut(BasicBlockId::from_raw(2)) {
        if let Some(Statement::Assign { rvalue, .. }) = latch.statements.first_mut() {
            *rvalue = binary_i32(
                MirBinaryOp::Add,
                Operand::Copy(Box::new(indexed(
                    SymbolId::from_raw(10),
                    fixture.induction,
                    1,
                    ScalarType::I32,
                ))),
                copy_local(scalar),
            );
        }
    }
    assert_eq!(
        rejection_reason(&analyze(&fixture.function), 0),
        Some(VectorPlanRejectReason::UnstableScalarInput { local: scalar })
    );
}

#[test]
fn vector_plan_rejects_opaque_memory_effect() {
    let mut fixture = map_fixture(ScalarType::I32, 1, false);
    if let Some(latch) = fixture.function.blocks.get_mut(BasicBlockId::from_raw(2)) {
        latch.statements.insert(
            0,
            Statement::ZeroInit {
                place: indexed(fixture.output, fixture.induction, 1, ScalarType::I32),
                elements: 1,
                element: ScalarType::I32,
            },
        );
    }
    assert_eq!(
        rejection_reason(&analyze(&fixture.function), 0),
        Some(VectorPlanRejectReason::UnsupportedMemoryEffect)
    );
}

#[test]
fn vector_plan_rejects_loop_without_load_store_map() {
    let mut fixture = map_fixture(ScalarType::I32, 1, false);
    if let Some(latch) = fixture.function.blocks.get_mut(BasicBlockId::from_raw(2)) {
        latch.statements = vec![induction_update(fixture.induction, 1)];
    }
    assert_eq!(
        rejection_reason(&analyze(&fixture.function), 0),
        Some(VectorPlanRejectReason::MissingLoadStoreMap)
    );
}

#[test]
fn vector_plan_rejects_non_i32_map() {
    let fixture = map_fixture(ScalarType::F32, 1, false);
    assert_eq!(
        rejection_reason(&analyze(&fixture.function), 0),
        Some(VectorPlanRejectReason::UnsupportedElementType {
            element: ScalarType::F32,
        })
    );
}

#[test]
fn vector_plan_rejects_non_unit_memory_stride() {
    let fixture = map_fixture(ScalarType::I32, 2, false);
    assert!(matches!(
        rejection_reason(&analyze(&fixture.function), 0),
        Some(VectorPlanRejectReason::NonUnitStride { .. })
    ));
}

#[test]
fn vector_plan_rejects_may_alias_load_and_store() {
    let fixture = map_fixture(ScalarType::I32, 1, true);
    assert!(matches!(
        rejection_reason(&analyze(&fixture.function), 0),
        Some(VectorPlanRejectReason::MayAlias { .. })
    ));
}

#[test]
fn vector_plan_rejects_incomplete_memory_ssa() {
    let fixture = map_fixture(ScalarType::I32, 1, false);
    let invalid = invalid_cfg_function();
    let invalid_alias = AliasFacts::new(&invalid);
    let memory = MemorySsaLite::new(&invalid, &invalid_alias);
    assert!(!memory.is_complete());
    let analysis = analyze_with_memory(&fixture.function, &memory);
    assert_eq!(
        rejection_reason(&analysis, 0),
        Some(VectorPlanRejectReason::MemorySsaIncomplete)
    );
}

#[test]
fn vector_plan_rejects_memory_ssa_from_another_function() {
    let fixture = map_fixture(ScalarType::I32, 1, false);
    let empty = empty_function();
    let empty_alias = AliasFacts::new(&empty);
    let memory = MemorySsaLite::new(&empty, &empty_alias);
    assert!(memory.is_complete());
    let analysis = analyze_with_memory(&fixture.function, &memory);
    assert!(matches!(
        rejection_reason(&analysis, 0),
        Some(VectorPlanRejectReason::MemorySsaMismatch { .. })
    ));
}

#[test]
fn vector_plan_bounds_pairwise_alias_work() {
    let mut fixture = map_fixture(ScalarType::I32, 1, false);
    let mut reads = Vec::new();
    for raw in 0..255u32 {
        let temporary = fixture.function.locals.push(LocalDecl {
            name: Some(format!("read_{raw}")),
            ty: MirType::I32,
            object: None,
            kind: LocalKind::Temp,
        });
        reads.push(Statement::Assign {
            place: Place::Local(temporary),
            rvalue: Rvalue::Use(Operand::Copy(Box::new(indexed(
                SymbolId::from_raw(100 + raw),
                fixture.induction,
                1,
                ScalarType::I32,
            )))),
        });
    }
    if let Some(latch) = fixture.function.blocks.get_mut(BasicBlockId::from_raw(2)) {
        latch.statements.splice(0..0, reads);
    }
    assert_eq!(
        rejection_reason(&analyze(&fixture.function), 0),
        Some(VectorPlanRejectReason::AnalysisBudgetExceeded {
            accesses: 257,
            limit: 256,
        })
    );
}

fn analyze(function: &MirFunction) -> VectorPlanAnalysis {
    let alias = AliasFacts::new(function);
    let memory = MemorySsaLite::new(function, &alias);
    analyze_with_facts(function, &alias, &memory)
}

fn analyze_with_memory(function: &MirFunction, memory: &MemorySsaLite) -> VectorPlanAnalysis {
    let alias = AliasFacts::new(function);
    analyze_with_facts(function, &alias, memory)
}

fn analyze_with_facts(
    function: &MirFunction,
    alias: &AliasFacts,
    memory: &MemorySsaLite,
) -> VectorPlanAnalysis {
    let cfg = Cfg::new(function);
    let doms = DominatorTree::new(function, &cfg);
    let loops = LoopInfo::new(function, &cfg, &doms);
    let nest = LoopNestAnalysis::new(&loops);
    let scev = ScevAnalysis::new_with_loop_info(function, &cfg, &loops);
    VectorPlanAnalysis::new(function, &cfg, &loops, &nest, &scev, alias, memory)
}

fn rejection_reason(
    analysis: &VectorPlanAnalysis,
    loop_id: usize,
) -> Option<VectorPlanRejectReason> {
    match analysis.decision(loop_id) {
        Some(VectorPlanDecision::Rejected(rejection)) => Some(rejection.reason().clone()),
        Some(VectorPlanDecision::Planned(_)) | None => None,
    }
}

fn map_fixture(element: ScalarType, stride: usize, same_base: bool) -> MapFixture {
    let mut locals = Arena::new();
    let bound = push_local(&mut locals, "bound", MirType::I32, LocalKind::Param);
    let induction = push_local(&mut locals, "i", MirType::I32, LocalKind::Source);
    let condition = push_local(&mut locals, "condition", MirType::I32, LocalKind::Temp);
    let input = SymbolId::from_raw(10);
    let output = if same_base {
        input
    } else {
        SymbolId::from_raw(11)
    };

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
                place: indexed(output, induction, stride, element),
                rvalue: Rvalue::Use(Operand::Copy(Box::new(indexed(
                    input, induction, stride, element,
                )))),
            },
            induction_update(induction, 1),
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
        condition,
        output,
    }
}

fn nested_map_function() -> MirFunction {
    let mut locals = Arena::new();
    let bound = push_local(&mut locals, "bound", MirType::I32, LocalKind::Param);
    let outer = push_local(&mut locals, "outer", MirType::I32, LocalKind::Source);
    let outer_condition = push_local(
        &mut locals,
        "outer_condition",
        MirType::I32,
        LocalKind::Temp,
    );
    let inner = push_local(&mut locals, "inner", MirType::I32, LocalKind::Source);
    let inner_condition = push_local(
        &mut locals,
        "inner_condition",
        MirType::I32,
        LocalKind::Temp,
    );
    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements: vec![assign_i32_const(outer, 0)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(outer_condition),
            rvalue: binary_i32(MirBinaryOp::Lt, copy_local(outer), copy_local(bound)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(outer_condition),
            false_target: BasicBlockId::from_raw(6),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![assign_i32_const(inner, 0)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(inner_condition),
            rvalue: binary_i32(MirBinaryOp::Lt, copy_local(inner), copy_local(bound)),
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(inner_condition),
            false_target: BasicBlockId::from_raw(5),
            true_target: BasicBlockId::from_raw(4),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: indexed(SymbolId::from_raw(21), inner, 1, ScalarType::I32),
                rvalue: Rvalue::Use(Operand::Copy(Box::new(indexed(
                    SymbolId::from_raw(20),
                    inner,
                    1,
                    ScalarType::I32,
                )))),
            },
            induction_update(inner, 1),
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
    });
    blocks.push(BasicBlock {
        statements: vec![induction_update(outer, 1)],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(None),
    });
    MirFunction {
        symbol: SymbolId::from_raw(1),
        sig: FunctionSig {
            params: vec![ParamSig::scalar(HirType::I32)],
            ret: HirType::Void,
        },
        locals,
        blocks,
        entry: BasicBlockId::from_raw(0),
    }
}

fn empty_function() -> MirFunction {
    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(None),
    });
    MirFunction {
        symbol: SymbolId::from_raw(2),
        sig: FunctionSig {
            params: Vec::new(),
            ret: HirType::Void,
        },
        locals: Arena::new(),
        blocks,
        entry: BasicBlockId::from_raw(0),
    }
}

fn invalid_cfg_function() -> MirFunction {
    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Goto(BasicBlockId::from_raw(99)),
    });
    MirFunction {
        symbol: SymbolId::from_raw(3),
        sig: FunctionSig {
            params: Vec::new(),
            ret: HirType::Void,
        },
        locals: Arena::new(),
        blocks,
        entry: BasicBlockId::from_raw(0),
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

fn indexed(symbol: SymbolId, induction: LocalId, stride: usize, element: ScalarType) -> Place {
    Place::Index {
        base: Box::new(Place::Global(symbol)),
        index: copy_local(induction),
        stride,
        element,
    }
}

fn replace_induction_update(function: &mut MirFunction, induction: LocalId, step: i32) {
    if let Some(latch) = function.blocks.get_mut(BasicBlockId::from_raw(2)) {
        if let Some(statement) = latch.statements.last_mut() {
            *statement = induction_update(induction, step);
        }
    }
}

fn induction_update(induction: LocalId, step: i32) -> Statement {
    Statement::Assign {
        place: Place::Local(induction),
        rvalue: binary_i32(MirBinaryOp::Add, copy_local(induction), const_i32(step)),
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
