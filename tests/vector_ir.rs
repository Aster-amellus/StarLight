use starlight_compiler::codegen::target::{BuiltinProfile, TargetProfile};
use starlight_compiler::codegen::vector::{
    AbiSpec, InactiveLanePolicy, MaskRepresentation, RegisterRef, VectorCallingConvention,
};
use starlight_compiler::collection::Arena;
use starlight_compiler::hir::{ConstValue, FunctionSig, HirType, ScalarType, SymbolId};
use starlight_compiler::mir::analysis::alias::AliasFacts;
use starlight_compiler::mir::analysis::memory_ssa::MemorySsaLite;
use starlight_compiler::mir::analysis::scev::ScevAnalysis;
use starlight_compiler::mir::analysis::{
    Cfg, DominatorTree, LoopInfo, LoopNestAnalysis, VectorPlanAnalysis, VectorPlanDecision,
    VirNodeKind, VirProducer, VirRejectReason, VirStoreKind, admitted_vir_cost,
    build_slp_vir_slices, build_vector_lowering_plan, estimate_vir_cost, legalize_vir_plan,
    verify_vir_plan,
};
use starlight_compiler::mir::{
    BasicBlock, BasicBlockId, LocalDecl, LocalId, LocalKind, MirBinaryOp, MirFunction, MirType,
    Operand, Place, Rvalue, Statement, Terminator,
};

#[test]
fn loop_lowering_plan_round_trips_through_vir_gate() {
    let fixture = loop_fixture();
    let analysis = analyze(&fixture.function);
    let Some(VectorPlanDecision::Planned(plan)) = analysis.decision(0) else {
        panic!("expected legal vector loop: {analysis:?}");
    };
    let lowering = build_vector_lowering_plan(&fixture.function, plan)
        .unwrap_or_else(|reason| panic!("lowering recipe failed: {reason:?}"));
    let vir =
        starlight_compiler::mir::analysis::VirFunctionPlan::from_loop_lowering_plan(&lowering);

    verify_vir_plan(&vir).unwrap_or_else(|reason| panic!("VIR verifier failed: {reason:?}"));
    let target = BuiltinProfile::Rvv10Scalable {
        minimum_vector_bits: 128,
    }
    .executable()
    .unwrap_or_else(|error| panic!("target validation failed: {error}"));
    let executable = legalize_vir_plan(&target, &vir)
        .unwrap_or_else(|reason| panic!("VIR legalization failed: {reason:?}"));
    assert!(admitted_vir_cost(estimate_vir_cost(&executable)));
}

#[test]
fn slp_builder_packs_contiguous_i32_binary_stores() {
    let function = slp_fixture(MirBinaryOp::Add, true);
    let slices = build_slp_vir_slices(&function);

    assert_eq!(slices.len(), 1);
    let slice = &slices[0];
    assert_eq!(
        slice.producer(),
        VirProducer::Slp {
            block: BasicBlockId::from_raw(0),
            first_statement: 0,
            statements_per_lane: 1
        }
    );
    assert_eq!(slice.nodes().len(), 3);
    assert!(matches!(
        slice.nodes()[0].kind(),
        VirNodeKind::SlpUnitStrideLoadI32 { lanes: 4, .. }
    ));
    assert!(matches!(
        slice.nodes()[1].kind(),
        VirNodeKind::ScalarSplatI32 { .. }
    ));
    assert!(matches!(
        slice.stores()[0].kind(),
        VirStoreKind::SlpUnitStrideI32 { lanes: 4, .. }
    ));

    let target = BuiltinProfile::Rvv10Fixed { vector_bits: 128 }
        .executable()
        .unwrap_or_else(|error| panic!("target validation failed: {error}"));
    legalize_vir_plan(&target, slice)
        .unwrap_or_else(|reason| panic!("SLP VIR legalization failed: {reason:?}"));
}

#[test]
fn slp_builder_preserves_2048_lanes_without_u8_truncation() {
    let function = slp_fixture_lanes(MirBinaryOp::Add, 2048, true);
    let slices = build_slp_vir_slices(&function);
    assert_eq!(slices.len(), 1);
    assert!(matches!(
        slices[0].stores()[0].kind(),
        VirStoreKind::SlpUnitStrideI32 { lanes: 2048, .. }
    ));
    let target = BuiltinProfile::Rvv10Fixed { vector_bits: 65536 }
        .executable()
        .unwrap_or_else(|error| panic!("target validation failed: {error}"));
    legalize_vir_plan(&target, &slices[0])
        .unwrap_or_else(|reason| panic!("2048-lane SLP legalization failed: {reason:?}"));
}

#[test]
fn slp_legalization_rejects_lanes_wider_than_fixed_vlen() {
    let function = slp_fixture_lanes(MirBinaryOp::Add, 2049, true);
    let slices = build_slp_vir_slices(&function);
    assert_eq!(slices.len(), 1);
    let target = BuiltinProfile::Rvv10Fixed { vector_bits: 65536 }
        .executable()
        .unwrap_or_else(|error| panic!("target validation failed: {error}"));
    assert!(matches!(
        legalize_vir_plan(&target, &slices[0]),
        Err(VirRejectReason::FixedLanesExceedTarget {
            lanes: 2049,
            minimum_bits: 65536
        })
    ));
}

#[test]
fn vir_legalization_accepts_custom_predicated_capabilities() {
    let function = slp_fixture(MirBinaryOp::Add, true);
    let slices = build_slp_vir_slices(&function);
    assert_eq!(slices.len(), 1);
    let mut draft = BuiltinProfile::Rvv10Fixed { vector_bits: 128 }.draft();
    draft.profile = Some(TargetProfile::CustomPredicated {
        name: "portable_pred".to_string(),
        revision: 1,
    });
    if let Some(mask) = &mut draft.mask {
        mask.representation = MaskRepresentation::PredicateRegisters;
        mask.inactive_lane_policies =
            vec![InactiveLanePolicy::Merge, InactiveLanePolicy::Undisturbed];
    }
    if let Some(registers) = &mut draft.registers {
        registers.predicate_registers = 8;
        registers.dedicated_mask = Some(RegisterRef::Predicate(0));
    }
    draft.abi = Some(AbiSpec {
        convention: VectorCallingConvention::CustomPredicated,
        stack_alignment_bytes: 16,
        vector_arguments: Vec::new(),
        vector_returns: Vec::new(),
        predicate_arguments: Vec::new(),
        predicate_returns: Vec::new(),
        callee_saved_vectors: Vec::new(),
        callee_saved_predicates: Vec::new(),
        preserves_vector_length_state: false,
    });
    let target = draft
        .validate()
        .unwrap_or_else(|error| panic!("custom target validation failed: {error}"));
    legalize_vir_plan(&target, &slices[0])
        .unwrap_or_else(|reason| panic!("custom VIR legalization failed: {reason:?}"));
}

#[test]
fn slp_builder_rejects_non_contiguous_store_run() {
    let function = slp_fixture(MirBinaryOp::Add, false);
    assert!(build_slp_vir_slices(&function).is_empty());
}

#[test]
fn slp_builder_rejects_unsupported_binary_op() {
    let function = slp_fixture(MirBinaryOp::Div, true);
    assert!(build_slp_vir_slices(&function).is_empty());
}

fn analyze(function: &MirFunction) -> VectorPlanAnalysis {
    let cfg = Cfg::new(function);
    let dominators = DominatorTree::new(function, &cfg);
    let loops = LoopInfo::new(function, &cfg, &dominators);
    let nest = LoopNestAnalysis::new(&loops);
    let scev = ScevAnalysis::new_with_loop_info(function, &cfg, &loops);
    let alias = AliasFacts::new(function);
    let memory = MemorySsaLite::new(function, &alias);
    VectorPlanAnalysis::new(function, &cfg, &loops, &nest, &scev, &alias, &memory)
}

struct LoopFixture {
    function: MirFunction,
}

fn loop_fixture() -> LoopFixture {
    let mut locals = Arena::new();
    let bound = push_local(&mut locals, MirType::I32, LocalKind::Param);
    let induction = push_local(&mut locals, MirType::I32, LocalKind::Source);
    let condition = push_local(&mut locals, MirType::I32, LocalKind::Temp);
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
                place: indexed_induction(output, induction),
                rvalue: binary_i32(
                    MirBinaryOp::Add,
                    Operand::Copy(Box::new(indexed_induction(input, induction))),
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

    LoopFixture {
        function: MirFunction {
            symbol: SymbolId::from_raw(0),
            sig: FunctionSig {
                params: Vec::new(),
                ret: HirType::Void,
            },
            locals,
            blocks,
            entry: BasicBlockId::from_raw(0),
        },
    }
}

fn slp_fixture(op: MirBinaryOp, contiguous: bool) -> MirFunction {
    slp_fixture_lanes(op, 4, contiguous)
}

fn slp_fixture_lanes(op: MirBinaryOp, lanes: i32, contiguous: bool) -> MirFunction {
    let locals = Arena::new();
    let input = SymbolId::from_raw(20);
    let output = SymbolId::from_raw(21);
    let mut statements = Vec::new();
    for lane in 0..lanes {
        let store_index = if contiguous { lane } else { lane * 2 };
        statements.push(Statement::Assign {
            place: indexed_const(output, store_index),
            rvalue: binary_i32(
                op,
                Operand::Copy(Box::new(indexed_const(input, lane))),
                const_i32(3),
            ),
        });
    }
    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements,
        terminator: Terminator::Return(None),
    });
    MirFunction {
        symbol: SymbolId::from_raw(1),
        sig: FunctionSig {
            params: Vec::new(),
            ret: HirType::Void,
        },
        locals,
        blocks,
        entry: BasicBlockId::from_raw(0),
    }
}

fn push_local(locals: &mut Arena<LocalDecl>, ty: MirType, kind: LocalKind) -> LocalId {
    locals.push(LocalDecl {
        name: None,
        ty,
        object: None,
        kind,
    })
}

fn assign_i32_const(local: LocalId, value: i32) -> Statement {
    Statement::Assign {
        place: Place::Local(local),
        rvalue: Rvalue::Use(const_i32(value)),
    }
}

fn induction_update(induction: LocalId) -> Statement {
    Statement::Assign {
        place: Place::Local(induction),
        rvalue: binary_i32(MirBinaryOp::Add, copy_local(induction), const_i32(1)),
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

fn indexed_induction(symbol: SymbolId, induction: LocalId) -> Place {
    Place::Index {
        base: Box::new(Place::Global(symbol)),
        index: copy_local(induction),
        stride: 1,
        element: ScalarType::I32,
    }
}

fn indexed_const(symbol: SymbolId, index: i32) -> Place {
    Place::Index {
        base: Box::new(Place::Global(symbol)),
        index: const_i32(index),
        stride: 1,
        element: ScalarType::I32,
    }
}
