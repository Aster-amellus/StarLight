use starlight_compiler::collection::Arena;
use starlight_compiler::hir::{ConstValue, FunctionSig, HirType, ParamSig, ScalarType, SymbolId};
use starlight_compiler::mir::analysis::affine::{
    AffineResolver, AffineValueFact, RuntimeAffineIndexFact,
};
use starlight_compiler::mir::analysis::alias::{AliasFacts, MemoryBase, MemoryClobber, MemoryKey};
use starlight_compiler::mir::analysis::evaluation::{EvaluationFacts, EvaluationProof};
use starlight_compiler::mir::analysis::memory_effects::RegionMemoryEffects;
use starlight_compiler::mir::analysis::memory_ssa::{
    MemoryAccess, MemoryAccessKind, MemoryLocation, MemoryPhiId, MemorySsaLite, ReachingMemoryDef,
    StoredValueFact,
};
use starlight_compiler::mir::analysis::range::{
    I32NoWrapFact, IntRangeFact, RangeFacts, RangeState, prove_i32_binary_no_wrap_facts,
};
use starlight_compiler::mir::analysis::reaching_definition::{
    DefLocation, DefSite, I32ConstantFact, ProgramPoint, ReachingDefinitionAnalysis,
    ReachingOrigin, ReachingUnknown, RegionDefinitionFact,
};
use starlight_compiler::mir::analysis::scev::{ScevAnalysis, ScevValue};
use starlight_compiler::mir::analysis::value_stability::{
    ValueSource, ValueStability, ValueStabilityUnknown,
};
use starlight_compiler::mir::analysis::{Cfg, DominatorTree, LoopInfo, LoopNestAnalysis};
use starlight_compiler::mir::core::expr::{
    assign_i32_binary, assign_i32_const, const_i32, copy_local,
};
use starlight_compiler::mir::core::loop_facts::{LoopRegion, LoopValueContract};
use starlight_compiler::mir::core::loop_shape::{
    CountedLoop, LoopSimplifyForm, analyze_counted_loop,
};
use starlight_compiler::mir::core::visit::{
    CopyLoadKind, PlaceContext, map_statement_copy_loads, visit_statement_copy_loads,
    visit_statement_place_roots_mut, visit_statement_read_places,
};
use starlight_compiler::mir::pass_manager::{MirAnalysisKind, MirPassContext};
use starlight_compiler::mir::passes::framework::AnalysisUsage;
use starlight_compiler::mir::ssa::SsaLitePlan;
use starlight_compiler::mir::{
    BasicBlock, BasicBlockId, LocalDecl, LocalId, LocalKind, MirBinaryOp, MirFunction,
    MirObjectType, MirType, Operand, Place, Rvalue, Statement, Terminator,
};

#[test]
fn mutable_place_root_visitor_preserves_context_and_source_order() {
    let write_root = Place::Index {
        base: Box::new(Place::Global(SymbolId::from_raw(0))),
        index: Operand::Copy(Box::new(Place::Local(LocalId::from_raw(0)))),
        stride: 4,
        element: ScalarType::I32,
    };
    let read_root = Place::Index {
        base: Box::new(Place::Global(SymbolId::from_raw(1))),
        index: Operand::Copy(Box::new(Place::Local(LocalId::from_raw(1)))),
        stride: 4,
        element: ScalarType::I32,
    };
    let mut statement = Statement::Assign {
        place: write_root.clone(),
        rvalue: Rvalue::Use(Operand::Copy(Box::new(read_root.clone()))),
    };
    let mut visited = Vec::new();

    visit_statement_place_roots_mut(&mut statement, &mut |place, context| {
        visited.push((place.clone(), context));
        *place = match context {
            PlaceContext::WriteTarget => Place::Local(LocalId::from_raw(2)),
            PlaceContext::Value => Place::Local(LocalId::from_raw(3)),
        };
    });

    assert_eq!(
        visited,
        vec![
            (write_root, PlaceContext::WriteTarget),
            (read_root, PlaceContext::Value),
        ]
    );
    assert_eq!(
        statement,
        Statement::Assign {
            place: Place::Local(LocalId::from_raw(2)),
            rvalue: Rvalue::Use(Operand::Copy(Box::new(Place::Local(LocalId::from_raw(3))))),
        }
    );
}

#[test]
fn read_place_visitor_distinguishes_address_inputs_from_memory_reads() {
    let index = |symbol, local| Place::Index {
        base: Box::new(Place::Global(SymbolId::from_raw(symbol))),
        index: Operand::Copy(Box::new(Place::Local(LocalId::from_raw(local)))),
        stride: 4,
        element: ScalarType::I32,
    };
    let destination = index(0, 0);
    let addressed = index(1, 1);
    let loaded = index(2, 2);

    let address_of = Statement::Assign {
        place: destination,
        rvalue: Rvalue::AddressOf(addressed),
    };
    let mut reads = Vec::new();
    visit_statement_read_places(&address_of, &mut |place| reads.push(place.clone()));
    assert_eq!(
        reads,
        vec![
            Place::Local(LocalId::from_raw(0)),
            Place::Local(LocalId::from_raw(1)),
        ]
    );

    let load = Statement::Assign {
        place: Place::Local(LocalId::from_raw(3)),
        rvalue: Rvalue::Load(loaded.clone()),
    };
    reads.clear();
    visit_statement_read_places(&load, &mut |place| reads.push(place.clone()));
    assert_eq!(reads, vec![Place::Local(LocalId::from_raw(2)), loaded]);
}

#[test]
fn copy_load_mapper_preserves_load_kind_and_address_order() {
    let index_global = Place::Global(SymbolId::from_raw(1));
    let indexed = Place::Index {
        base: Box::new(Place::Global(SymbolId::from_raw(0))),
        index: Operand::Copy(Box::new(index_global.clone())),
        stride: 4,
        element: ScalarType::I32,
    };
    let mut statement = Statement::Assign {
        place: Place::Local(LocalId::from_raw(0)),
        rvalue: Rvalue::Binary {
            op: MirBinaryOp::Add,
            lhs: Operand::Copy(Box::new(indexed.clone())),
            rhs: Operand::Move(Box::new(Place::Global(SymbolId::from_raw(2)))),
            ty: ScalarType::I32,
        },
    };
    let mut visited = Vec::new();
    visit_statement_copy_loads(&statement, &mut |place, kind| {
        visited.push((place.clone(), kind));
        false
    });
    assert_eq!(
        visited,
        vec![
            (indexed, CopyLoadKind::OperandCopy),
            (index_global.clone(), CopyLoadKind::OperandCopy),
        ]
    );

    map_statement_copy_loads(&mut statement, &mut |place, kind| {
        (kind == CopyLoadKind::OperandCopy && *place == index_global)
            .then_some(LocalId::from_raw(3))
    });
    let Statement::Assign {
        rvalue: Rvalue::Binary { lhs, rhs, .. },
        ..
    } = statement
    else {
        panic!("expected binary assignment");
    };
    let Operand::Copy(lhs_place) = lhs else {
        panic!("expected copied indexed lhs");
    };
    let Place::Index { index, .. } = lhs_place.as_ref() else {
        panic!("expected indexed lhs");
    };
    assert_eq!(
        index,
        &Operand::Copy(Box::new(Place::Local(LocalId::from_raw(3))))
    );
    assert_eq!(
        rhs,
        Operand::Move(Box::new(Place::Global(SymbolId::from_raw(2))))
    );

    let explicit_place = Place::Global(SymbolId::from_raw(4));
    let mut explicit = Statement::Assign {
        place: Place::Local(LocalId::from_raw(4)),
        rvalue: Rvalue::Load(explicit_place.clone()),
    };
    visited.clear();
    visit_statement_copy_loads(&explicit, &mut |place, kind| {
        visited.push((place.clone(), kind));
        true
    });
    assert_eq!(
        visited,
        vec![(explicit_place.clone(), CopyLoadKind::ExplicitLoad)]
    );
    map_statement_copy_loads(&mut explicit, &mut |place, kind| {
        (kind == CopyLoadKind::ExplicitLoad && *place == explicit_place)
            .then_some(LocalId::from_raw(5))
    });
    assert!(matches!(
        explicit,
        Statement::Assign {
            rvalue: Rvalue::Use(Operand::Copy(place)),
            ..
        } if *place == Place::Local(LocalId::from_raw(5))
    ));
}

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
    let Some(natural_loop) = loops.loops.iter().find(|natural_loop| {
        natural_loop.header == header && natural_loop.unique_latch() == Some(latch)
    }) else {
        panic!("expected loop header bb1 latch bb2, got {:?}", loops.loops);
    };

    assert_eq!(natural_loop.blocks, vec![header, latch]);
}

#[test]
fn loop_region_exposes_canonical_entry_and_exit_boundary() {
    let function = loop_function();
    let cfg = Cfg::new(&function);
    let doms = DominatorTree::new(&function, &cfg);
    let loops = LoopInfo::new(&function, &cfg, &doms);
    let natural_loop = &loops.loops[0];
    let region = LoopRegion::from_natural_loop(&function, &cfg, natural_loop)
        .unwrap_or_else(|| panic!("expected valid loop region"));
    let preheader = BasicBlockId::from_raw(0);
    let latch = BasicBlockId::from_raw(2);
    let exit = BasicBlockId::from_raw(3);

    assert!(region.has_single_external_entry(natural_loop.header, Some(preheader)));
    assert_eq!(region.dedicated_exits(&cfg), Some(vec![exit]));
    assert!(region.has_only_header_exit(natural_loop.header, Some(exit)));

    let form = LoopSimplifyForm::analyze(&function, &cfg, natural_loop)
        .unwrap_or_else(|| panic!("expected loop-simplify form"));
    assert_eq!(form.preheader(), preheader);
    assert_eq!(form.header(), natural_loop.header);
    assert_eq!(form.latch(), latch);
    assert_eq!(form.unique_plain_goto_latch(&function), Some(latch));
    assert_eq!(form.dedicated_exits(), &[exit]);
    assert_eq!(form.region().blocks(), region.blocks());
}

#[test]
fn loop_value_contract_classifies_inputs_carried_values_and_outputs() {
    let (function, input, induction, carried, output, condition) = loop_value_contract_function();
    let cfg = Cfg::new(&function);
    let doms = DominatorTree::new(&function, &cfg);
    let loops = LoopInfo::new(&function, &cfg, &doms);
    let natural_loop = loops
        .loops
        .iter()
        .find(|natural_loop| natural_loop.header == BasicBlockId::from_raw(1))
        .unwrap_or_else(|| panic!("expected loop header bb1"));
    let form = LoopSimplifyForm::analyze(&function, &cfg, natural_loop)
        .unwrap_or_else(|| panic!("expected loop-simplify form"));
    let contract =
        LoopValueContract::analyze(&function, &cfg, &form).unwrap_or_else(|err| panic!("{err}"));

    assert_eq!(contract.defined(), &[induction, carried, output, condition]);
    assert_eq!(contract.inputs(), &[input]);
    assert_eq!(contract.carried(), &[induction, carried, output]);
    assert_eq!(contract.outputs().len(), 1);
    assert_eq!(contract.outputs()[0].local(), output);
    assert_eq!(contract.outputs()[0].exits(), &[BasicBlockId::from_raw(3)]);
    assert!(!contract.has_address_exposed_defs());
}

#[test]
fn reaching_definition_reports_unique_def_at_branch_local_point() {
    let (function, x, _) = reaching_branch_join_function();
    let cfg = Cfg::new(&function);
    let alias = AliasFacts::new(&function);
    let reaching = ReachingDefinitionAnalysis::new(&function, &cfg, &alias);

    assert_eq!(
        reaching.origin_at(
            &function,
            x,
            ProgramPoint::before_statement(BasicBlockId::from_raw(1), 1)
        ),
        ReachingOrigin::Unique(def_site(x, BasicBlockId::from_raw(1), 0))
    );
}

#[test]
fn reaching_definition_reports_conflict_after_joining_different_defs() {
    let (function, x, branch_local) = reaching_branch_join_function();
    let cfg = Cfg::new(&function);
    let alias = AliasFacts::new(&function);
    let reaching = ReachingDefinitionAnalysis::new(&function, &cfg, &alias);

    assert_eq!(
        reaching.origin_at(
            &function,
            x,
            before_terminator(&function, BasicBlockId::from_raw(3))
        ),
        ReachingOrigin::Conflict
    );
    assert_eq!(
        reaching.definition_before_in_region_invocation(
            &function,
            BasicBlockId::from_raw(0),
            &[
                BasicBlockId::from_raw(0),
                BasicBlockId::from_raw(1),
                BasicBlockId::from_raw(2),
                BasicBlockId::from_raw(3),
            ],
            branch_local,
            ProgramPoint::block_entry(BasicBlockId::from_raw(3)),
        ),
        RegionDefinitionFact::MayDefinition,
        "a definition on only one incoming path is still possible"
    );
}

#[test]
fn reaching_definition_reports_initial_zero_before_first_non_param_def() {
    let (function, x) = reaching_initial_zero_function();
    let cfg = Cfg::new(&function);
    let alias = AliasFacts::new(&function);
    let reaching = ReachingDefinitionAnalysis::new(&function, &cfg, &alias);

    assert_eq!(
        reaching.origin_at(
            &function,
            x,
            ProgramPoint::before_statement(BasicBlockId::from_raw(0), 0)
        ),
        ReachingOrigin::InitialZero(x)
    );
    assert_eq!(
        reaching.i32_constant_at(
            &function,
            &Operand::Copy(Box::new(Place::Local(x))),
            ProgramPoint::before_statement(BasicBlockId::from_raw(0), 0),
        ),
        I32ConstantFact::Constant(0)
    );
}

#[test]
fn reaching_definition_i32_constant_query_rejects_non_i32_initial_zero() {
    let mut locals = Arena::new();
    let float = push_local(&mut locals, "float", MirType::F32, None);
    let pointer = push_local(
        &mut locals,
        "pointer",
        MirType::Pointer {
            pointee: ScalarType::I32,
        },
        None,
    );
    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements: Vec::new(),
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
    let cfg = Cfg::new(&function);
    let alias = AliasFacts::new(&function);
    let reaching = ReachingDefinitionAnalysis::new(&function, &cfg, &alias);
    let point = ProgramPoint::block_entry(BasicBlockId::from_raw(0));

    for local in [float, pointer] {
        assert_eq!(
            reaching.i32_constant_at(
                &function,
                &Operand::Copy(Box::new(Place::Local(local))),
                point,
            ),
            I32ConstantFact::Unknown
        );
    }
}

#[test]
fn reaching_definition_reports_entry_param_before_assignment() {
    let (function, param) = reaching_param_function();
    let cfg = Cfg::new(&function);
    let alias = AliasFacts::new(&function);
    let reaching = ReachingDefinitionAnalysis::new(&function, &cfg, &alias);

    assert_eq!(
        reaching.origin_at(
            &function,
            param,
            ProgramPoint::before_statement(BasicBlockId::from_raw(0), 0)
        ),
        ReachingOrigin::EntryParam(param)
    );
}

#[test]
fn reaching_definition_clobbers_exposed_scalar_and_recovers_after_direct_def() {
    let (function, x) = reaching_indirect_clobber_function();
    let cfg = Cfg::new(&function);
    let alias = AliasFacts::new(&function);
    let reaching = ReachingDefinitionAnalysis::new(&function, &cfg, &alias);

    assert_eq!(
        reaching.origin_at(
            &function,
            x,
            ProgramPoint::before_statement(BasicBlockId::from_raw(0), 1)
        ),
        ReachingOrigin::Unique(def_site(x, BasicBlockId::from_raw(0), 0))
    );
    assert_eq!(
        reaching.origin_at(
            &function,
            x,
            ProgramPoint::before_statement(BasicBlockId::from_raw(0), 3)
        ),
        ReachingOrigin::Unknown(ReachingUnknown::IndirectClobber)
    );
    assert_eq!(
        reaching.origin_at(
            &function,
            x,
            before_terminator(&function, BasicBlockId::from_raw(0))
        ),
        ReachingOrigin::Unique(def_site(x, BasicBlockId::from_raw(0), 3))
    );
}

#[test]
fn reaching_definition_models_call_clobbers_and_call_destinations_separately() {
    let (function, exposed, destination) = reaching_call_effect_function();
    let cfg = Cfg::new(&function);
    let alias = AliasFacts::new(&function);
    let reaching = ReachingDefinitionAnalysis::new(&function, &cfg, &alias);
    let successor = ProgramPoint::block_entry(BasicBlockId::from_raw(1));

    assert_eq!(
        reaching.origin_at(&function, exposed, successor),
        ReachingOrigin::Unknown(ReachingUnknown::IndirectClobber)
    );
    assert_eq!(
        reaching.origin_at(&function, destination, successor),
        ReachingOrigin::Unique(DefSite {
            local: destination,
            location: DefLocation::Call {
                block: BasicBlockId::from_raw(0),
            },
        })
    );
    assert_eq!(
        reaching.definition_before_in_region_invocation(
            &function,
            BasicBlockId::from_raw(0),
            &[BasicBlockId::from_raw(0), BasicBlockId::from_raw(1)],
            exposed,
            successor,
        ),
        RegionDefinitionFact::MayDefinition,
        "a call may define every address-exposed scalar in this invocation"
    );
}

#[test]
fn region_definition_fact_tracks_indirect_clobbers() {
    let (function, exposed) = reaching_region_indirect_clobber_function();
    let cfg = Cfg::new(&function);
    let alias = AliasFacts::new(&function);
    let reaching = ReachingDefinitionAnalysis::new(&function, &cfg, &alias);
    let block = BasicBlockId::from_raw(0);

    assert_eq!(
        reaching.definition_before_in_region_invocation(
            &function,
            block,
            &[block],
            exposed,
            ProgramPoint::before_statement(block, 1),
        ),
        RegionDefinitionFact::NoDefinition,
        "taking an address does not define the addressed value"
    );
    assert_eq!(
        reaching.definition_before_in_region_invocation(
            &function,
            block,
            &[block],
            exposed,
            before_terminator(&function, block),
        ),
        RegionDefinitionFact::MayDefinition,
        "an aliasing store may define the addressed value"
    );
}

#[test]
fn region_definition_fact_fails_closed_for_invalid_points() {
    let (function, local) = reaching_initial_zero_function();
    let cfg = Cfg::new(&function);
    let alias = AliasFacts::new(&function);
    let reaching = ReachingDefinitionAnalysis::new(&function, &cfg, &alias);
    let block = BasicBlockId::from_raw(0);

    assert_eq!(
        reaching.definition_before_in_region_invocation(
            &function,
            block,
            &[block],
            local,
            ProgramPoint::new(block, usize::MAX),
        ),
        RegionDefinitionFact::Unknown(ReachingUnknown::InvalidPoint)
    );
}

#[test]
fn region_definition_fact_fails_closed_when_move_makes_analysis_incomplete() {
    let (mut function, local) = reaching_initial_zero_function();
    let block = BasicBlockId::from_raw(0);
    let Some(entry) = function.blocks.get_mut(block) else {
        panic!("missing entry block");
    };
    entry.terminator = Terminator::Return(Some(Operand::Move(Box::new(Place::Local(local)))));
    let cfg = Cfg::new(&function);
    let alias = AliasFacts::new(&function);
    let reaching = ReachingDefinitionAnalysis::new(&function, &cfg, &alias);

    assert_eq!(
        reaching.definition_before_in_region_invocation(
            &function,
            block,
            &[block],
            local,
            ProgramPoint::block_entry(block),
        ),
        RegionDefinitionFact::Unknown(ReachingUnknown::ContainsMove)
    );
    assert_eq!(
        reaching.i32_constant_at(
            &function,
            &Operand::Const(ConstValue::I32(1)),
            ProgramPoint::block_entry(block),
        ),
        I32ConstantFact::Unknown
    );
}

#[test]
fn reaching_definition_ignores_address_of_when_checking_value_uses() {
    let (function, x) = reaching_address_of_value_use_function();
    let cfg = Cfg::new(&function);
    let alias = AliasFacts::new(&function);
    let reaching = ReachingDefinitionAnalysis::new(&function, &cfg, &alias);
    let def = def_site(x, BasicBlockId::from_raw(0), 0);

    assert_eq!(
        reaching.definition_rvalue(&function, def),
        Some(&Rvalue::Use(Operand::Const(ConstValue::I32(1))))
    );
    assert!(reaching.all_value_uses_reached_by(&function, def));
}

#[test]
fn reaching_definition_resolves_cross_block_i32_copy_chain_at_use_point() {
    let (function, value) = reaching_cross_block_constant_function(false);
    let cfg = Cfg::new(&function);
    let alias = AliasFacts::new(&function);
    let reaching = ReachingDefinitionAnalysis::new(&function, &cfg, &alias);

    assert_eq!(
        reaching.i32_constant_at(
            &function,
            &Operand::Copy(Box::new(Place::Local(value))),
            before_terminator(&function, BasicBlockId::from_raw(2)),
        ),
        I32ConstantFact::Constant(7)
    );
}

#[test]
fn reaching_definition_constant_query_rejects_merge_conflict_and_move() {
    let (function, value) = reaching_cross_block_constant_function(true);
    let cfg = Cfg::new(&function);
    let alias = AliasFacts::new(&function);
    let reaching = ReachingDefinitionAnalysis::new(&function, &cfg, &alias);

    assert_eq!(
        reaching.i32_constant_at(
            &function,
            &Operand::Copy(Box::new(Place::Local(value))),
            ProgramPoint::block_entry(BasicBlockId::from_raw(3)),
        ),
        I32ConstantFact::Unknown
    );
    assert_eq!(
        reaching.i32_constant_at(
            &function,
            &Operand::Move(Box::new(Place::Local(value))),
            ProgramPoint::block_entry(BasicBlockId::from_raw(3)),
        ),
        I32ConstantFact::Unknown
    );
}

#[test]
fn reaching_definition_keeps_entry_source_at_loop_header_join() {
    let (function, x) = reaching_loop_backedge_function();
    let cfg = Cfg::new(&function);
    let alias = AliasFacts::new(&function);
    let reaching = ReachingDefinitionAnalysis::new(&function, &cfg, &alias);

    assert_eq!(
        reaching.origin_at(
            &function,
            x,
            ProgramPoint::block_entry(BasicBlockId::from_raw(1))
        ),
        ReachingOrigin::Conflict
    );
    assert_eq!(
        reaching.definition_before_in_region_invocation(
            &function,
            BasicBlockId::from_raw(1),
            &[BasicBlockId::from_raw(1), BasicBlockId::from_raw(2)],
            x,
            ProgramPoint::block_entry(BasicBlockId::from_raw(1)),
        ),
        RegionDefinitionFact::NoDefinition,
        "the backedge definition belongs to the previous iteration"
    );
    assert_eq!(
        reaching.definition_before_in_region_invocation(
            &function,
            BasicBlockId::from_raw(1),
            &[BasicBlockId::from_raw(1), BasicBlockId::from_raw(2)],
            x,
            before_terminator(&function, BasicBlockId::from_raw(2)),
        ),
        RegionDefinitionFact::MayDefinition
    );
}

#[test]
fn canonical_loop_accepts_no_explicit_exit() {
    let locals = Arena::new();
    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    let function = MirFunction {
        symbol: SymbolId::from_raw(0),
        sig: FunctionSig {
            ret: HirType::Void,
            params: Vec::new(),
        },
        locals,
        blocks,
        entry: BasicBlockId::from_raw(0),
    };
    let cfg = Cfg::new(&function);
    let doms = DominatorTree::new(&function, &cfg);
    let loops = LoopInfo::new(&function, &cfg, &doms);
    let [natural_loop] = loops.loops.as_slice() else {
        panic!("expected one loop, got {:?}", loops.loops);
    };

    let form = LoopSimplifyForm::analyze(&function, &cfg, natural_loop)
        .unwrap_or_else(|| panic!("expected loop-simplify form"));
    assert!(form.dedicated_exits().is_empty());
    assert_eq!(
        form.unique_plain_goto_latch(&function),
        Some(BasicBlockId::from_raw(1))
    );
}

#[test]
fn loop_info_keeps_self_loop_preheader_outside() {
    let mut locals = Arena::new();
    let condition = push_local(&mut locals, "condition", MirType::I32, None);
    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::SwitchBool {
            discr: Operand::Copy(Box::new(Place::Local(condition))),
            false_target: BasicBlockId::from_raw(2),
            true_target: BasicBlockId::from_raw(1),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(None),
    });
    let function = MirFunction {
        symbol: SymbolId::from_raw(0),
        sig: FunctionSig {
            ret: HirType::Void,
            params: Vec::new(),
        },
        locals,
        blocks,
        entry: BasicBlockId::from_raw(0),
    };
    let cfg = Cfg::new(&function);
    let doms = DominatorTree::new(&function, &cfg);
    let loops = LoopInfo::new(&function, &cfg, &doms);

    assert_eq!(
        loops.loops,
        vec![starlight_compiler::mir::analysis::NaturalLoop {
            header: BasicBlockId::from_raw(1),
            latches: vec![BasicBlockId::from_raw(1)],
            blocks: vec![BasicBlockId::from_raw(1)],
        }]
    );
}

#[test]
fn loop_info_groups_multiple_backedges_by_header() {
    let mut locals = Arena::new();
    let choose_body = push_local(&mut locals, "choose_body", MirType::I32, None);
    let first_backedge = push_local(&mut locals, "first_backedge", MirType::I32, None);
    let second_backedge = push_local(&mut locals, "second_backedge", MirType::I32, None);
    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::SwitchBool {
            discr: Operand::Copy(Box::new(Place::Local(choose_body))),
            false_target: BasicBlockId::from_raw(2),
            true_target: BasicBlockId::from_raw(3),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::SwitchBool {
            discr: Operand::Copy(Box::new(Place::Local(first_backedge))),
            false_target: BasicBlockId::from_raw(4),
            true_target: BasicBlockId::from_raw(1),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::SwitchBool {
            discr: Operand::Copy(Box::new(Place::Local(second_backedge))),
            false_target: BasicBlockId::from_raw(4),
            true_target: BasicBlockId::from_raw(1),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(None),
    });
    let function = MirFunction {
        symbol: SymbolId::from_raw(0),
        sig: FunctionSig {
            ret: HirType::Void,
            params: Vec::new(),
        },
        locals,
        blocks,
        entry: BasicBlockId::from_raw(0),
    };
    let cfg = Cfg::new(&function);
    let doms = DominatorTree::new(&function, &cfg);
    let loops = LoopInfo::new(&function, &cfg, &doms);

    assert_eq!(loops.loops.len(), 1, "{:?}", loops.loops);
    assert_eq!(
        loops.loops[0].latches,
        vec![BasicBlockId::from_raw(2), BasicBlockId::from_raw(3)]
    );
    assert_eq!(loops.loops[0].unique_latch(), None);
    assert_eq!(
        loops.loops[0].blocks,
        vec![
            BasicBlockId::from_raw(1),
            BasicBlockId::from_raw(2),
            BasicBlockId::from_raw(3),
        ]
    );
}

#[test]
fn alias_facts_keep_scalar_call_destination_address_distinct() {
    let mut locals = Arena::new();
    let result = locals.push(LocalDecl {
        name: Some("result".to_string()),
        ty: MirType::I32,
        object: None,
        kind: LocalKind::Temp,
    });
    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Call {
            callee: SymbolId::from_raw(1),
            args: Vec::new(),
            destination: Some(Place::Local(result)),
            target: BasicBlockId::from_raw(1),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(Operand::Copy(Box::new(Place::Local(result))))),
    });
    let function = MirFunction {
        symbol: SymbolId::from_raw(0),
        sig: FunctionSig {
            ret: HirType::I32,
            params: Vec::new(),
        },
        locals,
        blocks,
        entry: BasicBlockId::from_raw(0),
    };

    // A local return destination is a normal scalar definition, not an
    // address escape. Treating it as escaped blocks otherwise legal alias
    // proofs for every user-function call result.
    assert_eq!(
        AliasFacts::new(&function).precise_place_key(&Place::Local(result)),
        Some(MemoryKey::Local(result.raw()))
    );
}

#[test]
fn alias_facts_distinguish_loaded_pointer_value_from_address_of_storage() {
    let mut locals = Arena::new();
    let loaded_pointer = push_local(
        &mut locals,
        "loaded_pointer",
        MirType::Pointer {
            pointee: ScalarType::I32,
        },
        None,
    );
    let object_address = push_local(
        &mut locals,
        "object_address",
        MirType::Pointer {
            pointee: ScalarType::I32,
        },
        None,
    );
    let global = SymbolId::from_raw(1);
    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(loaded_pointer),
                rvalue: Rvalue::Use(Operand::Copy(Box::new(Place::Global(global)))),
            },
            Statement::Assign {
                place: Place::Local(object_address),
                rvalue: Rvalue::AddressOf(Place::Global(global)),
            },
        ],
        terminator: Terminator::Return(None),
    });
    let function = MirFunction {
        symbol: SymbolId::from_raw(0),
        sig: FunctionSig {
            ret: HirType::Void,
            params: Vec::new(),
        },
        locals,
        blocks,
        entry: BasicBlockId::from_raw(0),
    };

    let aliases = AliasFacts::new(&function);
    assert_eq!(
        aliases.address_base(&Operand::Copy(Box::new(Place::Local(loaded_pointer)))),
        MemoryBase::DerefLocal(loaded_pointer.raw())
    );
    assert_eq!(
        aliases.address_base(&Operand::Copy(Box::new(Place::Local(object_address)))),
        MemoryBase::Global(global.raw())
    );
}

#[test]
fn alias_facts_keep_pointer_parameter_entry_provenance_unknown() {
    let mut locals = Arena::new();
    let pointer = locals.push(LocalDecl {
        name: Some("pointer".to_string()),
        ty: MirType::Pointer {
            pointee: ScalarType::I32,
        },
        object: None,
        kind: LocalKind::Param,
    });
    let global = SymbolId::from_raw(1);
    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements: vec![
            // The store observes the incoming parameter value. A later
            // reassignment cannot retroactively refine that entry provenance.
            Statement::Store {
                address: Operand::Copy(Box::new(Place::Local(pointer))),
                value: Operand::Const(ConstValue::I32(0)),
                ty: ScalarType::I32,
            },
            Statement::Assign {
                place: Place::Local(pointer),
                rvalue: Rvalue::AddressOf(Place::Global(global)),
            },
        ],
        terminator: Terminator::Return(None),
    });
    let function = MirFunction {
        symbol: SymbolId::from_raw(0),
        sig: FunctionSig {
            ret: HirType::Void,
            params: vec![ParamSig::array(ScalarType::I32, Vec::new())],
        },
        locals,
        blocks,
        entry: BasicBlockId::from_raw(0),
    };

    assert_eq!(
        AliasFacts::new(&function).address_base(&Operand::Copy(Box::new(Place::Local(pointer)))),
        MemoryBase::DerefLocal(pointer.raw())
    );
}

#[test]
fn memory_clobbers_distinguish_exact_base_and_unknown_writes() {
    let mut locals = Arena::new();
    let pointer = push_local(
        &mut locals,
        "pointer",
        MirType::Pointer {
            pointee: ScalarType::I32,
        },
        None,
    );
    let global = SymbolId::from_raw(1);
    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(pointer),
            rvalue: Rvalue::AddressOf(Place::Global(global)),
        }],
        terminator: Terminator::Return(None),
    });
    let function = MirFunction {
        symbol: SymbolId::from_raw(0),
        sig: FunctionSig {
            ret: HirType::Void,
            params: Vec::new(),
        },
        locals,
        blocks,
        entry: BasicBlockId::from_raw(0),
    };
    let aliases = AliasFacts::new(&function);

    assert_eq!(
        aliases.place_clobber(&Place::Global(global)),
        MemoryClobber::Exact {
            key: MemoryKey::Global(global.raw()),
            base: MemoryBase::Global(global.raw()),
            clobbers_unknown: false,
        }
    );
    let pointer_store = aliases.address_clobber(&Operand::Copy(Box::new(Place::Local(pointer))));
    assert_eq!(
        pointer_store,
        MemoryClobber::Exact {
            key: MemoryKey::DerefLocal(pointer.raw()),
            base: MemoryBase::Global(global.raw()),
            clobbers_unknown: false,
        }
    );
    assert!(pointer_store.may_clobber(&aliases, &MemoryKey::Global(global.raw())));
    assert!(!pointer_store.may_clobber(&aliases, &MemoryKey::Global(global.raw() + 1)));
    assert_eq!(
        aliases.address_clobber(&Operand::Move(Box::new(Place::Local(pointer)))),
        MemoryClobber::Base(MemoryBase::Global(global.raw()))
    );
    assert_eq!(
        aliases.address_clobber(&Operand::Const(ConstValue::I32(0))),
        MemoryClobber::Unknown
    );
}

#[test]
fn region_memory_effects_scan_writes_once_and_preserve_alias_precision() {
    let mut locals = Arena::new();
    let value = push_local(&mut locals, "value", MirType::I32, None);
    let written = SymbolId::from_raw(1);
    let untouched = SymbolId::from_raw(2);
    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(value),
                rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(7))),
            },
            Statement::Assign {
                place: Place::Global(written),
                rvalue: Rvalue::Use(Operand::Copy(Box::new(Place::Local(value)))),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(None),
    });
    let function = MirFunction {
        symbol: SymbolId::from_raw(0),
        sig: FunctionSig {
            ret: HirType::Void,
            params: Vec::new(),
        },
        locals,
        blocks,
        entry: BasicBlockId::from_raw(0),
    };
    let aliases = AliasFacts::new(&function);
    let effects = RegionMemoryEffects::analyze(&function, &aliases, [BasicBlockId::from_raw(0)])
        .unwrap_or_else(|| panic!("valid block region must be analyzable"));
    let memory = MemorySsaLite::new(&function, &aliases);
    let memory_effects =
        RegionMemoryEffects::from_memory_ssa(&memory, [BasicBlockId::from_raw(0)], None)
            .unwrap_or_else(|| panic!("complete MemorySSA region must be analyzable"));
    let effects_without_write = RegionMemoryEffects::from_memory_ssa(
        &memory,
        [BasicBlockId::from_raw(0)],
        Some(MemoryLocation::Statement { block: 0, index: 1 }),
    )
    .unwrap_or_else(|| panic!("complete MemorySSA region must support an excluded definition"));
    let empty = RegionMemoryEffects::analyze(&function, &aliases, [BasicBlockId::from_raw(1)])
        .unwrap_or_else(|| panic!("valid block region must be analyzable"));

    assert!(!effects.clobbers().is_empty());
    assert!(effects.may_clobber(&aliases, &MemoryKey::Global(written.raw())));
    assert!(!effects.may_clobber(&aliases, &MemoryKey::Global(untouched.raw())));
    assert_eq!(memory_effects.clobbers(), effects.clobbers());
    assert!(!effects_without_write.may_clobber(&aliases, &MemoryKey::Global(written.raw())));
    assert!(empty.clobbers().is_empty());
}

#[test]
fn value_stability_keeps_address_exposed_index_stable_across_unrelated_local_write() {
    let (function, index, _, _, address) =
        value_stability_same_block_function(SameBlockEffect::None);
    let analysis = value_stability_analysis(&function);
    let start = ProgramPoint::before_statement(BasicBlockId::from_raw(0), 2);
    let snapshot = match analysis.try_address_snapshot(&function, &address, start) {
        Some(snapshot) => snapshot,
        None => panic!("address-exposed scalar index must produce a dependency snapshot"),
    };

    assert_local_snapshot(snapshot.dependency_snapshots(), index, start);
    assert!(matches!(
        analysis.address_unchanged_between(
            &function,
            &snapshot,
            ProgramPoint::after_statement(BasicBlockId::from_raw(0), 2),
        ),
        ValueStability::Stable(ValueSource::AddressSnapshot { at, .. }) if at == start
    ));
}

#[test]
fn value_stability_reports_direct_modification_in_statement_range() {
    let (function, index, _, _, _) = value_stability_same_block_function(SameBlockEffect::Direct);
    let analysis = value_stability_analysis(&function);

    assert_eq!(
        analysis.unchanged_between(
            &function,
            index,
            ProgramPoint::before_statement(BasicBlockId::from_raw(0), 2),
            ProgramPoint::after_statement(BasicBlockId::from_raw(0), 2),
        ),
        ValueStability::DirectlyModified
    );
    assert!(matches!(
        analysis.unchanged_between(
            &function,
            index,
            ProgramPoint::before_statement(BasicBlockId::from_raw(0), 1),
            ProgramPoint::before_statement(BasicBlockId::from_raw(0), 2),
        ),
        ValueStability::Stable(_)
    ));
    assert!(matches!(
        analysis.unchanged_between(
            &function,
            index,
            ProgramPoint::before_statement(BasicBlockId::from_raw(0), 2),
            ProgramPoint::before_statement(BasicBlockId::from_raw(0), 2),
        ),
        ValueStability::Stable(_)
    ));
}

#[test]
fn value_stability_reports_alias_store_in_statement_range() {
    let (function, _, _, _, address) = value_stability_same_block_function(SameBlockEffect::Store);
    let analysis = value_stability_analysis(&function);
    let snapshot = match analysis.try_address_snapshot(
        &function,
        &address,
        ProgramPoint::before_statement(BasicBlockId::from_raw(0), 2),
    ) {
        Some(snapshot) => snapshot,
        None => panic!("address-exposed scalar index must produce a dependency snapshot"),
    };

    assert_eq!(
        analysis.address_unchanged_between(
            &function,
            &snapshot,
            ProgramPoint::after_statement(BasicBlockId::from_raw(0), 2),
        ),
        ValueStability::IndirectlyClobbered
    );
}

#[test]
fn value_stability_tracks_every_nested_index_dependency() {
    for effect in [SameBlockEffect::None, SameBlockEffect::Direct] {
        let (function, index, other, _, _) = value_stability_same_block_function(effect);
        let changed = if effect == SameBlockEffect::None {
            other
        } else {
            index
        };
        let address = Operand::Copy(Box::new(Place::Index {
            base: Box::new(Place::Index {
                base: Box::new(Place::Global(SymbolId::from_raw(101))),
                index: Operand::Copy(Box::new(Place::Local(index))),
                stride: 16,
                element: ScalarType::I32,
            }),
            index: Operand::Copy(Box::new(Place::Local(other))),
            stride: 4,
            element: ScalarType::I32,
        }));
        let analysis = value_stability_analysis(&function);
        let start = ProgramPoint::before_statement(BasicBlockId::from_raw(0), 2);
        let snapshot = match analysis.try_address_snapshot(&function, &address, start) {
            Some(snapshot) => snapshot,
            None => panic!("nested address must snapshot both scalar indices"),
        };
        let dependency_locals = snapshot
            .dependency_snapshots()
            .iter()
            .filter_map(|source| match source {
                ValueSource::LocalSnapshot { local, .. } => Some(*local),
                ValueSource::Constant(_) | ValueSource::AddressSnapshot { .. } => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(dependency_locals, vec![index, other]);
        assert_eq!(
            analysis.address_unchanged_between(
                &function,
                &snapshot,
                ProgramPoint::after_statement(BasicBlockId::from_raw(0), 2),
            ),
            ValueStability::DirectlyModified,
            "changing {changed:?} must invalidate the nested address"
        );
    }
}

#[test]
fn value_stability_reports_unknown_call_region_clobber() {
    let (function, index) = value_stability_call_region_function();
    let analysis = value_stability_analysis(&function);

    assert_eq!(
        analysis.operand_invariant_in_blocks(
            &function,
            BasicBlockId::from_raw(1),
            &[BasicBlockId::from_raw(1)],
            &Operand::Copy(Box::new(Place::Local(index))),
        ),
        ValueStability::IndirectlyClobbered
    );

    let address = indexed_global_operand(SymbolId::from_raw(121), index);
    let after_call = ProgramPoint::block_entry(BasicBlockId::from_raw(2));
    let snapshot = match analysis.try_address_snapshot(&function, &address, after_call) {
        Some(snapshot) => snapshot,
        None => panic!("a prior unknown call may define, but does not poison, a new snapshot"),
    };
    assert!(matches!(
        analysis.address_unchanged_between(&function, &snapshot, after_call),
        ValueStability::Stable(_)
    ));
}

#[test]
fn value_stability_reports_move_consumption_and_rejects_move_snapshot() {
    let (function, moved) = value_stability_move_function();
    let analysis = value_stability_analysis(&function);

    assert_eq!(
        analysis.unchanged_between(
            &function,
            moved,
            ProgramPoint::before_statement(BasicBlockId::from_raw(0), 0),
            ProgramPoint::after_statement(BasicBlockId::from_raw(0), 0),
        ),
        ValueStability::Consumed
    );
    assert!(
        analysis
            .try_address_snapshot(
                &function,
                &Operand::Move(Box::new(Place::Local(moved))),
                ProgramPoint::block_entry(BasicBlockId::from_raw(0)),
            )
            .is_none()
    );
}

#[test]
fn value_stability_rejects_memory_valued_index_snapshot() {
    let (function, address) = value_stability_memory_index_function();
    let analysis = value_stability_analysis(&function);

    assert!(
        analysis
            .try_address_snapshot(
                &function,
                &address,
                ProgramPoint::block_entry(BasicBlockId::from_raw(0)),
            )
            .is_none()
    );
}

#[test]
fn value_stability_proves_address_exposed_loop_bound_invariant() {
    let (function, header, bound) = value_stability_loop_function(LoopEffect::None);
    let cfg = Cfg::new(&function);
    let doms = DominatorTree::new(&function, &cfg);
    let loops = LoopInfo::new(&function, &cfg, &doms);
    let loop_id = only_loop_for_header(&loops, header);
    let analysis = value_stability_analysis(&function);

    match analysis.is_loop_invariant(&function, &loops.loops[loop_id], &bound) {
        ValueStability::Stable(ValueSource::LocalSnapshot { at, .. })
            if at == ProgramPoint::block_entry(header) => {}
        other => panic!("expected loop-entry value snapshot, got {other:?}"),
    }
}

#[test]
fn value_stability_allows_unrelated_direct_local_write_in_loop() {
    let (function, header, bound) = value_stability_loop_function(LoopEffect::UnrelatedLocal);
    let cfg = Cfg::new(&function);
    let doms = DominatorTree::new(&function, &cfg);
    let loops = LoopInfo::new(&function, &cfg, &doms);
    let loop_id = only_loop_for_header(&loops, header);
    let analysis = value_stability_analysis(&function);

    match analysis.is_loop_invariant(&function, &loops.loops[loop_id], &bound) {
        ValueStability::Stable(ValueSource::LocalSnapshot { at, .. })
            if at == ProgramPoint::block_entry(header) => {}
        other => panic!("expected stable loop-entry address snapshot, got {other:?}"),
    }
}

#[test]
fn value_stability_rejects_loop_carried_direct_definition() {
    let (function, header, bound) = value_stability_loop_function(LoopEffect::Direct);
    let cfg = Cfg::new(&function);
    let doms = DominatorTree::new(&function, &cfg);
    let loops = LoopInfo::new(&function, &cfg, &doms);
    let loop_id = only_loop_for_header(&loops, header);
    let analysis = value_stability_analysis(&function);

    assert_eq!(
        analysis.is_loop_invariant(&function, &loops.loops[loop_id], &bound),
        ValueStability::DirectlyModified
    );
}

#[test]
fn value_stability_rejects_loop_bound_invariant_on_alias_store() {
    let (function, header, bound) = value_stability_loop_function(LoopEffect::AliasStore);
    let cfg = Cfg::new(&function);
    let doms = DominatorTree::new(&function, &cfg);
    let loops = LoopInfo::new(&function, &cfg, &doms);
    let loop_id = only_loop_for_header(&loops, header);
    let analysis = value_stability_analysis(&function);

    assert_eq!(
        analysis.is_loop_invariant(&function, &loops.loops[loop_id], &bound),
        ValueStability::IndirectlyClobbered
    );
}

#[test]
fn value_stability_reports_unreachable_point_as_unknown() {
    let (function, local) = value_stability_unreachable_function();
    let analysis = value_stability_analysis(&function);

    assert_eq!(
        analysis.unchanged_between(
            &function,
            local,
            ProgramPoint::block_entry(BasicBlockId::from_raw(1)),
            ProgramPoint::block_entry(BasicBlockId::from_raw(1)),
        ),
        ValueStability::Unknown(ValueStabilityUnknown::Unreachable)
    );
}

#[test]
fn value_stability_rejects_unreachable_zero_dependency_address_snapshot() {
    let (function, address) = value_stability_unreachable_global_address_function();
    let analysis = value_stability_analysis(&function);

    assert!(
        analysis
            .try_address_snapshot(
                &function,
                &address,
                ProgramPoint::block_entry(BasicBlockId::from_raw(1)),
            )
            .is_none()
    );
}

#[test]
fn value_stability_reports_call_destination_direct_modification() {
    let (function, local) = value_stability_call_destination_function();
    let analysis = value_stability_analysis(&function);

    assert_eq!(
        analysis.operand_invariant_in_blocks(
            &function,
            BasicBlockId::from_raw(1),
            &[BasicBlockId::from_raw(1)],
            &Operand::Copy(Box::new(Place::Local(local))),
        ),
        ValueStability::DirectlyModified
    );
}

#[test]
fn value_stability_is_cached_and_available_through_try_snapshot_getter() {
    let (function, index, _, _, address) =
        value_stability_same_block_function(SameBlockEffect::None);
    let mut ctx = MirPassContext::default();
    let snapshot = ctx.snapshot_function(&function, AnalysisUsage::value_stability());
    let analysis = match snapshot.try_value_stability() {
        Some(analysis) => analysis,
        None => panic!("value stability usage must populate the optional snapshot"),
    };
    let point = ProgramPoint::before_statement(BasicBlockId::from_raw(0), 2);
    let address_snapshot = match analysis.try_address_snapshot(&function, &address, point) {
        Some(snapshot) => snapshot,
        None => panic!("address-exposed scalar index must produce a dependency snapshot"),
    };

    assert_local_snapshot(address_snapshot.dependency_snapshots(), index, point);
    assert_eq!(
        ctx.analyses
            .stats()
            .build_count(MirAnalysisKind::ValueStability),
        1
    );
}

#[test]
fn loop_nest_analysis_builds_parent_child_depth_for_nested_loops() {
    let function = nested_loop_function();
    let cfg = Cfg::new(&function);
    let doms = DominatorTree::new(&function, &cfg);
    let loops = LoopInfo::new(&function, &cfg, &doms);
    let nest = LoopNestAnalysis::new(&loops);

    let outer_header = BasicBlockId::from_raw(1);
    let inner_header = BasicBlockId::from_raw(2);
    let outer = only_loop_for_header(&loops, outer_header);
    let inner = only_loop_for_header(&loops, inner_header);

    assert_eq!(nest.parent(outer), None);
    assert_eq!(nest.parent(inner), Some(outer));
    assert_eq!(nest.children(outer), &[inner]);
    assert_eq!(nest.depth(outer), Some(1));
    assert_eq!(nest.depth(inner), Some(2));
    assert!(!nest.is_innermost(outer));
    assert!(nest.is_innermost(inner));
    assert_eq!(nest.innermost_pairs().collect::<Vec<_>>(), [(outer, inner)]);
    assert_eq!(
        nest.innermost_loop_for_block(BasicBlockId::from_raw(3)),
        Some(inner)
    );
}

#[test]
fn affine_expr_normalizes_constants_and_terms() {
    use starlight_compiler::mir::analysis::affine::AffineExpr;

    let i = LocalId::from_raw(1);
    let j = LocalId::from_raw(2);
    let expr = AffineExpr::term(i, 4)
        .add(AffineExpr::term(j, 1))
        .add(AffineExpr::constant(3))
        .add(AffineExpr::term(i, -1));

    assert_eq!(expr.constant_value(), 3);
    assert_eq!(expr.coeff(i), 3);
    assert_eq!(expr.coeff(j), 1);
    assert_eq!(expr.locals(), vec![i, j]);
}

#[test]
fn affine_expr_decomposes_unit_local_with_offset() {
    use starlight_compiler::mir::analysis::affine::AffineExpr;

    let parent = LocalId::from_raw(1);
    let expr = AffineExpr::term(parent, 1).add(AffineExpr::constant(3));

    assert_eq!(expr.unit_local_with_offset(), Some((parent, 3)));
    assert_eq!(expr.unit_local(), None);
}

#[test]
fn affine_expr_marks_arithmetic_overflow() {
    use starlight_compiler::mir::analysis::affine::AffineExpr;

    let expr = AffineExpr::constant(i64::MAX).add(AffineExpr::constant(1));

    assert!(expr.overflowed());
}

#[test]
fn affine_memory_access_flattens_nested_indices() {
    use starlight_compiler::mir::analysis::affine::AffineMemoryAccess;

    let root = LocalId::from_raw(1);
    let row = LocalId::from_raw(2);
    let column = LocalId::from_raw(3);
    let place = Place::Index {
        base: Box::new(Place::Index {
            base: Box::new(Place::Local(root)),
            index: Operand::Copy(Box::new(Place::Local(row))),
            stride: 64,
            element: ScalarType::I32,
        }),
        index: Operand::Copy(Box::new(Place::Local(column))),
        stride: 1,
        element: ScalarType::I32,
    };
    let access = AffineMemoryAccess::from_place(&place).expect("expected affine access");

    assert_eq!(access.root(), &Place::Local(root));
    assert_eq!(access.offset().coeff(row), 64);
    assert_eq!(access.offset().coeff(column), 1);
    assert_eq!(access.indices().len(), 2);
    assert_eq!(access.indices()[0].expr().unit_local(), Some(row));
    assert_eq!(access.indices()[0].stride(), 64);
    assert_eq!(access.indices()[1].expr().unit_local(), Some(column));
    assert_eq!(access.indices()[1].stride(), 1);
    assert!(access.has_row_major_shape(&[7, 64]));
    assert!(!access.has_row_major_shape(&[7, 63]));
    assert_eq!(access.element(), ScalarType::I32);
}

#[test]
fn affine_lane_classification_is_independent_of_operand_order_and_names() {
    use std::collections::HashSet;

    use starlight_compiler::mir::analysis::affine::lane_operands;

    let outer = LocalId::from_raw(10);
    let inner = LocalId::from_raw(20);
    let invariant_row = LocalId::from_raw(30);
    let common_root = LocalId::from_raw(50);
    let indexed = |root, major, minor| Place::Index {
        base: Box::new(Place::Index {
            base: Box::new(Place::Local(root)),
            index: Operand::Copy(Box::new(Place::Local(major))),
            stride: 16,
            element: ScalarType::I32,
        }),
        index: Operand::Copy(Box::new(Place::Local(minor))),
        stride: 1,
        element: ScalarType::I32,
    };
    let common = Operand::Copy(Box::new(indexed(common_root, invariant_row, inner)));
    let lane = Operand::Copy(Box::new(indexed(common_root, inner, outer)));
    let region_defs = HashSet::from([outer, inner]);

    let direct = lane_operands(&common, &lane, &region_defs, outer, &[outer, inner])
        .unwrap_or_else(|| panic!("expected direct lane classification"));
    let swapped = lane_operands(&lane, &common, &region_defs, outer, &[outer, inner])
        .unwrap_or_else(|| panic!("expected swapped lane classification"));

    assert!(direct.invariant_is_lhs);
    assert!(!swapped.invariant_is_lhs);
    assert_eq!(direct.varying_access.offset().coeff(inner), 16);
    assert_eq!(swapped.varying_access.offset().coeff(inner), 16);
    assert!(
        lane_operands(
            &common,
            &lane,
            &HashSet::from([outer, inner, invariant_row]),
            outer,
            &[outer, inner],
        )
        .is_none()
    );
}

#[test]
fn affine_divisibility_proves_adjacent_lane_disjointness() {
    use starlight_compiler::mir::analysis::affine::{AffineExpr, integer_equality_is_impossible};

    let row = LocalId::from_raw(1);
    let reduction = LocalId::from_raw(2);
    let lane = LocalId::from_raw(3);
    let output = AffineExpr::term(row, 4).add(AffineExpr::term(lane, 1));
    let input = AffineExpr::term(reduction, 4).add(AffineExpr::term(lane, 1));

    assert!(integer_equality_is_impossible(
        &output.shift(lane, 0),
        &input.shift(lane, 3),
    ));
    assert!(!integer_equality_is_impossible(
        &AffineExpr::term(row, 2).add(AffineExpr::term(lane, 1)),
        &AffineExpr::term(reduction, 2)
            .add(AffineExpr::term(lane, 1))
            .shift(lane, 2),
    ));
}

#[test]
fn bounded_affine_feasibility_proves_domain_disjointness() {
    use starlight_compiler::mir::analysis::affine::{
        AffineExpr, AffineFeasibility, AffineVariableBound, affine_equality_feasibility,
    };

    let source = LocalId::from_raw(1);
    let sink = LocalId::from_raw(2);
    let bounds = [
        AffineVariableBound {
            local: source,
            lower: 0,
            upper: 3,
        },
        AffineVariableBound {
            local: sink,
            lower: 5,
            upper: 8,
        },
    ];
    assert_eq!(
        affine_equality_feasibility(
            &AffineExpr::term(source, 1),
            &AffineExpr::term(sink, 1),
            &bounds,
        ),
        AffineFeasibility::Empty
    );
    assert_eq!(
        affine_equality_feasibility(
            &AffineExpr::term(source, 1).add(AffineExpr::constant(5)),
            &AffineExpr::term(sink, 1),
            &bounds,
        ),
        AffineFeasibility::NonEmpty
    );
}

#[test]
fn bounded_affine_feasibility_handles_conjunctive_domains() {
    use starlight_compiler::mir::analysis::affine::{
        AffineConstraint, AffineExpr, AffineFeasibility, AffineVariableBound,
        affine_integer_set_feasibility,
    };

    let i = LocalId::from_raw(1);
    let j = LocalId::from_raw(2);
    let bounds = [
        AffineVariableBound {
            local: i,
            lower: 0,
            upper: 7,
        },
        AffineVariableBound {
            local: j,
            lower: 0,
            upper: 7,
        },
    ];
    let triangular = [
        AffineConstraint::GreaterEqual(AffineExpr::term(j, 1).sub(AffineExpr::term(i, 1))),
        AffineConstraint::Equality(
            AffineExpr::term(i, 1)
                .add(AffineExpr::term(j, 1))
                .sub(AffineExpr::constant(3)),
        ),
    ];
    assert_eq!(
        affine_integer_set_feasibility(&triangular, &bounds),
        AffineFeasibility::NonEmpty
    );
    assert_eq!(
        affine_integer_set_feasibility(&triangular, &bounds[..1]),
        AffineFeasibility::Unknown
    );
}

#[test]
fn affine_feasibility_proves_symbolic_order_without_finite_bounds() {
    use starlight_compiler::mir::analysis::affine::{
        AffineConstraint, AffineExpr, AffineFeasibility, affine_integer_set_feasibility,
    };

    let source = LocalId::from_raw(1);
    let destination = LocalId::from_raw(2);
    let row_stride = 64;
    let constraints = [
        AffineConstraint::GreaterEqual(
            AffineExpr::term(destination, 1)
                .sub(AffineExpr::term(source, 1))
                .sub(AffineExpr::constant(1)),
        ),
        AffineConstraint::Equality(
            AffineExpr::term(destination, row_stride).sub(AffineExpr::term(source, row_stride)),
        ),
    ];

    assert_eq!(
        affine_integer_set_feasibility(&constraints, &[]),
        AffineFeasibility::Empty
    );
}

#[test]
fn bounded_affine_feasibility_fails_closed_on_dimension_limit() {
    use starlight_compiler::mir::analysis::affine::{
        AffineConstraint, AffineExpr, AffineFeasibility, AffineVariableBound,
        affine_integer_set_feasibility,
    };

    let locals = (0..13).map(LocalId::from_raw).collect::<Vec<LocalId>>();
    let expression = locals.iter().fold(AffineExpr::zero(), |sum, local| {
        sum.add(AffineExpr::term(*local, 1))
    });
    let constraints = [AffineConstraint::Equality(expression)];
    let bounds = locals
        .iter()
        .map(|local| AffineVariableBound {
            local: *local,
            lower: 0,
            upper: 1,
        })
        .collect::<Vec<_>>();
    assert_eq!(
        affine_integer_set_feasibility(&constraints, &bounds),
        AffineFeasibility::Unknown
    );
}

#[test]
fn scev_lite_finds_i32_counted_loop_addrec() {
    let (function, induction) = counted_loop_function();
    let scev = ScevAnalysis::new(&function);
    let header = BasicBlockId::from_raw(1);
    let latch = BasicBlockId::from_raw(2);
    let Some(add_rec) = scev.add_rec(header, induction) else {
        panic!("missing addrec for counted loop induction");
    };

    assert_eq!(add_rec.loop_header, header);
    assert_eq!(add_rec.latch, latch);
    assert_eq!(add_rec.local, induction);
    assert_eq!(add_rec.start, ScevValue::ConstI32(0));
    assert_eq!(add_rec.start_definition, Some(BasicBlockId::from_raw(0)));
    assert_eq!(add_rec.step, 1);
    assert_eq!(add_rec.update_statements, vec![0]);
    assert_eq!(scev.add_recs().count(), 1);
}

#[test]
fn scev_finds_normalized_counted_loop_control() {
    let (function, induction) = counted_loop_function();
    let header = BasicBlockId::from_raw(1);
    let Some(counted) = test_counted_loop(&function) else {
        panic!("missing counted-loop control");
    };

    assert_eq!(counted.preheader, BasicBlockId::from_raw(0));
    assert_eq!(counted.header, header);
    assert_eq!(counted.latch, BasicBlockId::from_raw(2));
    assert_eq!(counted.body, BasicBlockId::from_raw(2));
    assert_eq!(counted.exit, BasicBlockId::from_raw(3));
    assert_eq!(counted.induction, induction);
    assert_eq!(counted.start, ScevValue::ConstI32(0));
    assert_eq!(counted.step, 1);
    assert_eq!(counted.induction_update_statements, vec![0]);
    assert_eq!(counted.predicate, MirBinaryOp::Lt);
    assert_eq!(counted.bound, Operand::Const(ConstValue::I32(4)));
    assert!(counted.has_forward_lt_guard());
    assert!(counted.has_exact_forward_lt_guard());
    assert!(counted.has_zero_start_unit_step());

    let cfg = Cfg::new(&function);
    let doms = DominatorTree::new(&function, &cfg);
    let loops = LoopInfo::new(&function, &cfg, &doms);
    let natural_loop = loops
        .loops
        .iter()
        .find(|natural_loop| natural_loop.header == header)
        .unwrap_or_else(|| panic!("missing natural loop"));
    let form = LoopSimplifyForm::analyze(&function, &cfg, natural_loop)
        .unwrap_or_else(|| panic!("missing loop-simplify form"));
    assert!(counted.has_single_latch_body(&function, natural_loop, &form));
}

#[test]
fn counted_loop_accepts_call_edge_as_unique_external_entry() {
    let (mut function, _induction) = counted_loop_function();
    let call_result = push_local(&mut function.locals, "call_result", MirType::I32, None);
    let Some(preheader) = function.blocks.get_mut(BasicBlockId::from_raw(0)) else {
        panic!("missing counted-loop external predecessor");
    };
    preheader.terminator = Terminator::Call {
        callee: SymbolId::from_raw(1),
        args: Vec::new(),
        destination: Some(Place::Local(call_result)),
        target: BasicBlockId::from_raw(1),
    };

    let Some(counted) = test_counted_loop(&function) else {
        panic!("call target should remain a valid unique loop entry");
    };
    assert_eq!(counted.preheader, BasicBlockId::from_raw(0));
}

#[test]
fn counted_loop_normalizes_decreasing_and_non_unit_recurrences() {
    let (mut decreasing, _induction) = counted_loop_function();
    let Some(preheader) = decreasing.blocks.get_mut(BasicBlockId::from_raw(0)) else {
        panic!("missing counted-loop preheader");
    };
    let Statement::Assign { rvalue, .. } = &mut preheader.statements[0] else {
        panic!("missing induction seed");
    };
    *rvalue = Rvalue::Use(Operand::Const(ConstValue::I32(4)));
    let Some(header) = decreasing.blocks.get_mut(BasicBlockId::from_raw(1)) else {
        panic!("missing counted-loop header");
    };
    let Statement::Assign {
        rvalue: Rvalue::Binary { op, rhs, .. },
        ..
    } = &mut header.statements[0]
    else {
        panic!("missing counted-loop comparison");
    };
    *op = MirBinaryOp::Gt;
    *rhs = Operand::Const(ConstValue::I32(0));
    let Some(latch) = decreasing.blocks.get_mut(BasicBlockId::from_raw(2)) else {
        panic!("missing counted-loop latch");
    };
    let Statement::Assign {
        rvalue: Rvalue::Binary { op, .. },
        ..
    } = &mut latch.statements[0]
    else {
        panic!("missing induction update");
    };
    *op = MirBinaryOp::Sub;

    let decreasing = test_counted_loop(&decreasing).expect("missing decreasing counted loop");
    assert_eq!(decreasing.start, ScevValue::ConstI32(4));
    assert_eq!(decreasing.step, -1);
    assert_eq!(decreasing.predicate, MirBinaryOp::Gt);

    let (mut non_unit, _induction) = counted_loop_function();
    let Some(latch) = non_unit.blocks.get_mut(BasicBlockId::from_raw(2)) else {
        panic!("missing counted-loop latch");
    };
    let Statement::Assign {
        rvalue: Rvalue::Binary { rhs, .. },
        ..
    } = &mut latch.statements[0]
    else {
        panic!("missing induction update");
    };
    *rhs = Operand::Const(ConstValue::I32(2));

    assert_eq!(
        test_counted_loop(&non_unit)
            .expect("missing non-unit counted loop")
            .step,
        2
    );
}

#[test]
fn counted_loop_control_does_not_claim_exit_or_bound_legality() {
    let (mut function, _induction) = counted_loop_function();
    let bound = push_local(&mut function.locals, "variant_bound", MirType::I32, None);
    let Some(header) = function.blocks.get_mut(BasicBlockId::from_raw(1)) else {
        panic!("missing counted-loop header");
    };
    let Statement::Assign {
        rvalue: Rvalue::Binary { rhs, .. },
        ..
    } = &mut header.statements[0]
    else {
        panic!("missing counted-loop comparison");
    };
    *rhs = Operand::Copy(Box::new(Place::Local(bound)));
    let Some(latch) = function.blocks.get_mut(BasicBlockId::from_raw(2)) else {
        panic!("missing counted-loop latch");
    };
    latch.statements.insert(
        0,
        Statement::Assign {
            place: Place::Local(bound),
            rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(4))),
        },
    );
    latch.terminator = Terminator::SwitchBool {
        discr: Operand::Const(ConstValue::I32(1)),
        false_target: BasicBlockId::from_raw(3),
        true_target: BasicBlockId::from_raw(1),
    };

    let counted =
        test_counted_loop(&function).expect("primary header control should remain discoverable");
    assert_eq!(counted.bound, Operand::Copy(Box::new(Place::Local(bound))));
    assert_eq!(counted.exit, BasicBlockId::from_raw(3));
}

#[test]
fn counted_loop_rejects_ambiguous_induction_comparison() {
    let (mut function, induction) = counted_loop_function();
    let other = push_local(&mut function.locals, "other_induction", MirType::I32, None);
    let Some(preheader) = function.blocks.get_mut(BasicBlockId::from_raw(0)) else {
        panic!("missing counted-loop preheader");
    };
    preheader.statements.push(Statement::Assign {
        place: Place::Local(other),
        rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(8))),
    });
    let Some(header) = function.blocks.get_mut(BasicBlockId::from_raw(1)) else {
        panic!("missing counted-loop header");
    };
    let Statement::Assign {
        rvalue: Rvalue::Binary { lhs, rhs, .. },
        ..
    } = &mut header.statements[0]
    else {
        panic!("missing counted-loop comparison");
    };
    *lhs = Operand::Copy(Box::new(Place::Local(induction)));
    *rhs = Operand::Copy(Box::new(Place::Local(other)));
    let Some(latch) = function.blocks.get_mut(BasicBlockId::from_raw(2)) else {
        panic!("missing counted-loop latch");
    };
    latch.statements.push(Statement::Assign {
        place: Place::Local(other),
        rvalue: Rvalue::Binary {
            op: MirBinaryOp::Sub,
            lhs: Operand::Copy(Box::new(Place::Local(other))),
            rhs: Operand::Const(ConstValue::I32(1)),
            ty: ScalarType::I32,
        },
    });

    assert!(test_counted_loop(&function).is_none());
}

#[test]
fn scev_normalizes_reversed_counted_loop_guard_with_boolean_wrapper() {
    let (mut function, induction) = counted_loop_function();
    let wrapped = push_local(&mut function.locals, "wrapped", MirType::I32, None);
    let Some(header) = function.blocks.get_mut(BasicBlockId::from_raw(1)) else {
        panic!("missing counted-loop header");
    };
    let Statement::Assign {
        rvalue: Rvalue::Binary { op, lhs, rhs, .. },
        ..
    } = &mut header.statements[0]
    else {
        panic!("missing counted-loop comparison");
    };
    *op = MirBinaryOp::Gt;
    *lhs = Operand::Const(ConstValue::I32(4));
    *rhs = Operand::Copy(Box::new(Place::Local(induction)));
    let comparison = match &header.statements[0] {
        Statement::Assign {
            place: Place::Local(local),
            ..
        } => *local,
        _ => panic!("missing comparison destination"),
    };
    header.statements.push(Statement::Assign {
        place: Place::Local(wrapped),
        rvalue: Rvalue::Binary {
            op: MirBinaryOp::Ne,
            lhs: Operand::Copy(Box::new(Place::Local(comparison))),
            rhs: Operand::Const(ConstValue::I32(0)),
            ty: ScalarType::I32,
        },
    });
    let Terminator::SwitchBool { discr, .. } = &mut header.terminator else {
        panic!("missing counted-loop branch");
    };
    *discr = Operand::Copy(Box::new(Place::Local(wrapped)));

    let Some(counted) = test_counted_loop(&function) else {
        panic!("missing normalized counted-loop control");
    };

    assert_eq!(counted.condition, wrapped);
    assert_eq!(counted.predicate, MirBinaryOp::Lt);
    assert_eq!(counted.bound, Operand::Const(ConstValue::I32(4)));
}

#[test]
fn scev_rejects_counted_loop_when_condition_is_redefined() {
    let (mut function, _induction) = counted_loop_function();
    let Some(header) = function.blocks.get_mut(BasicBlockId::from_raw(1)) else {
        panic!("missing counted-loop header");
    };
    let condition = match &header.statements[0] {
        Statement::Assign {
            place: Place::Local(local),
            ..
        } => *local,
        _ => panic!("missing comparison destination"),
    };
    header.statements.push(Statement::Assign {
        place: Place::Local(condition),
        rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(1))),
    });

    assert!(test_counted_loop(&function).is_none());
}

#[test]
fn scev_finds_counted_loop_after_scalar_header_prefix() {
    let (mut function, _induction) = counted_loop_function();
    let prefix = push_local(&mut function.locals, "prefix", MirType::I32, None);
    let Some(header) = function.blocks.get_mut(BasicBlockId::from_raw(1)) else {
        panic!("missing counted-loop header");
    };
    header.statements.insert(
        0,
        Statement::Assign {
            place: Place::Local(prefix),
            rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(7))),
        },
    );

    let Some(counted) = test_counted_loop(&function) else {
        panic!("missing counted-loop control after header prefix");
    };

    assert_eq!(counted.comparison_statement, 1);
    assert_eq!(counted.predicate, MirBinaryOp::Lt);
}

#[test]
fn scev_finds_direct_counted_loop_before_harmless_header_suffix() {
    let (mut function, _induction) = counted_loop_function();
    let suffix = push_local(&mut function.locals, "suffix", MirType::I32, None);
    let Some(header) = function.blocks.get_mut(BasicBlockId::from_raw(1)) else {
        panic!("missing counted-loop header");
    };
    header.statements.push(Statement::Assign {
        place: Place::Local(suffix),
        rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(7))),
    });

    let Some(counted) = test_counted_loop(&function) else {
        panic!("missing counted-loop control before harmless header suffix");
    };

    assert_eq!(counted.comparison_statement, 0);
    assert!(!counted.guard_suffix_is_exact);
    assert!(!counted.has_exact_forward_lt_guard());
    assert_eq!(counted.predicate, MirBinaryOp::Lt);
}

#[test]
fn affine_resolver_recovers_use_point_add_sub_chain() {
    let mut locals = Arena::new();
    let variable = push_local(&mut locals, "variable", MirType::I32, None);
    let constant = push_local(&mut locals, "constant", MirType::I32, None);
    let sum = push_local(&mut locals, "sum", MirType::I32, None);
    let passthroughs = (0..20)
        .map(|index| {
            push_local(
                &mut locals,
                &format!("passthrough{index}"),
                MirType::I32,
                None,
            )
        })
        .collect::<Vec<_>>();
    let target = push_local(&mut locals, "target", MirType::I32, None);
    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(constant),
            rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(3))),
        }],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    let mut statements = vec![Statement::Assign {
        place: Place::Local(sum),
        rvalue: Rvalue::Binary {
            op: MirBinaryOp::Add,
            lhs: Operand::Copy(Box::new(Place::Local(variable))),
            rhs: Operand::Copy(Box::new(Place::Local(constant))),
            ty: ScalarType::I32,
        },
    }];
    let mut source = sum;
    for passthrough in passthroughs {
        statements.push(Statement::Assign {
            place: Place::Local(passthrough),
            rvalue: Rvalue::Use(Operand::Copy(Box::new(Place::Local(source)))),
        });
        source = passthrough;
    }
    statements.push(Statement::Assign {
        place: Place::Local(target),
        rvalue: Rvalue::Binary {
            op: MirBinaryOp::Sub,
            lhs: Operand::Copy(Box::new(Place::Local(source))),
            rhs: Operand::Const(ConstValue::I32(2)),
            ty: ScalarType::I32,
        },
    });
    blocks.push(BasicBlock {
        statements,
        terminator: Terminator::Return(Some(Operand::Copy(Box::new(Place::Local(target))))),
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
    let cfg = Cfg::new(&function);
    let doms = DominatorTree::new(&function, &cfg);
    let resolver = AffineResolver::at_block_end(&function, &doms, BasicBlockId::from_raw(1))
        .expect("missing affine use block");
    let expression = resolver
        .resolve(target, &[variable])
        .expect("expected exact affine expression");

    assert_eq!(expression.coeff(variable), 1);
    assert_eq!(expression.constant_value(), 1);
    assert_eq!(expression.locals(), vec![variable]);
}

#[test]
fn affine_resolver_recovers_dominating_cross_block_chain() {
    let mut locals = Arena::new();
    let variable = push_local(&mut locals, "variable", MirType::I32, None);
    let sum = push_local(&mut locals, "sum", MirType::I32, None);
    let target = push_local(&mut locals, "target", MirType::I32, None);
    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(sum),
            rvalue: Rvalue::Binary {
                op: MirBinaryOp::Add,
                lhs: Operand::Copy(Box::new(Place::Local(variable))),
                rhs: Operand::Const(ConstValue::I32(3)),
                ty: ScalarType::I32,
            },
        }],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(target),
            rvalue: Rvalue::Binary {
                op: MirBinaryOp::Sub,
                lhs: Operand::Copy(Box::new(Place::Local(sum))),
                rhs: Operand::Const(ConstValue::I32(2)),
                ty: ScalarType::I32,
            },
        }],
        terminator: Terminator::Return(Some(Operand::Copy(Box::new(Place::Local(target))))),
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
    let cfg = Cfg::new(&function);
    let doms = DominatorTree::new(&function, &cfg);
    let resolver = AffineResolver::at_block_end(&function, &doms, BasicBlockId::from_raw(1))
        .expect("missing affine use block");
    let expression = resolver
        .resolve(target, &[variable])
        .expect("expected dominating cross-block affine expression");

    assert_eq!(expression.coeff(variable), 1);
    assert_eq!(expression.constant_value(), 1);
    assert_eq!(expression.locals(), vec![variable]);
}

#[test]
fn affine_resolver_rejects_non_dominating_cross_block_chain() {
    let mut locals = Arena::new();
    let condition = push_local(&mut locals, "condition", MirType::I32, None);
    let variable = push_local(&mut locals, "variable", MirType::I32, None);
    let sum = push_local(&mut locals, "sum", MirType::I32, None);
    let target = push_local(&mut locals, "target", MirType::I32, None);
    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::SwitchBool {
            discr: Operand::Copy(Box::new(Place::Local(condition))),
            false_target: BasicBlockId::from_raw(2),
            true_target: BasicBlockId::from_raw(1),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(sum),
            rvalue: Rvalue::Binary {
                op: MirBinaryOp::Add,
                lhs: Operand::Copy(Box::new(Place::Local(variable))),
                rhs: Operand::Const(ConstValue::I32(1)),
                ty: ScalarType::I32,
            },
        }],
        terminator: Terminator::Goto(BasicBlockId::from_raw(2)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(target),
            rvalue: Rvalue::Use(Operand::Copy(Box::new(Place::Local(sum)))),
        }],
        terminator: Terminator::Return(Some(Operand::Copy(Box::new(Place::Local(target))))),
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
    let cfg = Cfg::new(&function);
    let doms = DominatorTree::new(&function, &cfg);
    let resolver = AffineResolver::at_block_end(&function, &doms, BasicBlockId::from_raw(2))
        .expect("missing affine use block");

    assert!(resolver.resolve(target, &[variable]).is_none());
}

#[test]
fn affine_resolver_rejects_definition_after_use() {
    let mut locals = Arena::new();
    let late = push_local(&mut locals, "late", MirType::I32, None);
    let target = push_local(&mut locals, "target", MirType::I32, None);
    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(target),
                rvalue: Rvalue::Use(Operand::Copy(Box::new(Place::Local(late)))),
            },
            Statement::Assign {
                place: Place::Local(late),
                rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(7))),
            },
        ],
        terminator: Terminator::Return(Some(Operand::Copy(Box::new(Place::Local(target))))),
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
    let cfg = Cfg::new(&function);
    let doms = DominatorTree::new(&function, &cfg);
    let resolver = AffineResolver::at_block_end(&function, &doms, BasicBlockId::from_raw(0))
        .expect("missing affine use block");

    assert!(resolver.resolve(target, &[]).is_none());
}

#[test]
fn affine_resolver_rejects_move_operand() {
    let mut locals = Arena::new();
    let variable = push_local(&mut locals, "variable", MirType::I32, None);
    let target = push_local(&mut locals, "target", MirType::I32, None);
    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(target),
            rvalue: Rvalue::Use(Operand::Move(Box::new(Place::Local(variable)))),
        }],
        terminator: Terminator::Return(Some(Operand::Copy(Box::new(Place::Local(target))))),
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
    let cfg = Cfg::new(&function);
    let doms = DominatorTree::new(&function, &cfg);
    let resolver = AffineResolver::at_block_end(&function, &doms, BasicBlockId::from_raw(0))
        .expect("missing affine use block");

    assert!(resolver.resolve(target, &[variable]).is_none());
}

fn single_block_i32_function(
    symbol: SymbolId,
    locals: Arena<LocalDecl>,
    statements: Vec<Statement>,
    result: LocalId,
) -> MirFunction {
    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements,
        terminator: Terminator::Return(Some(copy_local(result))),
    });
    MirFunction {
        symbol,
        sig: FunctionSig {
            params: Vec::new(),
            ret: HirType::I32,
        },
        locals,
        blocks,
        entry: BasicBlockId::from_raw(0),
    }
}

fn diamond_i32_function(
    symbol: SymbolId,
    locals: Arena<LocalDecl>,
    condition: LocalId,
    entry_statements: Vec<Statement>,
    branch_statement: Statement,
    result: LocalId,
) -> MirFunction {
    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements: entry_statements,
        terminator: Terminator::SwitchBool {
            discr: copy_local(condition),
            false_target: BasicBlockId::from_raw(1),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    for target in [BasicBlockId::from_raw(1), BasicBlockId::from_raw(2)] {
        let pushed = blocks.push(BasicBlock {
            statements: vec![branch_statement.clone()],
            terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
        });
        assert_eq!(pushed, target);
    }
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(result))),
    });
    MirFunction {
        symbol,
        sig: FunctionSig {
            params: Vec::new(),
            ret: HirType::I32,
        },
        locals,
        blocks,
        entry: BasicBlockId::from_raw(0),
    }
}

fn point_affine_fact(
    function: &MirFunction,
    point: ProgramPoint,
    operand: &Operand,
    variables: &[LocalId],
) -> AffineValueFact {
    let cfg = Cfg::new(function);
    let alias = AliasFacts::new(function);
    let reaching = ReachingDefinitionAnalysis::new(function, &cfg, &alias);
    let range = RangeFacts::new(function);
    let resolver = AffineResolver::at_program_point(function, &reaching, &range, point)
        .unwrap_or_else(|| panic!("missing point affine resolver"));
    resolver.resolve_operand_fact(operand, variables)
}

fn point_runtime_index_fact(
    function: &MirFunction,
    point: ProgramPoint,
    operand: &Operand,
    induction: LocalId,
    invariant_locals: &[LocalId],
) -> RuntimeAffineIndexFact {
    let cfg = Cfg::new(function);
    let alias = AliasFacts::new(function);
    let reaching = ReachingDefinitionAnalysis::new(function, &cfg, &alias);
    let range = RangeFacts::new(function);
    let resolver = AffineResolver::at_program_point(function, &reaching, &range, point)
        .unwrap_or_else(|| panic!("missing point affine resolver"));
    resolver.resolve_runtime_index_fact(operand, induction, invariant_locals)
}

#[test]
fn point_affine_proves_unique_reaching_definition_before_dead_redefinition() {
    let mut locals = Arena::new();
    let variable = push_local(&mut locals, "variable", MirType::I32, None);
    let index = push_local(&mut locals, "index", MirType::I32, None);
    let result = push_local(&mut locals, "result", MirType::I32, None);
    let function = single_block_i32_function(
        SymbolId::from_raw(210),
        locals,
        vec![
            assign_i32_const(variable, 3),
            assign_i32_binary(
                index,
                MirBinaryOp::Add,
                copy_local(variable),
                copy_local(variable),
            ),
            Statement::Assign {
                place: Place::Local(result),
                rvalue: Rvalue::Use(copy_local(index)),
            },
            assign_i32_const(index, 0),
        ],
        result,
    );
    let point = ProgramPoint::before_statement(BasicBlockId::from_raw(0), 2);
    let fact = point_affine_fact(&function, point, &copy_local(index), &[variable]);
    let AffineValueFact::Proven(value) = fact else {
        panic!("expected point-specific affine proof, got {fact:?}");
    };

    assert_eq!(value.expression().coeff(variable), 2);
    assert_eq!(value.expression().constant_value(), 0);
    assert!(value.proves_i32_no_wrap());
}

#[test]
fn point_affine_reports_intermediate_wrap_after_expression_cancellation() {
    let mut locals = Arena::new();
    let variable = push_local(&mut locals, "variable", MirType::I32, None);
    let wrapped = push_local(&mut locals, "wrapped", MirType::I32, None);
    let restored = push_local(&mut locals, "restored", MirType::I32, None);
    let function = single_block_i32_function(
        SymbolId::from_raw(211),
        locals,
        vec![
            assign_i32_const(variable, i32::MAX),
            assign_i32_binary(
                wrapped,
                MirBinaryOp::Add,
                copy_local(variable),
                const_i32(1),
            ),
            assign_i32_binary(
                restored,
                MirBinaryOp::Sub,
                copy_local(wrapped),
                const_i32(1),
            ),
        ],
        restored,
    );
    let point = ProgramPoint::before_terminator(BasicBlockId::from_raw(0), 3);
    let fact = point_affine_fact(&function, point, &copy_local(restored), &[variable]);
    let AffineValueFact::Proven(value) = fact else {
        panic!("expected wrapping affine expression, got {fact:?}");
    };

    assert_eq!(value.expression().coeff(variable), 1);
    assert_eq!(value.expression().constant_value(), 0);
    assert!(!value.proves_i32_no_wrap());
}

#[test]
fn point_affine_rejects_conflicting_reaching_definitions() {
    let mut locals = Arena::new();
    let condition = push_local(&mut locals, "condition", MirType::I32, None);
    let variable = push_local(&mut locals, "variable", MirType::I32, None);
    let index = push_local(&mut locals, "index", MirType::I32, None);
    let function = diamond_i32_function(
        SymbolId::from_raw(212),
        locals,
        condition,
        vec![assign_i32_const(variable, 3)],
        assign_i32_binary(index, MirBinaryOp::Add, copy_local(variable), const_i32(1)),
        index,
    );
    let point = ProgramPoint::block_entry(BasicBlockId::from_raw(3));

    assert_eq!(
        point_affine_fact(&function, point, &copy_local(index), &[variable],),
        AffineValueFact::Unknown
    );
}

#[test]
fn point_runtime_affine_proves_runtime_scale_and_prefix() {
    let mut locals = Arena::new();
    let induction = push_local(&mut locals, "i", MirType::I32, None);
    let scale = push_local(&mut locals, "scale", MirType::I32, None);
    let prefix = push_local(&mut locals, "prefix", MirType::I32, None);
    let product = push_local(&mut locals, "product", MirType::I32, None);
    let index = push_local(&mut locals, "index", MirType::I32, None);
    let function = single_block_i32_function(
        SymbolId::from_raw(213),
        locals,
        vec![
            assign_i32_const(induction, 4),
            assign_i32_const(scale, 3),
            assign_i32_const(prefix, 5),
            assign_i32_binary(
                product,
                MirBinaryOp::Mul,
                copy_local(induction),
                copy_local(scale),
            ),
            assign_i32_binary(
                index,
                MirBinaryOp::Add,
                copy_local(product),
                copy_local(prefix),
            ),
        ],
        index,
    );
    let point = before_terminator(&function, BasicBlockId::from_raw(0));
    let fact = point_runtime_index_fact(
        &function,
        point,
        &copy_local(index),
        induction,
        &[scale, prefix],
    );
    let RuntimeAffineIndexFact::Proven(value) = fact else {
        panic!("expected runtime affine index proof, got {fact:?}");
    };

    assert_eq!(value.induction(), induction);
    assert_eq!(value.scale(), &Operand::Copy(Box::new(Place::Local(scale))));
    assert_eq!(
        value.prefix(),
        Some(&Operand::Copy(Box::new(Place::Local(prefix))))
    );
}

#[test]
fn point_runtime_affine_proves_induction_plus_induction() {
    let mut locals = Arena::new();
    let induction = push_local(&mut locals, "i", MirType::I32, None);
    let index = push_local(&mut locals, "index", MirType::I32, None);
    let function = single_block_i32_function(
        SymbolId::from_raw(214),
        locals,
        vec![
            assign_i32_const(induction, 9),
            assign_i32_binary(
                index,
                MirBinaryOp::Add,
                copy_local(induction),
                copy_local(induction),
            ),
        ],
        index,
    );
    let point = before_terminator(&function, BasicBlockId::from_raw(0));
    let fact = point_runtime_index_fact(&function, point, &copy_local(index), induction, &[]);
    let RuntimeAffineIndexFact::Proven(value) = fact else {
        panic!("expected i + i runtime affine index proof, got {fact:?}");
    };

    assert_eq!(value.induction(), induction);
    assert_eq!(value.scale(), &Operand::Const(ConstValue::I32(2)));
    assert_eq!(value.prefix(), None);
}

#[test]
fn point_runtime_affine_rejects_conflicting_reaching_definitions() {
    let mut locals = Arena::new();
    let condition = push_local(&mut locals, "condition", MirType::I32, None);
    let induction = push_local(&mut locals, "i", MirType::I32, None);
    let index = push_local(&mut locals, "index", MirType::I32, None);
    let function = diamond_i32_function(
        SymbolId::from_raw(215),
        locals,
        condition,
        vec![assign_i32_const(induction, 3)],
        assign_i32_binary(index, MirBinaryOp::Add, copy_local(induction), const_i32(1)),
        index,
    );
    let point = ProgramPoint::block_entry(BasicBlockId::from_raw(3));

    assert_eq!(
        point_runtime_index_fact(&function, point, &copy_local(index), induction, &[]),
        RuntimeAffineIndexFact::Unknown
    );
}

#[test]
fn point_runtime_affine_rejects_min_times_negative_one_wrap() {
    let mut locals = Arena::new();
    let induction = push_local(&mut locals, "i", MirType::I32, None);
    let index = push_local(&mut locals, "index", MirType::I32, None);
    let function = single_block_i32_function(
        SymbolId::from_raw(217),
        locals,
        vec![
            assign_i32_const(induction, i32::MIN),
            assign_i32_binary(
                index,
                MirBinaryOp::Mul,
                copy_local(induction),
                const_i32(-1),
            ),
        ],
        index,
    );
    let point = before_terminator(&function, BasicBlockId::from_raw(0));

    assert_eq!(
        point_runtime_index_fact(&function, point, &copy_local(index), induction, &[]),
        RuntimeAffineIndexFact::Unknown
    );
}

#[test]
fn i32_no_wrap_identities_hold_at_lattice_top() {
    let top = IntRangeFact::Unknown;
    let zero = IntRangeFact::exact(0);
    let one = IntRangeFact::exact(1);

    assert_eq!(
        prove_i32_binary_no_wrap_facts(MirBinaryOp::Add, top, zero),
        I32NoWrapFact::Proven(top)
    );
    assert_eq!(
        prove_i32_binary_no_wrap_facts(MirBinaryOp::Sub, top, zero),
        I32NoWrapFact::Proven(top)
    );
    assert_eq!(
        prove_i32_binary_no_wrap_facts(MirBinaryOp::Mul, top, one),
        I32NoWrapFact::Proven(top)
    );
    assert_eq!(
        prove_i32_binary_no_wrap_facts(MirBinaryOp::Mul, top, zero),
        I32NoWrapFact::Proven(zero)
    );
    assert_eq!(
        prove_i32_binary_no_wrap_facts(
            MirBinaryOp::Mul,
            IntRangeFact::exact(i32::MIN),
            IntRangeFact::exact(-1),
        ),
        I32NoWrapFact::Unknown
    );
}

#[test]
fn scev_lite_finds_delayed_copy_chain_induction_update() {
    let mut locals = Arena::new();
    let i = push_local(&mut locals, "i", MirType::I32, None);
    let cond = push_local(&mut locals, "cond", MirType::I32, None);
    let next = push_local(&mut locals, "next", MirType::I32, None);
    let passthroughs = (0..6)
        .map(|index| {
            push_local(
                &mut locals,
                &format!("passthrough{index}"),
                MirType::I32,
                None,
            )
        })
        .collect::<Vec<_>>();
    let sink = push_local(&mut locals, "sink", MirType::I32, None);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(i),
            rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(0))),
        }],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(cond),
            rvalue: Rvalue::Binary {
                op: MirBinaryOp::Lt,
                lhs: Operand::Copy(Box::new(Place::Local(i))),
                rhs: Operand::Const(ConstValue::I32(4)),
                ty: ScalarType::I32,
            },
        }],
        terminator: Terminator::SwitchBool {
            discr: Operand::Copy(Box::new(Place::Local(cond))),
            false_target: BasicBlockId::from_raw(3),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    let mut latch_statements = vec![
        Statement::Assign {
            place: Place::Local(next),
            rvalue: Rvalue::Binary {
                op: MirBinaryOp::Add,
                lhs: Operand::Copy(Box::new(Place::Local(i))),
                rhs: Operand::Const(ConstValue::I32(1)),
                ty: ScalarType::I32,
            },
        },
        Statement::Assign {
            place: Place::Local(sink),
            rvalue: Rvalue::Use(Operand::Copy(Box::new(Place::Local(next)))),
        },
    ];
    let mut source = next;
    for passthrough in passthroughs {
        latch_statements.push(Statement::Assign {
            place: Place::Local(passthrough),
            rvalue: Rvalue::Use(Operand::Copy(Box::new(Place::Local(source)))),
        });
        source = passthrough;
    }
    latch_statements.push(Statement::Assign {
        place: Place::Local(i),
        rvalue: Rvalue::Use(Operand::Copy(Box::new(Place::Local(source)))),
    });
    blocks.push(BasicBlock {
        statements: latch_statements,
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(Operand::Copy(Box::new(Place::Local(sink))))),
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

    let scev = ScevAnalysis::new(&function);
    let Some(add_rec) = scev.add_rec(BasicBlockId::from_raw(1), i) else {
        panic!("missing delayed addrec for induction");
    };

    assert_eq!(add_rec.latch, BasicBlockId::from_raw(2));
    assert_eq!(add_rec.start, ScevValue::ConstI32(0));
    assert_eq!(add_rec.step, 1);
    assert_eq!(add_rec.update_statements, vec![0, 2, 3, 4, 5, 6, 7, 8]);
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
            layout: None,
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
fn ssa_lite_plan_rejects_alias_with_incoming_pointer_provenance() {
    let mut locals = Arena::new();
    let x = push_local(&mut locals, "x", MirType::I32, None);
    let p = locals.push(LocalDecl {
        name: Some("p".to_string()),
        ty: MirType::Pointer {
            pointee: ScalarType::I32,
        },
        object: None,
        kind: LocalKind::Param,
    });

    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Store {
                address: Operand::Copy(Box::new(Place::Local(p))),
                value: Operand::Const(ConstValue::I32(3)),
                ty: ScalarType::I32,
            },
            Statement::Assign {
                place: Place::Local(p),
                rvalue: Rvalue::AddressOf(Place::Local(x)),
            },
        ],
        terminator: Terminator::Return(Some(Operand::Copy(Box::new(Place::Local(x))))),
    });

    let function = MirFunction {
        symbol: SymbolId::from_raw(0),
        sig: FunctionSig {
            params: vec![ParamSig::array(ScalarType::I32, Vec::new())],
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

#[test]
fn ssa_lite_plan_rejects_scalar_alias_used_before_its_definition() {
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
            Statement::Store {
                address: Operand::Copy(Box::new(Place::Local(p))),
                value: Operand::Const(ConstValue::I32(3)),
                ty: ScalarType::I32,
            },
            Statement::Assign {
                place: Place::Local(p),
                rvalue: Rvalue::AddressOf(Place::Local(x)),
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
    assert!(!plan.is_promotable(x));
    assert_eq!(plan.scalar_address_alias(p), None);
}

#[test]
fn ssa_lite_plan_promotes_sequential_same_target_scalar_address_alias_defs() {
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
            Statement::Assign {
                place: Place::Local(p),
                rvalue: Rvalue::AddressOf(Place::Local(x)),
            },
            Statement::Store {
                address: Operand::Copy(Box::new(Place::Local(p))),
                value: Operand::Const(ConstValue::I32(9)),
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
fn ssa_lite_plan_rejects_scalar_alias_bypassed_at_merge() {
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
        statements: Vec::new(),
        terminator: Terminator::SwitchBool {
            discr: Operand::Const(ConstValue::I32(1)),
            false_target: BasicBlockId::from_raw(2),
            true_target: BasicBlockId::from_raw(1),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(p),
            rvalue: Rvalue::AddressOf(Place::Local(x)),
        }],
        terminator: Terminator::Goto(BasicBlockId::from_raw(2)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Store {
            address: Operand::Copy(Box::new(Place::Local(p))),
            value: Operand::Const(ConstValue::I32(11)),
            ty: ScalarType::I32,
        }],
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

#[test]
fn ssa_lite_plan_rejects_scalar_alias_after_call_destination_clobber() {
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
            args: Vec::new(),
            destination: Some(Place::Local(p)),
            target: BasicBlockId::from_raw(1),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Store {
            address: Operand::Copy(Box::new(Place::Local(p))),
            value: Operand::Const(ConstValue::I32(13)),
            ty: ScalarType::I32,
        }],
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

#[test]
fn range_facts_refine_i32_branch_conditions() {
    let mut locals = Arena::new();
    let x = push_local(&mut locals, "x", MirType::I32, None);
    let cond = push_local(&mut locals, "cond", MirType::I32, None);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(cond),
            rvalue: Rvalue::Binary {
                op: MirBinaryOp::Lt,
                lhs: Operand::Copy(Box::new(Place::Local(x))),
                rhs: Operand::Const(ConstValue::I32(10)),
                ty: ScalarType::I32,
            },
        }],
        terminator: Terminator::SwitchBool {
            discr: Operand::Copy(Box::new(Place::Local(cond))),
            false_target: BasicBlockId::from_raw(1),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(None),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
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

    let facts = RangeFacts::new(&function);
    let Some(false_state) = facts.in_state(BasicBlockId::from_raw(1)) else {
        panic!("missing false state");
    };
    let Some(true_state) = facts.in_state(BasicBlockId::from_raw(2)) else {
        panic!("missing true state");
    };

    assert_eq!(
        false_state.local_fact(x),
        IntRangeFact::Range {
            min: 10,
            max: i32::MAX
        }
    );
    assert_eq!(
        true_state.local_fact(x),
        IntRangeFact::Range {
            min: i32::MIN,
            max: 9
        }
    );
}

#[test]
fn range_state_rejects_consumed_operands_for_divisibility() {
    let local = LocalId::from_raw(0);
    let mut state = RangeState::unknown(1);
    state.transfer_statement(&Statement::Assign {
        place: Place::Local(local),
        rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(8))),
    });

    assert!(state
        .operand_has_guaranteed_low_zero_bits(&Operand::Copy(Box::new(Place::Local(local))), 3,));
    assert!(
        !state.operand_has_guaranteed_low_zero_bits(
            &Operand::Move(Box::new(Place::Local(local))),
            0,
        ),
        "Move must be rejected even when the requested bit count is zero"
    );
}

#[test]
fn range_facts_prove_joined_boolean_when_all_incoming_values_are_boolean() {
    let mut locals = Arena::new();
    let cond = push_local(&mut locals, "cond", MirType::I32, None);
    let flag = push_local(&mut locals, "flag", MirType::I32, None);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::SwitchBool {
            discr: copy_local(cond),
            false_target: BasicBlockId::from_raw(1),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    for value in [0, 1] {
        blocks.push(BasicBlock {
            statements: vec![Statement::Assign {
                place: Place::Local(flag),
                rvalue: Rvalue::Use(const_i32(value)),
            }],
            terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
        });
    }
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(flag))),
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
    let facts = RangeFacts::new(&function);
    let Some(join_state) = facts.in_state(BasicBlockId::from_raw(3)) else {
        panic!("missing joined boolean state");
    };

    assert!(join_state.proves_boolean(&copy_local(flag)));
}

#[test]
fn range_facts_do_not_prove_joined_boolean_when_one_incoming_value_is_not_boolean() {
    let mut locals = Arena::new();
    let cond = push_local(&mut locals, "cond", MirType::I32, None);
    let flag = push_local(&mut locals, "flag", MirType::I32, None);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::SwitchBool {
            discr: copy_local(cond),
            false_target: BasicBlockId::from_raw(1),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    for value in [0, 2] {
        blocks.push(BasicBlock {
            statements: vec![Statement::Assign {
                place: Place::Local(flag),
                rvalue: Rvalue::Use(const_i32(value)),
            }],
            terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
        });
    }
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(flag))),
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
    let facts = RangeFacts::new(&function);
    let Some(join_state) = facts.in_state(BasicBlockId::from_raw(3)) else {
        panic!("missing joined non-boolean state");
    };

    assert!(!join_state.proves_boolean(&copy_local(flag)));
}

#[test]
fn range_state_proves_boolean_only_for_zero_or_one_constants() {
    let state = RangeState::unknown(0);

    assert!(state.proves_boolean(&const_i32(0)));
    assert!(state.proves_boolean(&const_i32(1)));
    assert!(!state.proves_boolean(&const_i32(2)));
}

#[test]
fn range_facts_preserve_nonzero_when_disjoint_incoming_values_exclude_zero() {
    let mut locals = Arena::new();
    let cond = push_local(&mut locals, "cond", MirType::I32, None);
    let value = push_local(&mut locals, "value", MirType::I32, None);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::SwitchBool {
            discr: copy_local(cond),
            false_target: BasicBlockId::from_raw(1),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    for incoming in [1, 2] {
        blocks.push(BasicBlock {
            statements: vec![Statement::Assign {
                place: Place::Local(value),
                rvalue: Rvalue::Use(const_i32(incoming)),
            }],
            terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
        });
    }
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(value))),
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
    let facts = RangeFacts::new(&function);
    let Some(join_state) = facts.in_state(BasicBlockId::from_raw(3)) else {
        panic!("missing joined nonzero state");
    };

    assert_eq!(join_state.local_fact(value), IntRangeFact::Unknown);
    assert!(join_state.proves_nonzero(&copy_local(value)));
}

#[test]
fn range_facts_drop_nonzero_when_any_incoming_value_is_zero() {
    let mut locals = Arena::new();
    let cond = push_local(&mut locals, "cond", MirType::I32, None);
    let value = push_local(&mut locals, "value", MirType::I32, None);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::SwitchBool {
            discr: copy_local(cond),
            false_target: BasicBlockId::from_raw(1),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    for incoming in [0, 2] {
        blocks.push(BasicBlock {
            statements: vec![Statement::Assign {
                place: Place::Local(value),
                rvalue: Rvalue::Use(const_i32(incoming)),
            }],
            terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
        });
    }
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(copy_local(value))),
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
    let facts = RangeFacts::new(&function);
    let Some(join_state) = facts.in_state(BasicBlockId::from_raw(3)) else {
        panic!("missing joined maybe-zero state");
    };

    assert!(!join_state.proves_nonzero(&copy_local(value)));
}

#[test]
fn range_state_zero_init_kills_copy_equivalence_before_branch_refinement() {
    let source = LocalId::from_raw(0);
    let overwritten = LocalId::from_raw(1);
    let mut state = RangeState::unknown(2);
    state.transfer_statement(&Statement::Assign {
        place: Place::Local(overwritten),
        rvalue: Rvalue::Use(copy_local(source)),
    });
    state.transfer_statement(&Statement::ZeroInit {
        place: Place::Local(overwritten),
        elements: 1,
        element: ScalarType::I32,
    });

    assert_eq!(state.local_fact(overwritten), IntRangeFact::exact(0));
    assert_eq!(state.local_fact(source), IntRangeFact::Unknown);
    assert!(!state.proves_nonzero(&copy_local(source)));
}

#[test]
fn evaluation_facts_discard_dynamic_division_when_divisor_is_proven_positive() {
    let mut locals = Arena::new();
    let dividend = push_local(&mut locals, "dividend", MirType::I32, None);
    let divisor = push_local(&mut locals, "divisor", MirType::I32, None);
    let positive = push_local(&mut locals, "positive", MirType::I32, None);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(positive),
            rvalue: Rvalue::Binary {
                op: MirBinaryOp::Gt,
                lhs: copy_local(divisor),
                rhs: const_i32(0),
                ty: ScalarType::I32,
            },
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(positive),
            false_target: BasicBlockId::from_raw(2),
            true_target: BasicBlockId::from_raw(1),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(None),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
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
    let facts = RangeFacts::new(&function);
    let Some(positive_state) = facts.in_state(BasicBlockId::from_raw(1)) else {
        panic!("missing positive divisor state");
    };
    let division = Rvalue::Binary {
        op: MirBinaryOp::Div,
        lhs: copy_local(dividend),
        rhs: copy_local(divisor),
        ty: ScalarType::I32,
    };

    assert_eq!(
        EvaluationFacts::new(Some(positive_state)).can_discard(&division),
        EvaluationProof::Proven
    );
}

#[test]
fn evaluation_facts_do_not_discard_dynamic_division_when_divisor_can_be_zero() {
    let dividend = LocalId::from_raw(0);
    let divisor = LocalId::from_raw(1);
    let mut state = RangeState::unknown(2);
    state.transfer_statement(&Statement::Assign {
        place: Place::Local(divisor),
        rvalue: Rvalue::Use(const_i32(0)),
    });
    let division = Rvalue::Binary {
        op: MirBinaryOp::Div,
        lhs: copy_local(dividend),
        rhs: copy_local(divisor),
        ty: ScalarType::I32,
    };

    assert_eq!(
        EvaluationFacts::new(Some(&state)).can_discard(&division),
        EvaluationProof::Unknown
    );
}

#[test]
fn evaluation_facts_do_not_discard_dynamic_division_when_min_by_minus_one_is_possible() {
    let dividend = LocalId::from_raw(0);
    let divisor = LocalId::from_raw(1);
    let mut state = RangeState::unknown(2);
    state.transfer_statement(&Statement::Assign {
        place: Place::Local(dividend),
        rvalue: Rvalue::Use(const_i32(i32::MIN)),
    });
    state.transfer_statement(&Statement::Assign {
        place: Place::Local(divisor),
        rvalue: Rvalue::Use(const_i32(-1)),
    });
    let division = Rvalue::Binary {
        op: MirBinaryOp::Div,
        lhs: copy_local(dividend),
        rhs: copy_local(divisor),
        ty: ScalarType::I32,
    };

    assert_eq!(
        EvaluationFacts::new(Some(&state)).can_discard(&division),
        EvaluationProof::Unknown
    );
}

#[test]
fn evaluation_facts_discard_dynamic_remainder_when_min_by_minus_one_is_excluded() {
    let mut locals = Arena::new();
    let dividend = push_local(&mut locals, "dividend", MirType::I32, None);
    let not_min = push_local(&mut locals, "not_min", MirType::I32, None);
    let divisor = push_local(&mut locals, "divisor", MirType::I32, None);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(divisor),
                rvalue: Rvalue::Use(const_i32(-1)),
            },
            Statement::Assign {
                place: Place::Local(not_min),
                rvalue: Rvalue::Binary {
                    op: MirBinaryOp::Gt,
                    lhs: copy_local(dividend),
                    rhs: const_i32(i32::MIN),
                    ty: ScalarType::I32,
                },
            },
        ],
        terminator: Terminator::SwitchBool {
            discr: copy_local(not_min),
            false_target: BasicBlockId::from_raw(2),
            true_target: BasicBlockId::from_raw(1),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(None),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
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
    let facts = RangeFacts::new(&function);
    let Some(non_min_state) = facts.in_state(BasicBlockId::from_raw(1)) else {
        panic!("missing non-min dividend state");
    };
    let remainder = Rvalue::Binary {
        op: MirBinaryOp::Rem,
        lhs: copy_local(dividend),
        rhs: copy_local(divisor),
        ty: ScalarType::I32,
    };

    assert_eq!(
        EvaluationFacts::new(Some(non_min_state)).can_discard(&remainder),
        EvaluationProof::Proven
    );
}

#[test]
fn range_facts_prove_dynamic_shift_amount_after_lower_and_upper_bounds() {
    let mut locals = Arena::new();
    let amount = push_local(&mut locals, "amount", MirType::I32, None);
    let nonnegative = push_local(&mut locals, "nonnegative", MirType::I32, None);
    let below_width = push_local(&mut locals, "below_width", MirType::I32, None);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(nonnegative),
            rvalue: Rvalue::Binary {
                op: MirBinaryOp::Ge,
                lhs: copy_local(amount),
                rhs: const_i32(0),
                ty: ScalarType::I32,
            },
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(nonnegative),
            false_target: BasicBlockId::from_raw(3),
            true_target: BasicBlockId::from_raw(1),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(below_width),
            rvalue: Rvalue::Binary {
                op: MirBinaryOp::Lt,
                lhs: copy_local(amount),
                rhs: const_i32(32),
                ty: ScalarType::I32,
            },
        }],
        terminator: Terminator::SwitchBool {
            discr: copy_local(below_width),
            false_target: BasicBlockId::from_raw(3),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(None),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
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
    let facts = RangeFacts::new(&function);
    let Some(valid_state) = facts.in_state(BasicBlockId::from_raw(2)) else {
        panic!("missing valid shift amount state");
    };

    assert!(valid_state.proves_valid_shift(&copy_local(amount)));
}

#[test]
fn evaluation_facts_discard_dynamic_shift_when_amount_is_proven_valid() {
    let value = LocalId::from_raw(0);
    let amount = LocalId::from_raw(1);
    let mut state = RangeState::unknown(2);
    state.transfer_statement(&Statement::Assign {
        place: Place::Local(amount),
        rvalue: Rvalue::Use(const_i32(31)),
    });
    let shift = Rvalue::Binary {
        op: MirBinaryOp::Shl,
        lhs: copy_local(value),
        rhs: copy_local(amount),
        ty: ScalarType::I32,
    };

    assert_eq!(
        EvaluationFacts::new(Some(&state)).can_discard(&shift),
        EvaluationProof::Proven
    );
}

#[test]
fn range_state_proves_valid_shift_only_for_zero_through_thirty_one() {
    for (amount, valid) in [(-1, false), (0, true), (31, true), (32, false)] {
        let local = LocalId::from_raw(0);
        let mut state = RangeState::unknown(1);
        state.transfer_statement(&Statement::Assign {
            place: Place::Local(local),
            rvalue: Rvalue::Use(const_i32(amount)),
        });

        assert_eq!(
            state.proves_valid_shift(&copy_local(local)),
            valid,
            "unexpected valid-shift proof for amount {amount}"
        );
    }
}

#[test]
fn evaluation_facts_do_not_discard_dynamic_shift_when_amount_is_out_of_range() {
    let value = LocalId::from_raw(0);
    let amount = LocalId::from_raw(1);
    let mut state = RangeState::unknown(2);
    state.transfer_statement(&Statement::Assign {
        place: Place::Local(amount),
        rvalue: Rvalue::Use(const_i32(32)),
    });
    let shift = Rvalue::Binary {
        op: MirBinaryOp::Shr,
        lhs: copy_local(value),
        rhs: copy_local(amount),
        ty: ScalarType::I32,
    };

    assert_eq!(
        EvaluationFacts::new(Some(&state)).can_discard(&shift),
        EvaluationProof::Unknown
    );
}

#[test]
fn range_state_dynamically_retires_exposed_locals() {
    let addressed = LocalId::from_raw(0);
    let projected = LocalId::from_raw(1);
    let call_projected = LocalId::from_raw(2);
    let pointer = LocalId::from_raw(3);
    let mut state = RangeState::unknown(4);
    for local in [addressed, projected, call_projected] {
        state.transfer_statement(&Statement::Assign {
            place: Place::Local(local),
            rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(8))),
        });
    }

    state.transfer_statement(&Statement::Assign {
        place: Place::Local(pointer),
        rvalue: Rvalue::AddressOf(Place::Local(addressed)),
    });
    state.transfer_statement(&Statement::Store {
        address: Operand::Copy(Box::new(Place::Local(pointer))),
        value: Operand::Const(ConstValue::I32(-7)),
        ty: ScalarType::I32,
    });
    state.transfer_statement(&Statement::ZeroInit {
        place: Place::Index {
            base: Box::new(Place::Local(projected)),
            index: Operand::Const(ConstValue::I32(0)),
            stride: 1,
            element: ScalarType::I32,
        },
        elements: 1,
        element: ScalarType::I32,
    });
    state.apply_call_destination(Some(&Place::Index {
        base: Box::new(Place::Local(call_projected)),
        index: Operand::Const(ConstValue::I32(0)),
        stride: 1,
        element: ScalarType::I32,
    }));

    for local in [addressed, projected, call_projected] {
        assert_eq!(state.local_fact(local), IntRangeFact::Unknown);
        assert!(!state.operand_has_guaranteed_low_zero_bits(
            &Operand::Copy(Box::new(Place::Local(local))),
            1,
        ));
    }
}

#[test]
fn range_facts_do_not_track_projected_zero_or_call_destination_roots() {
    let mut locals = Arena::new();
    let zero_root = push_local(&mut locals, "zero_root", MirType::I32, None);
    let call_root = push_local(&mut locals, "call_root", MirType::I32, None);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(zero_root),
                rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(8))),
            },
            Statement::Assign {
                place: Place::Local(call_root),
                rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(8))),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(None),
    });
    // Keep both projected writes unreachable from entry. Only the function-wide
    // scanner can retire their roots at the observed bb1 state; dynamic transfer
    // never visits this sibling fixture.
    blocks.push(BasicBlock {
        statements: vec![Statement::ZeroInit {
            place: Place::Index {
                base: Box::new(Place::Local(zero_root)),
                index: Operand::Const(ConstValue::I32(0)),
                stride: 1,
                element: ScalarType::I32,
            },
            elements: 1,
            element: ScalarType::I32,
        }],
        terminator: Terminator::Call {
            callee: SymbolId::from_raw(1),
            args: Vec::new(),
            destination: Some(Place::Index {
                base: Box::new(Place::Local(call_root)),
                index: Operand::Const(ConstValue::I32(0)),
                stride: 1,
                element: ScalarType::I32,
            }),
            target: BasicBlockId::from_raw(3),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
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
    let facts = RangeFacts::new(&function);
    let Some(state) = facts.in_state(BasicBlockId::from_raw(1)) else {
        panic!("missing observed state");
    };

    for local in [zero_root, call_root] {
        assert_eq!(state.local_fact(local), IntRangeFact::Unknown);
        assert!(!state.operand_has_guaranteed_low_zero_bits(
            &Operand::Copy(Box::new(Place::Local(local))),
            1,
        ));
    }
}

#[test]
fn range_facts_do_not_resolve_an_address_taken_condition() {
    let mut locals = Arena::new();
    let x = push_local(&mut locals, "x", MirType::I32, None);
    let condition = push_local(&mut locals, "condition", MirType::I32, None);
    let pointer = push_local(
        &mut locals,
        "pointer",
        MirType::Pointer {
            pointee: ScalarType::I32,
        },
        None,
    );
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(condition),
                rvalue: Rvalue::Binary {
                    op: MirBinaryOp::Ge,
                    lhs: Operand::Copy(Box::new(Place::Local(x))),
                    rhs: Operand::Const(ConstValue::I32(0)),
                    ty: ScalarType::I32,
                },
            },
            Statement::Assign {
                place: Place::Local(pointer),
                rvalue: Rvalue::AddressOf(Place::Local(condition)),
            },
            Statement::Store {
                address: Operand::Copy(Box::new(Place::Local(pointer))),
                value: Operand::Const(ConstValue::I32(1)),
                ty: ScalarType::I32,
            },
        ],
        terminator: Terminator::SwitchBool {
            discr: Operand::Copy(Box::new(Place::Local(condition))),
            false_target: BasicBlockId::from_raw(1),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    for _ in 0..2 {
        blocks.push(BasicBlock {
            statements: Vec::new(),
            terminator: Terminator::Return(None),
        });
    }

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
    let facts = RangeFacts::new(&function);

    for block in [BasicBlockId::from_raw(1), BasicBlockId::from_raw(2)] {
        assert_eq!(
            facts.in_state(block).map(|state| state.local_fact(x)),
            Some(IntRangeFact::Unknown),
            "a stored condition cannot refine the value used by its old definition"
        );
    }
}

#[test]
fn range_facts_refine_through_copy_and_ne_zero_boolean_wrappers() {
    let mut locals = Arena::new();
    let x = push_local(&mut locals, "x", MirType::I32, None);
    let comparison = push_local(&mut locals, "comparison", MirType::I32, None);
    let copies = (0..10)
        .map(|index| push_local(&mut locals, &format!("copy{index}"), MirType::I32, None))
        .collect::<Vec<_>>();
    let normalized = push_local(&mut locals, "normalized", MirType::I32, None);
    let mut blocks = Arena::new();

    let mut statements = vec![Statement::Assign {
        place: Place::Local(comparison),
        rvalue: Rvalue::Binary {
            op: MirBinaryOp::Lt,
            lhs: Operand::Copy(Box::new(Place::Local(x))),
            rhs: Operand::Const(ConstValue::I32(48)),
            ty: ScalarType::I32,
        },
    }];
    let mut source = comparison;
    for copied in copies {
        statements.push(Statement::Assign {
            place: Place::Local(copied),
            rvalue: Rvalue::Use(Operand::Copy(Box::new(Place::Local(source)))),
        });
        source = copied;
    }
    statements.push(Statement::Assign {
        place: Place::Local(normalized),
        rvalue: Rvalue::Binary {
            op: MirBinaryOp::Ne,
            lhs: Operand::Copy(Box::new(Place::Local(source))),
            rhs: Operand::Const(ConstValue::I32(0)),
            ty: ScalarType::I32,
        },
    });
    blocks.push(BasicBlock {
        statements,
        terminator: Terminator::SwitchBool {
            discr: Operand::Copy(Box::new(Place::Local(normalized))),
            false_target: BasicBlockId::from_raw(1),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(None),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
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

    let facts = RangeFacts::new(&function);
    assert_eq!(
        facts
            .in_state(BasicBlockId::from_raw(1))
            .map(|state| state.local_fact(x)),
        Some(IntRangeFact::Range {
            min: 48,
            max: i32::MAX,
        })
    );
    assert_eq!(
        facts
            .in_state(BasicBlockId::from_raw(2))
            .map(|state| state.local_fact(x)),
        Some(IntRangeFact::Range {
            min: i32::MIN,
            max: 47,
        })
    );
}

#[test]
fn range_facts_keep_a_branch_bound_after_a_loop_header_widens() {
    let mut locals = Arena::new();
    let x = push_local(&mut locals, "x", MirType::I32, None);
    let comparison = push_local(&mut locals, "comparison", MirType::I32, None);
    let normalized = push_local(&mut locals, "normalized", MirType::I32, None);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(x),
            rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(0))),
        }],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(comparison),
                rvalue: Rvalue::Binary {
                    op: MirBinaryOp::Lt,
                    lhs: Operand::Copy(Box::new(Place::Local(x))),
                    rhs: Operand::Const(ConstValue::I32(64)),
                    ty: ScalarType::I32,
                },
            },
            Statement::Assign {
                place: Place::Local(normalized),
                rvalue: Rvalue::Binary {
                    op: MirBinaryOp::Ne,
                    lhs: Operand::Copy(Box::new(Place::Local(comparison))),
                    rhs: Operand::Const(ConstValue::I32(0)),
                    ty: ScalarType::I32,
                },
            },
        ],
        terminator: Terminator::SwitchBool {
            discr: Operand::Copy(Box::new(Place::Local(normalized))),
            false_target: BasicBlockId::from_raw(3),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(x),
            rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(1))),
        }],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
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

    let facts = RangeFacts::new(&function);
    assert_eq!(
        facts
            .in_state(BasicBlockId::from_raw(2))
            .map(|state| state.local_fact(x)),
        Some(IntRangeFact::Range { min: 0, max: 63 }),
        "backedge widening must preserve the nondecreasing entry lower bound"
    );
}

#[test]
fn range_facts_invert_eq_zero_boolean_wrapper_edges() {
    let mut locals = Arena::new();
    let x = push_local(&mut locals, "x", MirType::I32, None);
    let comparison = push_local(&mut locals, "comparison", MirType::I32, None);
    let inverted = push_local(&mut locals, "inverted", MirType::I32, None);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(comparison),
                rvalue: Rvalue::Binary {
                    op: MirBinaryOp::Lt,
                    lhs: Operand::Copy(Box::new(Place::Local(x))),
                    rhs: Operand::Const(ConstValue::I32(48)),
                    ty: ScalarType::I32,
                },
            },
            Statement::Assign {
                place: Place::Local(inverted),
                rvalue: Rvalue::Binary {
                    op: MirBinaryOp::Eq,
                    lhs: Operand::Copy(Box::new(Place::Local(comparison))),
                    rhs: Operand::Const(ConstValue::I32(0)),
                    ty: ScalarType::I32,
                },
            },
        ],
        terminator: Terminator::SwitchBool {
            discr: Operand::Copy(Box::new(Place::Local(inverted))),
            false_target: BasicBlockId::from_raw(1),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(None),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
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

    let facts = RangeFacts::new(&function);
    assert_eq!(
        facts
            .in_state(BasicBlockId::from_raw(1))
            .map(|state| state.local_fact(x)),
        Some(IntRangeFact::Range {
            min: i32::MIN,
            max: 47,
        })
    );
    assert_eq!(
        facts
            .in_state(BasicBlockId::from_raw(2))
            .map(|state| state.local_fact(x)),
        Some(IntRangeFact::Range {
            min: 48,
            max: i32::MAX,
        })
    );
}

#[test]
fn range_facts_do_not_refine_a_redefined_comparison_input() {
    let mut locals = Arena::new();
    let x = push_local(&mut locals, "x", MirType::I32, None);
    let comparison = push_local(&mut locals, "comparison", MirType::I32, None);
    let normalized = push_local(&mut locals, "normalized", MirType::I32, None);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(comparison),
                rvalue: Rvalue::Binary {
                    op: MirBinaryOp::Lt,
                    lhs: Operand::Copy(Box::new(Place::Local(x))),
                    rhs: Operand::Const(ConstValue::I32(48)),
                    ty: ScalarType::I32,
                },
            },
            Statement::Assign {
                place: Place::Local(normalized),
                rvalue: Rvalue::Binary {
                    op: MirBinaryOp::Ne,
                    lhs: Operand::Copy(Box::new(Place::Local(comparison))),
                    rhs: Operand::Const(ConstValue::I32(0)),
                    ty: ScalarType::I32,
                },
            },
            Statement::Assign {
                place: Place::Local(x),
                rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(0))),
            },
        ],
        terminator: Terminator::SwitchBool {
            discr: Operand::Copy(Box::new(Place::Local(normalized))),
            false_target: BasicBlockId::from_raw(1),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(None),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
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

    let facts = RangeFacts::new(&function);
    for block in [BasicBlockId::from_raw(1), BasicBlockId::from_raw(2)] {
        assert_eq!(
            facts.in_state(block).map(|state| state.local_fact(x)),
            Some(IntRangeFact::exact(0)),
            "the switch observes the old x, but successor state contains the reassigned x"
        );
    }
}

#[test]
fn range_facts_do_not_refine_a_self_overwriting_comparison() {
    let mut locals = Arena::new();
    let x = push_local(&mut locals, "x", MirType::I32, None);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(x),
            rvalue: Rvalue::Binary {
                op: MirBinaryOp::Lt,
                lhs: Operand::Copy(Box::new(Place::Local(x))),
                rhs: Operand::Const(ConstValue::I32(48)),
                ty: ScalarType::I32,
            },
        }],
        terminator: Terminator::SwitchBool {
            discr: Operand::Copy(Box::new(Place::Local(x))),
            false_target: BasicBlockId::from_raw(1),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(None),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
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

    let facts = RangeFacts::new(&function);
    for block in [BasicBlockId::from_raw(1), BasicBlockId::from_raw(2)] {
        assert_eq!(
            facts.in_state(block).map(|state| state.local_fact(x)),
            Some(IntRangeFact::bool()),
            "the comparison overwrites x, so its historical input cannot refine current x"
        );
    }
}

#[test]
fn range_facts_compose_nested_wrapped_bounds_for_arithmetic() {
    let mut locals = Arena::new();
    let x = push_local(&mut locals, "x", MirType::I32, None);
    let less_64 = push_local(&mut locals, "less_64", MirType::I32, None);
    let norm_64 = push_local(&mut locals, "norm_64", MirType::I32, None);
    let less_16 = push_local(&mut locals, "less_16", MirType::I32, None);
    let norm_16 = push_local(&mut locals, "norm_16", MirType::I32, None);
    let less_32 = push_local(&mut locals, "less_32", MirType::I32, None);
    let norm_32 = push_local(&mut locals, "norm_32", MirType::I32, None);
    let less_48 = push_local(&mut locals, "less_48", MirType::I32, None);
    let norm_48 = push_local(&mut locals, "norm_48", MirType::I32, None);
    let product = push_local(&mut locals, "product", MirType::I32, None);
    let remainder = push_local(&mut locals, "remainder", MirType::I32, None);
    let mut blocks = Arena::new();

    for (less, normalized, bound, false_target, true_target) in [
        (less_64, norm_64, 64, 5, 1),
        (less_16, norm_16, 16, 2, 5),
        (less_32, norm_32, 32, 3, 5),
        (less_48, norm_48, 48, 4, 5),
    ] {
        blocks.push(BasicBlock {
            statements: vec![
                Statement::Assign {
                    place: Place::Local(less),
                    rvalue: Rvalue::Binary {
                        op: MirBinaryOp::Lt,
                        lhs: Operand::Copy(Box::new(Place::Local(x))),
                        rhs: Operand::Const(ConstValue::I32(bound)),
                        ty: ScalarType::I32,
                    },
                },
                Statement::Assign {
                    place: Place::Local(normalized),
                    rvalue: Rvalue::Binary {
                        op: MirBinaryOp::Ne,
                        lhs: Operand::Copy(Box::new(Place::Local(less))),
                        rhs: Operand::Const(ConstValue::I32(0)),
                        ty: ScalarType::I32,
                    },
                },
            ],
            terminator: Terminator::SwitchBool {
                discr: Operand::Copy(Box::new(Place::Local(normalized))),
                false_target: BasicBlockId::from_raw(false_target),
                true_target: BasicBlockId::from_raw(true_target),
            },
        });
    }
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(product),
                rvalue: Rvalue::Binary {
                    op: MirBinaryOp::Mul,
                    lhs: Operand::Const(ConstValue::I32(7)),
                    rhs: Operand::Copy(Box::new(Place::Local(x))),
                    ty: ScalarType::I32,
                },
            },
            Statement::Assign {
                place: Place::Local(remainder),
                rvalue: Rvalue::Binary {
                    op: MirBinaryOp::Rem,
                    lhs: Operand::Copy(Box::new(Place::Local(product))),
                    rhs: Operand::Const(ConstValue::I32(16)),
                    ty: ScalarType::I32,
                },
            },
        ],
        terminator: Terminator::Return(Some(Operand::Copy(Box::new(Place::Local(remainder))))),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(None),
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
    let facts = RangeFacts::new(&function);
    let Some(mut state) = facts.in_state(BasicBlockId::from_raw(4)).cloned() else {
        panic!("missing x in [48, 64) path");
    };
    assert_eq!(
        state.local_fact(x),
        IntRangeFact::Range { min: 48, max: 63 }
    );
    state.transfer_statement(
        &function
            .blocks
            .get(BasicBlockId::from_raw(4))
            .unwrap()
            .statements[0],
    );
    assert_eq!(
        state.local_fact(product),
        IntRangeFact::Range { min: 336, max: 441 }
    );
}

#[test]
fn range_facts_evaluate_comparison_after_branch_refinement() {
    let mut locals = Arena::new();
    let x = push_local(&mut locals, "x", MirType::I32, None);
    let nonnegative = push_local(&mut locals, "nonnegative", MirType::I32, None);
    let negative = push_local(&mut locals, "negative", MirType::I32, None);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(nonnegative),
            rvalue: Rvalue::Binary {
                op: MirBinaryOp::Ge,
                lhs: Operand::Copy(Box::new(Place::Local(x))),
                rhs: Operand::Const(ConstValue::I32(0)),
                ty: ScalarType::I32,
            },
        }],
        terminator: Terminator::SwitchBool {
            discr: Operand::Copy(Box::new(Place::Local(nonnegative))),
            false_target: BasicBlockId::from_raw(3),
            true_target: BasicBlockId::from_raw(1),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(negative),
            rvalue: Rvalue::Binary {
                op: MirBinaryOp::Lt,
                lhs: Operand::Copy(Box::new(Place::Local(x))),
                rhs: Operand::Const(ConstValue::I32(0)),
                ty: ScalarType::I32,
            },
        }],
        terminator: Terminator::SwitchBool {
            discr: Operand::Copy(Box::new(Place::Local(negative))),
            false_target: BasicBlockId::from_raw(2),
            true_target: BasicBlockId::from_raw(4),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(None),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(None),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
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

    let facts = RangeFacts::new(&function);
    assert!(facts.in_state(BasicBlockId::from_raw(2)).is_some());
    assert!(facts.in_state(BasicBlockId::from_raw(3)).is_some());
    assert!(facts.in_state(BasicBlockId::from_raw(4)).is_none());
}

#[test]
fn range_facts_keep_nonnegative_bitand_with_signed_mask() {
    let mut locals = Arena::new();
    let x = push_local(&mut locals, "x", MirType::I32, None);
    let flag = push_local(&mut locals, "flag", MirType::I32, None);
    let mask = push_local(&mut locals, "mask", MirType::I32, None);
    let bounded = push_local(&mut locals, "bounded", MirType::I32, None);
    let masked = push_local(&mut locals, "masked", MirType::I32, None);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(flag),
                rvalue: Rvalue::Binary {
                    op: MirBinaryOp::Lt,
                    lhs: Operand::Copy(Box::new(Place::Local(x))),
                    rhs: Operand::Const(ConstValue::I32(0)),
                    ty: ScalarType::I32,
                },
            },
            Statement::Assign {
                place: Place::Local(mask),
                rvalue: Rvalue::Binary {
                    op: MirBinaryOp::Sub,
                    lhs: Operand::Const(ConstValue::I32(0)),
                    rhs: Operand::Copy(Box::new(Place::Local(flag))),
                    ty: ScalarType::I32,
                },
            },
            Statement::Assign {
                place: Place::Local(bounded),
                rvalue: Rvalue::Binary {
                    op: MirBinaryOp::BitAnd,
                    lhs: Operand::Copy(Box::new(Place::Local(x))),
                    rhs: Operand::Const(ConstValue::I32(255)),
                    ty: ScalarType::I32,
                },
            },
            Statement::Assign {
                place: Place::Local(masked),
                rvalue: Rvalue::Binary {
                    op: MirBinaryOp::BitAnd,
                    lhs: Operand::Copy(Box::new(Place::Local(bounded))),
                    rhs: Operand::Copy(Box::new(Place::Local(mask))),
                    ty: ScalarType::I32,
                },
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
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

    let facts = RangeFacts::new(&function);
    let Some(exit_state) = facts.in_state(BasicBlockId::from_raw(1)) else {
        panic!("missing exit state");
    };
    assert_eq!(
        exit_state.local_fact(masked),
        IntRangeFact::Range { min: 0, max: 255 }
    );
}

#[test]
fn range_state_bounds_signed_remainder_with_positive_divisor() {
    let dividend = LocalId::from_raw(0);
    let remainder = LocalId::from_raw(1);
    let mut state = RangeState::unknown(2);
    state.transfer_statement(&Statement::Assign {
        place: Place::Local(remainder),
        rvalue: Rvalue::Binary {
            op: MirBinaryOp::Rem,
            lhs: Operand::Copy(Box::new(Place::Local(dividend))),
            rhs: Operand::Const(ConstValue::I32(8)),
            ty: ScalarType::I32,
        },
    });

    assert_eq!(
        state.local_fact(remainder),
        IntRangeFact::Range { min: -7, max: 7 }
    );
}

#[test]
fn memory_ssa_tracks_precise_global_store_versions() {
    let global = SymbolId::from_raw(7);
    let mut locals = Arena::new();
    let first = push_local(&mut locals, "first", MirType::I32, None);
    let second = push_local(&mut locals, "second", MirType::I32, None);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(first),
                rvalue: Rvalue::Load(Place::Global(global)),
            },
            Statement::Assign {
                place: Place::Global(global),
                rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(5))),
            },
            Statement::Assign {
                place: Place::Local(second),
                rvalue: Rvalue::Load(Place::Global(global)),
            },
        ],
        terminator: Terminator::Return(Some(Operand::Copy(Box::new(Place::Local(second))))),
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

    let memory = memory_ssa(&function);
    let block_zero_accesses = memory
        .accesses_in_block(BasicBlockId::from_raw(0))
        .map(<[MemoryAccess]>::len);
    let block_one_accesses = memory
        .accesses_in_block(BasicBlockId::from_raw(1))
        .map(<[MemoryAccess]>::len);
    let global_key = MemoryKey::Global(global.raw());
    let first_load = find_memory_use(
        &memory,
        MemoryLocation::Statement { block: 0, index: 0 },
        &global_key,
    );
    let MemoryAccessKind::Use { stamp, .. } = &first_load.kind else {
        panic!("expected first global access to be a use");
    };
    assert_eq!(stamp.unknown, ReachingMemoryDef::Entry);
    assert_eq!(stamp.key, Some(ReachingMemoryDef::Entry));

    let store = find_memory_def(
        &memory,
        MemoryLocation::Statement { block: 0, index: 1 },
        Some(&global_key),
        false,
    );
    let second_load = find_memory_use(
        &memory,
        MemoryLocation::Statement { block: 0, index: 2 },
        &global_key,
    );
    let MemoryAccessKind::Use { stamp, .. } = &second_load.kind else {
        panic!("expected second global access to be a use");
    };
    assert_eq!(stamp.unknown, ReachingMemoryDef::Entry);
    assert_eq!(stamp.key, Some(ReachingMemoryDef::Access(store.id)));
    assert_eq!(block_zero_accesses, Some(6));
    assert_eq!(block_one_accesses, None);
}

#[test]
fn memory_ssa_separates_precise_base_epochs_for_dynamic_indices() {
    let written = SymbolId::from_raw(7);
    let untouched = SymbolId::from_raw(8);
    let mut locals = Arena::new();
    let first_index = push_local(&mut locals, "first_index", MirType::I32, None);
    let second_index = push_local(&mut locals, "second_index", MirType::I32, None);
    let untouched_value = push_local(&mut locals, "untouched_value", MirType::I32, None);
    let written_value = push_local(&mut locals, "written_value", MirType::I32, None);
    let indexed = |global, index| Place::Index {
        base: Box::new(Place::Global(global)),
        index: Operand::Copy(Box::new(Place::Local(index))),
        stride: 1,
        element: ScalarType::I32,
    };
    let untouched_at_first = indexed(untouched, first_index);
    let written_at_first = indexed(written, first_index);
    let written_at_second = indexed(written, second_index);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(first_index),
                rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(0))),
            },
            Statement::Assign {
                place: Place::Local(second_index),
                rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(1))),
            },
            Statement::Assign {
                place: written_at_second.clone(),
                rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(5))),
            },
            Statement::Assign {
                place: Place::Local(untouched_value),
                rvalue: Rvalue::Load(untouched_at_first.clone()),
            },
            Statement::Assign {
                place: Place::Local(written_value),
                rvalue: Rvalue::Load(written_at_first.clone()),
            },
        ],
        terminator: Terminator::Return(Some(Operand::Copy(Box::new(Place::Local(written_value))))),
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
    let aliases = AliasFacts::new(&function);
    let write_key = aliases
        .exact_place_key(&written_at_second)
        .unwrap_or_else(|| panic!("expected exact dynamic write key"));
    let untouched_key = aliases
        .exact_place_key(&untouched_at_first)
        .unwrap_or_else(|| panic!("expected exact untouched key"));
    let written_key = aliases
        .exact_place_key(&written_at_first)
        .unwrap_or_else(|| panic!("expected exact written-base key"));
    let memory = MemorySsaLite::new(&function, &aliases);
    let write = find_memory_def(
        &memory,
        MemoryLocation::Statement { block: 0, index: 2 },
        Some(&write_key),
        false,
    );

    let untouched_load = find_memory_use(
        &memory,
        MemoryLocation::Statement { block: 0, index: 3 },
        &untouched_key,
    );
    let MemoryAccessKind::Use {
        stamp: untouched_stamp,
        ..
    } = &untouched_load.kind
    else {
        panic!("expected untouched dynamic load");
    };
    assert_eq!(untouched_stamp.unknown, ReachingMemoryDef::Entry);
    assert_eq!(untouched_stamp.all, None);
    assert_eq!(untouched_stamp.base, Some(ReachingMemoryDef::Entry));
    assert_eq!(untouched_stamp.key, Some(ReachingMemoryDef::Entry));

    let written_load = find_memory_use(
        &memory,
        MemoryLocation::Statement { block: 0, index: 4 },
        &written_key,
    );
    let MemoryAccessKind::Use {
        stamp: written_stamp,
        ..
    } = &written_load.kind
    else {
        panic!("expected same-base dynamic load");
    };
    assert_eq!(written_stamp.unknown, ReachingMemoryDef::Entry);
    assert_eq!(written_stamp.all, None);
    assert_eq!(
        written_stamp.base,
        Some(ReachingMemoryDef::Access(write.id))
    );
    assert_eq!(written_stamp.key, Some(ReachingMemoryDef::Entry));
}

#[test]
fn memory_ssa_imprecise_load_observes_every_precise_write() {
    let written = SymbolId::from_raw(7);
    let mut locals = Arena::new();
    let pointer = locals.push(LocalDecl {
        name: Some("pointer".to_string()),
        ty: MirType::Pointer {
            pointee: ScalarType::I32,
        },
        object: None,
        kind: LocalKind::Param,
    });
    let value = push_local(&mut locals, "value", MirType::I32, None);
    let dereference = Place::Deref(pointer);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Global(written),
                rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(5))),
            },
            Statement::Assign {
                place: Place::Local(value),
                rvalue: Rvalue::Load(dereference.clone()),
            },
        ],
        terminator: Terminator::Return(Some(Operand::Copy(Box::new(Place::Local(value))))),
    });

    let function = MirFunction {
        symbol: SymbolId::from_raw(0),
        sig: FunctionSig {
            params: vec![ParamSig::array(ScalarType::I32, Vec::new())],
            ret: HirType::I32,
        },
        locals,
        blocks,
        entry: BasicBlockId::from_raw(0),
    };
    let aliases = AliasFacts::new(&function);
    let global_key = MemoryKey::Global(written.raw());
    let dereference_key = aliases
        .exact_place_key(&dereference)
        .unwrap_or_else(|| panic!("expected imprecise dereference key"));
    let memory = MemorySsaLite::new(&function, &aliases);
    let write = find_memory_def(
        &memory,
        MemoryLocation::Statement { block: 0, index: 0 },
        Some(&global_key),
        false,
    );
    let load = find_memory_use(
        &memory,
        MemoryLocation::Statement { block: 0, index: 1 },
        &dereference_key,
    );
    let MemoryAccessKind::Use { stamp, .. } = &load.kind else {
        panic!("expected dereference load");
    };
    assert_eq!(stamp.unknown, ReachingMemoryDef::Entry);
    assert_eq!(stamp.all, Some(ReachingMemoryDef::Access(write.id)));
    assert_eq!(stamp.base, None);
    assert_eq!(stamp.key, Some(ReachingMemoryDef::Entry));
}

#[test]
fn memory_ssa_block_accesses_reject_incomplete_analysis() {
    let mut locals = Arena::new();
    let value = push_local(&mut locals, "value", MirType::I32, None);
    let global = SymbolId::from_raw(7);
    let mut blocks = Arena::new();
    for _ in 0..2048 {
        blocks.push(BasicBlock {
            statements: vec![Statement::Assign {
                place: Place::Local(value),
                rvalue: Rvalue::Load(Place::Global(global)),
            }],
            terminator: Terminator::Return(None),
        });
    }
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

    let memory = memory_ssa(&function);

    assert!(!memory.is_complete());
    assert!(
        memory
            .accesses_in_block(BasicBlockId::from_raw(0))
            .is_none()
    );
}

#[test]
fn memory_ssa_marks_calls_as_unknown_clobbers() {
    let global = SymbolId::from_raw(7);
    let mut locals = Arena::new();
    let first = push_local(&mut locals, "first", MirType::I32, None);
    let second = push_local(&mut locals, "second", MirType::I32, None);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(first),
            rvalue: Rvalue::Load(Place::Global(global)),
        }],
        terminator: Terminator::Call {
            callee: SymbolId::from_raw(99),
            args: Vec::new(),
            destination: None,
            target: BasicBlockId::from_raw(1),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(second),
            rvalue: Rvalue::Load(Place::Global(global)),
        }],
        terminator: Terminator::Return(Some(Operand::Copy(Box::new(Place::Local(second))))),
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

    let memory = memory_ssa(&function);
    let aliases = AliasFacts::new(&function);
    let call_effects =
        RegionMemoryEffects::from_memory_ssa(&memory, [BasicBlockId::from_raw(0)], None)
            .unwrap_or_else(|| panic!("complete MemorySSA region must be analyzable"));
    let return_effects =
        RegionMemoryEffects::from_memory_ssa(&memory, [BasicBlockId::from_raw(1)], None)
            .unwrap_or_else(|| panic!("complete MemorySSA region must be analyzable"));
    let call_def = find_memory_def(&memory, MemoryLocation::Terminator { block: 0 }, None, true);
    let second_load = find_memory_use(
        &memory,
        MemoryLocation::Statement { block: 1, index: 0 },
        &MemoryKey::Global(global.raw()),
    );
    let MemoryAccessKind::Use { stamp, .. } = &second_load.kind else {
        panic!("expected post-call global access to be a use");
    };
    assert_eq!(stamp.unknown, ReachingMemoryDef::Access(call_def.id));
    assert_eq!(stamp.key, Some(ReachingMemoryDef::Entry));
    assert!(call_effects.may_clobber(&aliases, &MemoryKey::Global(global.raw())));
    assert!(!return_effects.may_clobber(&aliases, &MemoryKey::Global(global.raw())));
}

#[test]
fn memory_ssa_builds_exact_key_phi_for_diamond() {
    let global = SymbolId::from_raw(7);
    let mut locals = Arena::new();
    let cond = push_local(&mut locals, "cond", MirType::I32, None);
    let value = push_local(&mut locals, "value", MirType::I32, None);
    let branch_local = push_local(&mut locals, "branch_local", MirType::I32, None);
    let joined_local = push_local(&mut locals, "joined_local", MirType::I32, None);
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
        statements: vec![
            Statement::Assign {
                place: Place::Global(global),
                rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(1))),
            },
            Statement::Assign {
                place: Place::Local(branch_local),
                rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(2))),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(value),
                rvalue: Rvalue::Load(Place::Global(global)),
            },
            Statement::Assign {
                place: Place::Local(joined_local),
                rvalue: Rvalue::Use(Operand::Copy(Box::new(Place::Local(branch_local)))),
            },
        ],
        terminator: Terminator::Return(Some(Operand::Copy(Box::new(Place::Local(value))))),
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

    let memory = memory_ssa(&function);
    let global_key = MemoryKey::Global(global.raw());
    let joined_load = find_memory_use(
        &memory,
        MemoryLocation::Statement { block: 3, index: 0 },
        &global_key,
    );
    let MemoryAccessKind::Use { stamp, .. } = &joined_load.kind else {
        panic!("expected joined global access to be a use");
    };
    assert_eq!(stamp.unknown, ReachingMemoryDef::Entry);
    assert_eq!(stamp.all, None);
    let Some(base_def) = stamp.base else {
        panic!("expected a precise-base reaching definition");
    };
    expect_memory_phi(base_def);
    let Some(key_def) = stamp.key else {
        panic!("expected an exact-key reaching definition");
    };
    expect_memory_phi(key_def);

    // Direct-global Phi identity is the admitted analysis boundary; consumers
    // still prove scalar type separately. Locals keep the conservative join
    // until a pass needs their identity, preventing loop-local Phi explosion.
    let local_key = MemoryKey::Local(branch_local.raw());
    let local_use = find_memory_use(
        &memory,
        MemoryLocation::Statement { block: 3, index: 1 },
        &local_key,
    );
    let MemoryAccessKind::Use {
        stamp: local_stamp, ..
    } = &local_use.kind
    else {
        panic!("expected joined local access to be a use");
    };
    assert_eq!(local_stamp.key, Some(ReachingMemoryDef::Unknown));
    let alias = AliasFacts::new(&function);
    assert_eq!(
        memory.exact_use_at(
            &alias,
            &Place::Local(branch_local),
            MemoryLocation::Statement { block: 3, index: 1 },
        ),
        None,
        "an Unknown reaching definition is not an exact-version proof"
    );
}

#[test]
fn memory_ssa_proves_equal_constant_snapshots_at_join() {
    let (function, global) =
        stored_value_diamond(DiamondStoredValue::Const(7), DiamondStoredValue::Const(7));

    assert_eq!(
        stored_global_values_at_join(&function, global),
        [
            StoredValueFact::Proven(ConstValue::I32(7)),
            StoredValueFact::Proven(ConstValue::I32(7)),
        ]
    );
}

#[test]
fn memory_ssa_rejects_unproved_join_snapshots() {
    let cases = [
        (DiamondStoredValue::Const(7), DiamondStoredValue::Const(8)),
        (DiamondStoredValue::Const(7), DiamondStoredValue::Missing),
        (DiamondStoredValue::Const(7), DiamondStoredValue::Call),
        (DiamondStoredValue::Copy, DiamondStoredValue::Copy),
    ];

    for (left, right) in cases {
        let (function, global) = stored_value_diamond(left, right);
        assert_eq!(
            stored_global_values_at_join(&function, global),
            [StoredValueFact::Unknown, StoredValueFact::Unknown],
            "unexpected proof for {left:?} / {right:?}"
        );
    }
}

#[test]
fn memory_ssa_keeps_common_def_isolated_from_other_key_phi() {
    let common_global = SymbolId::from_raw(7);
    let other_global = SymbolId::from_raw(8);
    let mut locals = Arena::new();
    let cond = push_local(&mut locals, "cond", MirType::I32, None);
    let common_value = push_local(&mut locals, "common_value", MirType::I32, None);
    let other_value = push_local(&mut locals, "other_value", MirType::I32, None);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Global(common_global),
            rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(11))),
        }],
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
        statements: vec![Statement::Assign {
            place: Place::Global(other_global),
            rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(13))),
        }],
        terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(common_value),
                rvalue: Rvalue::Load(Place::Global(common_global)),
            },
            Statement::Assign {
                place: Place::Local(other_value),
                rvalue: Rvalue::Load(Place::Global(other_global)),
            },
        ],
        terminator: Terminator::Return(Some(Operand::Copy(Box::new(Place::Local(common_value))))),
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

    let memory = memory_ssa(&function);
    let common_key = MemoryKey::Global(common_global.raw());
    let other_key = MemoryKey::Global(other_global.raw());
    let common_store = find_memory_def(
        &memory,
        MemoryLocation::Statement { block: 0, index: 0 },
        Some(&common_key),
        false,
    );
    let common_load = find_memory_use(
        &memory,
        MemoryLocation::Statement { block: 3, index: 0 },
        &common_key,
    );
    let MemoryAccessKind::Use {
        stamp: common_stamp,
        ..
    } = &common_load.kind
    else {
        panic!("expected common-global access to be a use");
    };

    // A definition shared by both edges stays exact even when another memory
    // object needs a phi at the same join.
    assert_eq!(common_stamp.unknown, ReachingMemoryDef::Entry);
    assert_eq!(
        common_stamp.key,
        Some(ReachingMemoryDef::Access(common_store.id))
    );

    let other_load = find_memory_use(
        &memory,
        MemoryLocation::Statement { block: 3, index: 1 },
        &other_key,
    );
    let MemoryAccessKind::Use {
        stamp: other_stamp, ..
    } = &other_load.kind
    else {
        panic!("expected other-global access to be a use");
    };
    assert_eq!(other_stamp.unknown, ReachingMemoryDef::Entry);
    let Some(other_key_def) = other_stamp.key else {
        panic!("expected other-global exact-key reaching definition");
    };
    expect_memory_phi(other_key_def);
}

#[test]
fn memory_ssa_keeps_loop_phi_stable_across_backedge() {
    let global = SymbolId::from_raw(7);
    let untouched_global = SymbolId::from_raw(8);
    let mut locals = Arena::new();
    let cond = push_local(&mut locals, "cond", MirType::I32, None);
    let value = push_local(&mut locals, "value", MirType::I32, None);
    let exit_value = push_local(&mut locals, "exit_value", MirType::I32, None);
    let untouched_value = push_local(&mut locals, "untouched_value", MirType::I32, None);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(value),
            rvalue: Rvalue::Load(Place::Global(global)),
        }],
        terminator: Terminator::SwitchBool {
            discr: Operand::Copy(Box::new(Place::Local(cond))),
            false_target: BasicBlockId::from_raw(3),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Global(global),
            rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(17))),
        }],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(exit_value),
                rvalue: Rvalue::Load(Place::Global(global)),
            },
            Statement::Assign {
                place: Place::Local(untouched_value),
                rvalue: Rvalue::Load(Place::Global(untouched_global)),
            },
        ],
        terminator: Terminator::Return(Some(Operand::Copy(Box::new(Place::Local(exit_value))))),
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

    let memory = memory_ssa(&function);
    let global_key = MemoryKey::Global(global.raw());
    let untouched_key = MemoryKey::Global(untouched_global.raw());
    let header_load = find_memory_use(
        &memory,
        MemoryLocation::Statement { block: 1, index: 0 },
        &global_key,
    );
    let MemoryAccessKind::Use { stamp, .. } = &header_load.kind else {
        panic!("expected loop-header global access to be a use");
    };
    assert_eq!(stamp.unknown, ReachingMemoryDef::Entry);
    let Some(key_def) = stamp.key else {
        panic!("expected loop-header exact-key reaching definition");
    };
    let phi_id = expect_memory_phi(key_def);

    // Both the header use and its dominated exit use must refer to the same
    // stable Phi ID after the backedge reaches the fixed point.
    let exit_load = find_memory_use(
        &memory,
        MemoryLocation::Statement { block: 3, index: 0 },
        &global_key,
    );
    let MemoryAccessKind::Use {
        stamp: exit_stamp, ..
    } = &exit_load.kind
    else {
        panic!("expected loop-exit global access to be a use");
    };
    assert_eq!(exit_stamp.key, Some(ReachingMemoryDef::Phi(phi_id)));

    let untouched_load = find_memory_use(
        &memory,
        MemoryLocation::Statement { block: 3, index: 1 },
        &untouched_key,
    );
    let MemoryAccessKind::Use {
        stamp: untouched_stamp,
        ..
    } = &untouched_load.kind
    else {
        panic!("expected untouched-global access to be a use");
    };
    assert_eq!(untouched_stamp.unknown, ReachingMemoryDef::Entry);
    assert_eq!(untouched_stamp.key, Some(ReachingMemoryDef::Entry));
}

#[test]
fn memory_ssa_builds_unknown_channel_phi_for_call_edge() {
    let global = SymbolId::from_raw(7);
    let mut locals = Arena::new();
    let cond = push_local(&mut locals, "cond", MirType::I32, None);
    let value = push_local(&mut locals, "value", MirType::I32, None);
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
        terminator: Terminator::Call {
            callee: SymbolId::from_raw(99),
            args: Vec::new(),
            destination: None,
            target: BasicBlockId::from_raw(3),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(value),
            rvalue: Rvalue::Load(Place::Global(global)),
        }],
        terminator: Terminator::Return(Some(Operand::Copy(Box::new(Place::Local(value))))),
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

    let memory = memory_ssa(&function);
    let global_key = MemoryKey::Global(global.raw());
    let joined_load = find_memory_use(
        &memory,
        MemoryLocation::Statement { block: 3, index: 0 },
        &global_key,
    );
    let MemoryAccessKind::Use { stamp, .. } = &joined_load.kind else {
        panic!("expected post-join global access to be a use");
    };

    // Calls advance only the may-alias channel here; the exact global channel
    // remains at Entry and must not acquire a redundant phi.
    assert_eq!(stamp.key, Some(ReachingMemoryDef::Entry));
    expect_memory_phi(stamp.unknown);
}

#[test]
fn memory_ssa_ignores_unreachable_clobber_predecessor() {
    let global = SymbolId::from_raw(7);
    let mut locals = Arena::new();
    let value = push_local(&mut locals, "value", MirType::I32, None);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(value),
            rvalue: Rvalue::Load(Place::Global(global)),
        }],
        terminator: Terminator::Return(Some(Operand::Copy(Box::new(Place::Local(value))))),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Global(global),
            rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(19))),
        }],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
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

    let memory = memory_ssa(&function);
    let global_key = MemoryKey::Global(global.raw());
    let joined_load = find_memory_use(
        &memory,
        MemoryLocation::Statement { block: 1, index: 0 },
        &global_key,
    );
    let MemoryAccessKind::Use { stamp, .. } = &joined_load.kind else {
        panic!("expected reachable global access to be a use");
    };

    // A structurally listed predecessor without an entry-reachable output
    // state cannot contribute a runtime clobber or force a memory phi.
    assert_eq!(stamp.unknown, ReachingMemoryDef::Entry);
    assert_eq!(stamp.key, Some(ReachingMemoryDef::Entry));
    assert!(memory.in_state(BasicBlockId::from_raw(2)).is_none());
}

#[test]
fn memory_ssa_entry_loop_phi_keeps_synthetic_entry_incoming() {
    let global = SymbolId::from_raw(7);
    let mut locals = Arena::new();
    let cond = push_local(&mut locals, "cond", MirType::I32, None);
    let value = push_local(&mut locals, "value", MirType::I32, None);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(value),
            rvalue: Rvalue::Load(Place::Global(global)),
        }],
        terminator: Terminator::SwitchBool {
            discr: Operand::Copy(Box::new(Place::Local(cond))),
            false_target: BasicBlockId::from_raw(2),
            true_target: BasicBlockId::from_raw(1),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Global(global),
            rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(23))),
        }],
        terminator: Terminator::Goto(BasicBlockId::from_raw(0)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(Operand::Copy(Box::new(Place::Local(value))))),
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

    let memory = memory_ssa(&function);
    assert!(memory.is_complete());
    let global_key = MemoryKey::Global(global.raw());
    let header_load = find_memory_use(
        &memory,
        MemoryLocation::Statement { block: 0, index: 0 },
        &global_key,
    );
    let MemoryAccessKind::Use { stamp, .. } = &header_load.kind else {
        panic!("expected entry-header global access to be a use");
    };
    assert_eq!(stamp.unknown, ReachingMemoryDef::Entry);
    let Some(key_def) = stamp.key else {
        panic!("expected entry-header exact-key reaching definition");
    };
    expect_memory_phi(key_def);
}

#[test]
fn memory_ssa_ignores_unreachable_predecessor_to_entry() {
    let global = SymbolId::from_raw(7);
    let mut locals = Arena::new();
    let value = push_local(&mut locals, "value", MirType::I32, None);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(value),
            rvalue: Rvalue::Load(Place::Global(global)),
        }],
        terminator: Terminator::Return(Some(Operand::Copy(Box::new(Place::Local(value))))),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Global(global),
            rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(29))),
        }],
        terminator: Terminator::Goto(BasicBlockId::from_raw(0)),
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

    let memory = memory_ssa(&function);
    assert!(memory.is_complete());
    let global_key = MemoryKey::Global(global.raw());
    let entry_load = find_memory_use(
        &memory,
        MemoryLocation::Statement { block: 0, index: 0 },
        &global_key,
    );
    let MemoryAccessKind::Use { stamp, .. } = &entry_load.kind else {
        panic!("expected entry global access to be a use");
    };
    assert_eq!(stamp.unknown, ReachingMemoryDef::Entry);
    assert_eq!(stamp.key, Some(ReachingMemoryDef::Entry));
    assert!(memory.in_state(BasicBlockId::from_raw(1)).is_none());
}

#[test]
fn memory_ssa_no_write_loop_avoids_target_key_phi() {
    let global = SymbolId::from_raw(7);
    let mut locals = Arena::new();
    let cond = push_local(&mut locals, "cond", MirType::I32, None);
    let value = push_local(&mut locals, "value", MirType::I32, None);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(value),
            rvalue: Rvalue::Load(Place::Global(global)),
        }],
        terminator: Terminator::SwitchBool {
            discr: Operand::Copy(Box::new(Place::Local(cond))),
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
        terminator: Terminator::Return(Some(Operand::Copy(Box::new(Place::Local(value))))),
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

    let memory = memory_ssa(&function);
    assert!(memory.is_complete());
    let global_key = MemoryKey::Global(global.raw());
    let header_load = find_memory_use(
        &memory,
        MemoryLocation::Statement { block: 1, index: 0 },
        &global_key,
    );
    let MemoryAccessKind::Use { stamp, .. } = &header_load.kind else {
        panic!("expected loop-header global access to be a use");
    };
    assert_eq!(stamp.unknown, ReachingMemoryDef::Entry);
    assert_eq!(stamp.key, Some(ReachingMemoryDef::Entry));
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

fn loop_value_contract_function() -> (MirFunction, LocalId, LocalId, LocalId, LocalId, LocalId) {
    let mut locals = Arena::new();
    let input = push_local(&mut locals, "input", MirType::I32, None);
    let induction = push_local(&mut locals, "i", MirType::I32, None);
    let carried = push_local(&mut locals, "carried", MirType::I32, None);
    let output = push_local(&mut locals, "output", MirType::I32, None);
    let condition = push_local(&mut locals, "condition", MirType::I32, None);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(induction),
                rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(0))),
            },
            Statement::Assign {
                place: Place::Local(carried),
                rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(0))),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(condition),
            rvalue: Rvalue::Binary {
                op: starlight_compiler::mir::MirBinaryOp::Lt,
                lhs: Operand::Copy(Box::new(Place::Local(induction))),
                rhs: Operand::Const(ConstValue::I32(4)),
                ty: ScalarType::I32,
            },
        }],
        terminator: Terminator::SwitchBool {
            discr: Operand::Copy(Box::new(Place::Local(condition))),
            false_target: BasicBlockId::from_raw(3),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(carried),
                rvalue: Rvalue::Binary {
                    op: starlight_compiler::mir::MirBinaryOp::Add,
                    lhs: Operand::Copy(Box::new(Place::Local(carried))),
                    rhs: Operand::Copy(Box::new(Place::Local(input))),
                    ty: ScalarType::I32,
                },
            },
            Statement::Assign {
                place: Place::Local(output),
                rvalue: Rvalue::Use(Operand::Copy(Box::new(Place::Local(carried)))),
            },
            Statement::Assign {
                place: Place::Local(induction),
                rvalue: Rvalue::Binary {
                    op: starlight_compiler::mir::MirBinaryOp::Add,
                    lhs: Operand::Copy(Box::new(Place::Local(induction))),
                    rhs: Operand::Const(ConstValue::I32(1)),
                    ty: ScalarType::I32,
                },
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(Operand::Copy(Box::new(Place::Local(output))))),
    });

    (
        MirFunction {
            symbol: SymbolId::from_raw(0),
            sig: FunctionSig {
                params: vec![ParamSig::scalar(HirType::I32)],
                ret: HirType::I32,
            },
            locals,
            blocks,
            entry: BasicBlockId::from_raw(0),
        },
        input,
        induction,
        carried,
        output,
        condition,
    )
}

fn test_counted_loop(function: &MirFunction) -> Option<CountedLoop> {
    let cfg = Cfg::new(function);
    let doms = DominatorTree::new(function, &cfg);
    let loops = LoopInfo::new(function, &cfg, &doms);
    let natural_loop = loops
        .loops
        .iter()
        .find(|natural_loop| natural_loop.header == BasicBlockId::from_raw(1))?;
    let scev = ScevAnalysis::new_with_loop_info(function, &cfg, &loops);
    analyze_counted_loop(function, &cfg, natural_loop, &scev)
}

fn counted_loop_function() -> (MirFunction, LocalId) {
    let mut locals = Arena::new();
    let i = push_local(&mut locals, "i", MirType::I32, None);
    let cond = push_local(&mut locals, "cond", MirType::I32, None);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(i),
            rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(0))),
        }],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(cond),
            rvalue: Rvalue::Binary {
                op: MirBinaryOp::Lt,
                lhs: Operand::Copy(Box::new(Place::Local(i))),
                rhs: Operand::Const(ConstValue::I32(4)),
                ty: ScalarType::I32,
            },
        }],
        terminator: Terminator::SwitchBool {
            discr: Operand::Copy(Box::new(Place::Local(cond))),
            false_target: BasicBlockId::from_raw(3),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(i),
            rvalue: Rvalue::Binary {
                op: MirBinaryOp::Add,
                lhs: Operand::Copy(Box::new(Place::Local(i))),
                rhs: Operand::Const(ConstValue::I32(1)),
                ty: ScalarType::I32,
            },
        }],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(Operand::Copy(Box::new(Place::Local(i))))),
    });

    (
        MirFunction {
            symbol: SymbolId::from_raw(0),
            sig: FunctionSig {
                params: Vec::new(),
                ret: HirType::I32,
            },
            locals,
            blocks,
            entry: BasicBlockId::from_raw(0),
        },
        i,
    )
}

fn nested_loop_function() -> MirFunction {
    let mut locals = Arena::new();
    let i = push_local(&mut locals, "i", MirType::I32, None);
    let j = push_local(&mut locals, "j", MirType::I32, None);
    let outer_cond = push_local(&mut locals, "outer_cond", MirType::I32, None);
    let inner_cond = push_local(&mut locals, "inner_cond", MirType::I32, None);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(i),
            rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(0))),
        }],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(j),
                rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(0))),
            },
            Statement::Assign {
                place: Place::Local(outer_cond),
                rvalue: Rvalue::Binary {
                    op: MirBinaryOp::Lt,
                    lhs: Operand::Copy(Box::new(Place::Local(i))),
                    rhs: Operand::Const(ConstValue::I32(4)),
                    ty: ScalarType::I32,
                },
            },
        ],
        terminator: Terminator::SwitchBool {
            discr: Operand::Copy(Box::new(Place::Local(outer_cond))),
            false_target: BasicBlockId::from_raw(4),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(inner_cond),
            rvalue: Rvalue::Binary {
                op: MirBinaryOp::Lt,
                lhs: Operand::Copy(Box::new(Place::Local(j))),
                rhs: Operand::Const(ConstValue::I32(3)),
                ty: ScalarType::I32,
            },
        }],
        terminator: Terminator::SwitchBool {
            discr: Operand::Copy(Box::new(Place::Local(inner_cond))),
            false_target: BasicBlockId::from_raw(5),
            true_target: BasicBlockId::from_raw(3),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(j),
            rvalue: Rvalue::Binary {
                op: MirBinaryOp::Add,
                lhs: Operand::Copy(Box::new(Place::Local(j))),
                rhs: Operand::Const(ConstValue::I32(1)),
                ty: ScalarType::I32,
            },
        }],
        terminator: Terminator::Goto(BasicBlockId::from_raw(2)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(Operand::Copy(Box::new(Place::Local(i))))),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(i),
            rvalue: Rvalue::Binary {
                op: MirBinaryOp::Add,
                lhs: Operand::Copy(Box::new(Place::Local(i))),
                rhs: Operand::Const(ConstValue::I32(1)),
                ty: ScalarType::I32,
            },
        }],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });

    MirFunction {
        symbol: SymbolId::from_raw(0),
        sig: FunctionSig {
            params: Vec::new(),
            ret: HirType::I32,
        },
        locals,
        blocks,
        entry: BasicBlockId::from_raw(0),
    }
}

fn reaching_branch_join_function() -> (MirFunction, LocalId, LocalId) {
    let mut locals = Arena::new();
    let x = push_local(&mut locals, "x", MirType::I32, None);
    let y = push_local(&mut locals, "y", MirType::I32, None);
    let cond = push_local(&mut locals, "cond", MirType::I32, None);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::SwitchBool {
            discr: Operand::Copy(Box::new(Place::Local(cond))),
            false_target: BasicBlockId::from_raw(2),
            true_target: BasicBlockId::from_raw(1),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(x),
                rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(1))),
            },
            Statement::Assign {
                place: Place::Local(y),
                rvalue: Rvalue::Use(Operand::Copy(Box::new(Place::Local(x)))),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(x),
            rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(2))),
        }],
        terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(Operand::Copy(Box::new(Place::Local(x))))),
    });

    (
        MirFunction {
            symbol: SymbolId::from_raw(0),
            sig: FunctionSig {
                params: Vec::new(),
                ret: HirType::I32,
            },
            locals,
            blocks,
            entry: BasicBlockId::from_raw(0),
        },
        x,
        y,
    )
}

fn reaching_initial_zero_function() -> (MirFunction, LocalId) {
    let mut locals = Arena::new();
    let x = push_local(&mut locals, "x", MirType::I32, None);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(x),
            rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(1))),
        }],
        terminator: Terminator::Return(Some(Operand::Copy(Box::new(Place::Local(x))))),
    });

    (
        MirFunction {
            symbol: SymbolId::from_raw(0),
            sig: FunctionSig {
                params: Vec::new(),
                ret: HirType::I32,
            },
            locals,
            blocks,
            entry: BasicBlockId::from_raw(0),
        },
        x,
    )
}

fn reaching_param_function() -> (MirFunction, LocalId) {
    let mut locals = Arena::new();
    let param = push_param(&mut locals, "param", MirType::I32);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(param),
            rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(1))),
        }],
        terminator: Terminator::Return(Some(Operand::Copy(Box::new(Place::Local(param))))),
    });

    (
        MirFunction {
            symbol: SymbolId::from_raw(0),
            sig: FunctionSig {
                params: vec![ParamSig::scalar(HirType::I32)],
                ret: HirType::I32,
            },
            locals,
            blocks,
            entry: BasicBlockId::from_raw(0),
        },
        param,
    )
}

fn reaching_indirect_clobber_function() -> (MirFunction, LocalId) {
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
                place: Place::Local(x),
                rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(1))),
            },
            Statement::Assign {
                place: Place::Local(p),
                rvalue: Rvalue::AddressOf(Place::Local(x)),
            },
            Statement::Store {
                address: Operand::Copy(Box::new(Place::Local(p))),
                value: Operand::Const(ConstValue::I32(2)),
                ty: ScalarType::I32,
            },
            Statement::Assign {
                place: Place::Local(x),
                rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(3))),
            },
        ],
        terminator: Terminator::Return(Some(Operand::Copy(Box::new(Place::Local(x))))),
    });

    (
        MirFunction {
            symbol: SymbolId::from_raw(0),
            sig: FunctionSig {
                params: Vec::new(),
                ret: HirType::I32,
            },
            locals,
            blocks,
            entry: BasicBlockId::from_raw(0),
        },
        x,
    )
}

fn reaching_region_indirect_clobber_function() -> (MirFunction, LocalId) {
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
                value: Operand::Const(ConstValue::I32(2)),
                ty: ScalarType::I32,
            },
        ],
        terminator: Terminator::Return(Some(Operand::Copy(Box::new(Place::Local(x))))),
    });

    (
        MirFunction {
            symbol: SymbolId::from_raw(0),
            sig: FunctionSig {
                params: Vec::new(),
                ret: HirType::I32,
            },
            locals,
            blocks,
            entry: BasicBlockId::from_raw(0),
        },
        x,
    )
}

fn reaching_cross_block_constant_function(conflict: bool) -> (MirFunction, LocalId) {
    let mut locals = Arena::new();
    let source = push_local(&mut locals, "source", MirType::I32, None);
    let value = push_local(&mut locals, "value", MirType::I32, None);
    let condition = push_local(&mut locals, "condition", MirType::I32, None);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(source),
            rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(7))),
        }],
        terminator: if conflict {
            Terminator::SwitchBool {
                discr: Operand::Copy(Box::new(Place::Local(condition))),
                false_target: BasicBlockId::from_raw(2),
                true_target: BasicBlockId::from_raw(1),
            }
        } else {
            Terminator::Goto(BasicBlockId::from_raw(1))
        },
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(value),
            rvalue: Rvalue::Use(Operand::Copy(Box::new(Place::Local(source)))),
        }],
        terminator: Terminator::Goto(if conflict {
            BasicBlockId::from_raw(3)
        } else {
            BasicBlockId::from_raw(2)
        }),
    });
    blocks.push(BasicBlock {
        statements: if conflict {
            vec![Statement::Assign {
                place: Place::Local(value),
                rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(8))),
            }]
        } else {
            vec![Statement::Assign {
                place: Place::Local(source),
                rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(8))),
            }]
        },
        terminator: if conflict {
            Terminator::Goto(BasicBlockId::from_raw(3))
        } else {
            Terminator::Return(Some(Operand::Copy(Box::new(Place::Local(value)))))
        },
    });
    if conflict {
        blocks.push(BasicBlock {
            statements: Vec::new(),
            terminator: Terminator::Return(Some(Operand::Copy(Box::new(Place::Local(value))))),
        });
    }

    (
        MirFunction {
            symbol: SymbolId::from_raw(0),
            sig: FunctionSig {
                params: Vec::new(),
                ret: HirType::I32,
            },
            locals,
            blocks,
            entry: BasicBlockId::from_raw(0),
        },
        value,
    )
}

fn reaching_address_of_value_use_function() -> (MirFunction, LocalId) {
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
    let y = push_local(&mut locals, "y", MirType::I32, None);
    let mut blocks = Arena::new();

    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(x),
                rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(1))),
            },
            Statement::Assign {
                place: Place::Local(p),
                rvalue: Rvalue::AddressOf(Place::Local(x)),
            },
            Statement::Assign {
                place: Place::Local(y),
                rvalue: Rvalue::Use(Operand::Copy(Box::new(Place::Local(x)))),
            },
        ],
        terminator: Terminator::Return(Some(Operand::Copy(Box::new(Place::Local(y))))),
    });

    (
        MirFunction {
            symbol: SymbolId::from_raw(0),
            sig: FunctionSig {
                params: Vec::new(),
                ret: HirType::I32,
            },
            locals,
            blocks,
            entry: BasicBlockId::from_raw(0),
        },
        x,
    )
}

fn reaching_call_effect_function() -> (MirFunction, LocalId, LocalId) {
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
            args: Vec::new(),
            destination: Some(Place::Local(p)),
            target: BasicBlockId::from_raw(1),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(Operand::Copy(Box::new(Place::Local(x))))),
    });

    (
        MirFunction {
            symbol: SymbolId::from_raw(0),
            sig: FunctionSig {
                params: Vec::new(),
                ret: HirType::I32,
            },
            locals,
            blocks,
            entry: BasicBlockId::from_raw(0),
        },
        x,
        p,
    )
}

fn reaching_loop_backedge_function() -> (MirFunction, LocalId) {
    let mut locals = Arena::new();
    let x = push_local(&mut locals, "x", MirType::I32, None);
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
            false_target: BasicBlockId::from_raw(3),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(x),
            rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(1))),
        }],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(Some(Operand::Copy(Box::new(Place::Local(x))))),
    });

    (
        MirFunction {
            symbol: SymbolId::from_raw(0),
            sig: FunctionSig {
                params: Vec::new(),
                ret: HirType::I32,
            },
            locals,
            blocks,
            entry: BasicBlockId::from_raw(0),
        },
        x,
    )
}

fn def_site(local: LocalId, block: BasicBlockId, statement: usize) -> DefSite {
    DefSite {
        local,
        location: DefLocation::Statement { block, statement },
    }
}

fn before_terminator(function: &MirFunction, block: BasicBlockId) -> ProgramPoint {
    let statement_count = function
        .blocks
        .get(block)
        .map(|block| block.statements.len())
        .unwrap_or(0);
    ProgramPoint::before_terminator(block, statement_count)
}

fn only_loop_for_header(loops: &LoopInfo, header: BasicBlockId) -> usize {
    loops
        .loops
        .iter()
        .position(|natural_loop| natural_loop.header == header)
        .unwrap_or_else(|| panic!("expected loop for header bb{}", header.raw()))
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

fn push_param(locals: &mut Arena<LocalDecl>, name: &str, ty: MirType) -> LocalId {
    locals.push(LocalDecl {
        name: Some(name.to_string()),
        ty,
        object: None,
        kind: LocalKind::Param,
    })
}

fn memory_ssa(function: &MirFunction) -> MemorySsaLite {
    let alias = AliasFacts::new(function);
    MemorySsaLite::new(function, &alias)
}

#[derive(Debug, Clone, Copy)]
enum DiamondStoredValue {
    Const(i32),
    Copy,
    Missing,
    Call,
}

fn stored_value_diamond(
    left: DiamondStoredValue,
    right: DiamondStoredValue,
) -> (MirFunction, SymbolId) {
    let global = SymbolId::from_raw(170);
    let mut locals = Arena::new();
    let condition = push_local(&mut locals, "condition", MirType::I32, None);
    let source = push_local(&mut locals, "source", MirType::I32, None);
    let result = push_local(&mut locals, "result", MirType::I32, None);
    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::SwitchBool {
            discr: Operand::Copy(Box::new(Place::Local(condition))),
            false_target: BasicBlockId::from_raw(1),
            true_target: BasicBlockId::from_raw(2),
        },
    });
    push_stored_value_branch(&mut blocks, global, source, left, BasicBlockId::from_raw(3));
    push_stored_value_branch(
        &mut blocks,
        global,
        source,
        right,
        BasicBlockId::from_raw(3),
    );
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(result),
            rvalue: Rvalue::Load(Place::Global(global)),
        }],
        terminator: Terminator::Return(Some(Operand::Copy(Box::new(Place::Local(result))))),
    });
    (
        MirFunction {
            symbol: SymbolId::from_raw(171),
            sig: FunctionSig {
                ret: HirType::I32,
                params: Vec::new(),
            },
            locals,
            blocks,
            entry: BasicBlockId::from_raw(0),
        },
        global,
    )
}

fn push_stored_value_branch(
    blocks: &mut Arena<BasicBlock>,
    global: SymbolId,
    source: LocalId,
    value: DiamondStoredValue,
    target: BasicBlockId,
) {
    let statements = match value {
        DiamondStoredValue::Const(value) => vec![Statement::Assign {
            place: Place::Global(global),
            rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(value))),
        }],
        DiamondStoredValue::Copy => vec![Statement::Assign {
            place: Place::Global(global),
            rvalue: Rvalue::Use(Operand::Copy(Box::new(Place::Local(source)))),
        }],
        DiamondStoredValue::Missing | DiamondStoredValue::Call => Vec::new(),
    };
    let terminator = if matches!(value, DiamondStoredValue::Call) {
        Terminator::Call {
            callee: SymbolId::from_raw(172),
            args: Vec::new(),
            destination: None,
            target,
        }
    } else {
        Terminator::Goto(target)
    };
    blocks.push(BasicBlock {
        statements,
        terminator,
    });
}

fn stored_global_values_at_join(function: &MirFunction, global: SymbolId) -> [StoredValueFact; 2] {
    let alias = AliasFacts::new(function);
    let memory = MemorySsaLite::new(function, &alias);
    let location = MemoryLocation::Statement { block: 3, index: 0 };
    let exact_use = memory
        .exact_use_at(&alias, &Place::Global(global), location)
        .unwrap_or_else(|| panic!("missing exact join use"));
    [
        memory.stored_value_at_use(&exact_use),
        memory.stored_value_before(&alias, &Place::Global(global), location),
    ]
}

fn value_stability_analysis(
    function: &MirFunction,
) -> starlight_compiler::mir::analysis::value_stability::ValueStabilityAnalysis {
    let cfg = Cfg::new(function);
    let alias = AliasFacts::new(function);
    let reaching = ReachingDefinitionAnalysis::new(function, &cfg, &alias);
    let memory = MemorySsaLite::new(function, &alias);
    starlight_compiler::mir::analysis::value_stability::ValueStabilityAnalysis::new(
        function, &cfg, &alias, &reaching, &memory,
    )
}

fn assert_local_snapshot(snapshots: &[ValueSource], local: LocalId, at: ProgramPoint) {
    assert_eq!(snapshots.len(), 1);
    match &snapshots[0] {
        ValueSource::LocalSnapshot {
            local: actual,
            at: actual_at,
            ..
        } if *actual == local && *actual_at == at => {}
        other => panic!("expected local snapshot for {local:?} at {at:?}, got {other:?}"),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SameBlockEffect {
    None,
    Direct,
    Store,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LoopEffect {
    None,
    UnrelatedLocal,
    Direct,
    AliasStore,
}

fn value_stability_same_block_function(
    effect: SameBlockEffect,
) -> (MirFunction, LocalId, LocalId, LocalId, Operand) {
    let global = SymbolId::from_raw(101);
    let mut locals = Arena::new();
    let index = push_local(&mut locals, "index", MirType::I32, None);
    let other = push_local(&mut locals, "other", MirType::I32, None);
    let pointer = push_local(
        &mut locals,
        "pointer",
        MirType::Pointer {
            pointee: ScalarType::I32,
        },
        None,
    );
    let address = indexed_global_operand(global, index);
    let effect_statement = match effect {
        SameBlockEffect::None => Statement::Assign {
            place: Place::Local(other),
            rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(9))),
        },
        SameBlockEffect::Direct => Statement::Assign {
            place: Place::Local(index),
            rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(1))),
        },
        SameBlockEffect::Store => Statement::Store {
            address: Operand::Copy(Box::new(Place::Local(pointer))),
            value: Operand::Const(ConstValue::I32(1)),
            ty: ScalarType::I32,
        },
    };
    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(index),
                rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(0))),
            },
            Statement::Assign {
                place: Place::Local(pointer),
                rvalue: Rvalue::AddressOf(Place::Local(index)),
            },
            effect_statement,
        ],
        terminator: Terminator::Return(None),
    });

    (
        MirFunction {
            symbol: SymbolId::from_raw(100),
            sig: FunctionSig {
                ret: HirType::Void,
                params: Vec::new(),
            },
            locals,
            blocks,
            entry: BasicBlockId::from_raw(0),
        },
        index,
        other,
        pointer,
        address,
    )
}

fn value_stability_call_region_function() -> (MirFunction, LocalId) {
    let mut locals = Arena::new();
    let index = push_local(&mut locals, "index", MirType::I32, None);
    let pointer = push_local(
        &mut locals,
        "pointer",
        MirType::Pointer {
            pointee: ScalarType::I32,
        },
        None,
    );
    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(index),
                rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(0))),
            },
            Statement::Assign {
                place: Place::Local(pointer),
                rvalue: Rvalue::AddressOf(Place::Local(index)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Call {
            callee: SymbolId::from_raw(700),
            args: Vec::new(),
            destination: None,
            target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(None),
    });
    (
        MirFunction {
            symbol: SymbolId::from_raw(101),
            sig: FunctionSig {
                ret: HirType::Void,
                params: Vec::new(),
            },
            locals,
            blocks,
            entry: BasicBlockId::from_raw(0),
        },
        index,
    )
}

fn value_stability_move_function() -> (MirFunction, LocalId) {
    let mut locals = Arena::new();
    let moved = push_local(&mut locals, "moved", MirType::I32, None);
    let dst = push_local(&mut locals, "dst", MirType::I32, None);
    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements: vec![Statement::Assign {
            place: Place::Local(dst),
            rvalue: Rvalue::Use(Operand::Move(Box::new(Place::Local(moved)))),
        }],
        terminator: Terminator::Return(None),
    });
    (
        MirFunction {
            symbol: SymbolId::from_raw(102),
            sig: FunctionSig {
                ret: HirType::Void,
                params: Vec::new(),
            },
            locals,
            blocks,
            entry: BasicBlockId::from_raw(0),
        },
        moved,
    )
}

fn value_stability_memory_index_function() -> (MirFunction, Operand) {
    let global = SymbolId::from_raw(102);
    let mut locals = Arena::new();
    let pointer = push_local(
        &mut locals,
        "pointer",
        MirType::Pointer {
            pointee: ScalarType::I32,
        },
        None,
    );
    let address = Operand::Copy(Box::new(Place::Index {
        base: Box::new(Place::Global(global)),
        index: Operand::Copy(Box::new(Place::Deref(pointer))),
        stride: 4,
        element: ScalarType::I32,
    }));
    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(None),
    });
    (
        MirFunction {
            symbol: SymbolId::from_raw(103),
            sig: FunctionSig {
                ret: HirType::Void,
                params: Vec::new(),
            },
            locals,
            blocks,
            entry: BasicBlockId::from_raw(0),
        },
        address,
    )
}

fn value_stability_unreachable_function() -> (MirFunction, LocalId) {
    let mut locals = Arena::new();
    let local = push_local(&mut locals, "local", MirType::I32, None);
    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(None),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(None),
    });
    (
        MirFunction {
            symbol: SymbolId::from_raw(104),
            sig: FunctionSig {
                ret: HirType::Void,
                params: Vec::new(),
            },
            locals,
            blocks,
            entry: BasicBlockId::from_raw(0),
        },
        local,
    )
}

fn value_stability_unreachable_global_address_function() -> (MirFunction, Operand) {
    let address = Operand::Copy(Box::new(Place::Global(SymbolId::from_raw(120))));
    let locals = Arena::new();
    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(None),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(None),
    });
    (
        MirFunction {
            symbol: SymbolId::from_raw(107),
            sig: FunctionSig {
                ret: HirType::Void,
                params: Vec::new(),
            },
            locals,
            blocks,
            entry: BasicBlockId::from_raw(0),
        },
        address,
    )
}

fn value_stability_call_destination_function() -> (MirFunction, LocalId) {
    let mut locals = Arena::new();
    let local = push_local(&mut locals, "local", MirType::I32, None);
    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Call {
            callee: SymbolId::from_raw(701),
            args: Vec::new(),
            destination: Some(Place::Local(local)),
            target: BasicBlockId::from_raw(2),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(None),
    });
    (
        MirFunction {
            symbol: SymbolId::from_raw(105),
            sig: FunctionSig {
                ret: HirType::Void,
                params: Vec::new(),
            },
            locals,
            blocks,
            entry: BasicBlockId::from_raw(0),
        },
        local,
    )
}

fn value_stability_loop_function(effect: LoopEffect) -> (MirFunction, BasicBlockId, Operand) {
    let mut locals = Arena::new();
    let index = push_local(&mut locals, "index", MirType::I32, None);
    let cond = push_local(&mut locals, "cond", MirType::I32, None);
    let other = push_local(&mut locals, "other", MirType::I32, None);
    let pointer = push_local(
        &mut locals,
        "pointer",
        MirType::Pointer {
            pointee: ScalarType::I32,
        },
        None,
    );
    let bound = Operand::Copy(Box::new(Place::Local(index)));
    let loop_statements = match effect {
        LoopEffect::None => Vec::new(),
        LoopEffect::UnrelatedLocal => vec![Statement::Assign {
            place: Place::Local(other),
            rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(2))),
        }],
        LoopEffect::Direct => vec![Statement::Assign {
            place: Place::Local(index),
            rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(3))),
        }],
        LoopEffect::AliasStore => vec![Statement::Store {
            address: Operand::Copy(Box::new(Place::Local(pointer))),
            value: Operand::Const(ConstValue::I32(1)),
            ty: ScalarType::I32,
        }],
    };
    let mut blocks = Arena::new();
    blocks.push(BasicBlock {
        statements: vec![
            Statement::Assign {
                place: Place::Local(index),
                rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(0))),
            },
            Statement::Assign {
                place: Place::Local(cond),
                rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(1))),
            },
            Statement::Assign {
                place: Place::Local(other),
                rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(0))),
            },
            Statement::Assign {
                place: Place::Local(pointer),
                rvalue: Rvalue::AddressOf(Place::Local(index)),
            },
        ],
        terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
    });
    blocks.push(BasicBlock {
        statements: loop_statements,
        terminator: Terminator::SwitchBool {
            discr: Operand::Copy(Box::new(Place::Local(cond))),
            false_target: BasicBlockId::from_raw(2),
            true_target: BasicBlockId::from_raw(1),
        },
    });
    blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Return(None),
    });
    (
        MirFunction {
            symbol: SymbolId::from_raw(106),
            sig: FunctionSig {
                ret: HirType::Void,
                params: Vec::new(),
            },
            locals,
            blocks,
            entry: BasicBlockId::from_raw(0),
        },
        BasicBlockId::from_raw(1),
        bound,
    )
}

fn indexed_global_operand(global: SymbolId, index: LocalId) -> Operand {
    Operand::Copy(Box::new(Place::Index {
        base: Box::new(Place::Global(global)),
        index: Operand::Copy(Box::new(Place::Local(index))),
        stride: 4,
        element: ScalarType::I32,
    }))
}

fn expect_memory_phi(def: ReachingMemoryDef) -> MemoryPhiId {
    let ReachingMemoryDef::Phi(id) = def else {
        panic!("expected memory phi, got {def:?}");
    };
    id
}

fn find_memory_use<'a>(
    memory: &'a MemorySsaLite,
    location: MemoryLocation,
    expected_key: &MemoryKey,
) -> &'a MemoryAccess {
    for access in memory.accesses_at(location) {
        if let MemoryAccessKind::Use { key: Some(key), .. } = &access.kind {
            if key == expected_key {
                return access;
            }
        }
    }
    panic!("missing memory use for key {expected_key:?} at {location:?}");
}

fn find_memory_def<'a>(
    memory: &'a MemorySsaLite,
    location: MemoryLocation,
    expected_key: Option<&MemoryKey>,
    expected_unknown_clobber: bool,
) -> &'a MemoryAccess {
    for access in memory.accesses_at(location) {
        if let MemoryAccessKind::Def { clobber } = &access.kind {
            let key_matches = match (clobber.exact_key(), expected_key) {
                (Some(actual), Some(expected)) => actual == expected,
                (None, None) => true,
                (Some(_), None) | (None, Some(_)) => false,
            };
            if key_matches && clobber.clobbers_unknown() == expected_unknown_clobber {
                return access;
            }
        }
    }
    panic!("missing memory def for key {expected_key:?} at {location:?}");
}
