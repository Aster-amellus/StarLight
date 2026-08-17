use starlight_compiler::hir::types::ConstValue;
use starlight_compiler::mir::pass_manager::run_mir_pipeline;
use starlight_compiler::mir::passes::pipeline::{o1_pipeline, o1_vector_pipeline};
use starlight_compiler::mir::{
    MirPassContext, MirPassDebugOptions, MirProgram, Operand, Place, Rvalue, Statement, Terminator,
    run_required_pre_ssa_lowering, run_required_pre_vector_lowering, verify_mir_program,
};
use starlight_compiler::{CompilerConfig, LanguageProfile, build_mir, build_mir_with_config};

fn cursor_source() -> &'static str {
    r#"
    int a[128];
    int b[128];

    int main() {
        int n = getint();
        int i = 0;
        while (i < n) {
            b[i] = a[i] + a[i];
            i = i + 1;
        }
        return b[0];
    }
    "#
}

fn optimized_program(vector_aware: bool) -> (MirProgram, MirPassContext) {
    optimized_program_for(cursor_source(), vector_aware)
}

fn vector_preserve_source() -> &'static str {
    r#"
    int a[128];

    int main() {
        int n = getint();
        int i = 0;
        while (i < n) {
            putint(a[i]);
            i = i + 1;
        }
        return a[0];
    }
    "#
}

fn optimized_program_for(source: &str, vector_aware: bool) -> (MirProgram, MirPassContext) {
    let mut program = match build_mir(source) {
        Ok(program) => program,
        Err(err) => panic!("{err}"),
    };
    let mut passes = if vector_aware {
        o1_vector_pipeline()
    } else {
        o1_pipeline()
    };
    let mut ctx = MirPassContext::new(MirPassDebugOptions {
        verify_each: true,
        ..MirPassDebugOptions::default()
    });
    if let Err(err) = run_mir_pipeline(&mut program, &mut passes, &mut ctx) {
        panic!("{err}");
    }
    if let Err(err) = verify_mir_program(&program) {
        panic!("{err}");
    }
    (program, ctx)
}

#[test]
fn default_o1_pipeline_still_lowers_profitable_global_index_cursors() {
    let (program, ctx) = optimized_program(false);

    assert!(
        ctx.stats
            .counter("loop-optimizer", "child.loop-reduce.changed")
            > 0,
        "default O1 must still run address cursor lowering"
    );
    assert!(
        count_deref_places(&program) > 0,
        "address cursor lowering should introduce dereferenced pointer cursors"
    );
}

#[test]
fn vector_o1_pipeline_preserves_global_indexed_places_for_rvv_planning() {
    let (program, ctx) = optimized_program_for(vector_preserve_source(), true);

    assert_eq!(
        ctx.stats
            .counter("loop-optimizer-vector-prep", "child.loop-reduce.changed"),
        0,
        "vector O1 must not run scalar address cursor lowering"
    );
    assert!(
        ctx.stats
            .counter("loop-optimizer-vector-prep", "loop-reduce.skipped.vector")
            > 0,
        "vector O1 should record the deliberate address-lowering skip"
    );
    let vector_indexed_places = count_global_dynamic_indexes(&program);
    assert!(
        vector_indexed_places > 0,
        "vector O1 should preserve dynamic global indexed places"
    );
}

#[test]
fn required_pre_vector_lowering_canonicalizes_common_c_copy_chains_without_address_cursors() {
    let source = r#"
    int a[64];
    int b[64];

    int main() {
        int n = getint();
        for (int i = 0; i < n; i++) {
            b[i] = a[i];
        }
        return b[0];
    }
    "#;
    let config = CompilerConfig::new().with_language_profile(LanguageProfile::CommonC);
    let mut pre_ssa = match build_mir_with_config(source, config.clone()) {
        Ok(program) => program,
        Err(err) => panic!("{err}"),
    };
    let mut pre_vector = match build_mir_with_config(source, config) {
        Ok(program) => program,
        Err(err) => panic!("{err}"),
    };

    if let Err(err) = run_required_pre_ssa_lowering(&mut pre_ssa) {
        panic!("{err}");
    }
    if let Err(err) = run_required_pre_vector_lowering(&mut pre_vector) {
        panic!("{err}");
    }
    if let Err(err) = verify_mir_program(&pre_vector) {
        panic!("{err}");
    }

    assert!(
        count_local_to_local_copies(&pre_vector) < count_local_to_local_copies(&pre_ssa),
        "pre-vector lowering should clean CommonC assignment copy chains"
    );
    assert!(
        count_global_dynamic_indexes(&pre_vector) >= 2,
        "pre-vector lowering must leave canonical global indexed accesses for vector planning"
    );
    assert_eq!(
        count_deref_places(&pre_vector),
        0,
        "pre-vector lowering must not run address cursor lowering"
    );
}

fn count_global_dynamic_indexes(program: &MirProgram) -> usize {
    let mut count = 0usize;
    visit_program_places(program, &mut |place| {
        if global_dynamic_index(place) {
            count += 1;
        }
    });
    count
}

fn count_deref_places(program: &MirProgram) -> usize {
    let mut count = 0usize;
    visit_program_places(program, &mut |place| {
        if matches!(place, Place::Deref(_)) {
            count += 1;
        }
    });
    count
}

fn count_local_to_local_copies(program: &MirProgram) -> usize {
    let mut count = 0usize;
    for function in &program.functions {
        for (_, block) in function.blocks.iter() {
            for statement in &block.statements {
                if matches!(
                    statement,
                    Statement::Assign {
                        place: Place::Local(_),
                        rvalue: Rvalue::Use(Operand::Copy(source)),
                    } if matches!(source.as_ref(), Place::Local(_))
                ) {
                    count += 1;
                }
            }
        }
    }
    count
}

fn global_dynamic_index(place: &Place) -> bool {
    match place {
        Place::Index { base, index, .. } => {
            matches!(base.as_ref(), Place::Global(_)) && !matches!(index, Operand::Const(_))
        }
        Place::Local(_) | Place::Global(_) | Place::Deref(_) | Place::PointerIndex { .. } => false,
    }
}

fn visit_program_places(program: &MirProgram, visit: &mut impl FnMut(&Place)) {
    for function in &program.functions {
        for (_, block) in function.blocks.iter() {
            for statement in &block.statements {
                visit_statement_places(statement, visit);
            }
            visit_terminator_places(&block.terminator, visit);
        }
    }
}

fn visit_statement_places(statement: &Statement, visit: &mut impl FnMut(&Place)) {
    match statement {
        Statement::Assign { place, rvalue } => {
            visit_place(place, visit);
            visit_rvalue_places(rvalue, visit);
        }
        Statement::Store { address, value, .. } => {
            visit_operand_places(address, visit);
            visit_operand_places(value, visit);
        }
        Statement::StorePointer { place, value, .. } => {
            visit_place(place, visit);
            visit_operand_places(value, visit);
        }
        Statement::ZeroInit { place, .. } => visit_place(place, visit),
    }
}

fn visit_terminator_places(terminator: &Terminator, visit: &mut impl FnMut(&Place)) {
    match terminator {
        Terminator::Goto(_) | Terminator::Return(None) | Terminator::Unreachable => {}
        Terminator::Return(Some(operand)) => visit_operand_places(operand, visit),
        Terminator::SwitchBool { discr, .. } | Terminator::SwitchInt { discr, .. } => {
            visit_operand_places(discr, visit);
        }
        Terminator::Call {
            args, destination, ..
        } => {
            for arg in args {
                visit_operand_places(arg, visit);
            }
            if let Some(place) = destination {
                visit_place(place, visit);
            }
        }
    }
}

fn visit_rvalue_places(rvalue: &Rvalue, visit: &mut impl FnMut(&Place)) {
    match rvalue {
        Rvalue::Use(operand) => visit_operand_places(operand, visit),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => visit_operand_places(arg, visit),
        Rvalue::Binary { lhs, rhs, .. } => {
            visit_operand_places(lhs, visit);
            visit_operand_places(rhs, visit);
        }
        Rvalue::AddressOf(place) | Rvalue::Load(place) | Rvalue::LoadPointer { place, .. } => {
            visit_place(place, visit);
        }
    }
}

fn visit_operand_places(operand: &Operand, visit: &mut impl FnMut(&Place)) {
    match operand {
        Operand::Const(ConstValue::I32(_))
        | Operand::Const(ConstValue::F32(_) | ConstValue::F64(_) | ConstValue::Integer { .. }) => {}
        Operand::Copy(place) | Operand::Move(place) => visit_place(place, visit),
    }
}

fn visit_place(place: &Place, visit: &mut impl FnMut(&Place)) {
    visit(place);
    if let Place::Index { base, index, .. } = place {
        visit_place(base, visit);
        visit_operand_places(index, visit);
    }
}
