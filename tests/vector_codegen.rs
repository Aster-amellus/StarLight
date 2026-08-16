use starlight_compiler::LanguageProfile;
use starlight_compiler::codegen::riscv::emit_program;
use starlight_compiler::codegen::riscv::machine::target::{A0, A1, A2};
use starlight_compiler::codegen::riscv::machine::{
    GreedyMachineAllocator, GreedyMachineAllocatorConfig, MachineReg, Rv64GcTarget,
    apply_machine_register_assignments, emit_machine_function, verify_machine_function,
};
use starlight_compiler::codegen::riscv::vector_lower::{
    RvvKernelBindings, RvvKernelLoweringError, RvvKernelVectorLength,
    emit_program_with_vector_plans, lower_rvv10_kernel_chunk,
};
use starlight_compiler::codegen::target::BuiltinProfile;
use starlight_compiler::codegen::vector::{ElementWidth, Lmul, OpcodeEncoding, VectorOperation};
use starlight_compiler::collection::Arena;
use starlight_compiler::hir::symbol::SymbolTable;
use starlight_compiler::hir::{ConstValue, FunctionSig, HirType, ParamSig, ScalarType, SymbolId};
use starlight_compiler::mir::analysis::alias::AliasFacts;
use starlight_compiler::mir::analysis::memory_ssa::MemorySsaLite;
use starlight_compiler::mir::analysis::scev::ScevAnalysis;
use starlight_compiler::mir::analysis::{
    Cfg, DominatorTree, LoopInfo, LoopNestAnalysis, VectorLoweringPlan, VectorPlanAnalysis,
    VectorPlanDecision, build_vector_lowering_plan,
};
use starlight_compiler::mir::{
    BasicBlock, BasicBlockId, LocalDecl, LocalId, LocalKind, MirBinaryOp, MirFunction, MirType,
    Operand, Place, Rvalue, Statement, Terminator,
};
use starlight_compiler::{
    CompileOptions, CompilerConfig, build_lir, build_lir_with_config, build_mir_with_config,
    compile_to_asm_with_config,
};
use starlight_compiler::{RvvBackendCapabilities, RvvBackendCapability};

#[test]
fn vector_emit_without_plans_is_byte_equivalent_to_scalar_emit() {
    let source = r#"
int main() {
  int x;
  x = 1 + 2;
  return x;
}
"#;
    let options = CompileOptions { optimize: true };
    let program =
        build_lir(source, options).unwrap_or_else(|error| panic!("build_lir failed: {error}"));
    let target = BuiltinProfile::Rvv10Scalable {
        minimum_vector_bits: 128,
    }
    .executable()
    .unwrap_or_else(|error| panic!("target validation failed: {error}"));

    let scalar = emit_program(&program, options)
        .unwrap_or_else(|error| panic!("scalar emit failed: {error}"));
    let vector = emit_program_with_vector_plans(&program, options, &target, &[], &[], false)
        .unwrap_or_else(|error| panic!("vector emit failed: {error}"));

    assert_eq!(vector.stats.candidates, 0);
    assert_eq!(vector.stats.lowered, 0);
    assert_eq!(vector.stats.rejected, 0);
    assert_eq!(vector.asm, scalar);
}

#[test]
fn top_level_rvv_without_plans_uses_exact_scalar_o1_pipeline() {
    let source = r#"
int main() {
  int x;
  x = 3;
  return x * 9;
}
"#;
    let options = CompileOptions { optimize: true };
    let scalar = compile_to_asm_with_config(
        source,
        CompilerConfig::default().with_compile_options(options),
    )
    .unwrap_or_else(|error| panic!("scalar source compile failed: {error}"));
    let rvv = compile_to_asm_with_config(
        source,
        CompilerConfig::default()
            .with_compile_options(options)
            .with_builtin_target(BuiltinProfile::Rvv10Scalable {
                minimum_vector_bits: 128,
            }),
    )
    .unwrap_or_else(|error| panic!("optional RVV source compile failed: {error}"));
    assert_eq!(rvv, scalar);
}

#[test]
fn require_vector_rejects_zero_successful_vector_plans() {
    let source = "int main(){ return 0; }";
    let options = CompileOptions::default();
    let program =
        build_lir(source, options).unwrap_or_else(|error| panic!("build_lir failed: {error}"));
    let target = BuiltinProfile::Rvv10Fixed { vector_bits: 128 }
        .executable()
        .unwrap_or_else(|error| panic!("target validation failed: {error}"));

    let error =
        emit_program_with_vector_plans(&program, options, &target, &[], &[], true).unwrap_err();
    assert!(
        error.to_string().contains("no vector lowering plans"),
        "{error}"
    );
}

#[test]
fn rvv_fixed_kernel_chunk_lowers_to_real_vector_machine_code() {
    let plan = lowering_plan();
    let target = BuiltinProfile::Rvv10Fixed { vector_bits: 128 }
        .executable()
        .unwrap_or_else(|error| panic!("target validation failed: {error}"));
    let bindings = bindings_for_plan(&plan);
    let mut function = lower_rvv10_kernel_chunk(
        &target,
        &plan,
        &bindings,
        RvvKernelVectorLength::FixedLanes(4),
        "rvv_fixed_chunk",
    )
    .unwrap_or_else(|error| panic!("rvv lowering failed: {error:?}"));

    let asm = allocate_and_emit(&mut function);
    assert!(asm.contains("\tvsetivli zero, 4, e32, m1, ta, ma"), "{asm}");
    assert!(asm.contains("\tvle32.v "), "{asm}");
    assert!(asm.contains("\tvmv.v.x "), "{asm}");
    assert!(asm.contains("\tvadd.vv "), "{asm}");
    assert!(asm.contains("\tvse32.v "), "{asm}");
}

#[test]
fn rvv_scalable_kernel_chunk_uses_runtime_vl_register() {
    let plan = lowering_plan();
    let target = BuiltinProfile::Rvv10Scalable {
        minimum_vector_bits: 128,
    }
    .executable()
    .unwrap_or_else(|error| panic!("target validation failed: {error}"));
    let bindings = bindings_for_plan(&plan);
    let mut function = lower_rvv10_kernel_chunk(
        &target,
        &plan,
        &bindings,
        RvvKernelVectorLength::ScalableFromReg(MachineReg::phys(A2)),
        "rvv_scalable_chunk",
    )
    .unwrap_or_else(|error| panic!("rvv lowering failed: {error:?}"));

    let asm = allocate_and_emit(&mut function);
    assert!(asm.contains("\tvsetvli zero, a2, e32, m1, ta, ma"), "{asm}");
    assert!(asm.contains("\tvle32.v "), "{asm}");
    assert!(asm.contains("\tvse32.v "), "{asm}");
}

#[test]
fn rvv_kernel_chunk_rejects_scalar_target() {
    let plan = lowering_plan();
    let target = BuiltinProfile::ScalarRv64Gc
        .executable()
        .unwrap_or_else(|error| panic!("target validation failed: {error}"));
    let error = lower_rvv10_kernel_chunk(
        &target,
        &plan,
        &bindings_for_plan(&plan),
        RvvKernelVectorLength::FixedLanes(4),
        "scalar_rejected",
    )
    .unwrap_err();

    assert_eq!(error, RvvKernelLoweringError::UnsupportedTargetProfile);
}

#[test]
fn source_rvv_fixed_target_patches_loop_body() {
    let asm = compile_vector_source(BuiltinProfile::Rvv10Fixed { vector_bits: 128 });
    assert!(asm.contains("\tvsetvli "), "{asm}");
    assert!(asm.contains("\tvle32.v "), "{asm}");
    assert!(asm.contains("\tvmv.v.x "), "{asm}");
    assert!(asm.contains("\tvadd.vv "), "{asm}");
    assert!(asm.contains("\tvse32.v "), "{asm}");
}

#[test]
fn source_rvv_scalable_target_patches_loop_body() {
    let asm = compile_vector_source(BuiltinProfile::Rvv10Scalable {
        minimum_vector_bits: 128,
    });
    assert!(asm.contains("\tvsetvli "), "{asm}");
    assert!(asm.contains("\tvle32.v "), "{asm}");
    assert!(asm.contains("\tvadd.vv "), "{asm}");
    assert!(asm.contains("\tvse32.v "), "{asm}");
}

#[test]
fn source_rvv_common_c_patches_multistream_bitwise_dag() {
    let source = r#"
int a[37];
int b[37];
int c[37];
int main() {
  int i;
  i = 0;
  while (i < 37) {
    c[i] = (a[i] ^ b[i]) + 7;
    i = i + 1;
  }
  return c[36];
}
"#;
    let config = CompilerConfig::default()
        .with_language_profile(LanguageProfile::CommonC)
        .with_compile_options(CompileOptions { optimize: true })
        .with_builtin_target(BuiltinProfile::Rvv10Scalable {
            minimum_vector_bits: 128,
        })
        .with_require_vector(true);
    let asm = compile_to_asm_with_config(source, config)
        .unwrap_or_else(|error| panic!("vector source compile failed: {error}"));
    assert!(asm.contains("\tvle32.v "), "{asm}");
    assert!(asm.contains("\tvxor.vv "), "{asm}");
    assert!(asm.contains("\tvmv.v.x "), "{asm}");
    assert!(asm.contains("\tvadd.vv "), "{asm}");
    assert!(asm.contains("\tvse32.v "), "{asm}");
}

#[test]
fn partial_rvv_backend_without_unused_vsetivli_still_patches_loop() {
    let config = CompilerConfig::default()
        .with_compile_options(CompileOptions { optimize: true })
        .with_builtin_target(BuiltinProfile::Rvv10Scalable {
            minimum_vector_bits: 128,
        })
        .with_rvv_backend_capabilities(capabilities_without(
            VectorOperation::ConfigureVectorLengthImmediate,
        ))
        .with_require_vector(true);
    let asm = compile_to_asm_with_config(vector_source(), config)
        .unwrap_or_else(|error| panic!("vector source compile failed: {error}"));
    assert!(asm.contains("\tvsetvli "), "{asm}");
    assert!(asm.contains("\tvle32.v "), "{asm}");
    assert!(asm.contains("\tvmv.v.x "), "{asm}");
    assert!(asm.contains("\tvadd.vv "), "{asm}");
    assert!(asm.contains("\tvse32.v "), "{asm}");
}

#[test]
fn partial_rvv_backend_missing_required_broadcast_fails_closed() {
    let config = CompilerConfig::default()
        .with_compile_options(CompileOptions { optimize: true })
        .with_builtin_target(BuiltinProfile::Rvv10Scalable {
            minimum_vector_bits: 128,
        })
        .with_rvv_backend_capabilities(capabilities_without(VectorOperation::BroadcastScalar))
        .with_require_vector(true);
    let error = compile_to_asm_with_config(vector_source(), config)
        .expect_err("missing required RVV broadcast must fail under --require-vector");
    let message = error.to_string();
    assert!(message.contains("no candidates were emitted"), "{message}");
    assert!(message.contains("BroadcastScalar"), "{message}");
    assert!(message.contains("disabled"), "{message}");
}

#[test]
fn partial_rvv_target_with_unsupported_backend_mnemonic_fails_closed() {
    let target = executable_with_vector_operation_mnemonic(
        BuiltinProfile::Rvv10Scalable {
            minimum_vector_bits: 128,
        },
        VectorOperation::BroadcastScalar,
        "custom.vmv",
    );
    let config = CompilerConfig::default()
        .with_compile_options(CompileOptions { optimize: true })
        .with_executable_target(target)
        .with_require_vector(true);
    let error = compile_to_asm_with_config(vector_source(), config)
        .expect_err("unsupported RVV backend mnemonic must fail under --require-vector");
    let message = error.to_string();
    assert!(message.contains("no candidates were emitted"), "{message}");
    assert!(message.contains("RVV backend maps"), "{message}");
    assert!(message.contains("BroadcastScalar"), "{message}");
    assert!(message.contains("custom.vmv"), "{message}");
    assert!(message.contains("expected 'vmv.v.x'"), "{message}");
}

#[test]
fn optional_missing_backend_capability_uses_exact_scalar_o1_pipeline() {
    let config = CompilerConfig::default()
        .with_compile_options(CompileOptions { optimize: true })
        .with_builtin_target(BuiltinProfile::Rvv10Scalable {
            minimum_vector_bits: 128,
        })
        .with_rvv_backend_capabilities(capabilities_without(VectorOperation::BroadcastScalar));
    let fallback = compile_to_asm_with_config(vector_source(), config)
        .unwrap_or_else(|error| panic!("optional vector fallback failed: {error}"));
    let scalar = compile_to_asm_with_config(
        vector_source(),
        CompilerConfig::default().with_compile_options(CompileOptions { optimize: true }),
    )
    .unwrap_or_else(|error| panic!("scalar source compile failed: {error}"));
    assert_eq!(fallback, scalar);
}

#[test]
fn optional_vector_does_not_hide_a_stale_loop_plan_binding() {
    let options = CompileOptions { optimize: true };
    let config = CompilerConfig::default()
        .with_compile_options(options)
        .with_builtin_target(BuiltinProfile::Rvv10Scalable {
            minimum_vector_bits: 128,
        });
    let mut mir = build_mir_with_config(vector_source(), config.clone())
        .unwrap_or_else(|error| panic!("MIR build failed: {error}"));
    starlight_compiler::mir::run_o1_vector_passes_with_debug(
        &mut mir,
        starlight_compiler::mir::MirPassDebugOptions::default(),
    )
    .unwrap_or_else(|error| panic!("vector MIR preparation failed: {error}"));
    let mut plan = None;
    for function in &mir.functions {
        let analysis = analyze(function);
        let Some(candidate) = analysis.plans().next() else {
            continue;
        };
        plan = Some(
            build_vector_lowering_plan(function, candidate)
                .unwrap_or_else(|error| panic!("vector lowering plan failed: {error:?}")),
        );
        break;
    }
    let Some(plan) = plan else {
        panic!("expected a legal loop vector plan");
    };

    let mut lir = build_lir_with_config(vector_source(), config)
        .unwrap_or_else(|error| panic!("LIR build failed: {error}"));
    let Some(function) = lir
        .functions
        .iter_mut()
        .find(|function| function.symbol == plan.function())
    else {
        panic!("planned function must exist in LIR");
    };
    for (_, block) in function.blocks.iter_mut() {
        block.source = BasicBlockId::from_raw(u32::MAX);
    }
    let target = BuiltinProfile::Rvv10Scalable {
        minimum_vector_bits: 128,
    }
    .executable()
    .unwrap_or_else(|error| panic!("target validation failed: {error}"));

    let error = emit_program_with_vector_plans(&lir, options, &target, &[plan], &[], false)
        .expect_err("a stale LIR/Machine binding must remain an internal error");
    assert!(
        error.to_string().contains("0 LIR header bindings"),
        "{error}"
    );
}

#[test]
fn source_rvv_target_auto_patches_straight_line_slp() {
    let asm = compile_slp_source(
        BuiltinProfile::Rvv10Fixed { vector_bits: 128 },
        CompileOptions { optimize: true },
        true,
    );
    assert!(asm.contains("\tvsetivli zero, 4, e32, m1, ta, ma"), "{asm}");
    assert!(asm.contains("\tvle32.v "), "{asm}");
    assert!(asm.contains("\tvmv.v.x "), "{asm}");
    assert!(asm.contains("\tvadd.vv "), "{asm}");
    assert!(asm.contains("\tvse32.v "), "{asm}");
}

#[test]
fn source_rvv_target_without_o1_keeps_straight_line_slp_scalar() {
    let asm = compile_slp_source(
        BuiltinProfile::Rvv10Fixed { vector_bits: 128 },
        CompileOptions { optimize: false },
        false,
    );
    assert!(!asm.contains("\tvle32.v "), "{asm}");
    assert!(!asm.contains("\tvse32.v "), "{asm}");
}

#[test]
fn source_scalar_target_keeps_straight_line_slp_scalar() {
    let source = slp_source();
    let config = CompilerConfig::default()
        .with_compile_options(CompileOptions { optimize: true })
        .with_builtin_target(BuiltinProfile::ScalarRv64Gc);
    let asm = compile_to_asm_with_config(source, config)
        .unwrap_or_else(|error| panic!("scalar source compile failed: {error}"));
    assert!(!asm.contains("\tvle32.v "), "{asm}");
    assert!(!asm.contains("\tvse32.v "), "{asm}");
}

#[test]
fn source_rvv_target_rejects_slp_with_live_scalar_outputs() {
    let config = CompilerConfig::default()
        .with_compile_options(CompileOptions { optimize: true })
        .with_builtin_target(BuiltinProfile::Rvv10Fixed { vector_bits: 128 })
        .with_require_vector(true);
    let error = compile_to_asm_with_config(slp_liveout_source(), config)
        .expect_err("SLP live-out source must fail closed under --require-vector");
    let detail = error.to_string();
    assert!(
        detail.contains("vector lowering required but no legal vector plan was produced")
            || detail.contains("vector lowering required but no candidates were emitted"),
        "{error}"
    );
}

#[test]
fn optional_slp_with_cross_block_live_scalar_outputs_falls_back() {
    let config = CompilerConfig::default()
        .with_compile_options(CompileOptions { optimize: true })
        .with_builtin_target(BuiltinProfile::Rvv10Fixed { vector_bits: 128 });
    let asm = compile_to_asm_with_config(slp_cross_block_liveout_source(), config)
        .unwrap_or_else(|error| panic!("optional SLP fallback compile failed: {error}"));
    assert!(!asm.contains("\tvle32.v "), "{asm}");
    assert!(!asm.contains("\tvse32.v "), "{asm}");
}

#[test]
fn require_vector_rejects_slp_with_cross_block_live_scalar_outputs() {
    let config = CompilerConfig::default()
        .with_compile_options(CompileOptions { optimize: true })
        .with_builtin_target(BuiltinProfile::Rvv10Fixed { vector_bits: 128 })
        .with_require_vector(true);
    let error = compile_to_asm_with_config(slp_cross_block_liveout_source(), config)
        .expect_err("cross-block SLP live-out source must fail closed under --require-vector");
    let detail = error.to_string();
    assert!(
        detail.contains("vector lowering required but no legal vector plan was produced")
            || detail.contains("vector lowering required but no candidates were emitted"),
        "{error}"
    );
}

#[test]
fn non_required_vector_cost_rejection_falls_back_to_scalar() {
    let config = CompilerConfig::default()
        .with_compile_options(CompileOptions { optimize: true })
        .with_builtin_target(BuiltinProfile::Rvv10Scalable {
            minimum_vector_bits: 128,
        });
    let asm = compile_to_asm_with_config(high_pressure_loop_source(), config)
        .unwrap_or_else(|error| panic!("fallback compile failed: {error}"));
    assert!(!asm.contains("\tvle32.v "), "{asm}");
    assert!(!asm.contains("\tvse32.v "), "{asm}");
}

#[test]
fn require_vector_reports_per_candidate_cost_rejection() {
    let config = CompilerConfig::default()
        .with_compile_options(CompileOptions { optimize: true })
        .with_builtin_target(BuiltinProfile::Rvv10Scalable {
            minimum_vector_bits: 128,
        })
        .with_require_vector(true);
    let error = compile_to_asm_with_config(high_pressure_loop_source(), config).unwrap_err();
    let message = error.to_string();
    assert!(message.contains("no candidates were emitted"), "{message}");
    assert!(message.contains("cost rejected"), "{message}");
}

fn compile_vector_source(target: BuiltinProfile) -> String {
    let config = CompilerConfig::default()
        .with_compile_options(CompileOptions { optimize: true })
        .with_builtin_target(target)
        .with_require_vector(true);
    compile_to_asm_with_config(vector_source(), config)
        .unwrap_or_else(|error| panic!("vector source compile failed: {error}"))
}

fn vector_source() -> &'static str {
    r#"
int a[37];
int b[37];
int c[37];
int main() {
  int i;
  i = 0;
  while (i < 37) {
    c[i] = a[i] + 7;
    i = i + 1;
  }
  return c[36];
}
"#
}

fn capabilities_without(operation: VectorOperation) -> RvvBackendCapabilities {
    RvvBackendCapabilities::current().without(RvvBackendCapability::new(
        operation,
        ElementWidth::Bits32,
        Lmul::One,
        false,
    ))
}

fn executable_with_vector_operation_mnemonic(
    profile: BuiltinProfile,
    operation: VectorOperation,
    mnemonic: &str,
) -> starlight_compiler::ExecutableSpec {
    let mut draft = profile.draft();
    let Some(opcodes) = &mut draft.opcodes else {
        panic!("built-in vector profile must define opcodes");
    };
    for opcode in opcodes
        .iter_mut()
        .filter(|opcode| opcode.operation == operation)
    {
        let OpcodeEncoding::Mnemonic(encoding) = &mut opcode.encoding else {
            panic!("built-in RVV opcode must use mnemonic encoding");
        };
        encoding.mnemonic = mnemonic.to_string();
    }
    draft
        .validate()
        .unwrap_or_else(|error| panic!("custom RVV mnemonic target validation failed: {error}"))
}

fn compile_slp_source(
    target: BuiltinProfile,
    options: CompileOptions,
    require_vector: bool,
) -> String {
    let config = CompilerConfig::default()
        .with_compile_options(options)
        .with_builtin_target(target)
        .with_require_vector(require_vector);
    compile_to_asm_with_config(slp_source(), config)
        .unwrap_or_else(|error| panic!("SLP source compile failed: {error}"))
}

fn slp_source() -> &'static str {
    r#"
int a[4];
int c[4];
int main() {
  c[0] = a[0] + 3;
  c[1] = a[1] + 3;
  c[2] = a[2] + 3;
  c[3] = a[3] + 3;
  return 0;
}
"#
}

fn slp_liveout_source() -> &'static str {
    r#"
int a[4];
int c[4];
int main() {
  c[0] = a[0] + 3;
  c[1] = a[1] + 3;
  c[2] = a[2] + 3;
  c[3] = a[3] + 3;
  return c[0] + c[1] + c[2] + c[3];
}
"#
}

fn slp_cross_block_liveout_source() -> &'static str {
    r#"
int a[4];
int c[4];
int flag;
int main() {
  int t0;
  int t1;
  int t2;
  int t3;
  t0 = a[0] + 3;
  c[0] = t0;
  t1 = a[1] + 3;
  c[1] = t1;
  t2 = a[2] + 3;
  c[2] = t2;
  t3 = a[3] + 3;
  c[3] = t3;
  if (flag) {
    return t0 + t1 + t2 + t3;
  }
  return 0;
}
"#
}

fn high_pressure_loop_source() -> &'static str {
    r#"
int a[8];
int c[8];
int main() {
  int i;
  i = 0;
  while (i < 8) {
    c[i] = a[i] + 1 + 1 + 1 + 1 + 1 + 1 + 1 + 1
         + 1 + 1 + 1 + 1 + 1 + 1 + 1 + 1
         + 1 + 1 + 1 + 1 + 1 + 1 + 1 + 1
         + 1 + 1 + 1 + 1 + 1 + 1 + 1 + 1
         + 1 + 1 + 1 + 1;
    i = i + 1;
  }
  return c[7];
}
"#
}

fn allocate_and_emit(
    function: &mut starlight_compiler::codegen::riscv::machine::MachineFunction,
) -> String {
    verify_machine_function(function)
        .unwrap_or_else(|error| panic!("machine verifier failed before RA: {error}"));
    let allocator = GreedyMachineAllocator::new(
        Rv64GcTarget::default().with_vector(true),
        GreedyMachineAllocatorConfig::default(),
    );
    let allocation = allocator.allocate_in_place(function);
    assert!(allocation.spilled.is_empty(), "{allocation:?}");
    apply_machine_register_assignments(function, &allocation.assignments);
    verify_machine_function(function)
        .unwrap_or_else(|error| panic!("machine verifier failed after RA: {error}"));
    emit_machine_function(function, &SymbolTable::new())
        .unwrap_or_else(|error| panic!("machine emit failed: {error}"))
        .join("\n")
}

fn bindings_for_plan(plan: &VectorLoweringPlan) -> RvvKernelBindings {
    let max_access = plan
        .nodes()
        .iter()
        .filter_map(|node| match node.kind() {
            starlight_compiler::mir::analysis::VectorLoweringNodeKind::UnitStrideLoadI32 {
                memory_access,
                ..
            } => Some(*memory_access),
            _ => None,
        })
        .chain(plan.stores().iter().map(|store| store.memory_access()))
        .max()
        .unwrap_or(0);
    let mut bases = vec![MachineReg::phys(A0); max_access + 1];
    for store in plan.stores() {
        bases[store.memory_access()] = MachineReg::phys(A1);
    }
    RvvKernelBindings::new(bases)
}

fn lowering_plan() -> VectorLoweringPlan {
    let fixture = map_fixture();
    let analysis = analyze(&fixture.function);
    let Some(VectorPlanDecision::Planned(plan)) = analysis.decision(0) else {
        panic!("expected legal vector plan: {analysis:?}");
    };
    build_vector_lowering_plan(&fixture.function, plan)
        .unwrap_or_else(|error| panic!("vector lowering plan failed: {error:?}"))
}

struct MapFixture {
    function: MirFunction,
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
