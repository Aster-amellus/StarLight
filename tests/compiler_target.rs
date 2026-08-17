use starlight_compiler::codegen::riscv::machine::{MachineOpcode, RvOpcode};
use starlight_compiler::codegen::target::TargetProfile;
use starlight_compiler::codegen::vector::{
    AbiSpec, InactiveLanePolicy, MaskRepresentation, RegisterRef, VectorCallingConvention,
};
use starlight_compiler::{
    BuiltinProfile, CompileOptions, CompilerConfig, CompilerDebugOptions, RiscvInstructionTiming,
    RiscvModuloSchedulerConfig, RiscvSchedResource, TargetSelection, compile_to_asm,
    compile_to_asm_with_config, compile_to_lir_dump_with_config_and_debug,
    compile_to_mir_dump_with_config_and_debug,
};

const SCALAR_SOURCE: &str = r#"
int main() {
  int value;
  value = 6 * 7;
  return value;
}
"#;

const VECTOR_SOURCE: &str = r#"
int input[37];
int output[37];
int main() {
  int i;
  i = 0;
  while (i < 37) {
    output[i] = input[i] + 7;
    i = i + 1;
  }
  return output[36];
}
"#;

#[test]
fn invalid_modulo_scheduler_configuration_is_rejected_at_codegen_entry() {
    let config = CompilerConfig::new()
        .with_optimize(true)
        .with_modulo_scheduler(
            RiscvModuloSchedulerConfig::enabled(2, 2, 1).with_max_search_states(0),
        );
    let error = compile_to_asm_with_config(SCALAR_SOURCE, config)
        .expect_err("zero modulo search budget must be rejected");
    assert!(
        error
            .to_string()
            .contains("modulo schedule search budget must be non-zero")
    );
}

#[test]
fn configured_modulo_scheduler_runs_through_the_scalar_codegen_pipeline() {
    let config = CompilerConfig::new()
        .with_optimize(true)
        .with_modulo_scheduler(
            RiscvModuloSchedulerConfig::enabled(2, 2, 1).with_opcode_timing(
                MachineOpcode::Rv(RvOpcode::Lw),
                RiscvInstructionTiming::single_resource(3, 1, RiscvSchedResource::LoadStore, 1),
            ),
        );
    let assembly = compile_to_asm_with_config(VECTOR_SOURCE, config)
        .expect("configured scalar codegen must remain valid");
    assert!(assembly.contains("main:"));
}

#[test]
fn default_config_keeps_scalar_target_and_byte_identical_assembly() {
    let options = CompileOptions { optimize: true };
    let legacy = compile_to_asm(SCALAR_SOURCE, options)
        .unwrap_or_else(|error| panic!("legacy compile failed: {error}"));
    let config = CompilerConfig::new().with_compile_options(options);
    assert_eq!(
        config.target(),
        &TargetSelection::Builtin(BuiltinProfile::ScalarRv64Gc)
    );

    let configured = compile_to_asm_with_config(SCALAR_SOURCE, config)
        .unwrap_or_else(|error| panic!("configured compile failed: {error}"));
    assert_eq!(configured, legacy);
    assert!(!configured.contains("vset"));
}

#[test]
fn require_vector_rejects_the_scalar_target() {
    let config = CompilerConfig::new()
        .with_optimize(true)
        .with_require_vector(true);
    let error = compile_to_asm_with_config(SCALAR_SOURCE, config).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("required for the scalar RV64GC target"),
        "{error}"
    );
}

#[test]
fn rvv_target_without_o1_uses_scalar_emission() {
    let options = CompileOptions { optimize: false };
    let scalar = compile_to_asm_with_config(
        VECTOR_SOURCE,
        CompilerConfig::new()
            .with_compile_options(options)
            .with_builtin_target(BuiltinProfile::ScalarRv64Gc),
    )
    .unwrap_or_else(|error| panic!("scalar compilation failed: {error}"));
    let rvv = compile_to_asm_with_config(
        VECTOR_SOURCE,
        CompilerConfig::new()
            .with_compile_options(options)
            .with_builtin_target(BuiltinProfile::Rvv10Scalable {
                minimum_vector_bits: 128,
            }),
    )
    .unwrap_or_else(|error| panic!("rvv compilation without -O1 failed: {error}"));

    assert_eq!(rvv, scalar);
    assert!(!rvv.contains("\tvset"));
}

#[test]
fn rvv_target_without_o1_uses_scalar_ir_pipelines() {
    let scalar_config = CompilerConfig::new().with_builtin_target(BuiltinProfile::ScalarRv64Gc);
    let rvv_config = CompilerConfig::new().with_builtin_target(BuiltinProfile::Rvv10Scalable {
        minimum_vector_bits: 128,
    });
    let debug = CompilerDebugOptions::default();

    let scalar_mir =
        compile_to_mir_dump_with_config_and_debug(VECTOR_SOURCE, scalar_config.clone(), &debug)
            .unwrap_or_else(|error| panic!("scalar MIR compilation failed: {error}"));
    let rvv_mir =
        compile_to_mir_dump_with_config_and_debug(VECTOR_SOURCE, rvv_config.clone(), &debug)
            .unwrap_or_else(|error| panic!("RVV MIR compilation without -O1 failed: {error}"));
    assert_eq!(rvv_mir, scalar_mir);

    let scalar_lir =
        compile_to_lir_dump_with_config_and_debug(VECTOR_SOURCE, scalar_config, &debug)
            .unwrap_or_else(|error| panic!("scalar LIR compilation failed: {error}"));
    let rvv_lir = compile_to_lir_dump_with_config_and_debug(VECTOR_SOURCE, rvv_config, &debug)
        .unwrap_or_else(|error| panic!("RVV LIR compilation without -O1 failed: {error}"));
    assert_eq!(rvv_lir, scalar_lir);
}

#[test]
fn fixed_rvv_target_reaches_vector_emission_from_the_public_api() {
    let assembly = compile_vector_source(BuiltinProfile::Rvv10Fixed { vector_bits: 128 });
    assert_vector_loop(&assembly);
}

#[test]
fn scalable_rvv_target_reaches_vector_emission_from_the_public_api() {
    let assembly = compile_vector_source(BuiltinProfile::Rvv10Scalable {
        minimum_vector_bits: 128,
    });
    assert_vector_loop(&assembly);
}

#[test]
fn optimized_rvv_target_preserves_affine_indices_for_vector_emission() {
    let assembly = compile_to_asm_with_config(
        VECTOR_SOURCE,
        CompilerConfig::new()
            .with_optimize(true)
            .with_builtin_target(BuiltinProfile::Rvv10Scalable {
                minimum_vector_bits: 128,
            })
            .with_require_vector(true),
    )
    .unwrap_or_else(|error| panic!("optimized vector compilation failed: {error}"));
    assert_vector_loop(&assembly);
}

#[test]
fn require_vector_rejects_a_program_without_a_legal_loop() {
    let config = CompilerConfig::new()
        .with_optimize(true)
        .with_builtin_target(BuiltinProfile::Rvv10Fixed { vector_bits: 128 })
        .with_require_vector(true);
    let error = compile_to_asm_with_config(SCALAR_SOURCE, config).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("no legal vector plan was produced"),
        "{error}"
    );
}

#[test]
fn require_vector_without_o1_is_rejected_for_a_valid_rvv_target() {
    let config = CompilerConfig::new()
        .with_builtin_target(BuiltinProfile::Rvv10Fixed { vector_bits: 128 })
        .with_require_vector(true);
    let error = compile_to_asm_with_config(VECTOR_SOURCE, config).unwrap_err();
    assert!(error.to_string().contains("requires -O1"), "{error}");
}

#[test]
fn require_vector_is_rejected_by_non_assembly_library_apis() {
    let config = CompilerConfig::new()
        .with_optimize(true)
        .with_builtin_target(BuiltinProfile::Rvv10Fixed { vector_bits: 128 })
        .with_require_vector(true);
    let debug = CompilerDebugOptions::default();

    let mir_error =
        compile_to_mir_dump_with_config_and_debug(VECTOR_SOURCE, config.clone(), &debug)
            .unwrap_err();
    assert!(
        mir_error
            .to_string()
            .contains("only valid for assembly output"),
        "{mir_error}"
    );

    let lir_error =
        compile_to_lir_dump_with_config_and_debug(VECTOR_SOURCE, config, &debug).unwrap_err();
    assert!(
        lir_error
            .to_string()
            .contains("only valid for assembly output"),
        "{lir_error}"
    );
}

#[test]
fn validated_custom_target_without_an_adapter_fails_closed() {
    let mut draft = BuiltinProfile::Rvv10Fixed { vector_bits: 128 }.draft();
    draft.profile = Some(TargetProfile::CustomPredicated {
        name: "integration_predicate".to_string(),
        revision: 1,
    });
    if let Some(mask) = &mut draft.mask {
        mask.representation = MaskRepresentation::PredicateRegisters;
        mask.inactive_lane_policies =
            vec![InactiveLanePolicy::Merge, InactiveLanePolicy::Undisturbed];
    }
    if let Some(registers) = &mut draft.registers {
        registers.vector_registers = 16;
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

    let error = compile_to_asm_with_config(
        SCALAR_SOURCE,
        CompilerConfig::new().with_executable_target(target),
    )
    .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("validated but has no executable backend adapter"),
        "{error}"
    );
}

fn compile_vector_source(target: BuiltinProfile) -> String {
    compile_to_asm_with_config(
        VECTOR_SOURCE,
        CompilerConfig::new()
            .with_optimize(true)
            .with_builtin_target(target)
            .with_require_vector(true),
    )
    .unwrap_or_else(|error| panic!("vector compilation failed: {error}"))
}

fn assert_vector_loop(assembly: &str) {
    assert!(assembly.contains("\tvsetvli "), "{assembly}");
    assert!(assembly.contains("\tvle32.v "), "{assembly}");
    assert!(assembly.contains("\tvmv.v.x "), "{assembly}");
    assert!(assembly.contains("\tvadd.vv "), "{assembly}");
    assert!(assembly.contains("\tvse32.v "), "{assembly}");
}
