#![cfg_attr(test, allow(clippy::expect_used, clippy::unwrap_used))]

pub mod codegen;
pub mod collection;
pub mod error;
mod fingerprint;
pub mod frontend;
#[path = "hir/lib.rs"]
pub mod hir;
#[path = "lir/lib.rs"]
pub mod lir;
#[path = "mir/lib.rs"]
pub mod mir;

use error::CompileError;
use frontend::parser::Parser;

pub use codegen::riscv::machine::{
    RiscvInstructionTiming, RiscvModuloSchedulerConfig, RiscvResourceUsage, RiscvSchedResource,
};
pub use codegen::riscv::vector_adapter::{RvvBackendCapabilities, RvvBackendCapability};
pub use codegen::target::{BuiltinProfile, ExecutableSpec};
pub use frontend::features::{CommonCFeature, CommonCFeatureSet};
pub use frontend::parser::LanguageProfile;
pub use frontend::type_spec::{
    DraftTypeAlias, DraftTypeSpec, ExecutableTypeSpec, TypeAlias, TypeAliasBinding, TypeFeature,
    TypeFeatureParseError, TypeFeatureSet, TypeSpecBuiltin, TypeSpecFieldMapping, TypeSpecHash,
    TypeSpecJsonError, TypeSpecValidationErrors, TypeSpecValidationIssue,
    TypeSpecValidationIssueKind,
};

#[derive(Debug, Clone, Copy, Default)]
pub struct CompileOptions {
    pub optimize: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TargetSelection {
    Builtin(BuiltinProfile),
    // PERF: Executable descriptors are large, cold configuration objects.
    // Indirection keeps the default built-in target cheap to move through the
    // public compile APIs without adding allocation to that common path.
    Executable(Box<ExecutableSpec>),
}

impl Default for TargetSelection {
    fn default() -> Self {
        Self::Builtin(BuiltinProfile::ScalarRv64Gc)
    }
}

impl TargetSelection {
    fn executable(&self) -> Result<ExecutableSpec, CompileError> {
        match self {
            Self::Builtin(profile) => profile
                .executable()
                .map_err(|error| CompileError::new(format!("invalid target profile: {error}"))),
            Self::Executable(spec) => Ok(spec.as_ref().clone()),
        }
    }

    fn uses_rvv_pipeline(&self) -> Result<bool, CompileError> {
        match self {
            Self::Builtin(BuiltinProfile::ScalarRv64Gc) => Ok(false),
            Self::Builtin(profile @ BuiltinProfile::Rvv10Fixed { .. })
            | Self::Builtin(profile @ BuiltinProfile::Rvv10Scalable { .. }) => {
                profile.executable().map_err(|error| {
                    CompileError::new(format!("invalid target profile: {error}"))
                })?;
                Ok(true)
            }
            Self::Executable(spec) => Ok(matches!(
                spec.profile(),
                codegen::target::TargetProfile::Rvv10Fixed
                    | codegen::target::TargetProfile::Rvv10Scalable
            )),
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct CompilerConfig {
    compile_options: CompileOptions,
    language_profile: LanguageProfile,
    common_c_features: CommonCFeatureSet,
    type_features: TypeFeatureSet,
    type_spec: Option<Box<ExecutableTypeSpec>>,
    target: TargetSelection,
    rvv_backend_capabilities: RvvBackendCapabilities,
    modulo_scheduler: RiscvModuloSchedulerConfig,
    require_vector: bool,
}

impl CompilerConfig {
    pub fn new() -> Self {
        Self::default()
    }

    pub const fn compile_options(&self) -> CompileOptions {
        self.compile_options
    }

    pub const fn language_profile(&self) -> LanguageProfile {
        self.language_profile
    }

    pub const fn common_c_features(&self) -> CommonCFeatureSet {
        self.common_c_features
    }

    pub const fn type_features(&self) -> TypeFeatureSet {
        self.type_features
    }

    pub fn type_spec(&self) -> Option<&ExecutableTypeSpec> {
        self.type_spec.as_deref()
    }

    pub const fn target(&self) -> &TargetSelection {
        &self.target
    }

    pub const fn rvv_backend_capabilities(&self) -> &RvvBackendCapabilities {
        &self.rvv_backend_capabilities
    }

    pub const fn modulo_scheduler(&self) -> &RiscvModuloSchedulerConfig {
        &self.modulo_scheduler
    }

    pub const fn require_vector(&self) -> bool {
        self.require_vector
    }

    pub fn with_compile_options(mut self, compile_options: CompileOptions) -> Self {
        self.compile_options = compile_options;
        self
    }

    pub fn with_optimize(mut self, optimize: bool) -> Self {
        self.compile_options.optimize = optimize;
        self
    }

    pub fn with_language_profile(mut self, language_profile: LanguageProfile) -> Self {
        self.language_profile = language_profile;
        self
    }

    pub fn with_common_c_features(mut self, common_c_features: CommonCFeatureSet) -> Self {
        self.common_c_features = common_c_features;
        self
    }

    pub fn with_type_features(mut self, type_features: TypeFeatureSet) -> Self {
        self.type_features = type_features;
        self
    }

    pub fn with_type_spec(mut self, type_spec: ExecutableTypeSpec) -> Self {
        self.type_spec = Some(Box::new(type_spec));
        self
    }

    pub fn with_builtin_target(mut self, target: BuiltinProfile) -> Self {
        self.target = TargetSelection::Builtin(target);
        self
    }

    pub fn with_executable_target(mut self, target: ExecutableSpec) -> Self {
        self.target = TargetSelection::Executable(Box::new(target));
        self
    }

    pub fn with_rvv_backend_capabilities(mut self, capabilities: RvvBackendCapabilities) -> Self {
        self.rvv_backend_capabilities = capabilities;
        self
    }

    /// Configure the optional RV64 machine modulo scheduler.
    pub fn with_modulo_scheduler(mut self, config: RiscvModuloSchedulerConfig) -> Self {
        self.modulo_scheduler = config;
        self
    }

    pub fn with_require_vector(mut self, require_vector: bool) -> Self {
        self.require_vector = require_vector;
        self
    }
}

impl From<CompileOptions> for CompilerConfig {
    fn from(compile_options: CompileOptions) -> Self {
        Self::default().with_compile_options(compile_options)
    }
}

#[derive(Debug, Clone, Default)]
pub struct CompilerDebugOptions {
    pub mir: mir::MirPassDebugOptions,
    pub verify_ssa: bool,
    pub verify_lir: bool,
}

pub fn compile_to_asm(source: &str, options: CompileOptions) -> Result<String, CompileError> {
    let debug = CompilerDebugOptions::default();
    compile_to_asm_with_debug(source, options, &debug)
}

pub fn compile_to_asm_with_config(
    source: &str,
    config: CompilerConfig,
) -> Result<String, CompileError> {
    let debug = CompilerDebugOptions::default();
    compile_to_asm_with_config_and_debug(source, config, &debug)
}

pub fn compile_to_asm_with_debug(
    source: &str,
    options: CompileOptions,
    debug: &CompilerDebugOptions,
) -> Result<String, CompileError> {
    compile_to_asm_with_config_and_debug(source, options.into(), debug)
}

pub fn compile_to_asm_with_config_and_debug(
    source: &str,
    config: CompilerConfig,
    debug: &CompilerDebugOptions,
) -> Result<String, CompileError> {
    let options = config.compile_options();
    let target = config.target().executable()?;
    let require_vector = config.require_vector();
    let rvv_backend_capabilities = config.rvv_backend_capabilities().clone();
    let modulo_scheduler = config.modulo_scheduler().clone();
    if require_vector && !options.optimize {
        return Err(CompileError::new("require_vector requires -O1"));
    }
    if modulo_scheduler.is_enabled() && !options.optimize {
        return Err(CompileError::new("modulo scheduling requires -O1"));
    }
    let pipeline_config = config.with_require_vector(false);
    match target.profile() {
        codegen::target::TargetProfile::ScalarRv64Gc => {
            if require_vector {
                return Err(CompileError::new(
                    "vector lowering was required for the scalar RV64GC target",
                ));
            }
            let program = build_lir_with_config_and_debug(source, pipeline_config, debug)?;
            codegen::riscv::vector_adapter::validate_explicit_rvv_intrinsics(
                &program,
                &target,
                &rvv_backend_capabilities,
            )?;
            codegen::riscv::emit_program_with_modulo_scheduler(&program, options, &modulo_scheduler)
        }
        codegen::target::TargetProfile::Rvv10Fixed
        | codegen::target::TargetProfile::Rvv10Scalable => {
            if !options.optimize {
                let program = build_lir_with_config_and_debug(source, pipeline_config, debug)?;
                codegen::riscv::vector_adapter::validate_explicit_rvv_intrinsics(
                    &program,
                    &target,
                    &rvv_backend_capabilities,
                )?;
                return codegen::riscv::emit_program_with_modulo_scheduler(
                    &program,
                    options,
                    &modulo_scheduler,
                );
            }
            let mut scalar_mir = build_unprepared_mir(source, pipeline_config, debug)?;
            let mut vector_mir = scalar_mir.clone();
            prepare_mir_program_for_ssa(&mut vector_mir, options, true, debug)?;
            let vector_plans = collect_vector_lowering_plans(&vector_mir, require_vector)?;
            if vector_plans.loops.is_empty() && vector_plans.slp.is_empty() {
                prepare_mir_program_for_ssa(&mut scalar_mir, options, false, debug)?;
                let scalar_lir = build_lir_from_prepared_mir(&scalar_mir, options, debug)?;
                codegen::riscv::vector_adapter::validate_explicit_rvv_intrinsics(
                    &scalar_lir,
                    &target,
                    &rvv_backend_capabilities,
                )?;
                return codegen::riscv::emit_program_with_modulo_scheduler(
                    &scalar_lir,
                    options,
                    &modulo_scheduler,
                );
            }
            let vector_lir = build_lir_from_prepared_mir(&vector_mir, options, debug)?;
            codegen::riscv::vector_adapter::validate_explicit_rvv_intrinsics(
                &vector_lir,
                &target,
                &rvv_backend_capabilities,
            )?;
            match codegen::riscv::vector_lower::try_emit_program_with_vector_plans_and_capabilities(
                &vector_lir,
                options,
                &target,
                &rvv_backend_capabilities,
                &vector_plans.loops,
                &vector_plans.slp,
                codegen::riscv::vector_lower::VectorEmitOptions {
                    require_vector,
                    modulo_scheduler: &modulo_scheduler,
                },
            )? {
                codegen::riscv::vector_lower::VectorEmitAttempt::Emitted(result) => Ok(result.asm),
                codegen::riscv::vector_lower::VectorEmitAttempt::Rejected(_) => {
                    prepare_mir_program_for_ssa(&mut scalar_mir, options, false, debug)?;
                    let scalar_lir = build_lir_from_prepared_mir(&scalar_mir, options, debug)?;
                    codegen::riscv::vector_adapter::validate_explicit_rvv_intrinsics(
                        &scalar_lir,
                        &target,
                        &rvv_backend_capabilities,
                    )?;
                    codegen::riscv::emit_program_with_modulo_scheduler(
                        &scalar_lir,
                        options,
                        &modulo_scheduler,
                    )
                }
            }
        }
        codegen::target::TargetProfile::CustomPredicated { name, revision } => {
            Err(CompileError::new(format!(
                "target '{name}' revision {revision} is validated but has no executable backend adapter"
            )))
        }
    }
}

pub fn build_typed_hir(source: &str) -> Result<hir::HirProgram, CompileError> {
    build_typed_hir_with_config(source, CompilerConfig::default())
}

pub fn build_typed_hir_with_config(
    source: &str,
    config: CompilerConfig,
) -> Result<hir::HirProgram, CompileError> {
    let CompilerConfig {
        language_profile,
        common_c_features,
        type_features,
        type_spec,
        require_vector,
        target,
        ..
    } = config;
    if require_vector {
        return Err(CompileError::new(
            "require_vector is only valid for assembly output",
        ));
    }
    let type_spec = type_spec
        .map(|type_spec| *type_spec)
        .unwrap_or_else(ExecutableTypeSpec::builtin);
    let mut parser = Parser::new_with_profile_features_and_type_spec(
        source,
        language_profile,
        common_c_features,
        type_features,
        type_spec,
    )?;
    let program = parser.parse_program()?;
    let target = target.executable()?;
    let data_model = target.data_model().copied().ok_or_else(|| {
        CompileError::new("selected target does not define a scalar data model for HIR lowering")
    })?;
    hir::builder::build_typed_hir_with_data_model(&program, data_model)
}

pub fn compile_to_hir_dump(source: &str) -> Result<String, CompileError> {
    compile_to_hir_dump_with_config(source, CompilerConfig::default())
}

pub fn compile_to_hir_dump_with_config(
    source: &str,
    config: CompilerConfig,
) -> Result<String, CompileError> {
    let program = build_typed_hir_with_config(source, config)?;
    Ok(hir::dump_hir(&program))
}

pub fn build_mir(source: &str) -> Result<mir::MirProgram, CompileError> {
    build_mir_with_config(source, CompilerConfig::default())
}

pub fn build_mir_with_config(
    source: &str,
    config: CompilerConfig,
) -> Result<mir::MirProgram, CompileError> {
    let program = build_typed_hir_with_config(source, config)?;
    mir::build_mir(&program)
}

pub fn compile_to_mir_dump(source: &str) -> Result<String, CompileError> {
    compile_to_mir_dump_with_config(source, CompilerConfig::default())
}

pub fn compile_to_mir_dump_with_config(
    source: &str,
    config: CompilerConfig,
) -> Result<String, CompileError> {
    let debug = CompilerDebugOptions::default();
    compile_to_mir_dump_with_config_and_debug(source, config, &debug)
}

pub fn compile_to_mir_dump_with_options(
    source: &str,
    options: CompileOptions,
) -> Result<String, CompileError> {
    let debug = CompilerDebugOptions::default();
    compile_to_mir_dump_with_debug(source, options, &debug)
}

pub fn compile_to_mir_dump_with_debug(
    source: &str,
    options: CompileOptions,
    debug: &CompilerDebugOptions,
) -> Result<String, CompileError> {
    compile_to_mir_dump_with_config_and_debug(source, options.into(), debug)
}

pub fn compile_to_mir_dump_with_config_and_debug(
    source: &str,
    config: CompilerConfig,
    debug: &CompilerDebugOptions,
) -> Result<String, CompileError> {
    let options = config.compile_options();
    let use_rvv_pipeline = config.target().uses_rvv_pipeline()? && options.optimize;
    let mut program = build_mir_with_config(source, config)?;
    if debug.mir.verify_each {
        mir::verify_mir_program(&program)?;
    }
    if options.optimize {
        if use_rvv_pipeline {
            mir::run_o1_vector_passes_with_debug(&mut program, debug.mir.clone())?;
        } else {
            mir::run_o1_passes_with_debug(&mut program, debug.mir.clone())?;
        }
    }
    Ok(mir::dump_mir(&program))
}

pub fn build_ssa(source: &str) -> Result<mir::ssa::MirSsaProgram, CompileError> {
    build_ssa_with_options(source, CompileOptions::default())
}

pub fn build_ssa_with_config(
    source: &str,
    config: CompilerConfig,
) -> Result<mir::ssa::MirSsaProgram, CompileError> {
    let debug = CompilerDebugOptions::default();
    build_ssa_with_config_and_debug(source, config, &debug)
}

pub fn build_ssa_with_options(
    source: &str,
    options: CompileOptions,
) -> Result<mir::ssa::MirSsaProgram, CompileError> {
    let debug = CompilerDebugOptions::default();
    build_ssa_with_debug(source, options, &debug)
}

pub fn build_ssa_with_debug(
    source: &str,
    options: CompileOptions,
    debug: &CompilerDebugOptions,
) -> Result<mir::ssa::MirSsaProgram, CompileError> {
    build_ssa_with_config_and_debug(source, options.into(), debug)
}

pub fn build_ssa_with_config_and_debug(
    source: &str,
    config: CompilerConfig,
    debug: &CompilerDebugOptions,
) -> Result<mir::ssa::MirSsaProgram, CompileError> {
    let options = config.compile_options();
    let program = prepare_mir_for_ssa(source, config, debug)?;
    build_ssa_from_prepared_mir(&program, options, debug)
}

fn prepare_mir_for_ssa(
    source: &str,
    config: CompilerConfig,
    debug: &CompilerDebugOptions,
) -> Result<mir::MirProgram, CompileError> {
    let options = config.compile_options();
    let use_rvv_pipeline = config.target().uses_rvv_pipeline()? && options.optimize;
    let mut program = build_unprepared_mir(source, config, debug)?;
    prepare_mir_program_for_ssa(&mut program, options, use_rvv_pipeline, debug)?;
    Ok(program)
}

fn build_unprepared_mir(
    source: &str,
    config: CompilerConfig,
    debug: &CompilerDebugOptions,
) -> Result<mir::MirProgram, CompileError> {
    let program = build_mir_with_config(source, config)?;
    if debug.mir.verify_each {
        mir::verify_mir_program(&program)?;
    }
    Ok(program)
}

fn prepare_mir_program_for_ssa(
    program: &mut mir::MirProgram,
    options: CompileOptions,
    use_rvv_pipeline: bool,
    debug: &CompilerDebugOptions,
) -> Result<(), CompileError> {
    if options.optimize {
        if use_rvv_pipeline {
            mir::run_o1_vector_passes_with_debug(program, debug.mir.clone())?;
        } else {
            mir::run_o1_passes_with_debug(program, debug.mir.clone())?;
        }
    } else if use_rvv_pipeline {
        mir::run_required_pre_vector_lowering(program)?;
        if debug.mir.verify_each {
            mir::verify_mir_program(program)?;
        }
    } else {
        mir::run_required_pre_ssa_lowering(program)?;
        if debug.mir.verify_each {
            mir::verify_mir_program(program)?;
        }
    }
    Ok(())
}

fn build_ssa_from_prepared_mir(
    program: &mir::MirProgram,
    options: CompileOptions,
    debug: &CompilerDebugOptions,
) -> Result<mir::ssa::MirSsaProgram, CompileError> {
    let mut program = mir::ssa::build_ssa(program)?;
    if debug.verify_ssa {
        mir::ssa::verify_mir_ssa_lcssa(&program)?;
    }
    if options.optimize {
        mir::ssa::optimize_ssa_with_debug(
            &mut program,
            mir::ssa::MirSsaPassDebugOptions {
                verify_each: debug.verify_ssa,
                print_pass_stats: debug.mir.print_pass_stats,
                time_passes: debug.mir.time_passes,
            },
        )?;
        if debug.verify_ssa {
            mir::ssa::verify_mir_ssa_lcssa(&program)?;
        }
    }
    Ok(program)
}

pub fn compile_to_ssa_dump(source: &str) -> Result<String, CompileError> {
    compile_to_ssa_dump_with_options(source, CompileOptions::default())
}

pub fn compile_to_ssa_dump_with_config(
    source: &str,
    config: CompilerConfig,
) -> Result<String, CompileError> {
    let debug = CompilerDebugOptions::default();
    compile_to_ssa_dump_with_config_and_debug(source, config, &debug)
}

pub fn compile_to_ssa_dump_with_options(
    source: &str,
    options: CompileOptions,
) -> Result<String, CompileError> {
    let debug = CompilerDebugOptions::default();
    compile_to_ssa_dump_with_debug(source, options, &debug)
}

pub fn compile_to_ssa_dump_with_debug(
    source: &str,
    options: CompileOptions,
    debug: &CompilerDebugOptions,
) -> Result<String, CompileError> {
    compile_to_ssa_dump_with_config_and_debug(source, options.into(), debug)
}

pub fn compile_to_ssa_dump_with_config_and_debug(
    source: &str,
    config: CompilerConfig,
    debug: &CompilerDebugOptions,
) -> Result<String, CompileError> {
    let program = build_ssa_with_config_and_debug(source, config, debug)?;
    Ok(mir::ssa::dump_ssa(&program))
}

pub fn build_lir(source: &str, options: CompileOptions) -> Result<lir::LirProgram, CompileError> {
    let debug = CompilerDebugOptions::default();
    build_lir_with_debug(source, options, &debug)
}

pub fn build_lir_with_config(
    source: &str,
    config: CompilerConfig,
) -> Result<lir::LirProgram, CompileError> {
    let debug = CompilerDebugOptions::default();
    build_lir_with_config_and_debug(source, config, &debug)
}

pub fn build_lir_with_debug(
    source: &str,
    options: CompileOptions,
    debug: &CompilerDebugOptions,
) -> Result<lir::LirProgram, CompileError> {
    build_lir_with_config_and_debug(source, options.into(), debug)
}

pub fn build_lir_with_config_and_debug(
    source: &str,
    config: CompilerConfig,
    debug: &CompilerDebugOptions,
) -> Result<lir::LirProgram, CompileError> {
    let options = config.compile_options();
    let mir_program = prepare_mir_for_ssa(source, config, debug)?;
    build_lir_from_prepared_mir(&mir_program, options, debug)
}

fn build_lir_from_prepared_mir(
    program: &mir::MirProgram,
    options: CompileOptions,
    debug: &CompilerDebugOptions,
) -> Result<lir::LirProgram, CompileError> {
    let mut ssa_program = build_ssa_from_prepared_mir(program, options, debug)?;
    mir::ssa::deconstruct_lcssa(&mut ssa_program);
    if debug.verify_ssa {
        mir::ssa::verify_mir_ssa_program(&ssa_program)?;
    }
    let mut program = lir::lower_mir_ssa_to_lir(&ssa_program)?;
    if debug.verify_lir {
        lir::verify_lir_program(&program)?;
    }
    if options.optimize {
        lir::run_lir_cleanup(&mut program)?;
        if debug.verify_lir {
            lir::verify_lir_program(&program)?;
        }
    }
    Ok(program)
}

struct CollectedVectorPlans {
    loops: Vec<mir::analysis::VectorLoweringPlan>,
    slp: Vec<mir::analysis::VirFunctionPlan>,
}

fn collect_vector_lowering_plans(
    program: &mir::MirProgram,
    require_vector: bool,
) -> Result<CollectedVectorPlans, CompileError> {
    use mir::analysis::alias::AliasFacts;
    use mir::analysis::memory_ssa::MemorySsaLite;
    use mir::analysis::scev::ScevAnalysis;
    use mir::analysis::{
        Cfg, DominatorTree, LoopInfo, LoopNestAnalysis, VectorPlanAnalysis, VectorPlanDecision,
        build_slp_vir_slices, build_vector_lowering_plan,
    };

    let mut loop_plans = Vec::new();
    let mut slp = Vec::new();
    let mut rejections = Vec::new();
    for function in &program.functions {
        slp.extend(build_slp_vir_slices(function));
        let cfg = Cfg::new(function);
        let dominators = DominatorTree::new(function, &cfg);
        let loop_info = LoopInfo::new(function, &cfg, &dominators);
        let nest = LoopNestAnalysis::new(&loop_info);
        let scev = ScevAnalysis::new_with_loop_info(function, &cfg, &loop_info);
        let alias = AliasFacts::new(function);
        let memory = MemorySsaLite::new(function, &alias);
        let analysis =
            VectorPlanAnalysis::new(function, &cfg, &loop_info, &nest, &scev, &alias, &memory);
        for decision in analysis.decisions() {
            match decision {
                VectorPlanDecision::Planned(plan) => {
                    match build_vector_lowering_plan(function, plan) {
                        Ok(plan) => loop_plans.push(plan),
                        Err(reason) => rejections.push(format!(
                            "function #{} loop {} recipe rejected: {reason:?}",
                            function.symbol.raw(),
                            plan.loop_id()
                        )),
                    }
                }
                VectorPlanDecision::Rejected(rejection) => rejections.push(format!(
                    "function #{} loop {} rejected: {:?}",
                    function.symbol.raw(),
                    rejection.loop_id(),
                    rejection.reason()
                )),
            }
        }
    }
    if require_vector && loop_plans.is_empty() && slp.is_empty() {
        let detail = rejections
            .first()
            .map(String::as_str)
            .unwrap_or("program contains no analyzable loops");
        return Err(CompileError::new(format!(
            "vector lowering required but no legal vector plan was produced: {detail}"
        )));
    }
    Ok(CollectedVectorPlans {
        loops: loop_plans,
        slp,
    })
}

pub fn compile_to_lir_dump(source: &str, options: CompileOptions) -> Result<String, CompileError> {
    let debug = CompilerDebugOptions::default();
    compile_to_lir_dump_with_debug(source, options, &debug)
}

pub fn compile_to_lir_dump_with_config(
    source: &str,
    config: CompilerConfig,
) -> Result<String, CompileError> {
    let debug = CompilerDebugOptions::default();
    compile_to_lir_dump_with_config_and_debug(source, config, &debug)
}

pub fn compile_to_lir_dump_with_debug(
    source: &str,
    options: CompileOptions,
    debug: &CompilerDebugOptions,
) -> Result<String, CompileError> {
    compile_to_lir_dump_with_config_and_debug(source, options.into(), debug)
}

pub fn compile_to_lir_dump_with_config_and_debug(
    source: &str,
    config: CompilerConfig,
    debug: &CompilerDebugOptions,
) -> Result<String, CompileError> {
    let program = build_lir_with_config_and_debug(source, config, debug)?;
    Ok(lir::dump_lir(&program))
}
