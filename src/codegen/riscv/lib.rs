pub mod abi;
pub mod machine;
pub mod vector_adapter;
pub mod vector_lower;

mod asm;

use std::time::Instant;

use crate::CompileOptions;
use crate::error::CompileError;
use crate::lir::{LirFunction, LirProgram};

use self::asm::cleanup_asm_lines;
use self::machine::{
    GlobalAddressLayout, GlobalAnchorStats, GreedyMachineAllocation, GreedyMachineAllocator,
    GreedyMachineAllocatorConfig, MachineFunction, MachineInvariantDivisorStats,
    MachineLoopCursorStats, MachineLoopInvariantStats, MachineRegBank, MachineSchedModel,
    ModuloPipelineStats, ModuloSearchBudget, RiscvModuloSchedulerConfig, Rv64GcTarget,
    apply_machine_register_assignments, combine_machine_producer_copies, dump_machine_function,
    eliminate_machine_loop_control_iv, eliminate_machine_loop_control_iv_preserving_entry_guards,
    emit_machine_function, finalize_machine_frame_operands, fold_physical_producer_copies,
    fold_post_schedule_physical_identities, global_align, global_bytes,
    hoist_machine_natural_loop_constants, hoist_machine_simple_loop_constants,
    layout_machine_frame, localize_owned_global_addresses, lower_lir_function_to_machine,
    pipeline_modulo_loop_candidates, rotate_machine_loop_branches, schedule_machine_function,
    share_block_local_global_addresses, share_bounded_natural_loop_global_addresses,
    share_dominating_global_anchor, share_natural_loop_global_addresses,
    strength_reduce_machine_loop_divisors, verify_machine_function,
};

// PERF: A second candidate covers independent hot loops without turning
// dominator construction into an unbounded optimization loop. Both candidates
// share one GreedyRA gate; if their combined pressure loses, the first proven
// candidate is retried alone instead of discarding its dynamic saving.
const MAX_NATURAL_LOOP_GLOBAL_ADDRESS_CANDIDATES: usize = 2;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ProgramEmitError {
    VectorResourceRejected {
        function: String,
        nonspillable_intervals: usize,
    },
    Internal(CompileError),
}

impl ProgramEmitError {
    pub(crate) fn into_compile_error(self) -> CompileError {
        match self {
            ProgramEmitError::VectorResourceRejected {
                function,
                nonspillable_intervals,
            } => CompileError::new(format!(
                "machine greedy vector register allocation for {function} left {nonspillable_intervals} nonspillable vector or mask intervals",
            )),
            ProgramEmitError::Internal(error) => error,
        }
    }
}

impl From<CompileError> for ProgramEmitError {
    fn from(error: CompileError) -> Self {
        ProgramEmitError::Internal(error)
    }
}

pub fn emit_program(program: &LirProgram, options: CompileOptions) -> Result<String, CompileError> {
    let modulo_scheduler = RiscvModuloSchedulerConfig::default();
    emit_program_with_modulo_scheduler(program, options, &modulo_scheduler)
}

pub(crate) fn emit_program_with_modulo_scheduler(
    program: &LirProgram,
    options: CompileOptions,
    modulo_scheduler: &RiscvModuloSchedulerConfig,
) -> Result<String, CompileError> {
    emit_program_with_lowerer_and_modulo_scheduler(
        program,
        options,
        modulo_scheduler,
        |program, function| lower_lir_function_to_machine(&program.symbols, function),
    )
}

fn emit_program_with_lowerer_and_modulo_scheduler<F>(
    program: &LirProgram,
    options: CompileOptions,
    modulo_scheduler: &RiscvModuloSchedulerConfig,
    lowerer: F,
) -> Result<String, CompileError>
where
    F: FnMut(&LirProgram, &LirFunction) -> Result<MachineFunction, CompileError>,
{
    emit_program_with_classified_lowerer_and_modulo_scheduler(
        program,
        options,
        modulo_scheduler,
        lowerer,
    )
    .map_err(ProgramEmitError::into_compile_error)
}

#[cfg(test)]
pub(crate) fn emit_program_with_classified_lowerer<F>(
    program: &LirProgram,
    options: CompileOptions,
    lowerer: F,
) -> Result<String, ProgramEmitError>
where
    F: FnMut(&LirProgram, &LirFunction) -> Result<MachineFunction, CompileError>,
{
    let modulo_scheduler = RiscvModuloSchedulerConfig::default();
    emit_program_with_classified_lowerer_and_modulo_scheduler(
        program,
        options,
        &modulo_scheduler,
        lowerer,
    )
}

pub(crate) fn emit_program_with_classified_lowerer_and_modulo_scheduler<F>(
    program: &LirProgram,
    options: CompileOptions,
    modulo_scheduler: &RiscvModuloSchedulerConfig,
    mut lowerer: F,
) -> Result<String, ProgramEmitError>
where
    F: FnMut(&LirProgram, &LirFunction) -> Result<MachineFunction, CompileError>,
{
    let modulo_model = MachineSchedModel::from_config(modulo_scheduler).map_err(|error| {
        CompileError::new(format!(
            "invalid RISC-V modulo scheduler configuration: {error}"
        ))
    })?;
    let modulo_budget = ModuloSearchBudget {
        max_states: modulo_scheduler.max_search_states(),
    };
    emit_program_with_model(program, options, &modulo_model, modulo_budget, &mut lowerer)
}

fn emit_program_with_model<F>(
    program: &LirProgram,
    options: CompileOptions,
    modulo_model: &MachineSchedModel,
    modulo_budget: ModuloSearchBudget,
    mut lowerer: F,
) -> Result<String, ProgramEmitError>
where
    F: FnMut(&LirProgram, &LirFunction) -> Result<MachineFunction, CompileError>,
{
    let mut out = Vec::new();
    out.push("\t.option norelax".to_string());
    out.push("\t.text".to_string());
    let stage_stats = std::env::var_os("STARLIGHT_MACHINE_STAGE_STATS").is_some();
    let global_layout = GlobalAddressLayout::new(&program.globals)?;
    for function in &program.functions {
        // LIR function -> MachineFunction
        let function_name = function_name(program, function.symbol)?;
        let mut stage_start = Instant::now();
        let mut machine = lowerer(program, function)?;
        if stage_stats {
            print_machine_stage_stats(&function_name, "lower", stage_start, &machine);
        }
        if machine_contains_vector_registers(&machine) {
            stage_start = Instant::now();
            verify_machine_function(&machine)?;
            if stage_stats {
                print_machine_stage_stats(
                    &function_name,
                    "verify-vector-before-ra",
                    stage_start,
                    &machine,
                );
            }
            stage_start = Instant::now();
            let allocator = GreedyMachineAllocator::new(
                Rv64GcTarget::default().with_vector(true),
                GreedyMachineAllocatorConfig::default(),
            );
            let allocation = allocator.allocate_in_place(&mut machine);
            if stage_stats {
                print_machine_stage_stats(
                    &function_name,
                    "vector-greedy-ra",
                    stage_start,
                    &machine,
                );
            }
            if !allocation.spilled.is_empty() {
                return Err(classify_vector_allocation_failure(
                    &function_name,
                    &allocation,
                ));
            }
            stage_start = Instant::now();
            apply_machine_register_assignments(&mut machine, &allocation.assignments);
            finalize_machine_frame_operands(&mut machine);
            if stage_stats {
                print_machine_stage_stats(
                    &function_name,
                    "vector-apply-registers",
                    stage_start,
                    &machine,
                );
            }
            stage_start = Instant::now();
            verify_machine_function(&machine)?;
            if stage_stats {
                print_machine_stage_stats(
                    &function_name,
                    "verify-vector-after-ra",
                    stage_start,
                    &machine,
                );
            }
            out.extend(emit_machine_function(&machine, &program.symbols)?);
            continue;
        }
        stage_start = Instant::now();
        let combine_stats = combine_machine_producer_copies(&mut machine);
        if stage_stats {
            print_machine_stage_stats(&function_name, "combine", stage_start, &machine);
        }
        if std::env::var_os("STARLIGHT_MACHINE_COMBINE_STATS").is_some() {
            eprintln!(
                "machine-combine\t{}\tproducer_copies_folded={}",
                function_name, combine_stats.producer_copies_folded,
            );
        }
        stage_start = Instant::now();
        let loop_branch_stats = rotate_machine_loop_branches(&mut machine);
        if stage_stats {
            print_machine_stage_stats(&function_name, "loop-branch", stage_start, &machine);
        }
        if std::env::var_os("STARLIGHT_MACHINE_COMBINE_STATS").is_some() {
            eprintln!(
                "machine-loop-branch\t{}\tloops_rotated={}\tinvariant_headers_rotated={}\tmulti_block_loops_rotated={}\treject_cfg={}\treject_pressure={}",
                function_name,
                loop_branch_stats.loops_rotated,
                loop_branch_stats.invariant_headers_rotated,
                loop_branch_stats.multi_block_loops_rotated,
                loop_branch_stats.rejected_cfg,
                loop_branch_stats.rejected_pressure,
            );
        }
        let mut loop_constant_stats = MachineLoopInvariantStats::default();
        if options.optimize {
            stage_start = Instant::now();
            loop_constant_stats = hoist_machine_simple_loop_constants(&mut machine);
            if stage_stats {
                print_machine_stage_stats(&function_name, "loop-invariant", stage_start, &machine);
            }
        }
        let mut invariant_divisor_stats = MachineInvariantDivisorStats::default();
        let mut invariant_divisor_rolled_back = false;
        if options.optimize {
            stage_start = Instant::now();
            let baseline = machine.clone();
            invariant_divisor_stats = strength_reduce_machine_loop_divisors(&mut machine);
            if stage_stats {
                print_machine_stage_stats(
                    &function_name,
                    "loop-invariant-divisor",
                    stage_start,
                    &machine,
                );
            }
            if invariant_divisor_stats.divisors_reduced != 0 {
                let mut scheduled_candidate = machine.clone();
                let mut scheduled_baseline = baseline.clone();
                // PERF: Compare the exact instruction order consumed by
                // GreedyRA. The reciprocal keeps two values live through the
                // loop; if those ranges add any spill, save, or frame traffic,
                // the high-latency DIVW/REMW baseline is still the safer code.
                schedule_machine_function(&mut scheduled_candidate);
                schedule_machine_function(&mut scheduled_baseline);
                verify_machine_function(&scheduled_candidate)?;
                verify_machine_function(&scheduled_baseline)?;
                if !machine_invariant_divisor_allocation_is_admissible(
                    &scheduled_candidate,
                    &scheduled_baseline,
                ) {
                    machine = baseline;
                    invariant_divisor_rolled_back = true;
                }
                if stage_stats {
                    print_machine_stage_stats(
                        &function_name,
                        "loop-invariant-divisor-ra-gate",
                        stage_start,
                        &machine,
                    );
                }
            }
        }
        if std::env::var_os("STARLIGHT_MACHINE_LOOP_STATS").is_some() {
            eprintln!(
                "machine-loop-divisor\t{}\treject_cfg={}\tloops_seen={}\tcandidates_seen={}\tdivisors_reduced={}\tdivrem_rewritten={}\trolled_back={}\treject_preheader={}\treject_call={}\treject_shape={}\treject_variant_divisor={}\treject_unprofitable={}",
                function_name,
                invariant_divisor_stats.rejected_cfg,
                invariant_divisor_stats.loops_seen,
                invariant_divisor_stats.candidates_seen,
                invariant_divisor_stats.divisors_reduced,
                invariant_divisor_stats.divrem_rewritten,
                usize::from(invariant_divisor_rolled_back),
                invariant_divisor_stats.rejected_preheader,
                invariant_divisor_stats.rejected_call,
                invariant_divisor_stats.rejected_shape,
                invariant_divisor_stats.rejected_variant_divisor,
                invariant_divisor_stats.rejected_unprofitable,
            );
        }
        let mut natural_loop_constants_rolled_back = false;
        if options.optimize {
            stage_start = Instant::now();
            let baseline = machine.clone();
            let natural_stats = hoist_machine_natural_loop_constants(&mut machine);
            let natural_changed = natural_stats.constants_hoisted != 0
                || natural_stats.constant_materializations_eliminated != 0;
            loop_constant_stats.add(natural_stats);
            if stage_stats {
                print_machine_stage_stats(
                    &function_name,
                    "loop-invariant-natural",
                    stage_start,
                    &machine,
                );
            }
            if natural_changed {
                let mut scheduled_candidate = machine.clone();
                let mut scheduled_baseline = baseline.clone();
                schedule_machine_function(&mut scheduled_candidate);
                schedule_machine_function(&mut scheduled_baseline);
                verify_machine_function(&scheduled_candidate)?;
                verify_machine_function(&scheduled_baseline)?;
                if !machine_loop_invariant_allocation_is_admissible(
                    &scheduled_candidate,
                    &scheduled_baseline,
                ) {
                    machine = baseline;
                    natural_loop_constants_rolled_back = true;
                }
                if stage_stats {
                    print_machine_stage_stats(
                        &function_name,
                        "loop-invariant-natural-ra-gate",
                        stage_start,
                        &machine,
                    );
                }
            }
        }
        if std::env::var_os("STARLIGHT_MACHINE_LOOP_STATS").is_some() {
            eprintln!(
                "machine-loop-invariant\t{}\treject_cfg={}\tloops_seen={}\tcandidates_seen={}\tconstants_hoisted={}\tconstant_materializations_eliminated={}\tinvariant_scales_hoisted={}\trolled_back={}\treject_preheader={}\treject_call={}\treject_non_unique_def={}\treject_variant_input={}\treject_external_use={}\treject_use_order={}\treject_pressure={}\treject_unprofitable={}",
                function_name,
                loop_constant_stats.rejected_cfg,
                loop_constant_stats.loops_seen,
                loop_constant_stats.candidates_seen,
                loop_constant_stats.constants_hoisted,
                loop_constant_stats.constant_materializations_eliminated,
                loop_constant_stats.invariant_scales_hoisted,
                usize::from(natural_loop_constants_rolled_back),
                loop_constant_stats.rejected_preheader,
                loop_constant_stats.rejected_call,
                loop_constant_stats.rejected_non_unique_def,
                loop_constant_stats.rejected_variant_input,
                loop_constant_stats.rejected_external_use,
                loop_constant_stats.rejected_use_order,
                loop_constant_stats.rejected_pressure,
                loop_constant_stats.rejected_unprofitable,
            );
        }
        let mut modulo_stats = ModuloPipelineStats::default();
        let mut modulo_rolled_back = false;
        let mut modulo_candidates_considered = 0usize;
        let mut modulo_candidates_admissible = 0usize;
        let mut modulo_winner: Option<usize> = None;
        if options.optimize && modulo_model.permits_codegen() {
            stage_start = Instant::now();
            let baseline = machine.clone();
            let (candidates, stats) =
                pipeline_modulo_loop_candidates(&machine, modulo_model, modulo_budget)?;
            modulo_stats = stats;
            if !candidates.is_empty() {
                let mut scheduled_baseline = baseline.clone();
                schedule_machine_function(&mut scheduled_baseline);
                verify_machine_function(&scheduled_baseline)?;
                let selection = select_modulo_schedule_candidate(candidates, &scheduled_baseline)?;
                modulo_candidates_considered = selection.considered;
                modulo_candidates_admissible = selection.admissible;
                modulo_winner = selection.winner_index;
                if let Some(winner) = selection.machine {
                    machine = winner;
                } else {
                    machine = baseline;
                    modulo_rolled_back = true;
                }
            }
            if stage_stats {
                print_machine_stage_stats(&function_name, "modulo-schedule", stage_start, &machine);
            }
        }
        if std::env::var_os("STARLIGHT_MACHINE_LOOP_STATS").is_some() {
            let eligibility = modulo_stats.eligibility;
            eprintln!(
                "machine-modulo\t{}\tloops_seen={}\tcandidates={}\tschedules_found={}\tloops_pipelined={}\trolled_back={}\tschedule_candidates={}\tra_admissible={}\twinner={}\tnormalized_constant_breaks={}\treject_cfg={}\treject_control={}\treject_opcode={}\treject_register={}\treject_live_out={}\treject_dependence={}\treject_unprofitable={}\treject_budget={}",
                function_name,
                eligibility.loops_seen,
                eligibility.candidates,
                eligibility.schedules_found,
                modulo_stats.loops_pipelined,
                usize::from(modulo_rolled_back),
                modulo_candidates_considered,
                modulo_candidates_admissible,
                modulo_winner.map_or_else(|| "none".to_string(), |index| index.to_string()),
                eligibility.normalized_constant_breaks,
                eligibility.rejected_cfg,
                eligibility.rejected_control,
                eligibility.rejected_opcode,
                eligibility.rejected_register,
                eligibility.rejected_live_out,
                eligibility.rejected_dependence,
                eligibility.rejected_unprofitable,
                eligibility.rejected_budget,
            );
        }
        let mut loop_cursor_stats = MachineLoopCursorStats::default();
        let mut loop_cursor_baseline = None;
        let mut loop_cursor_raw_baseline = None;
        if options.optimize && !has_locked_schedule_blocks(&machine) {
            stage_start = Instant::now();
            let baseline = machine.clone();
            loop_cursor_stats = eliminate_machine_loop_control_iv(&mut machine);
            if loop_cursor_stats.control_ivs_eliminated != 0 {
                loop_cursor_raw_baseline = Some(baseline.clone());
                loop_cursor_baseline = Some(baseline);
            }
            if stage_stats {
                print_machine_stage_stats(&function_name, "loop-cursor", stage_start, &machine);
            }
        }
        stage_start = Instant::now();
        let pre_ra_schedule_stats = schedule_machine_function(&mut machine);
        if let Some(baseline) = loop_cursor_baseline.as_mut() {
            // PERF: Keep the control-IV transaction comparable through the exact
            // instruction-ordering stage that feeds GreedyRA.
            schedule_machine_function(baseline);
        }
        if stage_stats {
            print_machine_stage_stats(&function_name, "schedule-pre-ra", stage_start, &machine);
        }
        if std::env::var_os("STARLIGHT_MACHINE_SCHEDULE_STATS").is_some() {
            eprintln!(
                "machine-schedule-pre-ra\t{}\tloads_hoisted={}\tload_use_gaps_filled={}\tlate_load_use_gaps_filled={}",
                function_name,
                pre_ra_schedule_stats.loads_hoisted,
                pre_ra_schedule_stats.load_use_gaps_filled,
                pre_ra_schedule_stats.late_load_use_gaps_filled,
            );
        }
        let mut loop_cursor_rolled_back = false;
        if let Some(baseline) = loop_cursor_baseline.take() {
            stage_start = Instant::now();
            verify_machine_function(&machine)?;
            verify_machine_function(&baseline)?;
            if !machine_loop_cursor_allocation_is_admissible(&machine, &baseline) {
                let aggressive_guards = loop_cursor_stats.entry_guards_eliminated;
                let guarded_fallback = if aggressive_guards == 0 {
                    None
                } else if let Some(mut fallback) = loop_cursor_raw_baseline.take() {
                    let mut fallback_stats =
                        eliminate_machine_loop_control_iv_preserving_entry_guards(&mut fallback);
                    if fallback_stats.control_ivs_eliminated == 0 {
                        None
                    } else {
                        schedule_machine_function(&mut fallback);
                        verify_machine_function(&fallback)?;
                        fallback_stats.entry_guard_rollbacks = aggressive_guards;
                        machine_loop_cursor_allocation_is_admissible(&fallback, &baseline)
                            .then_some((fallback, fallback_stats))
                    }
                } else {
                    None
                };
                if let Some((fallback, fallback_stats)) = guarded_fallback {
                    // PERF: Removing a cold entry guard can still perturb
                    // GreedyRA enough to lose the profitable steady-state
                    // cursor. Keep the already-proven guarded cursor as the
                    // conservative tier instead of rolling the entire pass
                    // back to a scalar control IV.
                    machine = fallback;
                    loop_cursor_stats = fallback_stats;
                } else {
                    machine = baseline;
                    loop_cursor_rolled_back = true;
                }
            }
            if stage_stats {
                print_machine_stage_stats(
                    &function_name,
                    "loop-cursor-ra-gate",
                    stage_start,
                    &machine,
                );
            }
        }
        if std::env::var_os("STARLIGHT_MACHINE_LOOP_STATS").is_some() {
            eprintln!(
                "machine-loop-cursor\t{}\tloops_seen={}\tcandidates_seen={}\tcontrol_ivs_eliminated={}\tentry_guards_eliminated={}\tentry_guard_rollbacks={}\trolled_back={}\treject_cfg={}\treject_call={}\treject_control={}\treject_init={}\treject_cursor={}\treject_address_safety={}\treject_pressure={}",
                function_name,
                loop_cursor_stats.loops_seen,
                loop_cursor_stats.candidates_seen,
                loop_cursor_stats.control_ivs_eliminated,
                loop_cursor_stats.entry_guards_eliminated,
                loop_cursor_stats.entry_guard_rollbacks,
                usize::from(loop_cursor_rolled_back),
                loop_cursor_stats.rejected_cfg,
                loop_cursor_stats.rejected_call,
                loop_cursor_stats.rejected_control,
                loop_cursor_stats.rejected_init,
                loop_cursor_stats.rejected_cursor,
                loop_cursor_stats.rejected_address_safety,
                loop_cursor_stats.rejected_pressure,
            );
        }
        let allocator = GreedyMachineAllocator::new(
            Rv64GcTarget::default(),
            GreedyMachineAllocatorConfig::default(),
        );
        let mut global_anchor_stats = GlobalAnchorStats::default();
        let mut global_anchor_rolled_back = false;
        let mut block_local_address_rolled_back = false;
        let mut natural_loop_address_rolled_back = false;
        let mut prepared_baselines = None;
        if options.optimize && !has_locked_schedule_blocks(&machine) {
            stage_start = Instant::now();
            let (downstream_stats, downstream_baselines) =
                prepare_global_address_phase(&mut machine, &global_layout);
            global_anchor_stats.add(&downstream_stats);
            prepared_baselines = Some(downstream_baselines);
            if stage_stats {
                print_machine_stage_stats(&function_name, "global-anchor", stage_start, &machine);
            }
        }
        stage_start = Instant::now();
        verify_machine_function(&machine)?;
        if stage_stats {
            print_machine_stage_stats(&function_name, "verify-before-ra", stage_start, &machine);
        }
        stage_start = Instant::now();
        let mut allocation;
        if let Some(baselines) = prepared_baselines {
            let phase = allocate_global_address_phase(
                machine,
                baselines,
                &allocator,
                global_anchor_stats.anchors_created != 0,
            );
            machine = phase.machine;
            allocation = phase.allocation;
            global_anchor_rolled_back = phase.global_anchor_rolled_back;
            block_local_address_rolled_back = phase.block_local_address_rolled_back;
        } else {
            allocation = allocator.allocate_in_place(&mut machine);
        }
        if stage_stats {
            print_machine_stage_stats(&function_name, "greedy-ra", stage_start, &machine);
        }
        if options.optimize && !has_locked_schedule_blocks(&machine) {
            stage_start = Instant::now();
            let (batch_stats, loop_baseline) = share_bounded_natural_loop_global_addresses(
                &mut machine,
                &global_layout,
                MAX_NATURAL_LOOP_GLOBAL_ADDRESS_CANDIDATES,
            );
            let batch_candidates = batch_stats.loop_anchors_created;
            if let Some(baseline) = loop_baseline {
                verify_machine_function(&machine)?;
                let candidate_allocation = allocator.allocate_in_place(&mut machine);
                if natural_loop_global_address_allocation_is_admissible(
                    &machine,
                    &candidate_allocation,
                    &baseline,
                    &allocation,
                ) {
                    global_anchor_stats.add(&batch_stats);
                    allocation = candidate_allocation;
                } else {
                    global_anchor_stats.rejected_allocation += 1;
                    natural_loop_address_rolled_back = true;
                    if batch_candidates > 1 {
                        machine = baseline.clone();
                        let (single_stats, single_baseline) =
                            share_natural_loop_global_addresses(&mut machine, &global_layout);
                        global_anchor_stats.add(&single_stats);
                        if let Some(single_baseline) = single_baseline {
                            verify_machine_function(&machine)?;
                            let single_allocation = allocator.allocate_in_place(&mut machine);
                            if natural_loop_global_address_allocation_is_admissible(
                                &machine,
                                &single_allocation,
                                &single_baseline,
                                &allocation,
                            ) {
                                allocation = single_allocation;
                            } else {
                                machine = single_baseline;
                                global_anchor_stats.rejected_allocation += 1;
                            }
                        } else {
                            machine = baseline;
                        }
                    } else {
                        global_anchor_stats.add(&batch_stats);
                        machine = baseline;
                    }
                }
            } else {
                global_anchor_stats.add(&batch_stats);
            }
            if stage_stats {
                print_machine_stage_stats(
                    &function_name,
                    "global-anchor-loop-ra-gate",
                    stage_start,
                    &machine,
                );
            }
        }
        if std::env::var_os("STARLIGHT_MACHINE_GLOBAL_ANCHOR_STATS").is_some() {
            eprintln!(
                "machine-global-address\t{}\tlocalized={}\tblock_local_reused={}\tloops_seen={}\tloop_candidates={}\tloop_anchors={}\tloop_rolled_back={}\tanchors={}\tdirect_folded={}\trebased={}\testimated_address_insts_saved={}\trolled_back={}\tblock_local_rolled_back={}\treject_unowned={}\treject_complexity={}\treject_unprofitable={}\treject_cfg={}\treject_preheader={}\treject_call={}\treject_allocation={}",
                function_name,
                global_anchor_stats.localized_addresses,
                global_anchor_stats.block_local_addresses_reused,
                global_anchor_stats.natural_loops_seen,
                global_anchor_stats.loop_candidates_seen,
                global_anchor_stats.loop_anchors_created,
                usize::from(natural_loop_address_rolled_back),
                global_anchor_stats.anchors_created,
                global_anchor_stats.direct_accesses_folded,
                global_anchor_stats.rebased_addresses,
                global_anchor_stats.estimated_address_instructions_saved,
                usize::from(global_anchor_rolled_back),
                usize::from(block_local_address_rolled_back),
                global_anchor_stats.rejected_unowned_addresses,
                global_anchor_stats.rejected_complexity,
                global_anchor_stats.rejected_unprofitable,
                global_anchor_stats.rejected_cfg,
                global_anchor_stats.rejected_preheader,
                global_anchor_stats.rejected_call,
                global_anchor_stats.rejected_allocation,
            );
        }
        if std::env::var_os("STARLIGHT_MACHINE_GREEDY_DUMP").is_some() {
            eprintln!("{}", dump_machine_function(&machine));
            eprintln!("assignments:");
            for (raw, reg) in &allocation.assignments {
                eprintln!("  %{raw} -> {}", reg.name());
            }
        }
        if std::env::var_os("STARLIGHT_MACHINE_GREEDY_STATS").is_some() {
            eprintln!(
                "machine-greedy\t{}\tallocated={}\tspilled={}\trewrites={}\treloads={}\tstores={}\tcoalesced={}\tcallee_saved_removed={}\tcallee_saved_recolored={}\tcallee_saved_search_nodes={}",
                function_name,
                allocation.stats.allocated,
                allocation.stats.spilled,
                allocation.stats.rewrite_rounds,
                allocation.stats.reloads_inserted,
                allocation.stats.spill_stores_inserted,
                allocation.stats.coalesced_copies,
                allocation.stats.callee_saved_regs_removed,
                allocation.stats.callee_saved_vregs_recolored,
                allocation.stats.callee_saved_color_search_nodes,
            );
        }
        if !allocation.spilled.is_empty() {
            return Err(CompileError::new(format!(
                "machine greedy register allocation for {} left {} spilled intervals",
                function_name,
                allocation.spilled.len()
            ))
            .into());
        }
        stage_start = Instant::now();
        apply_machine_register_assignments(&mut machine, &allocation.assignments);
        if stage_stats {
            print_machine_stage_stats(&function_name, "apply-registers", stage_start, &machine);
        }
        stage_start = Instant::now();
        let mut physical_combine_stats = fold_physical_producer_copies(&mut machine);
        if stage_stats {
            print_machine_stage_stats(&function_name, "combine-physical", stage_start, &machine);
        }
        stage_start = Instant::now();
        let schedule_stats = schedule_machine_function(&mut machine);
        if stage_stats {
            print_machine_stage_stats(&function_name, "schedule", stage_start, &machine);
        }
        if std::env::var_os("STARLIGHT_MACHINE_SCHEDULE_STATS").is_some() {
            eprintln!(
                "machine-schedule\t{}\tloads_hoisted={}\tload_use_gaps_filled={}\tlate_load_use_gaps_filled={}",
                function_name,
                schedule_stats.loads_hoisted,
                schedule_stats.load_use_gaps_filled,
                schedule_stats.late_load_use_gaps_filled,
            );
        }
        stage_start = Instant::now();
        let scheduled_copy_stats = fold_physical_producer_copies(&mut machine);
        physical_combine_stats.physical_producer_copies_folded +=
            scheduled_copy_stats.physical_producer_copies_folded;
        let frame_operands_resolved = finalize_machine_frame_operands(&mut machine);
        let identity_stats = fold_post_schedule_physical_identities(&mut machine);
        physical_combine_stats.physical_zero_stores_folded +=
            identity_stats.physical_zero_stores_folded;
        physical_combine_stats.physical_address_offsets_folded +=
            identity_stats.physical_address_offsets_folded;
        physical_combine_stats.physical_redundant_expressions_folded +=
            identity_stats.physical_redundant_expressions_folded;
        if stage_stats {
            print_machine_stage_stats(
                &function_name,
                "combine-post-schedule",
                stage_start,
                &machine,
            );
        }
        if std::env::var_os("STARLIGHT_MACHINE_COMBINE_STATS").is_some() {
            eprintln!(
                "machine-combine-physical\t{}\tphysical_producer_copies_folded={}\tframe_operands_resolved={}\tphysical_zero_stores_folded={}\tphysical_address_offsets_folded={}\tphysical_redundant_expressions_folded={}",
                function_name,
                physical_combine_stats.physical_producer_copies_folded,
                frame_operands_resolved,
                physical_combine_stats.physical_zero_stores_folded,
                physical_combine_stats.physical_address_offsets_folded,
                physical_combine_stats.physical_redundant_expressions_folded,
            );
        }
        stage_start = Instant::now();
        verify_machine_function(&machine)?;
        if stage_stats {
            print_machine_stage_stats(&function_name, "verify-after-ra", stage_start, &machine);
        }
        stage_start = Instant::now();
        out.extend(emit_machine_function(&machine, &program.symbols)?);
        if stage_stats {
            print_machine_stage_stats(&function_name, "emit", stage_start, &machine);
        }
    }
    emit_globals(program, &global_layout, options.optimize, &mut out)?;
    Ok(cleanup_asm_lines(out).join("\n") + "\n")
}

#[derive(Debug)]
struct ModuloCandidateSelection {
    machine: Option<MachineFunction>,
    considered: usize,
    admissible: usize,
    winner_index: Option<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct ModuloAllocationScore {
    remaining_spills: usize,
    spills: usize,
    rewrite_rounds: usize,
    reloads: usize,
    spill_stores: usize,
    splits: usize,
    saved_registers: usize,
    frame_bytes: i64,
    post_ra_instructions: usize,
    candidate_index: usize,
}

struct EvaluatedModuloMachine {
    allocation: GreedyMachineAllocation,
    locked_blocks_unchanged: bool,
    saved_registers: usize,
    frame_bytes: i64,
    post_ra_instructions: usize,
}

fn select_modulo_schedule_candidate(
    candidates: Vec<MachineFunction>,
    scheduled_baseline: &MachineFunction,
) -> Result<ModuloCandidateSelection, CompileError> {
    let allocator = GreedyMachineAllocator::new(
        Rv64GcTarget::default(),
        GreedyMachineAllocatorConfig::default(),
    );
    let baseline = evaluate_modulo_machine(scheduled_baseline, &allocator);
    let considered = candidates.len();
    let mut admissible = 0usize;
    let mut winner = None::<(ModuloAllocationScore, usize, MachineFunction)>;

    for (candidate_index, mut candidate) in candidates.into_iter().enumerate() {
        schedule_machine_function(&mut candidate);
        verify_machine_function(&candidate)?;
        let evaluated = evaluate_modulo_machine(&candidate, &allocator);
        // PERF: Stage renaming is accepted only when the exact GreedyRA and
        // frame result is no worse than the scheduled scalar fallback in any
        // spill/split/save/frame category.  The final instruction count is a
        // tie-break among already admissible schedules, not a correctness or
        // pressure estimate.
        if allocation_cost_is_higher(&evaluated.allocation, &baseline.allocation)
            || !evaluated.locked_blocks_unchanged
            || evaluated.saved_registers > baseline.saved_registers
            || evaluated.frame_bytes > baseline.frame_bytes
        {
            continue;
        }
        admissible += 1;
        let score = ModuloAllocationScore {
            remaining_spills: evaluated.allocation.spilled.len(),
            spills: evaluated.allocation.stats.spilled,
            rewrite_rounds: evaluated.allocation.stats.rewrite_rounds,
            reloads: evaluated.allocation.stats.reloads_inserted,
            spill_stores: evaluated.allocation.stats.spill_stores_inserted,
            splits: evaluated.allocation.split_plans.len(),
            saved_registers: evaluated.saved_registers,
            frame_bytes: evaluated.frame_bytes,
            post_ra_instructions: evaluated.post_ra_instructions,
            candidate_index,
        };
        if winner.as_ref().is_none_or(|(best, _, _)| score < *best) {
            winner = Some((score, candidate_index, candidate));
        }
    }

    let (winner_index, machine) = match winner {
        Some((_, index, machine)) => (Some(index), Some(machine)),
        None => (None, None),
    };
    Ok(ModuloCandidateSelection {
        machine,
        considered,
        admissible,
        winner_index,
    })
}

fn evaluate_modulo_machine(
    function: &MachineFunction,
    allocator: &GreedyMachineAllocator,
) -> EvaluatedModuloMachine {
    let mut allocated = function.clone();
    let allocation = allocator.allocate_in_place(&mut allocated);
    let locked_blocks_unchanged = locked_schedule_blocks_unchanged(function, &allocated);
    apply_machine_register_assignments(&mut allocated, &allocation.assignments);
    let saved = machine::emit::used_callee_saved_regs(&allocated);
    let frame = layout_machine_frame(&allocated, &saved);
    let post_ra_instructions = post_ra_weighted_instruction_cost(&allocated);
    EvaluatedModuloMachine {
        allocation,
        locked_blocks_unchanged,
        saved_registers: saved.len(),
        frame_bytes: frame.frame_size,
        post_ra_instructions,
    }
}

fn locked_schedule_blocks_unchanged(before: &MachineFunction, after: &MachineFunction) -> bool {
    before
        .blocks
        .iter()
        .filter(|(block, _)| before.block_schedule_is_locked(*block))
        .all(|(block, data)| after.blocks.get(block) == Some(data))
}

fn has_locked_schedule_blocks(function: &MachineFunction) -> bool {
    function
        .blocks
        .iter()
        .any(|(block, _)| function.block_schedule_is_locked(block))
}

fn global_anchor_allocation_is_admissible(
    candidate: &MachineFunction,
    candidate_allocation: &GreedyMachineAllocation,
    baseline: &MachineFunction,
    baseline_allocation: &GreedyMachineAllocation,
) -> bool {
    if allocation_cost_is_higher(candidate_allocation, baseline_allocation) {
        return false;
    }
    let mut assigned_candidate = candidate.clone();
    apply_machine_register_assignments(&mut assigned_candidate, &candidate_allocation.assignments);
    let mut assigned_baseline = baseline.clone();
    apply_machine_register_assignments(&mut assigned_baseline, &baseline_allocation.assignments);
    let candidate_saved = machine::emit::used_callee_saved_regs(&assigned_candidate);
    let baseline_saved = machine::emit::used_callee_saved_regs(&assigned_baseline);
    let candidate_frame = layout_machine_frame(&assigned_candidate, &candidate_saved);
    let baseline_frame = layout_machine_frame(&assigned_baseline, &baseline_saved);

    // PERF: A shared address base is profitable only when its longer live range
    // does not add a save/restore pair, spill, split, or larger frame.
    candidate_saved.len() <= baseline_saved.len()
        && candidate_frame.frame_size <= baseline_frame.frame_size
}

fn allocation_cost_is_higher(
    candidate: &GreedyMachineAllocation,
    baseline: &GreedyMachineAllocation,
) -> bool {
    candidate.spilled.len() > baseline.spilled.len()
        || candidate.stats.spilled > baseline.stats.spilled
        || candidate.stats.rewrite_rounds > baseline.stats.rewrite_rounds
        || candidate.stats.reloads_inserted > baseline.stats.reloads_inserted
        || candidate.stats.spill_stores_inserted > baseline.stats.spill_stores_inserted
        || candidate.split_plans.len() > baseline.split_plans.len()
}

fn machine_loop_cursor_allocation_is_admissible(
    candidate: &MachineFunction,
    baseline: &MachineFunction,
) -> bool {
    machine_loop_rewrite_allocation_is_admissible(candidate, baseline, 0, 0)
}

fn machine_loop_invariant_allocation_is_admissible(
    candidate: &MachineFunction,
    baseline: &MachineFunction,
) -> bool {
    machine_loop_rewrite_allocation_is_admissible(candidate, baseline, 0, 0)
}

fn machine_invariant_divisor_allocation_is_admissible(
    candidate: &MachineFunction,
    baseline: &MachineFunction,
) -> bool {
    machine_loop_rewrite_allocation_is_admissible(candidate, baseline, 0, 0)
}

fn machine_loop_rewrite_allocation_is_admissible(
    candidate: &MachineFunction,
    baseline: &MachineFunction,
    max_extra_saved: usize,
    max_extra_frame_bytes: i64,
) -> bool {
    let allocator = GreedyMachineAllocator::new(
        Rv64GcTarget::default(),
        GreedyMachineAllocatorConfig::default(),
    );
    let mut allocated_candidate = candidate.clone();
    let candidate_allocation = allocator.allocate_in_place(&mut allocated_candidate);
    let mut allocated_baseline = baseline.clone();
    let baseline_allocation = allocator.allocate_in_place(&mut allocated_baseline);

    // PERF: Machine loop rewrites extend loop-live values. Accept them only
    // when the real GreedyRA result is no worse than the scheduled baseline in
    // every spill/split category.
    if allocation_cost_is_higher(&candidate_allocation, &baseline_allocation) {
        return false;
    }

    apply_machine_register_assignments(&mut allocated_candidate, &candidate_allocation.assignments);
    apply_machine_register_assignments(&mut allocated_baseline, &baseline_allocation.assignments);
    let candidate_saved = machine::emit::used_callee_saved_regs(&allocated_candidate);
    let baseline_saved = machine::emit::used_callee_saved_regs(&allocated_baseline);
    let candidate_frame = layout_machine_frame(&allocated_candidate, &candidate_saved);
    let baseline_frame = layout_machine_frame(&allocated_baseline, &baseline_saved);
    if std::env::var_os("STARLIGHT_MACHINE_LOOP_STATS").is_some() {
        eprintln!(
            "machine-loop-ra-gate\tcandidate_spilled={}\tbaseline_spilled={}\tcandidate_reloads={}\tbaseline_reloads={}\tcandidate_stores={}\tbaseline_stores={}\tcandidate_saved={}\tbaseline_saved={}\tcandidate_frame={}\tbaseline_frame={}",
            candidate_allocation.stats.spilled,
            baseline_allocation.stats.spilled,
            candidate_allocation.stats.reloads_inserted,
            baseline_allocation.stats.reloads_inserted,
            candidate_allocation.stats.spill_stores_inserted,
            baseline_allocation.stats.spill_stores_inserted,
            candidate_saved.len(),
            baseline_saved.len(),
            candidate_frame.frame_size,
            baseline_frame.frame_size,
        );
    }

    // These transforms create no frame objects and do not cross a call. Each
    // caller supplies the one-time save/frame allowance justified by its cost
    // model; spill/reload growth was rejected above in all cases.
    if candidate_saved.len() > baseline_saved.len().saturating_add(max_extra_saved)
        || candidate_frame.frame_size
            > baseline_frame
                .frame_size
                .saturating_add(max_extra_frame_bytes)
    {
        return false;
    }
    true
}

fn post_ra_weighted_instruction_cost(function: &MachineFunction) -> usize {
    let mut post_ra = function.clone();
    fold_physical_producer_copies(&mut post_ra);
    schedule_machine_function(&mut post_ra);
    fold_physical_producer_copies(&mut post_ra);
    finalize_machine_frame_operands(&mut post_ra);
    fold_post_schedule_physical_identities(&mut post_ra);
    post_ra
        .blocks
        .iter()
        .flat_map(|(_, block)| &block.insts)
        .map(|inst| {
            // PERF: An internal-label `lla` is an AUIPC+ADDI pair after
            // assembler expansion. Other changed instructions in this pass
            // are single RV64 operations or coalescible copies.
            if inst.opcode == machine::MachineOpcode::Pseudo(machine::PseudoOpcode::LoadAddress) {
                2
            } else {
                1
            }
        })
        .sum()
}

fn print_machine_stage_stats(
    function: &str,
    stage: &str,
    start: Instant,
    machine: &machine::MachineFunction,
) {
    let insts = machine
        .blocks
        .iter()
        .map(|(_, block)| block.insts.len())
        .sum::<usize>();
    eprintln!(
        "machine-stage\t{function}\t{stage}\t{}us\tblocks={}\tinsts={}\tvregs={}\tframes={}",
        start.elapsed().as_micros(),
        machine.blocks.len(),
        insts,
        machine.vregs.len(),
        machine.frame_objects.len(),
    );
}

fn emit_globals(
    program: &LirProgram,
    layout: &GlobalAddressLayout,
    emit_local_aliases: bool,
    out: &mut Vec<String>,
) -> Result<(), CompileError> {
    use crate::hir::tree::GlobalInit;

    emit_const_globals(program, layout, emit_local_aliases, false, "\t.data", out)?;
    emit_const_globals(
        program,
        layout,
        emit_local_aliases,
        true,
        "\t.section .rodata",
        out,
    )?;

    if program
        .globals
        .iter()
        .any(|global| matches!(global.init, GlobalInit::Zero))
    {
        out.push("\t.bss".to_string());
        for global in &program.globals {
            if !matches!(global.init, GlobalInit::Zero) {
                continue;
            }
            let name = symbol_name(program, global.symbol)?;
            let bytes = global_bytes(global)?;
            out.push(format!("\t.globl {name}"));
            out.push(format!(
                "\t.p2align {}",
                match global_align(global)? {
                    8 => 3,
                    4 => 2,
                    2 => 1,
                    _ => 0,
                }
            ));
            if emit_local_aliases {
                let address = layout.get(global.symbol).ok_or_else(|| {
                    CompileError::new("internal error: missing global address layout")
                })?;
                out.push(format!("{}:", address.local_label));
            }
            out.push(format!("{name}:"));
            out.push(format!("\t.zero {bytes}"));
        }
    }
    Ok(())
}

fn emit_const_globals(
    program: &LirProgram,
    layout: &GlobalAddressLayout,
    emit_local_aliases: bool,
    compiler_internal: bool,
    section: &str,
    out: &mut Vec<String>,
) -> Result<(), CompileError> {
    use crate::hir::tree::GlobalInit;

    if !program.globals.iter().any(|global| {
        global.compiler_internal == compiler_internal
            && matches!(
                global.init,
                GlobalInit::ConstWords(_) | GlobalInit::ConstBytes(_)
            )
    }) {
        return Ok(());
    }
    out.push(section.to_string());
    for global in &program.globals {
        let init = match &global.init {
            GlobalInit::ConstWords(words) => EitherConstInit::Words(words),
            GlobalInit::ConstBytes(bytes) => EitherConstInit::Bytes(bytes),
            GlobalInit::Zero => continue,
        };
        if global.compiler_internal != compiler_internal {
            continue;
        };
        let name = symbol_name(program, global.symbol)?;
        if !compiler_internal {
            out.push(format!("\t.globl {name}"));
        }
        out.push(format!(
            "\t.p2align {}",
            match global_align(global)? {
                8 => 3,
                4 => 2,
                2 => 1,
                _ => 0,
            }
        ));
        if emit_local_aliases {
            let address = layout.get(global.symbol).ok_or_else(|| {
                CompileError::new("internal error: missing global address layout")
            })?;
            out.push(format!("{}:", address.local_label));
        }
        out.push(format!("{name}:"));
        match init {
            EitherConstInit::Words(words) => asm::emit_const_words(out, words),
            EitherConstInit::Bytes(bytes) => asm::emit_const_bytes(out, bytes),
        }
    }
    Ok(())
}

enum EitherConstInit<'a> {
    Words(&'a [u32]),
    Bytes(&'a [u8]),
}

fn symbol_name(
    program: &LirProgram,
    id: crate::hir::symbol::SymbolId,
) -> Result<String, CompileError> {
    function_name(program, id)
}

fn function_name(
    program: &LirProgram,
    id: crate::hir::symbol::SymbolId,
) -> Result<String, CompileError> {
    program
        .symbols
        .get(id)
        .map(|symbol| symbol.name.clone())
        .ok_or_else(|| CompileError::new("internal error: invalid symbol id"))
}

fn machine_contains_vector_registers(function: &MachineFunction) -> bool {
    function
        .vregs
        .iter()
        .any(|(_, vreg)| matches!(vreg.bank, MachineRegBank::Vector | MachineRegBank::Mask))
}

fn classify_vector_allocation_failure(
    function: &str,
    allocation: &GreedyMachineAllocation,
) -> ProgramEmitError {
    if allocation.stats.nonspillable_spilled != 0 {
        ProgramEmitError::VectorResourceRejected {
            function: function.to_string(),
            nonspillable_intervals: allocation.stats.nonspillable_spilled,
        }
    } else {
        ProgramEmitError::Internal(CompileError::new(format!(
            "machine greedy register allocation for {function} left {} spilled intervals",
            allocation.spilled.len(),
        )))
    }
}

struct GlobalAddressPhaseBaselines {
    dominating: Option<MachineFunction>,
    block_local: Option<MachineFunction>,
}

struct AllocatedGlobalAddressPhase {
    machine: MachineFunction,
    allocation: GreedyMachineAllocation,
    global_anchor_rolled_back: bool,
    block_local_address_rolled_back: bool,
}

fn prepare_global_address_phase(
    function: &mut MachineFunction,
    layout: &GlobalAddressLayout,
) -> (GlobalAnchorStats, GlobalAddressPhaseBaselines) {
    let mut stats = GlobalAnchorStats::default();
    let (block_local, mut block_local_baseline) =
        share_block_local_global_addresses(function, layout);
    stats.add(&block_local);
    let (shared, mut dominating_baseline) = share_dominating_global_anchor(function, layout);
    stats.add(&shared);
    let localized = localize_owned_global_addresses(function, layout);
    stats.add(&localized);
    if let Some(baseline) = &mut dominating_baseline {
        localize_owned_global_addresses(baseline, layout);
    }
    if let Some(baseline) = &mut block_local_baseline {
        localize_owned_global_addresses(baseline, layout);
    }
    (
        stats,
        GlobalAddressPhaseBaselines {
            dominating: dominating_baseline,
            block_local: block_local_baseline,
        },
    )
}

fn allocate_global_address_phase(
    mut machine: MachineFunction,
    mut baselines: GlobalAddressPhaseBaselines,
    allocator: &GreedyMachineAllocator,
    anchor_was_created: bool,
) -> AllocatedGlobalAddressPhase {
    let mut allocation = allocator.allocate_in_place(&mut machine);
    let mut global_anchor_rolled_back = false;
    let mut block_local_address_rolled_back = false;
    if let Some(mut baseline) = baselines.dominating.take() {
        let baseline_allocation = allocator.allocate_in_place(&mut baseline);
        if !global_anchor_allocation_is_admissible(
            &machine,
            &allocation,
            &baseline,
            &baseline_allocation,
        ) {
            machine = baseline;
            allocation = baseline_allocation;
            global_anchor_rolled_back = true;
        }
    }
    if let Some(mut baseline) = baselines.block_local.take() {
        let baseline_allocation = allocator.allocate_in_place(&mut baseline);
        if !global_anchor_allocation_is_admissible(
            &machine,
            &allocation,
            &baseline,
            &baseline_allocation,
        ) {
            machine = baseline;
            allocation = baseline_allocation;
            block_local_address_rolled_back = true;
            global_anchor_rolled_back |= anchor_was_created;
        }
    }
    AllocatedGlobalAddressPhase {
        machine,
        allocation,
        global_anchor_rolled_back,
        block_local_address_rolled_back,
    }
}

fn natural_loop_global_address_allocation_is_admissible(
    candidate: &MachineFunction,
    candidate_allocation: &GreedyMachineAllocation,
    baseline: &MachineFunction,
    baseline_allocation: &GreedyMachineAllocation,
) -> bool {
    if !global_anchor_allocation_is_admissible(
        candidate,
        candidate_allocation,
        baseline,
        baseline_allocation,
    ) {
        return false;
    }
    let candidate_cost =
        allocated_post_ra_weighted_instruction_cost(candidate, candidate_allocation);
    let baseline_cost = allocated_post_ra_weighted_instruction_cost(baseline, baseline_allocation);
    if std::env::var_os("STARLIGHT_MACHINE_GLOBAL_ANCHOR_STATS").is_some() {
        eprintln!(
            "machine-loop-global-cost\tcandidate={}\tbaseline={}",
            candidate_cost, baseline_cost,
        );
    }
    candidate_cost <= baseline_cost
}

fn allocated_post_ra_weighted_instruction_cost(
    function: &MachineFunction,
    allocation: &GreedyMachineAllocation,
) -> usize {
    let mut assigned = function.clone();
    apply_machine_register_assignments(&mut assigned, &allocation.assignments);
    post_ra_weighted_instruction_cost(&assigned)
}

#[cfg(test)]
mod tests {
    use crate::build_lir;
    use crate::codegen::riscv::machine::target::{
        A0, A1, A2, INT_ALLOCATABLE_GREEDY, T6, V1, ZERO,
    };
    use crate::codegen::riscv::machine::{
        MachineInst, MachineOpcode, MachineOperand, MachineReg, PseudoOpcode, RegClass, RvOpcode,
    };
    use crate::hir::symbol::SymbolId;

    use super::*;

    #[test]
    fn classified_vector_emitter_keeps_verifier_errors_internal() {
        let options = CompileOptions::default();
        let program = build_lir("int main(){ return 0; }", options)
            .unwrap_or_else(|error| panic!("build_lir failed: {error}"));
        let error =
            emit_program_with_classified_lowerer(&program, options, |_program, function| {
                let mut machine = MachineFunction::new(function.symbol, "bad_vector");
                let entry = machine.entry;
                machine.append_inst(
                    entry,
                    MachineInst::new(
                        MachineOpcode::Rv(RvOpcode::Vle32V),
                        vec![
                            MachineOperand::reg(MachineReg::phys(V1)),
                            MachineOperand::reg(MachineReg::phys(A0)),
                        ],
                    ),
                );
                machine.append_inst(
                    entry,
                    MachineInst::new(MachineOpcode::Pseudo(PseudoOpcode::Return), Vec::new()),
                );
                Ok(machine)
            })
            .err();

        let Some(ProgramEmitError::Internal(error)) = error else {
            panic!("vector verifier error must remain internal");
        };
        assert!(
            error
                .to_string()
                .contains("requires a dominating e32,m1 vset"),
            "{error}"
        );
    }

    #[test]
    fn vector_allocation_fallback_requires_a_nonspillable_bank_failure() {
        let mut allocation = GreedyMachineAllocation {
            assignments: std::collections::BTreeMap::new(),
            spilled: vec![crate::codegen::riscv::machine::MachineVRegId::from_raw(0)],
            split_plans: Vec::new(),
            stats: crate::codegen::riscv::machine::GreedyMachineAllocationStats::default(),
        };

        let scalar_failure = classify_vector_allocation_failure("candidate", &allocation);
        assert!(matches!(scalar_failure, ProgramEmitError::Internal(_)));

        allocation.stats.nonspillable_spilled = 1;
        let vector_failure = classify_vector_allocation_failure("candidate", &allocation);
        assert!(matches!(
            vector_failure,
            ProgramEmitError::VectorResourceRejected {
                nonspillable_intervals: 1,
                ..
            }
        ));
    }

    #[test]
    fn modulo_ra_gate_rejects_rewrites_inside_a_locked_schedule() {
        let mut before = MachineFunction::new(SymbolId::from_raw(0), "locked_modulo");
        let entry = before.entry;
        before.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Addi),
                vec![
                    MachineOperand::reg(MachineReg::phys(A0)),
                    MachineOperand::reg(MachineReg::phys(A0)),
                    MachineOperand::imm(1),
                ],
            ),
        );
        assert!(before.lock_block_schedule(entry));

        let mut rewritten = before.clone();
        rewritten.append_inst(
            entry,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Addi),
                vec![
                    MachineOperand::reg(MachineReg::phys(A1)),
                    MachineOperand::reg(MachineReg::phys(A1)),
                    MachineOperand::imm(1),
                ],
            ),
        );
        assert!(!locked_schedule_blocks_unchanged(&before, &rewritten));
        assert!(locked_schedule_blocks_unchanged(&before, &before));
    }

    fn fixed_register_pressure_function(live_values: usize) -> MachineFunction {
        let mut function = MachineFunction::new(SymbolId::from_raw(0), "pressure");
        let entry = function.entry;
        let values = (0..live_values)
            .map(|index| function.add_vreg(RegClass::Int, None, Some(format!("live.{index}"))))
            .collect::<Vec<_>>();

        for value in &values {
            function.append_inst(
                entry,
                MachineInst::new(
                    MachineOpcode::Rv(RvOpcode::Addw),
                    vec![
                        MachineOperand::reg(MachineReg::virt(*value)),
                        MachineOperand::reg(MachineReg::phys(ZERO)),
                        MachineOperand::reg(MachineReg::phys(ZERO)),
                    ],
                ),
            );
        }

        // Keep every virtual value live across three fixed allocatable registers.
        // The candidate still meets the cursor pass's two-register reserve, but
        // GreedyRA has one fewer legal color and must create a real memory spill.
        for fixed in [A0, A1, A2] {
            function.append_inst(
                entry,
                MachineInst::new(
                    MachineOpcode::Rv(RvOpcode::Addw),
                    vec![
                        MachineOperand::reg(MachineReg::phys(T6)),
                        MachineOperand::reg(MachineReg::phys(fixed)),
                        MachineOperand::reg(MachineReg::phys(ZERO)),
                    ],
                ),
            );
        }

        for value in values {
            function.append_inst(
                entry,
                MachineInst::new(
                    MachineOpcode::Rv(RvOpcode::Addw),
                    vec![
                        MachineOperand::reg(MachineReg::phys(T6)),
                        MachineOperand::reg(MachineReg::virt(value)),
                        MachineOperand::reg(MachineReg::phys(ZERO)),
                    ],
                ),
            );
        }
        function.append_inst(
            entry,
            MachineInst::new(MachineOpcode::Pseudo(PseudoOpcode::Return), Vec::new()),
        );
        function
    }

    fn loop_global_address_gate(candidate: &MachineFunction, baseline: &MachineFunction) -> bool {
        let allocator = GreedyMachineAllocator::new(
            Rv64GcTarget::default(),
            GreedyMachineAllocatorConfig::default(),
        );
        let mut allocated_candidate = candidate.clone();
        let candidate_allocation = allocator.allocate_in_place(&mut allocated_candidate);
        let mut allocated_baseline = baseline.clone();
        let baseline_allocation = allocator.allocate_in_place(&mut allocated_baseline);
        natural_loop_global_address_allocation_is_admissible(
            &allocated_candidate,
            &candidate_allocation,
            &allocated_baseline,
            &baseline_allocation,
        )
    }

    #[test]
    fn machine_loop_cursor_ra_gate_rejects_fixed_register_pressure() {
        let baseline = fixed_register_pressure_function(INT_ALLOCATABLE_GREEDY.len() - 3);
        let candidate = fixed_register_pressure_function(INT_ALLOCATABLE_GREEDY.len() - 2);
        let allocator = GreedyMachineAllocator::new(
            Rv64GcTarget::default(),
            GreedyMachineAllocatorConfig::default(),
        );
        let mut allocated_baseline = baseline.clone();
        let baseline_allocation = allocator.allocate_in_place(&mut allocated_baseline);
        let mut allocated_candidate = candidate.clone();
        let candidate_allocation = allocator.allocate_in_place(&mut allocated_candidate);

        assert_eq!(baseline_allocation.stats.reloads_inserted, 0);
        assert_eq!(baseline_allocation.stats.spill_stores_inserted, 0);
        assert!(
            candidate_allocation.stats.reloads_inserted
                > baseline_allocation.stats.reloads_inserted
        );
        assert!(
            candidate_allocation.stats.spill_stores_inserted
                > baseline_allocation.stats.spill_stores_inserted
        );
        assert!(allocated_candidate.frame_objects.len() > allocated_baseline.frame_objects.len());
        assert!(!machine_loop_cursor_allocation_is_admissible(
            &candidate, &baseline,
        ));
    }

    #[test]
    fn machine_invariant_divisor_ra_gate_rejects_fixed_register_pressure() {
        let baseline = fixed_register_pressure_function(INT_ALLOCATABLE_GREEDY.len() - 3);
        let candidate = fixed_register_pressure_function(INT_ALLOCATABLE_GREEDY.len() - 2);

        assert!(!machine_invariant_divisor_allocation_is_admissible(
            &candidate, &baseline,
        ));
    }

    #[test]
    fn machine_loop_invariant_ra_gate_rejects_fixed_register_pressure() {
        let baseline = fixed_register_pressure_function(INT_ALLOCATABLE_GREEDY.len() - 3);
        let candidate = fixed_register_pressure_function(INT_ALLOCATABLE_GREEDY.len() - 2);

        assert!(!machine_loop_invariant_allocation_is_admissible(
            &candidate, &baseline,
        ));
    }

    #[test]
    fn machine_loop_global_address_ra_gate_rejects_fixed_register_pressure() {
        let baseline = fixed_register_pressure_function(INT_ALLOCATABLE_GREEDY.len() - 3);
        let candidate = fixed_register_pressure_function(INT_ALLOCATABLE_GREEDY.len() - 2);

        assert!(!loop_global_address_gate(&candidate, &baseline));
    }

    #[test]
    fn machine_loop_global_address_gate_rejects_post_ra_code_growth() {
        let mut baseline = MachineFunction::new(SymbolId::from_raw(0), "post_ra_growth");
        baseline.append_inst(
            baseline.entry,
            MachineInst::new(MachineOpcode::Pseudo(PseudoOpcode::Return), Vec::new()),
        );
        let mut candidate = baseline.clone();
        let Some(entry) = candidate.blocks.get_mut(candidate.entry) else {
            assert!(false, "entry block must remain present");
            return;
        };
        entry.insts.insert(
            0,
            MachineInst::new(
                MachineOpcode::Rv(RvOpcode::Mulw),
                vec![
                    MachineOperand::reg(MachineReg::phys(T6)),
                    MachineOperand::reg(MachineReg::phys(A0)),
                    MachineOperand::reg(MachineReg::phys(A1)),
                ],
            ),
        );

        assert!(!loop_global_address_gate(&candidate, &baseline));
    }

    #[test]
    fn machine_loop_global_address_gate_accepts_lower_weighted_address_cost() {
        let mut baseline = MachineFunction::new(SymbolId::from_raw(0), "post_ra_saving");
        for (register, label) in [(A0, "first"), (A1, "second")] {
            baseline.append_inst(
                baseline.entry,
                MachineInst::new(
                    MachineOpcode::Pseudo(PseudoOpcode::LoadAddress),
                    vec![
                        MachineOperand::reg(MachineReg::phys(register)),
                        MachineOperand::Label(label.to_string()),
                    ],
                ),
            );
        }
        baseline.append_inst(
            baseline.entry,
            MachineInst::new(MachineOpcode::Pseudo(PseudoOpcode::Return), Vec::new()),
        );
        let mut candidate = baseline.clone();
        let Some(entry) = candidate.blocks.get_mut(candidate.entry) else {
            assert!(false, "entry block must remain present");
            return;
        };
        entry.insts.retain(|inst| {
            !matches!(
                inst.operands.as_slice(),
                [_, MachineOperand::Label(label)] if label == "second"
            )
        });

        assert!(loop_global_address_gate(&candidate, &baseline));
    }

    #[test]
    fn global_address_ra_gate_rejects_added_spill_pressure() {
        let baseline = fixed_register_pressure_function(INT_ALLOCATABLE_GREEDY.len() - 3);
        let candidate = fixed_register_pressure_function(INT_ALLOCATABLE_GREEDY.len() - 2);
        let allocator = GreedyMachineAllocator::new(
            Rv64GcTarget::default(),
            GreedyMachineAllocatorConfig::default(),
        );
        let mut allocated_baseline = baseline.clone();
        let baseline_allocation = allocator.allocate_in_place(&mut allocated_baseline);
        let mut allocated_candidate = candidate.clone();
        let candidate_allocation = allocator.allocate_in_place(&mut allocated_candidate);

        assert!(!global_anchor_allocation_is_admissible(
            &allocated_candidate,
            &candidate_allocation,
            &allocated_baseline,
            &baseline_allocation,
        ));
    }
}
