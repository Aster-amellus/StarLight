pub mod machine;

mod asm;

use std::time::Instant;

use crate::CompileOptions;
use crate::error::CompileError;
use crate::lir::LirProgram;

use self::asm::cleanup_asm_lines;
use self::machine::frame::frame_plan_follows_guard_gate;
use self::machine::{
    GlobalAddressLayout, GlobalAnchorStats, GreedyMachineAllocation, GreedyMachineAllocator,
    GreedyMachineAllocatorConfig, MachineFramePlan, MachineFunction, MachineLoopCursorStats,
    Rv64GcTarget, apply_machine_register_assignments, combine_machine_producer_copies,
    dump_machine_function, eliminate_machine_loop_control_iv, emit_machine_function,
    fold_physical_producer_copies, forward_redundant_spill_reloads, fuse_machine_compare_branches,
    global_align, global_bytes, hoist_machine_loop_constants, layout_machine_frame,
    localize_owned_global_addresses, lower_lir_function_to_machine, plan_machine_frame,
    rotate_machine_loop_branches, schedule_machine_function, schedule_machine_function_post_ra,
    schedule_machine_function_pre_ra, share_bounded_global_anchor,
    split_machine_frame_guard_live_ranges, verify_machine_function,
};

pub fn emit_program(program: &LirProgram, options: CompileOptions) -> Result<String, CompileError> {
    let mut out = Vec::new();
    out.push("\t.option norelax".to_string());
    out.push("\t.text".to_string());
    let stage_stats = std::env::var_os("STARLIGHT_MACHINE_STAGE_STATS").is_some();
    let global_layout = GlobalAddressLayout::new(&program.globals);
    for function in &program.functions {
        // LIR function -> MachineFunction
        let function_name = function_name(program, function.symbol)?;
        let mut stage_start = Instant::now();
        let mut machine = lower_lir_function_to_machine(&program.symbols, function)?;
        if stage_stats {
            print_machine_stage_stats(&function_name, "lower", stage_start, &machine);
        }
        stage_start = Instant::now();
        let combine_stats = combine_machine_producer_copies(&mut machine);
        if stage_stats {
            print_machine_stage_stats(&function_name, "combine", stage_start, &machine);
        }
        if std::env::var_os("STARLIGHT_MACHINE_COMBINE_STATS").is_some() {
            eprintln!(
                "machine-combine\t{}\tproducer_copies_folded={}\tcompare_branches_fused={}",
                function_name,
                combine_stats.producer_copies_folded,
                combine_stats.compare_branches_fused,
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
        if options.optimize {
            stage_start = Instant::now();
            let loop_constant_stats = hoist_machine_loop_constants(&mut machine);
            if stage_stats {
                print_machine_stage_stats(&function_name, "loop-invariant", stage_start, &machine);
            }
            if std::env::var_os("STARLIGHT_MACHINE_LOOP_STATS").is_some() {
                eprintln!(
                    "machine-loop-invariant\t{}\treject_cfg={}\tloops_seen={}\tcandidates_seen={}\tconstants_hoisted={}\tinvariant_scales_hoisted={}\treject_preheader={}\treject_call={}\treject_non_unique_def={}\treject_variant_input={}\treject_external_use={}\treject_use_order={}\treject_pressure={}",
                    function_name,
                    loop_constant_stats.rejected_cfg,
                    loop_constant_stats.loops_seen,
                    loop_constant_stats.candidates_seen,
                    loop_constant_stats.constants_hoisted,
                    loop_constant_stats.invariant_scales_hoisted,
                    loop_constant_stats.rejected_preheader,
                    loop_constant_stats.rejected_call,
                    loop_constant_stats.rejected_non_unique_def,
                    loop_constant_stats.rejected_variant_input,
                    loop_constant_stats.rejected_external_use,
                    loop_constant_stats.rejected_use_order,
                    loop_constant_stats.rejected_pressure,
                );
            }
        }
        let mut loop_cursor_stats = MachineLoopCursorStats::default();
        let mut loop_cursor_baseline = None;
        if options.optimize {
            stage_start = Instant::now();
            let baseline = machine.clone();
            loop_cursor_stats = eliminate_machine_loop_control_iv(&mut machine);
            if loop_cursor_stats.control_ivs_eliminated != 0 {
                loop_cursor_baseline = Some(baseline);
            }
            if stage_stats {
                print_machine_stage_stats(&function_name, "loop-cursor", stage_start, &machine);
            }
        }
        stage_start = Instant::now();
        // PERF: At -O1, schedule the dependency DAG while values are still virtual
        // registers. The scheduler accepts a reorder only when it covers more
        // producer latency without raising the measured integer or float pressure.
        // Keep the smaller legacy load hoist on the unoptimized pipeline.
        let pre_ra_schedule_stats = if options.optimize {
            schedule_machine_function_pre_ra(&mut machine)
        } else {
            schedule_machine_function(&mut machine)
        };
        if let Some(baseline) = loop_cursor_baseline.as_mut() {
            // PERF: Keep the control-IV transaction comparable through the exact
            // instruction-ordering stage that feeds GreedyRA.
            schedule_machine_function_pre_ra(baseline);
        }
        if stage_stats {
            print_machine_stage_stats(&function_name, "schedule-pre-ra", stage_start, &machine);
        }
        if std::env::var_os("STARLIGHT_MACHINE_SCHEDULE_STATS").is_some() {
            eprintln!(
                "machine-schedule-pre-ra\t{}\tloads_hoisted={}\tload_use_gaps_filled={}\tdag_regions_seen={}\tdag_regions_reordered={}\tdag_blocks_reordered={}\tdag_instructions_moved={}\tlatency_slots_gained={}\tpressure_rejected_int={}\tpressure_rejected_float={}\tliveness_rejected={}\tlarge_regions_rejected={}",
                function_name,
                pre_ra_schedule_stats.loads_hoisted,
                pre_ra_schedule_stats.load_use_gaps_filled,
                pre_ra_schedule_stats.dag_regions_seen,
                pre_ra_schedule_stats.dag_regions_reordered,
                pre_ra_schedule_stats.dag_blocks_reordered,
                pre_ra_schedule_stats.dag_instructions_moved,
                pre_ra_schedule_stats.latency_slots_gained,
                pre_ra_schedule_stats.pressure_rejected_int,
                pre_ra_schedule_stats.pressure_rejected_float,
                pre_ra_schedule_stats.liveness_rejected,
                pre_ra_schedule_stats.large_regions_rejected,
            );
        }
        let mut loop_cursor_rolled_back = false;
        if let Some(baseline) = loop_cursor_baseline.take() {
            stage_start = Instant::now();
            verify_machine_function(&machine)?;
            verify_machine_function(&baseline)?;
            if !machine_loop_cursor_allocation_is_admissible(&machine, &baseline) {
                machine = baseline;
                loop_cursor_rolled_back = true;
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
                "machine-loop-cursor\t{}\tloops_seen={}\tcandidates_seen={}\tcontrol_ivs_eliminated={}\trolled_back={}\treject_cfg={}\treject_call={}\treject_control={}\treject_init={}\treject_cursor={}\treject_address_safety={}\treject_pressure={}",
                function_name,
                loop_cursor_stats.loops_seen,
                loop_cursor_stats.candidates_seen,
                loop_cursor_stats.control_ivs_eliminated,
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
        let mut frame_guard_baseline = None;
        let mut frame_guard_applied = false;
        let mut frame_guard_gate = None;
        if options.optimize {
            stage_start = Instant::now();
            // PERF: Split only a bounded, proven scalar entry guard before RA.
            // This prevents guard parameters from inheriting the callee-saved
            // allocation required by their call-crossing steady-state uses.
            let baseline = machine.clone();
            let frame_guard_stats = split_machine_frame_guard_live_ranges(&mut machine);
            frame_guard_gate = frame_guard_stats.frame_gate;
            frame_guard_applied = frame_guard_gate.is_some();
            if frame_guard_gate.is_some() {
                frame_guard_baseline = Some(baseline);
            }
            if stage_stats {
                print_machine_stage_stats(
                    &function_name,
                    "frame-guard-split",
                    stage_start,
                    &machine,
                );
                eprintln!(
                    "machine-frame-guard\t{}\tblocks_cloned={}\tlive_ranges_split={}",
                    function_name,
                    frame_guard_stats.blocks_cloned,
                    frame_guard_stats.live_ranges_split,
                );
            }
        }
        let mut global_anchor_stats = GlobalAnchorStats::default();
        let mut global_anchor_baseline = None;
        if options.optimize {
            stage_start = Instant::now();
            if frame_guard_applied {
                // Keep the two speculative live-range transforms separate.
                // Local aliases are pressure-neutral, but composing an entry
                // anchor with a cloned frame gate needs a joint rollback model.
                let localized = localize_owned_global_addresses(&mut machine, &global_layout);
                global_anchor_stats.add(&localized);
                if let Some(baseline) = frame_guard_baseline.as_mut() {
                    localize_owned_global_addresses(baseline, &global_layout);
                }
            } else {
                let (shared, baseline) = share_bounded_global_anchor(&mut machine, &global_layout);
                global_anchor_stats.add(&shared);
                let localized = localize_owned_global_addresses(&mut machine, &global_layout);
                global_anchor_stats.add(&localized);
                if let Some(mut baseline) = baseline {
                    localize_owned_global_addresses(&mut baseline, &global_layout);
                    global_anchor_baseline = Some(baseline);
                }
            }
            if stage_stats {
                print_machine_stage_stats(&function_name, "global-anchor", stage_start, &machine);
            }
        }
        stage_start = Instant::now();
        verify_machine_function(&machine)?;
        if stage_stats {
            print_machine_stage_stats(&function_name, "verify-before-ra", stage_start, &machine);
        }
        let allocator = GreedyMachineAllocator::new(
            Rv64GcTarget::default(),
            GreedyMachineAllocatorConfig::default(),
        );
        stage_start = Instant::now();
        let mut allocation = allocator.allocate_in_place(&mut machine);
        let mut frame_guard_rolled_back = false;
        if let (Some(baseline), Some(frame_gate)) = (frame_guard_baseline.take(), frame_guard_gate)
        {
            // PERF: Guard cloning is transactional across register allocation.
            // A caller-saved short range is useful only when the final physical
            // function admits the exact one-shot frame gate without spill
            // rewriting. Otherwise retain the original CFG and allocation.
            let mut assigned_candidate = machine.clone();
            apply_machine_register_assignments(&mut assigned_candidate, &allocation.assignments);
            let candidate_plan = plan_machine_frame(&assigned_candidate);
            if stage_stats {
                eprintln!(
                    "machine-frame-guard-candidate\t{}\tspilled={}\trewrites={}\texpected_gate={}\tplanned_gate={}",
                    function_name,
                    allocation.spilled.len(),
                    allocation.stats.rewrite_rounds,
                    frame_gate.raw(),
                    candidate_plan
                        .prologue_block()
                        .map_or_else(|| "entry".to_string(), |block| block.raw().to_string()),
                );
            }
            let candidate_is_admissible = allocation.spilled.is_empty()
                && allocation.stats.rewrite_rounds == 0
                && matches!(candidate_plan, MachineFramePlan::ShrinkWrapped { .. })
                && frame_plan_follows_guard_gate(&assigned_candidate, frame_gate, &candidate_plan);
            if !candidate_is_admissible {
                machine = baseline;
                allocation = allocator.allocate_in_place(&mut machine);
                frame_guard_rolled_back = true;
            }
        }
        let mut global_anchor_rolled_back = false;
        if let Some(mut baseline) = global_anchor_baseline.take() {
            // PERF: A whole-function anchor is profitable only if final RA
            // preserves its address savings. Compare against the already
            // localized baseline and roll back on any new spill, split, or
            // rematerialization work, even when it happens inside the same
            // rewrite round; a call-containing function may consume one saved
            // register only when its static savings pay the save/restore pair.
            let baseline_allocation = allocator.allocate_in_place(&mut baseline);
            let candidate_is_admissible = global_anchor_allocation_is_admissible(
                &machine,
                &allocation,
                &baseline,
                &baseline_allocation,
                global_anchor_stats.estimated_address_instructions_saved,
            );
            if !candidate_is_admissible {
                machine = baseline;
                allocation = baseline_allocation;
                global_anchor_rolled_back = true;
            }
        }
        if stage_stats {
            print_machine_stage_stats(&function_name, "greedy-ra", stage_start, &machine);
            if frame_guard_applied {
                eprintln!(
                    "machine-frame-guard-result\t{}\trolled_back={}",
                    function_name,
                    usize::from(frame_guard_rolled_back),
                );
            }
        }
        if std::env::var_os("STARLIGHT_MACHINE_GLOBAL_ANCHOR_STATS").is_some() {
            eprintln!(
                "machine-global-anchor\t{}\tlocalized={}\tanchors={}\tloop_scoped={}\tloop_scope_members_pruned={}\tdirect_folded={}\trebased={}\testimated_address_insts_saved={}\trolled_back={}\treject_unowned={}\treject_single_symbol={}\treject_range={}\treject_unprofitable={}\treject_direct_offset={}\treject_alternative_bases={}\treject_complexity={}\treject_incomplete_cfg={}\treject_loop_scope_cfg={}\treject_loop_scope_call={}\treject_loop_scope_complexity={}",
                function_name,
                global_anchor_stats.localized_addresses,
                global_anchor_stats.anchors_created,
                global_anchor_stats.loop_scoped_anchors,
                global_anchor_stats.loop_scope_members_pruned,
                global_anchor_stats.direct_accesses_folded,
                global_anchor_stats.rebased_addresses,
                global_anchor_stats.estimated_address_instructions_saved,
                usize::from(global_anchor_rolled_back),
                global_anchor_stats.rejected_unowned_addresses,
                global_anchor_stats.rejected_single_symbol,
                global_anchor_stats.rejected_out_of_range,
                global_anchor_stats.rejected_unprofitable,
                global_anchor_stats.rejected_direct_offset,
                global_anchor_stats.rejected_alternative_bases,
                global_anchor_stats.rejected_complexity,
                global_anchor_stats.rejected_incomplete_cfg,
                global_anchor_stats.rejected_loop_scope_cfg,
                global_anchor_stats.rejected_loop_scope_call,
                global_anchor_stats.rejected_loop_scope_complexity,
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
                "machine-greedy\t{}\tallocated={}\tspilled={}\trewrites={}\treloads={}\tstores={}\tremats={}\tsplits={}\tcall_split_candidates={}\tcall_split_plans={}\tcall_split_rollbacks={}\tcall_split_reject_not_crossing={}\tcall_split_reject_multi_def={}\tcall_split_reject_call_count={}\tcall_split_reject_def_order={}\tcall_split_reject_cfg={}\tcall_split_reject_use={}\tcall_split_reject_no_post_use={}\tcoalesced={}\tcallee_saved_removed={}\tcallee_saved_recolored={}\tcallee_saved_search_nodes={}",
                function_name,
                allocation.stats.allocated,
                allocation.stats.spilled,
                allocation.stats.rewrite_rounds,
                allocation.stats.reloads_inserted,
                allocation.stats.spill_stores_inserted,
                allocation.stats.rematerialized_inserted,
                allocation.stats.live_range_splits,
                allocation.stats.call_split_candidates,
                allocation.stats.call_split_plans,
                allocation.stats.call_split_rollbacks,
                allocation.stats.call_split_rejected_not_call_crossing,
                allocation.stats.call_split_rejected_multi_def,
                allocation.stats.call_split_rejected_call_count,
                allocation.stats.call_split_rejected_def_not_before_call,
                allocation.stats.call_split_rejected_cfg_shape,
                allocation.stats.call_split_rejected_use_shape,
                allocation.stats.call_split_rejected_no_post_call_use,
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
            )));
        }
        stage_start = Instant::now();
        let late_combine_stats = fuse_machine_compare_branches(&mut machine);
        if stage_stats {
            print_machine_stage_stats(&function_name, "combine-late", stage_start, &machine);
        }
        if std::env::var_os("STARLIGHT_MACHINE_COMBINE_STATS").is_some() {
            eprintln!(
                "machine-combine-late\t{}\tcompare_branches_fused={}",
                function_name, late_combine_stats.compare_branches_fused,
            );
        }
        stage_start = Instant::now();
        apply_machine_register_assignments(&mut machine, &allocation.assignments);
        if stage_stats {
            print_machine_stage_stats(&function_name, "apply-registers", stage_start, &machine);
        }
        stage_start = Instant::now();
        let spill_forward_stats = forward_redundant_spill_reloads(&mut machine);
        if stage_stats {
            print_machine_stage_stats(&function_name, "spill-forward", stage_start, &machine);
        }
        if std::env::var_os("STARLIGHT_MACHINE_GREEDY_STATS").is_some() {
            eprintln!(
                "machine-spill-forward\t{}\treloads_forwarded={}\tdead_stores_removed={}",
                function_name,
                spill_forward_stats.reloads_forwarded,
                spill_forward_stats.dead_stores_removed,
            );
        }
        stage_start = Instant::now();
        let physical_combine_stats = fold_physical_producer_copies(&mut machine);
        if stage_stats {
            print_machine_stage_stats(&function_name, "combine-physical", stage_start, &machine);
        }
        if std::env::var_os("STARLIGHT_MACHINE_COMBINE_STATS").is_some() {
            eprintln!(
                "machine-combine-physical\t{}\tphysical_producer_copies_folded={}",
                function_name, physical_combine_stats.physical_producer_copies_folded,
            );
        }
        stage_start = Instant::now();
        // PERF: Physical assignment turns coalesced loop recurrences into
        // in-place updates. The post-RA DAG can use those updates as free
        // latency fillers while respecting every physical RAW/WAR/WAW edge.
        let schedule_stats = if options.optimize {
            schedule_machine_function_post_ra(&mut machine)
        } else {
            schedule_machine_function(&mut machine)
        };
        if stage_stats {
            print_machine_stage_stats(&function_name, "schedule", stage_start, &machine);
        }
        if std::env::var_os("STARLIGHT_MACHINE_SCHEDULE_STATS").is_some() {
            eprintln!(
                "machine-schedule\t{}\tloads_hoisted={}\tload_use_gaps_filled={}\tdag_regions_seen={}\tdag_regions_reordered={}\tdag_blocks_reordered={}\tdag_instructions_moved={}\tlatency_slots_gained={}\tlarge_regions_rejected={}",
                function_name,
                schedule_stats.loads_hoisted,
                schedule_stats.load_use_gaps_filled,
                schedule_stats.dag_regions_seen,
                schedule_stats.dag_regions_reordered,
                schedule_stats.dag_blocks_reordered,
                schedule_stats.dag_instructions_moved,
                schedule_stats.latency_slots_gained,
                schedule_stats.large_regions_rejected,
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

fn global_anchor_allocation_is_admissible(
    candidate: &MachineFunction,
    candidate_allocation: &GreedyMachineAllocation,
    baseline: &MachineFunction,
    baseline_allocation: &GreedyMachineAllocation,
    estimated_savings: usize,
) -> bool {
    if !candidate_allocation.spilled.is_empty()
        || candidate_allocation.stats.rewrite_rounds > baseline_allocation.stats.rewrite_rounds
        || candidate_allocation.stats.reloads_inserted > baseline_allocation.stats.reloads_inserted
        || candidate_allocation.stats.spill_stores_inserted
            > baseline_allocation.stats.spill_stores_inserted
        || candidate_allocation.stats.rematerialized_inserted
            > baseline_allocation.stats.rematerialized_inserted
        || candidate_allocation.stats.live_range_splits
            > baseline_allocation.stats.live_range_splits
        || candidate_allocation.split_plans.len() > baseline_allocation.split_plans.len()
    {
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
    if candidate_frame.frame_size > baseline_frame.frame_size {
        return false;
    }

    let saved_growth = candidate_saved.len().saturating_sub(baseline_saved.len());
    let has_calls = assigned_candidate
        .blocks
        .iter()
        .any(|(_, block)| block.insts.iter().any(|inst| inst.is_call()));
    if !has_calls {
        saved_growth == 0
    } else {
        saved_growth <= 1 && estimated_savings > saved_growth * 2
    }
}

fn machine_loop_cursor_allocation_is_admissible(
    candidate: &MachineFunction,
    baseline: &MachineFunction,
) -> bool {
    let allocator = GreedyMachineAllocator::new(
        Rv64GcTarget::default(),
        GreedyMachineAllocatorConfig::default(),
    );
    let mut allocated_candidate = candidate.clone();
    let candidate_allocation = allocator.allocate_in_place(&mut allocated_candidate);
    let mut allocated_baseline = baseline.clone();
    let baseline_allocation = allocator.allocate_in_place(&mut allocated_baseline);

    // PERF: The cursor/end rewrite removes one hot instruction but adds a
    // loop-live end pointer. Accept it only when the real GreedyRA result is no
    // worse than the scheduled baseline in every spill/split category.
    if candidate_allocation.spilled.len() > baseline_allocation.spilled.len()
        || candidate_allocation.stats.spilled > baseline_allocation.stats.spilled
        || candidate_allocation.stats.rewrite_rounds > baseline_allocation.stats.rewrite_rounds
        || candidate_allocation.stats.reloads_inserted > baseline_allocation.stats.reloads_inserted
        || candidate_allocation.stats.spill_stores_inserted
            > baseline_allocation.stats.spill_stores_inserted
        || candidate_allocation.stats.rematerialized_inserted
            > baseline_allocation.stats.rematerialized_inserted
        || candidate_allocation.stats.live_range_splits
            > baseline_allocation.stats.live_range_splits
        || candidate_allocation.split_plans.len() > baseline_allocation.split_plans.len()
    {
        return false;
    }

    apply_machine_register_assignments(&mut allocated_candidate, &candidate_allocation.assignments);
    apply_machine_register_assignments(&mut allocated_baseline, &baseline_allocation.assignments);
    let candidate_saved = machine::emit::used_callee_saved_regs(&allocated_candidate);
    let baseline_saved = machine::emit::used_callee_saved_regs(&allocated_baseline);
    let candidate_frame = layout_machine_frame(&allocated_candidate, &candidate_saved);
    let baseline_frame = layout_machine_frame(&allocated_baseline, &baseline_saved);

    // The transform creates no frame objects and does not cross a call. A new
    // save/restore pair or a larger frame would consume the intended hot-loop
    // saving, so either outcome rolls the whole transaction back.
    candidate_saved.len() <= baseline_saved.len()
        && candidate_frame.frame_size <= baseline_frame.frame_size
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

    if program
        .globals
        .iter()
        .any(|global| matches!(global.init, GlobalInit::ConstWords(_)))
    {
        out.push("\t.data".to_string());
        for global in &program.globals {
            let GlobalInit::ConstWords(words) = &global.init else {
                continue;
            };
            let name = symbol_name(program, global.symbol)?;
            let bytes = global_bytes(global);
            out.push(format!("\t.globl {name}"));
            out.push(format!(
                "\t.p2align {}",
                if global_align(bytes) == 8 { 3 } else { 2 }
            ));
            if emit_local_aliases {
                let address = layout.get(global.symbol).ok_or_else(|| {
                    CompileError::new("internal error: missing global address layout")
                })?;
                out.push(format!("{}:", address.local_label));
            }
            out.push(format!("{name}:"));
            asm::emit_const_words(out, words);
        }
    }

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
            let bytes = global_bytes(global);
            out.push(format!("\t.globl {name}"));
            out.push(format!(
                "\t.p2align {}",
                if global_align(bytes) == 8 { 3 } else { 2 }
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

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use crate::codegen::riscv::machine::target::{A0, A1, A2, INT_ALLOCATABLE_GREEDY, T6, ZERO};
    use crate::codegen::riscv::machine::{
        GreedyMachineAllocationStats, MachineInst, MachineOpcode, MachineOperand, MachineReg,
        PseudoOpcode, RegClass, RvOpcode,
    };
    use crate::hir::symbol::SymbolId;

    use super::*;

    fn allocation(stats: GreedyMachineAllocationStats) -> GreedyMachineAllocation {
        GreedyMachineAllocation {
            assignments: BTreeMap::new(),
            spilled: Vec::new(),
            split_plans: Vec::new(),
            stats,
        }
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

    #[test]
    fn global_anchor_ra_gate_rejects_hidden_rematerialization_and_splitting() {
        let baseline = MachineFunction::new(SymbolId::from_raw(0), "baseline");
        let candidate = baseline.clone();
        let baseline_allocation = allocation(GreedyMachineAllocationStats::default());

        assert!(global_anchor_allocation_is_admissible(
            &candidate,
            &allocation(GreedyMachineAllocationStats::default()),
            &baseline,
            &baseline_allocation,
            8,
        ));

        let rematerialized = GreedyMachineAllocationStats {
            rematerialized_inserted: 1,
            ..GreedyMachineAllocationStats::default()
        };
        assert!(!global_anchor_allocation_is_admissible(
            &candidate,
            &allocation(rematerialized),
            &baseline,
            &baseline_allocation,
            8,
        ));

        let split = GreedyMachineAllocationStats {
            live_range_splits: 1,
            ..GreedyMachineAllocationStats::default()
        };
        assert!(!global_anchor_allocation_is_admissible(
            &candidate,
            &allocation(split),
            &baseline,
            &baseline_allocation,
            8,
        ));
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
        assert_eq!(candidate_allocation.stats.rematerialized_inserted, 0);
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
}
