pub mod machine;

mod asm;

use std::time::Instant;

use crate::CompileOptions;
use crate::error::CompileError;
use crate::lir::LirProgram;

use self::asm::cleanup_asm_lines;
use self::machine::{
    GlobalAddressLayout, GlobalAnchorStats, GreedyMachineAllocation, GreedyMachineAllocator,
    GreedyMachineAllocatorConfig, MachineFunction, MachineLoopCursorStats, Rv64GcTarget,
    apply_machine_register_assignments, combine_machine_producer_copies, dump_machine_function,
    eliminate_machine_loop_control_iv, emit_machine_function, finalize_machine_frame_operands,
    fold_physical_producer_copies, fold_post_schedule_physical_identities,
    forward_redundant_spill_reloads, global_align, global_bytes, hoist_machine_loop_constants,
    layout_machine_frame, localize_owned_global_addresses, lower_lir_function_to_machine,
    rotate_machine_loop_branches, schedule_machine_function, share_dominating_global_anchor,
    verify_machine_function,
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
                "machine-schedule-pre-ra\t{}\tloads_hoisted={}\tload_use_gaps_filled={}",
                function_name,
                pre_ra_schedule_stats.loads_hoisted,
                pre_ra_schedule_stats.load_use_gaps_filled,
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
        let mut global_anchor_stats = GlobalAnchorStats::default();
        let mut global_anchor_baseline = None;
        if options.optimize {
            stage_start = Instant::now();
            let (shared, baseline) = share_dominating_global_anchor(&mut machine, &global_layout);
            global_anchor_stats.add(&shared);
            let localized = localize_owned_global_addresses(&mut machine, &global_layout);
            global_anchor_stats.add(&localized);
            if let Some(mut baseline) = baseline {
                localize_owned_global_addresses(&mut baseline, &global_layout);
                global_anchor_baseline = Some(baseline);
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
        let mut global_anchor_rolled_back = false;
        if let Some(mut baseline) = global_anchor_baseline.take() {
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
        if stage_stats {
            print_machine_stage_stats(&function_name, "greedy-ra", stage_start, &machine);
        }
        if std::env::var_os("STARLIGHT_MACHINE_GLOBAL_ANCHOR_STATS").is_some() {
            eprintln!(
                "machine-global-address\t{}\tlocalized={}\tanchors={}\tdirect_folded={}\trebased={}\testimated_address_insts_saved={}\trolled_back={}\treject_unowned={}\treject_complexity={}\treject_unprofitable={}\treject_cfg={}",
                function_name,
                global_anchor_stats.localized_addresses,
                global_anchor_stats.anchors_created,
                global_anchor_stats.direct_accesses_folded,
                global_anchor_stats.rebased_addresses,
                global_anchor_stats.estimated_address_instructions_saved,
                usize::from(global_anchor_rolled_back),
                global_anchor_stats.rejected_unowned_addresses,
                global_anchor_stats.rejected_complexity,
                global_anchor_stats.rejected_unprofitable,
                global_anchor_stats.rejected_cfg,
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
                "machine-schedule\t{}\tloads_hoisted={}\tload_use_gaps_filled={}",
                function_name, schedule_stats.loads_hoisted, schedule_stats.load_use_gaps_filled,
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
                "machine-combine-physical\t{}\tphysical_producer_copies_folded={}\tframe_operands_resolved={}\tphysical_zero_stores_folded={}\tphysical_address_offsets_folded={}",
                function_name,
                physical_combine_stats.physical_producer_copies_folded,
                frame_operands_resolved,
                physical_combine_stats.physical_zero_stores_folded,
                physical_combine_stats.physical_address_offsets_folded,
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
        || candidate.stats.rematerialized_inserted > baseline.stats.rematerialized_inserted
        || candidate.stats.live_range_splits > baseline.stats.live_range_splits
        || candidate.split_plans.len() > baseline.split_plans.len()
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
    if allocation_cost_is_higher(&candidate_allocation, &baseline_allocation) {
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
    use crate::codegen::riscv::machine::target::{A0, A1, A2, INT_ALLOCATABLE_GREEDY, T6, ZERO};
    use crate::codegen::riscv::machine::{
        MachineInst, MachineOpcode, MachineOperand, MachineReg, PseudoOpcode, RegClass, RvOpcode,
    };
    use crate::hir::symbol::SymbolId;

    use super::*;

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
