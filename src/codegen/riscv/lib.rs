pub mod machine;

mod asm;

use crate::CompileOptions;
use crate::error::CompileError;
use crate::lir::LirProgram;

use self::asm::cleanup_asm_lines;
use self::machine::{
    GreedyMachineAllocator, GreedyMachineAllocatorConfig, Rv64GcTarget,
    apply_machine_register_assignments, compress_machine_inst, dump_machine_function,
    emit_machine_function, lower_lir_function_to_machine, verify_machine_function,
};

pub fn emit_program(
    program: &LirProgram,
    _options: CompileOptions,
) -> Result<String, CompileError> {
    let mut out = Vec::new();
    out.push("\t.option norelax".to_string());
    out.push("\t.text".to_string());
    for function in &program.functions {
        let mut machine = lower_lir_function_to_machine(&program.symbols, function)?;
        verify_machine_function(&machine)?;
        let allocator = GreedyMachineAllocator::new(
            Rv64GcTarget::default(),
            GreedyMachineAllocatorConfig::default(),
        );
        let allocation = allocator.allocate_in_place(&mut machine);
        if std::env::var_os("STARLIGHT_MACHINE_GREEDY_DUMP").is_some() {
            eprintln!("{}", dump_machine_function(&machine));
            eprintln!("assignments:");
            for (raw, reg) in &allocation.assignments {
                eprintln!("  %{raw} -> {}", reg.name());
            }
        }
        if std::env::var_os("STARLIGHT_MACHINE_GREEDY_STATS").is_some() {
            eprintln!(
                "machine-greedy\t{}\tallocated={}\tspilled={}\trewrites={}\treloads={}\tstores={}\tcompact={}",
                function_name(program, function.symbol)?,
                allocation.stats.allocated,
                allocation.stats.spilled,
                allocation.stats.rewrite_rounds,
                allocation.stats.reloads_inserted,
                allocation.stats.spill_stores_inserted,
                allocation.stats.compact_gpr_assignments,
            );
        }
        if !allocation.spilled.is_empty() {
            return Err(CompileError::new(format!(
                "machine greedy register allocation for {} left {} spilled intervals",
                function_name(program, function.symbol)?,
                allocation.spilled.len()
            )));
        }
        apply_machine_register_assignments(&mut machine, &allocation.assignments);
        compress_machine_function(&mut machine);
        verify_machine_function(&machine)?;
        out.extend(emit_machine_function(&machine, &program.symbols)?);
    }
    emit_globals(program, &mut out)?;
    Ok(cleanup_asm_lines(out).join("\n") + "\n")
}

fn compress_machine_function(function: &mut machine::MachineFunction) {
    for (_, block) in function.blocks.iter_mut() {
        for inst in &mut block.insts {
            compress_machine_inst(inst);
        }
    }
}

fn emit_globals(program: &LirProgram, out: &mut Vec<String>) -> Result<(), CompileError> {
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
            let bytes = global
                .object
                .as_ref()
                .map(|object| object.element_count() as i64 * 4)
                .unwrap_or(4);
            out.push(format!("\t.globl {name}"));
            out.push(format!("\t.p2align {}", if bytes >= 8 { 3 } else { 2 }));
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
            let bytes = global
                .object
                .as_ref()
                .map(|object| object.element_count() as i64 * 4)
                .unwrap_or(4);
            out.push(format!("\t.globl {name}"));
            out.push(format!("\t.p2align {}", if bytes >= 8 { 3 } else { 2 }));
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
