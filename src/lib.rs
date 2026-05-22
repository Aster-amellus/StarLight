#![cfg_attr(test, allow(clippy::expect_used, clippy::unwrap_used))]

pub mod codegen;
pub mod collection;
pub mod error;
pub mod frontend;
#[path = "hir/lib.rs"]
pub mod hir;
#[path = "lir/lib.rs"]
pub mod lir;
#[path = "mir/lib.rs"]
pub mod mir;
#[path = "ssa/lib.rs"]
pub mod ssa;

use error::CompileError;
use frontend::parser::Parser;

#[derive(Debug, Clone, Copy, Default)]
pub struct CompileOptions {
    pub optimize: bool,
}

#[derive(Debug, Clone, Default)]
pub struct CompilerDebugOptions {
    pub mir: mir::MirPassDebugOptions,
}

pub fn compile_to_asm(source: &str, options: CompileOptions) -> Result<String, CompileError> {
    let debug = CompilerDebugOptions::default();
    compile_to_asm_with_debug(source, options, &debug)
}

pub fn compile_to_asm_with_debug(
    source: &str,
    options: CompileOptions,
    debug: &CompilerDebugOptions,
) -> Result<String, CompileError> {
    let program = build_lir_with_debug(source, options, debug)?;
    codegen::riscv::emit_program(&program, options)
}

pub fn build_typed_hir(source: &str) -> Result<hir::HirProgram, CompileError> {
    let mut parser = Parser::new(source)?;
    let program = parser.parse_program()?;
    hir::build_typed_hir(&program)
}

pub fn compile_to_hir_dump(source: &str) -> Result<String, CompileError> {
    let program = build_typed_hir(source)?;
    Ok(hir::dump_hir(&program))
}

pub fn build_mir(source: &str) -> Result<mir::MirProgram, CompileError> {
    let program = build_typed_hir(source)?;
    mir::build_mir(&program)
}

pub fn compile_to_mir_dump(source: &str) -> Result<String, CompileError> {
    let program = build_mir(source)?;
    Ok(mir::dump_mir(&program))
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
    let mut program = build_mir(source)?;
    if options.optimize {
        mir::run_o1_passes_with_debug(&mut program, debug.mir.clone())?;
    }
    Ok(mir::dump_mir(&program))
}

pub fn build_ssa(source: &str) -> Result<ssa::SsaProgram, CompileError> {
    build_ssa_with_options(source, CompileOptions::default())
}

pub fn build_ssa_with_options(
    source: &str,
    options: CompileOptions,
) -> Result<ssa::SsaProgram, CompileError> {
    let debug = CompilerDebugOptions::default();
    build_ssa_with_debug(source, options, &debug)
}

pub fn build_ssa_with_debug(
    source: &str,
    options: CompileOptions,
    debug: &CompilerDebugOptions,
) -> Result<ssa::SsaProgram, CompileError> {
    let mut program = build_mir(source)?;
    if options.optimize {
        mir::run_o1_passes_with_debug(&mut program, debug.mir.clone())?;
    }
    let mut program = ssa::build_ssa(&program)?;
    if options.optimize {
        ssa::optimize_ssa(&mut program);
    }
    Ok(program)
}

pub fn compile_to_ssa_dump(source: &str) -> Result<String, CompileError> {
    compile_to_ssa_dump_with_options(source, CompileOptions::default())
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
    let program = build_ssa_with_debug(source, options, debug)?;
    Ok(ssa::dump_ssa(&program))
}

pub fn build_lir(source: &str, options: CompileOptions) -> Result<lir::LirProgram, CompileError> {
    let debug = CompilerDebugOptions::default();
    build_lir_with_debug(source, options, &debug)
}

pub fn build_lir_with_debug(
    source: &str,
    options: CompileOptions,
    debug: &CompilerDebugOptions,
) -> Result<lir::LirProgram, CompileError> {
    let mut mir_program = build_mir(source)?;
    if options.optimize {
        mir::run_o1_passes_with_debug(&mut mir_program, debug.mir.clone())?;
    }
    mir::lower_large_zero_inits(&mut mir_program)?;
    let mut lir_program = lir::lower_mir_to_lir(&mir_program)?;
    if options.optimize {
        if std::env::var_os("STARLIGHT_DISABLE_SSA_LIR").is_some() {
            lir::run_lir_cleanup(&mut lir_program)?;
            return Ok(lir_program);
        }
        let force_ssa_lir = std::env::var_os("STARLIGHT_FORCE_SSA_LIR").is_some();
        let mut ssa_program = ssa::build_ssa(&mir_program)?;
        ssa::optimize_ssa(&mut ssa_program);
        let mut ssa_lir_program = lir::lower_ssa_to_lir(&mir_program, &ssa_program)?;
        lir::run_lir_cleanup(&mut lir_program)?;
        lir::run_lir_cleanup(&mut ssa_lir_program)?;
        let print_ssa_lir_stats = std::env::var_os("STARLIGHT_SSA_LIR_STATS").is_some();
        let function_names = if print_ssa_lir_stats {
            lir_program
                .functions
                .iter()
                .map(|function| {
                    lir_program
                        .symbols
                        .get(function.symbol)
                        .map(|symbol| symbol.name.clone())
                        .unwrap_or_else(|| format!("#{}", function.symbol.raw()))
                })
                .collect::<Vec<_>>()
        } else {
            Vec::new()
        };
        for (index, ((target, source), ssa_function)) in lir_program
            .functions
            .iter_mut()
            .zip(ssa_lir_program.functions)
            .zip(ssa_program.functions.iter())
            .enumerate()
        {
            let estimate = lir::estimate_ssa_lir_profitability(ssa_function);
            let selection = estimate.select_with_lir_cost(target, &source);
            let use_ssa = force_ssa_lir || selection.uses_ssa();
            if print_ssa_lir_stats {
                eprintln!(
                    "ssa-lir-select\t{}\tmode={}\tselected={}\tauto_selected={}\tdirect_cost={}\tssa_cost={}\tpressure_penalty={}\tblocks={}\tphis={}\tphi_copies={}\tloop_phi_copies={}\tedge_copy_cost={}",
                    function_names
                        .get(index)
                        .map(String::as_str)
                        .unwrap_or("<unknown>"),
                    if force_ssa_lir { "force-ssa" } else { "auto" },
                    if use_ssa { "ssa" } else { "direct" },
                    selection.selected.as_str(),
                    selection.direct_cost,
                    selection.ssa_cost,
                    selection.pressure_penalty,
                    estimate.block_count,
                    estimate.phi_count,
                    estimate.phi_copy_count,
                    estimate.loop_phi_copy_count,
                    estimate.estimated_edge_copy_cost,
                );
            }
            if use_ssa {
                *target = source;
            }
        }
    }
    Ok(lir_program)
}

pub fn build_lir_via_ssa(
    source: &str,
    options: CompileOptions,
) -> Result<lir::LirProgram, CompileError> {
    let debug = CompilerDebugOptions::default();
    build_lir_via_ssa_with_debug(source, options, &debug)
}

pub fn build_lir_via_ssa_with_debug(
    source: &str,
    options: CompileOptions,
    debug: &CompilerDebugOptions,
) -> Result<lir::LirProgram, CompileError> {
    let mut program = build_mir(source)?;
    if options.optimize {
        mir::run_o1_passes_with_debug(&mut program, debug.mir.clone())?;
    }
    mir::lower_large_zero_inits(&mut program)?;
    let mut ssa_program = ssa::build_ssa(&program)?;
    if options.optimize {
        ssa::optimize_ssa(&mut ssa_program);
    }
    let mut program = lir::lower_ssa_to_lir(&program, &ssa_program)?;
    if options.optimize {
        lir::run_lir_cleanup(&mut program)?;
    }
    Ok(program)
}

pub fn compile_to_lir_dump(source: &str, options: CompileOptions) -> Result<String, CompileError> {
    let debug = CompilerDebugOptions::default();
    compile_to_lir_dump_with_debug(source, options, &debug)
}

pub fn compile_to_lir_dump_with_debug(
    source: &str,
    options: CompileOptions,
    debug: &CompilerDebugOptions,
) -> Result<String, CompileError> {
    let program = build_lir_with_debug(source, options, debug)?;
    Ok(lir::dump_lir(&program))
}

pub fn compile_to_lir_dump_via_ssa(
    source: &str,
    options: CompileOptions,
) -> Result<String, CompileError> {
    let debug = CompilerDebugOptions::default();
    let program = build_lir_via_ssa_with_debug(source, options, &debug)?;
    Ok(lir::dump_lir(&program))
}
