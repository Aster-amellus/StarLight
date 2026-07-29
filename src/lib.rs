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

use error::CompileError;
use frontend::parser::Parser;

#[derive(Debug, Clone, Copy, Default)]
pub struct CompileOptions {
    pub optimize: bool,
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
    if debug.mir.verify_each {
        mir::verify_mir_program(&program)?;
    }
    if options.optimize {
        mir::run_o1_passes_with_debug(&mut program, debug.mir.clone())?;
    }
    Ok(mir::dump_mir(&program))
}

pub fn build_ssa(source: &str) -> Result<mir::ssa::MirSsaProgram, CompileError> {
    build_ssa_with_options(source, CompileOptions::default())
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
    let mut program = build_mir(source)?;
    if debug.mir.verify_each {
        mir::verify_mir_program(&program)?;
    }
    if options.optimize {
        mir::run_o1_passes_with_debug(&mut program, debug.mir.clone())?;
    } else {
        mir::run_required_pre_ssa_lowering(&mut program)?;
        if debug.mir.verify_each {
            mir::verify_mir_program(&program)?;
        }
    }
    let mut program = mir::ssa::build_ssa(&program)?;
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
    Ok(mir::ssa::dump_ssa(&program))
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
    let mut ssa_program = build_ssa_with_debug(source, options, debug)?;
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
