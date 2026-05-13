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

use codegen::riscv::{LirRiscvCodegen, MirRiscvCodegen};
use error::CompileError;
use frontend::parser::Parser;

#[derive(Debug, Clone, Copy, Default)]
pub struct CompileOptions {
    pub optimize: bool,
}

pub fn compile_to_asm(source: &str, options: CompileOptions) -> Result<String, CompileError> {
    let program = build_lir(source, options)?;
    LirRiscvCodegen::new(options).emit_program(&program)
}

pub fn compile_to_asm_via_mir(
    source: &str,
    options: CompileOptions,
) -> Result<String, CompileError> {
    let mut program = build_mir(source)?;
    if options.optimize {
        mir::run_o1_passes(&mut program)?;
    }
    MirRiscvCodegen::new(options).emit_program(&program)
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

pub fn build_ssa(source: &str) -> Result<ssa::SsaProgram, CompileError> {
    build_ssa_with_options(source, CompileOptions::default())
}

pub fn build_ssa_with_options(
    source: &str,
    options: CompileOptions,
) -> Result<ssa::SsaProgram, CompileError> {
    let mut program = build_mir(source)?;
    if options.optimize {
        mir::run_o1_passes(&mut program)?;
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
    let program = build_ssa_with_options(source, options)?;
    Ok(ssa::dump_ssa(&program))
}

pub fn build_lir(source: &str, options: CompileOptions) -> Result<lir::LirProgram, CompileError> {
    let mut mir_program = build_mir(source)?;
    if options.optimize {
        mir::run_o1_passes(&mut mir_program)?;
    }
    let mut lir_program = lir::lower_mir_to_lir(&mir_program)?;
    if options.optimize {
        let mut ssa_program = ssa::build_ssa(&mir_program)?;
        ssa::optimize_ssa(&mut ssa_program);
        let mut ssa_lir_program = lir::lower_ssa_to_lir(&mir_program, &ssa_program)?;
        lir::run_lir_cleanup(&mut lir_program)?;
        lir::run_lir_cleanup(&mut ssa_lir_program)?;
        for ((target, source), ssa_function) in lir_program
            .functions
            .iter_mut()
            .zip(ssa_lir_program.functions)
            .zip(ssa_program.functions.iter())
        {
            if lir::estimate_ssa_lir_profitability(ssa_function)
                .should_lower_via_ssa_with_lir_cost(target, &source)
            {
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
    let mut program = build_mir(source)?;
    if options.optimize {
        mir::run_o1_passes(&mut program)?;
    }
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
    let program = build_lir(source, options)?;
    Ok(lir::dump_lir(&program))
}

pub fn compile_to_lir_dump_via_ssa(
    source: &str,
    options: CompileOptions,
) -> Result<String, CompileError> {
    let program = build_lir_via_ssa(source, options)?;
    Ok(lir::dump_lir(&program))
}
