pub mod codegen;
pub mod collection;
pub mod error;
pub mod frontend;
#[path = "hir/lib.rs"]
pub mod hir;

use codegen::riscv::RiscvCodegen;
use error::CompileError;
use frontend::parser::Parser;

#[derive(Debug, Clone, Copy, Default)]
pub struct CompileOptions {
    pub optimize: bool,
}

pub fn compile_to_asm(source: &str, options: CompileOptions) -> Result<String, CompileError> {
    let mut parser = Parser::new(source)?;
    let program = parser.parse_program()?;
    RiscvCodegen::new(options).emit_program(&program)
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
