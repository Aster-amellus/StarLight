pub mod codegen;
pub mod error;
pub mod frontend;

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
