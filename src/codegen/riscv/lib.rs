pub mod machine;
mod regalloc;

mod asm;
#[path = "emit/lib.rs"]
mod emit;

pub use emit::LirRiscvCodegen;
