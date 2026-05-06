use crate::error::CompileError;
use crate::mir::MirProgram;
use crate::mir::passes::MirPass;

pub struct ConstFold;

impl MirPass for ConstFold {
    fn name(&self) -> &'static str {
        "const-fold"
    }

    fn run(&mut self, _program: &mut MirProgram) -> Result<(), CompileError> {
        Ok(())
    }
}
