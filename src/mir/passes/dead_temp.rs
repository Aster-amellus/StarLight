use crate::error::CompileError;
use crate::mir::MirProgram;
use crate::mir::passes::MirPass;

pub struct DeadTempElim;

impl MirPass for DeadTempElim {
    fn name(&self) -> &'static str {
        "dead-temp-elim"
    }

    fn run(&mut self, _program: &mut MirProgram) -> Result<(), CompileError> {
        Ok(())
    }
}
