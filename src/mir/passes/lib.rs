pub mod cfg;
pub mod const_fold;
pub mod dead_temp;

use crate::error::CompileError;
use crate::mir::MirProgram;

pub trait MirPass {
    fn name(&self) -> &'static str;
    fn run(&mut self, program: &mut MirProgram) -> Result<(), CompileError>;
}

pub fn run_o1_passes(program: &mut MirProgram) -> Result<(), CompileError> {
    let mut simplify_cfg = cfg::SimplifyCfg;
    simplify_cfg.run(program)?;

    let mut const_fold = const_fold::ConstFold;
    const_fold.run(program)?;

    let mut simplify_cfg = cfg::SimplifyCfg;
    simplify_cfg.run(program)?;

    let mut dead_temp = dead_temp::DeadTempElim;
    dead_temp.run(program)?;

    let mut simplify_cfg = cfg::SimplifyCfg;
    simplify_cfg.run(program)?;

    Ok(())
}
