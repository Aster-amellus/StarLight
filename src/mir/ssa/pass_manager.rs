use std::time::Instant;

use crate::error::CompileError;
use crate::mir::pass_manager::PassStats;
use crate::mir::ssa::{MirSsaProgram, verify_mir_ssa_program};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SsaPassInfo {
    pub name: &'static str,
}

impl SsaPassInfo {
    pub const fn new(name: &'static str) -> Self {
        Self { name }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SsaPassResult {
    pub changed: bool,
}

impl SsaPassResult {
    pub const fn changed(changed: bool) -> Self {
        Self { changed }
    }
}

#[derive(Debug, Clone, Default)]
pub struct MirSsaPassDebugOptions {
    pub verify_each: bool,
    pub print_pass_stats: bool,
    pub time_passes: bool,
}

#[derive(Debug, Clone, Default)]
pub struct MirSsaPassContext {
    pub debug: MirSsaPassDebugOptions,
    pub stats: SsaPassStats,
}

impl MirSsaPassContext {
    pub fn new(debug: MirSsaPassDebugOptions) -> Self {
        Self {
            debug,
            ..Self::default()
        }
    }
}

pub type SsaPassStats = PassStats;

pub trait MirSsaPass {
    fn info(&self) -> SsaPassInfo;

    fn run_with_context(
        &mut self,
        program: &mut MirSsaProgram,
        ctx: &mut MirSsaPassContext,
    ) -> Result<SsaPassResult, CompileError>;
}

pub fn run_ssa_pipeline(
    program: &mut MirSsaProgram,
    passes: &mut [Box<dyn MirSsaPass>],
    ctx: &mut MirSsaPassContext,
) -> Result<(), CompileError> {
    for pass in passes {
        run_one_ssa_pass(program, pass.as_mut(), ctx)?;
    }

    if ctx.debug.print_pass_stats || ctx.debug.time_passes {
        ctx.stats
            .print_named_to_stderr("ssa-pass-stats", ctx.debug.time_passes);
    }

    Ok(())
}

pub(crate) fn run_one_ssa_pass(
    program: &mut MirSsaProgram,
    pass: &mut dyn MirSsaPass,
    ctx: &mut MirSsaPassContext,
) -> Result<SsaPassResult, CompileError> {
    let info = pass.info();
    let start = Instant::now();
    let result = pass.run_with_context(program, ctx)?;
    ctx.stats.record_run(info.name, start.elapsed());

    if ctx.debug.verify_each {
        verify_mir_ssa_program(program)
            .map_err(|err| CompileError::new(format!("{err} after SSA pass {}", info.name)))?;
    }

    Ok(result)
}
