use std::collections::{HashMap, HashSet};

use crate::error::CompileError;
use crate::hir::symbol::SymbolId;
use crate::hir::types::ScalarType;
use crate::mir::analysis::alias::{AliasFacts, MemoryKey};
use crate::mir::analysis::memory_effects::RegionMemoryEffects;
use crate::mir::analysis::{Cfg, NaturalLoop};
use crate::mir::core::loop_shape::LoopSimplifyForm;
use crate::mir::core::visit::{
    map_direct_global_operand_reads_in_statement, map_direct_global_operand_reads_in_terminator,
};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::counters::PassCounters;
use crate::mir::passes::framework::{
    AnalysisSnapshot, AnalysisUsage, ChangeSet, FunctionPassDriver, PassInfo,
};
use crate::mir::{
    BasicBlockId, LocalId, MirFunction, MirGlobal, MirProgram, MirType, Operand, Place, Rvalue,
    Statement,
};

pub struct LoopGlobalValueHoist;

impl MirPass for LoopGlobalValueHoist {
    fn info(&self) -> PassInfo {
        PassInfo::disabled_by(
            "global-load-hoisting",
            "STARLIGHT_DISABLE_LOOP_GLOBAL_VALUE_HOIST",
        )
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        let globals = program.globals.clone();
        FunctionPassDriver::new(
            self.info(),
            AnalysisUsage {
                alias: true,
                ..AnalysisUsage::loops()
            },
        )
        .run(program, ctx, |function, analyses, counters| {
            optimize_function(function, &globals, analyses, counters)
        })
    }
}

fn optimize_function(
    function: &mut MirFunction,
    globals: &[MirGlobal],
    analyses: &AnalysisSnapshot,
    counters: &mut PassCounters,
) -> Result<ChangeSet, CompileError> {
    let mut hoisted = 0usize;
    let mut loop_order = analyses.loops().loops.clone();
    loop_order.sort_by(|lhs, rhs| {
        rhs.blocks
            .len()
            .cmp(&lhs.blocks.len())
            .then(lhs.header.raw().cmp(&rhs.header.raw()))
    });

    for natural_loop in &loop_order {
        hoisted += hoist_loop_globals(
            function,
            globals,
            analyses.cfg(),
            natural_loop,
            analyses.alias(),
        )?;
    }
    counters.add("hoisted_globals", hoisted);
    Ok(if hoisted > 0 {
        ChangeSet::memory()
    } else {
        ChangeSet::none()
    })
}

fn hoist_loop_globals(
    function: &mut MirFunction,
    globals: &[MirGlobal],
    cfg: &Cfg,
    natural_loop: &NaturalLoop,
    alias: &AliasFacts,
) -> Result<usize, CompileError> {
    let Some(form) = LoopSimplifyForm::analyze(function, cfg, natural_loop) else {
        return Ok(0);
    };
    let loop_blocks = form.region().blocks();
    // PERF: Keep pointer provenance in the shared summary so an indirect write
    // to one proven object does not block unrelated scalar-global hoists. This
    // preserves the conv2d-1 N_eff preheader load reduction (32->29 memory ops,
    // 12->11 mulw in main) without a pass-local memory scanner.
    let effects = RegionMemoryEffects::analyze(function, alias, loop_blocks.iter().copied())
        .ok_or_else(|| CompileError::new("internal error: invalid loop global block"))?;

    let candidates = loop_scalar_global_reads(function, globals, loop_blocks, alias, &effects);
    if candidates.is_empty() {
        return Ok(0);
    }

    let mut replacements = HashMap::<SymbolId, LocalId>::new();
    let mut preheader_loads = Vec::new();
    for (symbol, scalar) in &candidates {
        let temp = function.push_named_temp(
            format!(".loop.global.{}", symbol.raw()),
            MirType::from_scalar(*scalar),
        );
        replacements.insert(*symbol, temp);
        preheader_loads.push(Statement::Assign {
            place: Place::Local(temp),
            rvalue: Rvalue::Use(copy_global(*symbol)),
        });
    }

    let preheader_block = function
        .blocks
        .get_mut(form.preheader())
        .ok_or_else(|| CompileError::new("internal error: invalid loop global preheader"))?;
    preheader_block.statements.extend(preheader_loads);

    for block_id in loop_blocks {
        let Some(block) = function.blocks.get_mut(*block_id) else {
            continue;
        };
        for statement in &mut block.statements {
            map_direct_global_operand_reads_in_statement(statement, &mut |symbol| {
                replacements.get(&symbol).copied()
            });
        }
        map_direct_global_operand_reads_in_terminator(&mut block.terminator, &mut |symbol| {
            replacements.get(&symbol).copied()
        });
    }

    Ok(candidates.len())
}

fn loop_scalar_global_reads(
    function: &mut MirFunction,
    globals: &[MirGlobal],
    loop_blocks: &HashSet<BasicBlockId>,
    alias: &AliasFacts,
    effects: &RegionMemoryEffects,
) -> Vec<(SymbolId, ScalarType)> {
    let mut candidates = Vec::<(SymbolId, ScalarType)>::new();
    for block_id in loop_blocks {
        let Some(block) = function.blocks.get_mut(*block_id) else {
            continue;
        };
        for statement in &mut block.statements {
            map_direct_global_operand_reads_in_statement(statement, &mut |symbol| {
                if let Some(scalar) = hoistable_global(symbol, globals, alias, effects) {
                    candidates.push((symbol, scalar));
                }
                None
            });
        }
        map_direct_global_operand_reads_in_terminator(&mut block.terminator, &mut |symbol| {
            if let Some(scalar) = hoistable_global(symbol, globals, alias, effects) {
                candidates.push((symbol, scalar));
            }
            None
        });
    }
    candidates.sort_by_key(|(symbol, _)| symbol.raw());
    candidates.dedup_by_key(|(symbol, _)| symbol.raw());
    candidates
}

fn hoistable_global(
    symbol: SymbolId,
    globals: &[MirGlobal],
    alias: &AliasFacts,
    effects: &RegionMemoryEffects,
) -> Option<ScalarType> {
    let global = globals
        .iter()
        .find(|global| global.symbol == symbol && global.object.is_none())?;
    let scalar = global.ty.scalar()?;
    if effects.may_clobber(alias, &MemoryKey::Global(symbol.raw())) {
        return None;
    }
    Some(scalar)
}

fn copy_global(symbol: SymbolId) -> Operand {
    Operand::Copy(Box::new(Place::Global(symbol)))
}
