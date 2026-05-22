use std::collections::{HashMap, HashSet};

use crate::error::CompileError;
use crate::hir::symbol::SymbolId;
use crate::hir::types::ScalarType;
use crate::mir::analysis::alias::{AliasFacts, MemoryKey};
use crate::mir::analysis::{Cfg, DominatorTree, LoopInfo, NaturalLoop};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::{
    BasicBlockId, LocalDecl, LocalId, LocalKind, MirFunction, MirGlobal, MirProgram, MirType,
    Operand, Place, Rvalue, Statement, Terminator,
};

pub struct LoopGlobalValueHoist;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct LoopGlobalHoistStats {
    hoisted_globals: usize,
}

impl MirPass for LoopGlobalValueHoist {
    fn name(&self) -> &'static str {
        "loop-global-value-hoist"
    }

    fn run(&mut self, program: &mut MirProgram) -> Result<(), CompileError> {
        optimize_program(program).map(|_| ())
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        let globals = program.globals.clone();
        let analyses = program
            .functions
            .iter()
            .map(|function| {
                let cfg = ctx.analyses.cfg(function).clone();
                let loops = ctx.analyses.loop_info(function).clone();
                let alias = ctx.analyses.alias_facts(function).clone();
                (function.symbol, cfg, loops, alias)
            })
            .collect::<Vec<_>>();

        let mut total = LoopGlobalHoistStats::default();
        for function in &mut program.functions {
            let Some((_, cfg, loops, alias)) = analyses
                .iter()
                .find(|(symbol, _, _, _)| *symbol == function.symbol)
            else {
                unreachable!("loop global analyses were built for every function");
            };
            let stats = optimize_function(function, &globals, cfg, loops, alias)?;
            total.hoisted_globals += stats.hoisted_globals;
        }
        if total.hoisted_globals > 0 {
            ctx.stats
                .inc(self.name(), "hoisted_globals", total.hoisted_globals);
        }
        Ok(PreservedAnalyses::None)
    }
}

fn optimize_program(program: &mut MirProgram) -> Result<usize, CompileError> {
    let globals = program.globals.clone();
    let mut hoisted = 0;
    for function in &mut program.functions {
        let cfg = Cfg::new(function);
        let doms = DominatorTree::new(function, &cfg);
        let loops = LoopInfo::new(function, &cfg, &doms);
        let alias = AliasFacts::new(function);
        hoisted += optimize_function(function, &globals, &cfg, &loops, &alias)?.hoisted_globals;
    }
    Ok(hoisted)
}

fn optimize_function(
    function: &mut MirFunction,
    globals: &[MirGlobal],
    cfg: &Cfg,
    loops: &LoopInfo,
    alias: &AliasFacts,
) -> Result<LoopGlobalHoistStats, CompileError> {
    let mut stats = LoopGlobalHoistStats::default();
    let mut loop_order = loops.loops.clone();
    loop_order.sort_by(|lhs, rhs| {
        rhs.blocks
            .len()
            .cmp(&lhs.blocks.len())
            .then(lhs.header.raw().cmp(&rhs.header.raw()))
    });

    for natural_loop in &loop_order {
        stats.hoisted_globals += hoist_loop_globals(function, globals, cfg, natural_loop, alias)?;
    }
    Ok(stats)
}

fn hoist_loop_globals(
    function: &mut MirFunction,
    globals: &[MirGlobal],
    cfg: &Cfg,
    natural_loop: &NaturalLoop,
    alias: &AliasFacts,
) -> Result<usize, CompileError> {
    let Some(preheader) = unique_goto_preheader(function, cfg, natural_loop)? else {
        return Ok(0);
    };
    let loop_blocks = natural_loop.blocks.iter().copied().collect::<HashSet<_>>();
    let (written_memory, has_unknown_write) = loop_written_memory(function, &loop_blocks, alias)?;
    if has_unknown_write {
        return Ok(0);
    }

    let candidates =
        loop_scalar_global_reads(function, globals, &loop_blocks, alias, &written_memory);
    if candidates.is_empty() {
        return Ok(0);
    }

    let mut replacements = HashMap::<u32, LocalId>::new();
    let mut preheader_loads = Vec::new();
    for (symbol, scalar) in &candidates {
        let temp = push_temp(function, *symbol, *scalar);
        replacements.insert(symbol.raw(), temp);
        preheader_loads.push(Statement::Assign {
            place: Place::Local(temp),
            rvalue: Rvalue::Use(copy_global(*symbol)),
        });
    }

    let preheader_block = function
        .blocks
        .get_mut(preheader)
        .ok_or_else(|| CompileError::new("internal error: invalid loop global preheader"))?;
    preheader_block.statements.extend(preheader_loads);

    for block_id in &natural_loop.blocks {
        let Some(block) = function.blocks.get_mut(*block_id) else {
            continue;
        };
        for statement in &mut block.statements {
            rewrite_statement_global_reads(statement, &replacements);
        }
        rewrite_terminator_global_reads(&mut block.terminator, &replacements);
    }

    Ok(candidates.len())
}

fn unique_goto_preheader(
    function: &MirFunction,
    cfg: &Cfg,
    natural_loop: &NaturalLoop,
) -> Result<Option<BasicBlockId>, CompileError> {
    let loop_blocks = natural_loop.blocks.iter().copied().collect::<HashSet<_>>();
    let outside_preds = cfg
        .predecessors(natural_loop.header)
        .iter()
        .copied()
        .filter(|pred| !loop_blocks.contains(pred))
        .collect::<Vec<_>>();
    let [preheader] = outside_preds.as_slice() else {
        return Ok(None);
    };
    let Some(block) = function.blocks.get(*preheader) else {
        return Ok(None);
    };
    Ok(
        matches!(block.terminator, Terminator::Goto(target) if target == natural_loop.header)
            .then_some(*preheader),
    )
}

fn loop_scalar_global_reads(
    function: &MirFunction,
    globals: &[MirGlobal],
    loop_blocks: &HashSet<BasicBlockId>,
    alias: &AliasFacts,
    written_memory: &HashSet<MemoryKey>,
) -> Vec<(SymbolId, ScalarType)> {
    let mut candidates = Vec::<(SymbolId, ScalarType)>::new();
    for block_id in loop_blocks {
        let Some(block) = function.blocks.get(*block_id) else {
            continue;
        };
        for statement in &block.statements {
            collect_statement_global_reads(
                statement,
                globals,
                alias,
                written_memory,
                &mut candidates,
            );
        }
        collect_terminator_global_reads(
            &block.terminator,
            globals,
            alias,
            written_memory,
            &mut candidates,
        );
    }
    candidates.sort_by_key(|(symbol, _)| symbol.raw());
    candidates.dedup_by_key(|(symbol, _)| symbol.raw());
    candidates
}

fn collect_statement_global_reads(
    statement: &Statement,
    globals: &[MirGlobal],
    alias: &AliasFacts,
    written_memory: &HashSet<MemoryKey>,
    out: &mut Vec<(SymbolId, ScalarType)>,
) {
    match statement {
        Statement::Assign { place, rvalue } => {
            collect_place_index_global_reads(place, globals, alias, written_memory, out);
            collect_rvalue_global_reads(rvalue, globals, alias, written_memory, out);
        }
        Statement::Store { address, value, .. } => {
            collect_operand_global_reads(address, globals, alias, written_memory, out);
            collect_operand_global_reads(value, globals, alias, written_memory, out);
        }
        Statement::ZeroInit { place, .. } => {
            collect_place_index_global_reads(place, globals, alias, written_memory, out);
        }
    }
}

fn collect_rvalue_global_reads(
    rvalue: &Rvalue,
    globals: &[MirGlobal],
    alias: &AliasFacts,
    written_memory: &HashSet<MemoryKey>,
    out: &mut Vec<(SymbolId, ScalarType)>,
) {
    match rvalue {
        Rvalue::Use(operand) => {
            collect_operand_global_reads(operand, globals, alias, written_memory, out)
        }
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => {
            collect_operand_global_reads(arg, globals, alias, written_memory, out)
        }
        Rvalue::Binary { lhs, rhs, .. } => {
            collect_operand_global_reads(lhs, globals, alias, written_memory, out);
            collect_operand_global_reads(rhs, globals, alias, written_memory, out);
        }
        Rvalue::AddressOf(place) | Rvalue::Load(place) => {
            collect_place_index_global_reads(place, globals, alias, written_memory, out);
        }
    }
}

fn collect_terminator_global_reads(
    terminator: &Terminator,
    globals: &[MirGlobal],
    alias: &AliasFacts,
    written_memory: &HashSet<MemoryKey>,
    out: &mut Vec<(SymbolId, ScalarType)>,
) {
    match terminator {
        Terminator::Goto(_) | Terminator::Unreachable | Terminator::Return(None) => {}
        Terminator::SwitchBool { discr, .. } | Terminator::Return(Some(discr)) => {
            collect_operand_global_reads(discr, globals, alias, written_memory, out);
        }
        Terminator::Call {
            args, destination, ..
        } => {
            for arg in args {
                collect_operand_global_reads(arg, globals, alias, written_memory, out);
            }
            if let Some(destination) = destination {
                collect_place_index_global_reads(destination, globals, alias, written_memory, out);
            }
        }
    }
}

fn collect_operand_global_reads(
    operand: &Operand,
    globals: &[MirGlobal],
    alias: &AliasFacts,
    written_memory: &HashSet<MemoryKey>,
    out: &mut Vec<(SymbolId, ScalarType)>,
) {
    match operand {
        Operand::Const(_) => {}
        Operand::Copy(place) | Operand::Move(place) => match place.as_ref() {
            Place::Global(symbol) => {
                if let Some(scalar) = hoistable_global(*symbol, globals, alias, written_memory) {
                    out.push((*symbol, scalar));
                }
            }
            place => collect_place_index_global_reads(place, globals, alias, written_memory, out),
        },
    }
}

fn collect_place_index_global_reads(
    place: &Place,
    globals: &[MirGlobal],
    alias: &AliasFacts,
    written_memory: &HashSet<MemoryKey>,
    out: &mut Vec<(SymbolId, ScalarType)>,
) {
    match place {
        Place::Local(_) | Place::Global(_) | Place::Deref(_) => {}
        Place::Index { base, index, .. } => {
            collect_place_index_global_reads(base, globals, alias, written_memory, out);
            collect_operand_global_reads(index, globals, alias, written_memory, out);
        }
    }
}

fn hoistable_global(
    symbol: SymbolId,
    globals: &[MirGlobal],
    alias: &AliasFacts,
    written_memory: &HashSet<MemoryKey>,
) -> Option<ScalarType> {
    let global = globals
        .iter()
        .find(|global| global.symbol == symbol && global.object.is_none())?;
    let scalar = global.ty.scalar()?;
    let place = Place::Global(symbol);
    if written_memory
        .iter()
        .any(|key| alias.key_may_alias_place(key, &place))
    {
        return None;
    }
    Some(scalar)
}

fn rewrite_statement_global_reads(statement: &mut Statement, replacements: &HashMap<u32, LocalId>) {
    match statement {
        Statement::Assign { place, rvalue } => {
            rewrite_place_index_global_reads(place, replacements);
            rewrite_rvalue_global_reads(rvalue, replacements);
        }
        Statement::Store { address, value, .. } => {
            rewrite_operand_global_reads(address, replacements);
            rewrite_operand_global_reads(value, replacements);
        }
        Statement::ZeroInit { place, .. } => rewrite_place_index_global_reads(place, replacements),
    }
}

fn rewrite_rvalue_global_reads(rvalue: &mut Rvalue, replacements: &HashMap<u32, LocalId>) {
    match rvalue {
        Rvalue::Use(operand) => rewrite_operand_global_reads(operand, replacements),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => {
            rewrite_operand_global_reads(arg, replacements)
        }
        Rvalue::Binary { lhs, rhs, .. } => {
            rewrite_operand_global_reads(lhs, replacements);
            rewrite_operand_global_reads(rhs, replacements);
        }
        Rvalue::AddressOf(place) | Rvalue::Load(place) => {
            rewrite_place_index_global_reads(place, replacements);
        }
    }
}

fn rewrite_terminator_global_reads(
    terminator: &mut Terminator,
    replacements: &HashMap<u32, LocalId>,
) {
    match terminator {
        Terminator::Goto(_) | Terminator::Unreachable | Terminator::Return(None) => {}
        Terminator::SwitchBool { discr, .. } | Terminator::Return(Some(discr)) => {
            rewrite_operand_global_reads(discr, replacements);
        }
        Terminator::Call {
            args, destination, ..
        } => {
            for arg in args {
                rewrite_operand_global_reads(arg, replacements);
            }
            if let Some(destination) = destination {
                rewrite_place_index_global_reads(destination, replacements);
            }
        }
    }
}

fn rewrite_operand_global_reads(operand: &mut Operand, replacements: &HashMap<u32, LocalId>) {
    match operand {
        Operand::Const(_) => {}
        Operand::Copy(place) | Operand::Move(place) => match place.as_mut() {
            Place::Global(symbol) => {
                if let Some(local) = replacements.get(&symbol.raw()).copied() {
                    **place = Place::Local(local);
                }
            }
            place => rewrite_place_index_global_reads(place, replacements),
        },
    }
}

fn rewrite_place_index_global_reads(place: &mut Place, replacements: &HashMap<u32, LocalId>) {
    match place {
        Place::Local(_) | Place::Global(_) | Place::Deref(_) => {}
        Place::Index { base, index, .. } => {
            rewrite_place_index_global_reads(base, replacements);
            rewrite_operand_global_reads(index, replacements);
        }
    }
}

fn push_temp(function: &mut MirFunction, symbol: SymbolId, scalar: ScalarType) -> LocalId {
    function.locals.push(LocalDecl {
        name: Some(format!(".loop.global.{}", symbol.raw())),
        ty: match scalar {
            ScalarType::I32 => MirType::I32,
            ScalarType::F32 => MirType::F32,
        },
        object: None,
        kind: LocalKind::Temp,
    })
}

fn copy_global(symbol: SymbolId) -> Operand {
    Operand::Copy(Box::new(Place::Global(symbol)))
}

fn loop_written_memory(
    function: &MirFunction,
    loop_blocks: &HashSet<BasicBlockId>,
    alias: &AliasFacts,
) -> Result<(HashSet<MemoryKey>, bool), CompileError> {
    let mut written = HashSet::new();
    let mut has_unknown = false;
    for block_id in loop_blocks {
        let block = function
            .blocks
            .get(*block_id)
            .ok_or_else(|| CompileError::new("internal error: invalid loop global block"))?;
        for statement in &block.statements {
            match statement {
                Statement::Assign { place, .. } | Statement::ZeroInit { place, .. } => {
                    if let Some(key) = alias.precise_place_key(place) {
                        written.insert(key);
                    } else if let Some(key) = alias.exact_place_key(place) {
                        written.insert(key);
                    } else if place_may_write_memory(function, place) {
                        has_unknown = true;
                    }
                }
                Statement::Store { address, .. } => {
                    if let Some(key) = alias.precise_address_key(address) {
                        written.insert(key);
                    } else {
                        has_unknown = true;
                    }
                }
            }
        }
        if matches!(block.terminator, Terminator::Call { .. }) {
            has_unknown = true;
        }
    }
    Ok((written, has_unknown))
}

fn place_may_write_memory(function: &MirFunction, place: &Place) -> bool {
    match place {
        Place::Local(local) => function
            .locals
            .get(*local)
            .is_none_or(|decl| decl.object.is_some()),
        Place::Global(_) | Place::Deref(_) | Place::Index { .. } => true,
    }
}
