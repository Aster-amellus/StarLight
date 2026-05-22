use std::collections::{HashMap, HashSet};

use crate::error::CompileError;
use crate::hir::types::ScalarType;
use crate::mir::analysis::alias::{AliasFacts, MemoryKey};
use crate::mir::analysis::{Cfg, DominatorTree, LoopInfo, NaturalLoop};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::{
    BasicBlockId, LocalId, LocalKind, MirBinaryOp, MirFunction, MirProgram, Operand, Place, Rvalue,
    Statement, Terminator,
};

pub struct LicmLite;

struct HoistContext<'a> {
    def_counts: &'a HashMap<LocalId, usize>,
    outside_uses: &'a HashSet<LocalId>,
    doms: &'a DominatorTree,
    exit_successors: &'a [BasicBlockId],
    latch: BasicBlockId,
    can_hoist_loads: bool,
    alias: &'a AliasFacts,
    written_memory: &'a HashSet<MemoryKey>,
    has_unknown_write: bool,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct LicmStats {
    hoisted_statements: usize,
}

impl MirPass for LicmLite {
    fn name(&self) -> &'static str {
        "licm-lite"
    }

    fn run(&mut self, program: &mut MirProgram) -> Result<(), CompileError> {
        for function in &mut program.functions {
            optimize_function(function)?;
        }
        Ok(())
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        let analyses = program
            .functions
            .iter()
            .map(|function| {
                let cfg = ctx.analyses.cfg(function).clone();
                let doms = ctx.analyses.dominator_tree(function).clone();
                let loops = ctx.analyses.loop_info(function).clone();
                let alias = ctx.analyses.alias_facts(function).clone();
                (function.symbol, cfg, doms, loops, alias)
            })
            .collect::<Vec<_>>();

        let mut total = LicmStats::default();
        for function in &mut program.functions {
            let Some((_, cfg, doms, loops, alias)) = analyses
                .iter()
                .find(|(symbol, _, _, _, _)| *symbol == function.symbol)
            else {
                unreachable!("licm analyses were built for every function");
            };
            let stats = optimize_function_with_analyses(function, cfg, doms, loops, alias)?;
            total.hoisted_statements += stats.hoisted_statements;
        }
        if total.hoisted_statements > 0 {
            ctx.stats
                .inc(self.name(), "hoisted_statements", total.hoisted_statements);
        }
        Ok(PreservedAnalyses::None)
    }
}

fn optimize_function(function: &mut MirFunction) -> Result<(), CompileError> {
    let cfg = Cfg::new(function);
    let doms = DominatorTree::new(function, &cfg);
    let loops = LoopInfo::new(function, &cfg, &doms);
    let alias = AliasFacts::new(function);

    optimize_function_with_analyses(function, &cfg, &doms, &loops, &alias)?;
    Ok(())
}

fn optimize_function_with_analyses(
    function: &mut MirFunction,
    cfg: &Cfg,
    doms: &DominatorTree,
    loops: &LoopInfo,
    alias: &AliasFacts,
) -> Result<LicmStats, CompileError> {
    let mut stats = LicmStats::default();
    for natural_loop in &loops.loops {
        stats.hoisted_statements += hoist_loop(function, cfg, doms, natural_loop, alias)?;
    }
    Ok(stats)
}

fn hoist_loop(
    function: &mut MirFunction,
    cfg: &Cfg,
    doms: &DominatorTree,
    natural_loop: &NaturalLoop,
    alias: &AliasFacts,
) -> Result<usize, CompileError> {
    let Some(preheader) = unique_goto_preheader(function, cfg, natural_loop)? else {
        return Ok(0);
    };

    let loop_blocks = natural_loop.blocks.iter().copied().collect::<HashSet<_>>();
    let def_counts = loop_local_def_counts(function, &loop_blocks)?;
    let outside_uses = outside_local_uses(function, &loop_blocks);
    let can_hoist_loads = loop_is_read_only(function, &loop_blocks)?;
    let (written_memory, has_unknown_write) = loop_written_memory(function, &loop_blocks, alias)?;
    let exit_successors = loop_exit_successors(cfg, &loop_blocks);
    let hoist_context = HoistContext {
        def_counts: &def_counts,
        outside_uses: &outside_uses,
        doms,
        exit_successors: &exit_successors,
        latch: natural_loop.latch,
        can_hoist_loads,
        alias,
        written_memory: &written_memory,
        has_unknown_write,
    };
    let mut by_block = HashMap::<u32, Vec<usize>>::new();
    let mut hoisted = Vec::new();

    for block_id in &natural_loop.blocks {
        let Some(block) = function.blocks.get(*block_id) else {
            continue;
        };
        for (index, statement) in block.statements.iter().enumerate() {
            if is_hoistable_statement(function, *block_id, statement, &hoist_context) {
                by_block.entry(block_id.raw()).or_default().push(index);
                hoisted.push(statement.clone());
            }
        }
    }

    if hoisted.is_empty() {
        return Ok(0);
    }

    let hoisted_count = hoisted.len();
    for block_id in natural_loop.blocks.iter().rev() {
        let Some(indices) = by_block.get_mut(&block_id.raw()) else {
            continue;
        };
        indices.sort_unstable();
        let Some(block) = function.blocks.get_mut(*block_id) else {
            continue;
        };
        for index in indices.iter().rev() {
            block.statements.remove(*index);
        }
    }

    let preheader_block = function
        .blocks
        .get_mut(preheader)
        .ok_or_else(|| CompileError::new("internal error: invalid LICM preheader"))?;
    preheader_block.statements.extend(hoisted);
    Ok(hoisted_count)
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

fn loop_local_def_counts(
    function: &MirFunction,
    loop_blocks: &HashSet<BasicBlockId>,
) -> Result<HashMap<LocalId, usize>, CompileError> {
    let mut counts = HashMap::new();
    for block_id in loop_blocks {
        let block = function
            .blocks
            .get(*block_id)
            .ok_or_else(|| CompileError::new("internal error: invalid LICM loop block"))?;
        for statement in &block.statements {
            match statement {
                Statement::Assign { place, .. } | Statement::ZeroInit { place, .. } => {
                    count_place_definition(place, &mut counts);
                }
                Statement::Store { .. } => {}
            }
        }
        if let Terminator::Call {
            destination: Some(destination),
            ..
        } = &block.terminator
        {
            count_place_definition(destination, &mut counts);
        }
    }
    Ok(counts)
}

fn loop_is_read_only(
    function: &MirFunction,
    loop_blocks: &HashSet<BasicBlockId>,
) -> Result<bool, CompileError> {
    for block_id in loop_blocks {
        let block = function
            .blocks
            .get(*block_id)
            .ok_or_else(|| CompileError::new("internal error: invalid LICM loop block"))?;
        for statement in &block.statements {
            match statement {
                Statement::Assign {
                    place: Place::Local(local),
                    ..
                } => {
                    let Some(local) = function.locals.get(*local) else {
                        return Err(CompileError::new("internal error: invalid LICM local"));
                    };
                    if local.object.is_some() {
                        return Ok(false);
                    }
                }
                Statement::Assign { .. } | Statement::Store { .. } | Statement::ZeroInit { .. } => {
                    return Ok(false);
                }
            }
        }
        if matches!(block.terminator, Terminator::Call { .. }) {
            return Ok(false);
        }
    }
    Ok(true)
}

fn count_place_definition(place: &Place, counts: &mut HashMap<LocalId, usize>) {
    match place {
        Place::Local(local) => {
            *counts.entry(*local).or_insert(0) += 1;
        }
        Place::Index { base, .. } => {
            count_place_definition(base, counts);
        }
        Place::Global(_) | Place::Deref(_) => {}
    }
}

fn outside_local_uses(
    function: &MirFunction,
    loop_blocks: &HashSet<BasicBlockId>,
) -> HashSet<LocalId> {
    let mut uses = HashSet::new();
    for (block_id, block) in function.blocks.iter() {
        if loop_blocks.contains(&block_id) {
            continue;
        }
        for statement in &block.statements {
            collect_statement_uses(statement, &mut uses);
        }
        collect_terminator_uses(&block.terminator, &mut uses);
    }
    uses
}

fn loop_exit_successors(cfg: &Cfg, loop_blocks: &HashSet<BasicBlockId>) -> Vec<BasicBlockId> {
    let mut exits = Vec::new();
    for block in loop_blocks {
        for successor in cfg.successors(*block) {
            if !loop_blocks.contains(successor) && !exits.contains(successor) {
                exits.push(*successor);
            }
        }
    }
    exits
}

fn is_hoistable_statement(
    function: &MirFunction,
    block_id: BasicBlockId,
    statement: &Statement,
    context: &HoistContext<'_>,
) -> bool {
    let Statement::Assign {
        place: Place::Local(dst),
        rvalue,
    } = statement
    else {
        return false;
    };
    let Some(local) = function.locals.get(*dst) else {
        return false;
    };
    if local.kind != LocalKind::Temp || local.object.is_some() {
        return false;
    }
    if context.def_counts.get(dst).copied().unwrap_or(0) != 1 {
        return false;
    }
    let block_dominates_exits = context
        .exit_successors
        .iter()
        .all(|exit| context.doms.dominates(block_id, *exit));
    if context.outside_uses.contains(dst) && !block_dominates_exits {
        return false;
    }
    if matches!(rvalue, Rvalue::Load(_))
        && (!block_dominates_exits || !context.doms.dominates(block_id, context.latch))
    {
        return false;
    }
    if let Rvalue::Load(_) = rvalue {
        return rvalue_is_loop_invariant_load(
            rvalue,
            context.def_counts,
            context.alias,
            context.written_memory,
            context.has_unknown_write,
        );
    }
    rvalue_is_loop_invariant(rvalue, context.def_counts, context.can_hoist_loads)
}

fn rvalue_is_loop_invariant(
    rvalue: &Rvalue,
    def_counts: &HashMap<LocalId, usize>,
    can_hoist_loads: bool,
) -> bool {
    match rvalue {
        Rvalue::Use(operand) => operand_is_loop_invariant(operand, def_counts),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => {
            operand_is_loop_invariant(arg, def_counts)
        }
        Rvalue::Binary { op, lhs, rhs, ty } => {
            is_safe_hoist_binary(*op, *ty)
                && operand_is_loop_invariant(lhs, def_counts)
                && operand_is_loop_invariant(rhs, def_counts)
        }
        Rvalue::Load(place) => can_hoist_loads && load_place_is_loop_invariant(place, def_counts),
        Rvalue::AddressOf(place) => address_of_place_is_loop_invariant(place, def_counts),
    }
}

fn is_safe_hoist_binary(op: MirBinaryOp, ty: ScalarType) -> bool {
    !matches!((op, ty), (MirBinaryOp::Div | MirBinaryOp::Rem, _))
}

fn operand_is_loop_invariant(operand: &Operand, def_counts: &HashMap<LocalId, usize>) -> bool {
    match operand {
        Operand::Const(_) => true,
        Operand::Copy(place) | Operand::Move(place) => place_is_loop_invariant(place, def_counts),
    }
}

fn place_is_loop_invariant(place: &Place, def_counts: &HashMap<LocalId, usize>) -> bool {
    match place {
        Place::Local(local) => !def_counts.contains_key(local),
        Place::Global(_) | Place::Deref(_) | Place::Index { .. } => false,
    }
}

fn address_of_place_is_loop_invariant(place: &Place, def_counts: &HashMap<LocalId, usize>) -> bool {
    match place {
        Place::Local(local) => !def_counts.contains_key(local),
        Place::Global(_) => true,
        Place::Deref(local) => !def_counts.contains_key(local),
        Place::Index { base, index, .. } => {
            address_of_place_is_loop_invariant(base, def_counts)
                && operand_is_loop_invariant(index, def_counts)
        }
    }
}

fn load_place_is_loop_invariant(place: &Place, def_counts: &HashMap<LocalId, usize>) -> bool {
    match place {
        Place::Local(local) | Place::Deref(local) => !def_counts.contains_key(local),
        Place::Global(_) => true,
        Place::Index { base, index, .. } => {
            load_place_is_loop_invariant(base, def_counts)
                && operand_is_loop_invariant(index, def_counts)
        }
    }
}

fn rvalue_is_loop_invariant_load(
    rvalue: &Rvalue,
    def_counts: &HashMap<LocalId, usize>,
    alias: &AliasFacts,
    written_memory: &HashSet<MemoryKey>,
    has_unknown_write: bool,
) -> bool {
    let Rvalue::Load(place) = rvalue else {
        return false;
    };
    load_place_not_aliased(place, def_counts, alias, written_memory, has_unknown_write)
}

fn load_place_not_aliased(
    place: &Place,
    def_counts: &HashMap<LocalId, usize>,
    alias: &AliasFacts,
    written_memory: &HashSet<MemoryKey>,
    has_unknown_write: bool,
) -> bool {
    if has_unknown_write {
        return false;
    }
    if written_memory
        .iter()
        .any(|key| alias.key_may_alias_place(key, place))
    {
        return false;
    }
    match place {
        Place::Local(local) | Place::Deref(local) => !def_counts.contains_key(local),
        Place::Global(_) => true,
        Place::Index { base, index, .. } => {
            load_place_not_aliased(base, def_counts, alias, written_memory, has_unknown_write)
                && operand_is_loop_invariant(index, def_counts)
        }
    }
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
            .ok_or_else(|| CompileError::new("internal error: invalid LICM loop block"))?;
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

fn collect_statement_uses(statement: &Statement, out: &mut HashSet<LocalId>) {
    match statement {
        Statement::Assign { place, rvalue } => {
            collect_rvalue_uses(rvalue, out);
            collect_place_address_uses(place, out);
        }
        Statement::Store { address, value, .. } => {
            collect_operand_uses(address, out);
            collect_operand_uses(value, out);
        }
        Statement::ZeroInit { place, .. } => collect_place_address_uses(place, out),
    }
}

fn collect_terminator_uses(terminator: &Terminator, out: &mut HashSet<LocalId>) {
    match terminator {
        Terminator::SwitchBool { discr, .. } => collect_operand_uses(discr, out),
        Terminator::Call {
            args, destination, ..
        } => {
            for arg in args {
                collect_operand_uses(arg, out);
            }
            if let Some(destination) = destination {
                collect_place_address_uses(destination, out);
            }
        }
        Terminator::Return(Some(value)) => collect_operand_uses(value, out),
        Terminator::Goto(_) | Terminator::Return(None) | Terminator::Unreachable => {}
    }
}

fn collect_rvalue_uses(rvalue: &Rvalue, out: &mut HashSet<LocalId>) {
    match rvalue {
        Rvalue::Use(operand) => collect_operand_uses(operand, out),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => collect_operand_uses(arg, out),
        Rvalue::Binary { lhs, rhs, .. } => {
            collect_operand_uses(lhs, out);
            collect_operand_uses(rhs, out);
        }
        Rvalue::AddressOf(place) | Rvalue::Load(place) => collect_place_address_uses(place, out),
    }
}

fn collect_operand_uses(operand: &Operand, out: &mut HashSet<LocalId>) {
    match operand {
        Operand::Copy(place) | Operand::Move(place) => collect_place_value_uses(place, out),
        Operand::Const(_) => {}
    }
}

fn collect_place_value_uses(place: &Place, out: &mut HashSet<LocalId>) {
    match place {
        Place::Local(local) | Place::Deref(local) => {
            out.insert(*local);
        }
        Place::Index { base, index, .. } => {
            collect_place_address_uses(base, out);
            collect_operand_uses(index, out);
        }
        Place::Global(_) => {}
    }
}

fn collect_place_address_uses(place: &Place, out: &mut HashSet<LocalId>) {
    match place {
        Place::Deref(local) => {
            out.insert(*local);
        }
        Place::Index { base, index, .. } => {
            collect_place_address_uses(base, out);
            collect_operand_uses(index, out);
        }
        Place::Local(_) | Place::Global(_) => {}
    }
}
