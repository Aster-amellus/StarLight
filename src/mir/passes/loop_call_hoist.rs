use std::collections::{BTreeSet, HashMap, HashSet};

use crate::error::CompileError;
use crate::hir::types::ScalarType;
use crate::mir::analysis::alias::{AliasFacts, MemoryKey};
use crate::mir::analysis::{Cfg, DominatorTree, LoopInfo, NaturalLoop};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::call_cse::pure_function_symbols;
use crate::mir::{
    BasicBlock, BasicBlockId, LocalId, LocalKind, MirBinaryOp, MirFunction, MirProgram, Operand,
    Place, Rvalue, Statement, Terminator,
};

pub struct LoopInvariantCallHoist;

#[derive(Debug, Clone)]
struct HeaderGuard {
    statements: Vec<Statement>,
    discr: Operand,
    false_enters_loop: bool,
    true_enters_loop: bool,
}

#[derive(Debug, Clone)]
struct CallCandidate {
    block: BasicBlockId,
    callee: crate::hir::symbol::SymbolId,
    args: Vec<Operand>,
    destination: Place,
    target: BasicBlockId,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct LoopCallHoistStats {
    hoisted_calls: usize,
}

impl MirPass for LoopInvariantCallHoist {
    fn name(&self) -> &'static str {
        "loop-invariant-call-hoist"
    }

    fn run(&mut self, program: &mut MirProgram) -> Result<(), CompileError> {
        let pure = pure_function_symbols(program);
        for function in &mut program.functions {
            optimize_function(function, &pure)?;
        }
        Ok(())
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        let pure = pure_function_symbols(program);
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

        let mut total = LoopCallHoistStats::default();
        for function in &mut program.functions {
            let Some((_, cfg, doms, loops, alias)) = analyses
                .iter()
                .find(|(symbol, _, _, _, _)| *symbol == function.symbol)
            else {
                unreachable!("loop-call-hoist analyses were built for every function");
            };
            let stats = optimize_function_with_analyses(function, cfg, doms, loops, alias, &pure)?;
            total.hoisted_calls += stats.hoisted_calls;
        }
        if total.hoisted_calls > 0 {
            ctx.stats
                .inc(self.name(), "hoisted_calls", total.hoisted_calls);
        }
        Ok(PreservedAnalyses::None)
    }
}

fn optimize_function(
    function: &mut MirFunction,
    pure: &BTreeSet<u32>,
) -> Result<LoopCallHoistStats, CompileError> {
    let cfg = Cfg::new(function);
    let doms = DominatorTree::new(function, &cfg);
    let loops = LoopInfo::new(function, &cfg, &doms);
    let alias = AliasFacts::new(function);
    optimize_function_with_analyses(function, &cfg, &doms, &loops, &alias, pure)
}

fn optimize_function_with_analyses(
    function: &mut MirFunction,
    cfg: &Cfg,
    doms: &DominatorTree,
    loops: &LoopInfo,
    alias: &AliasFacts,
    pure: &BTreeSet<u32>,
) -> Result<LoopCallHoistStats, CompileError> {
    let mut stats = LoopCallHoistStats::default();
    for natural_loop in &loops.loops {
        if hoist_loop_call(function, cfg, doms, natural_loop, alias, pure)? {
            stats.hoisted_calls += 1;
        }
    }
    Ok(stats)
}

fn hoist_loop_call(
    function: &mut MirFunction,
    cfg: &Cfg,
    doms: &DominatorTree,
    natural_loop: &NaturalLoop,
    alias: &AliasFacts,
    pure: &BTreeSet<u32>,
) -> Result<bool, CompileError> {
    let Some(preheader) = unique_goto_preheader(function, cfg, natural_loop)? else {
        return Ok(false);
    };
    let loop_blocks = natural_loop.blocks.iter().copied().collect::<HashSet<_>>();
    let Some(guard) = header_guard(function, natural_loop, &loop_blocks) else {
        return Ok(false);
    };
    let def_counts = loop_local_def_counts(function, &loop_blocks)?;
    let outside_uses = outside_local_uses(function, &loop_blocks);
    let (written_memory, has_unknown_write) = loop_written_memory(function, &loop_blocks, alias)?;
    let Some(candidate) = loop_call_candidate(
        function,
        natural_loop,
        &loop_blocks,
        doms,
        alias,
        pure,
        &def_counts,
        &outside_uses,
        &written_memory,
        has_unknown_write,
    ) else {
        return Ok(false);
    };

    apply_call_hoist(function, preheader, natural_loop.header, guard, candidate)?;
    Ok(true)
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

fn header_guard(
    function: &MirFunction,
    natural_loop: &NaturalLoop,
    loop_blocks: &HashSet<BasicBlockId>,
) -> Option<HeaderGuard> {
    let header = function.blocks.get(natural_loop.header)?;
    let Terminator::SwitchBool {
        discr,
        false_target,
        true_target,
    } = &header.terminator
    else {
        return None;
    };
    let false_enters_loop = loop_blocks.contains(false_target);
    let true_enters_loop = loop_blocks.contains(true_target);
    if false_enters_loop == true_enters_loop {
        return None;
    }
    if header
        .statements
        .iter()
        .any(|statement| !statement_is_safe_guard_duplicate(function, statement))
    {
        return None;
    }
    Some(HeaderGuard {
        statements: header.statements.clone(),
        discr: discr.clone(),
        false_enters_loop,
        true_enters_loop,
    })
}

fn statement_is_safe_guard_duplicate(function: &MirFunction, statement: &Statement) -> bool {
    let Statement::Assign {
        place: Place::Local(local),
        rvalue,
    } = statement
    else {
        return false;
    };
    function
        .locals
        .get(*local)
        .is_some_and(|decl| decl.kind == LocalKind::Temp && decl.object.is_none())
        && rvalue_is_safe_guard_duplicate(rvalue)
}

fn rvalue_is_safe_guard_duplicate(rvalue: &Rvalue) -> bool {
    match rvalue {
        Rvalue::Use(operand) => operand_is_safe_guard_duplicate(operand),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => {
            operand_is_safe_guard_duplicate(arg)
        }
        Rvalue::Binary { op, lhs, rhs, ty } => {
            *ty == ScalarType::I32
                && !matches!(op, MirBinaryOp::Div | MirBinaryOp::Rem)
                && operand_is_safe_guard_duplicate(lhs)
                && operand_is_safe_guard_duplicate(rhs)
        }
        Rvalue::AddressOf(_) | Rvalue::Load(_) => false,
    }
}

fn operand_is_safe_guard_duplicate(operand: &Operand) -> bool {
    match operand {
        Operand::Const(_) => true,
        Operand::Copy(place) | Operand::Move(place) => {
            matches!(place.as_ref(), Place::Local(_) | Place::Global(_))
        }
    }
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
            .ok_or_else(|| CompileError::new("internal error: invalid call-hoist loop block"))?;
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

fn count_place_definition(place: &Place, counts: &mut HashMap<LocalId, usize>) {
    match place {
        Place::Local(local) => {
            *counts.entry(*local).or_insert(0) += 1;
        }
        Place::Index { base, .. } => count_place_definition(base, counts),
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
            .ok_or_else(|| CompileError::new("internal error: invalid call-hoist loop block"))?;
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

#[allow(clippy::too_many_arguments)]
fn loop_call_candidate(
    function: &MirFunction,
    natural_loop: &NaturalLoop,
    loop_blocks: &HashSet<BasicBlockId>,
    doms: &DominatorTree,
    alias: &AliasFacts,
    pure: &BTreeSet<u32>,
    def_counts: &HashMap<LocalId, usize>,
    outside_uses: &HashSet<LocalId>,
    written_memory: &HashSet<MemoryKey>,
    has_unknown_write: bool,
) -> Option<CallCandidate> {
    for block_id in loop_blocks {
        if !doms.dominates(*block_id, natural_loop.latch) {
            continue;
        }
        let block = function.blocks.get(*block_id)?;
        let Terminator::Call {
            callee,
            args,
            destination: Some(destination),
            target,
        } = &block.terminator
        else {
            continue;
        };
        if !loop_blocks.contains(target) || !pure.contains(&callee.raw()) {
            continue;
        }
        let Some(dst) = local_place(destination) else {
            continue;
        };
        let Some(dst_decl) = function.locals.get(dst) else {
            continue;
        };
        if dst_decl.kind != LocalKind::Temp
            || dst_decl.object.is_some()
            || def_counts.get(&dst).copied().unwrap_or(0) != 1
            || outside_uses.contains(&dst)
        {
            continue;
        }
        if args.iter().all(|arg| {
            operand_is_loop_invariant_for_call(
                arg,
                def_counts,
                alias,
                written_memory,
                has_unknown_write,
            )
        }) {
            return Some(CallCandidate {
                block: *block_id,
                callee: *callee,
                args: args.clone(),
                destination: destination.clone(),
                target: *target,
            });
        }
    }
    None
}

fn operand_is_loop_invariant_for_call(
    operand: &Operand,
    def_counts: &HashMap<LocalId, usize>,
    alias: &AliasFacts,
    written_memory: &HashSet<MemoryKey>,
    has_unknown_write: bool,
) -> bool {
    match operand {
        Operand::Const(_) => true,
        Operand::Copy(place) | Operand::Move(place) => place_is_loop_invariant_for_call(
            place,
            def_counts,
            alias,
            written_memory,
            has_unknown_write,
        ),
    }
}

fn place_is_loop_invariant_for_call(
    place: &Place,
    def_counts: &HashMap<LocalId, usize>,
    alias: &AliasFacts,
    written_memory: &HashSet<MemoryKey>,
    has_unknown_write: bool,
) -> bool {
    match place {
        Place::Local(local) => !def_counts.contains_key(local),
        Place::Global(_) => {
            !has_unknown_write
                && !written_memory
                    .iter()
                    .any(|key| alias.key_may_alias_place(key, place))
        }
        Place::Deref(_) | Place::Index { .. } => false,
    }
}

fn apply_call_hoist(
    function: &mut MirFunction,
    preheader: BasicBlockId,
    header: BasicBlockId,
    guard: HeaderGuard,
    candidate: CallCandidate,
) -> Result<(), CompileError> {
    let call_block = function.blocks.push(BasicBlock {
        statements: Vec::new(),
        terminator: Terminator::Call {
            callee: candidate.callee,
            args: candidate.args,
            destination: Some(candidate.destination),
            target: header,
        },
    });
    let preheader_block = function
        .blocks
        .get_mut(preheader)
        .ok_or_else(|| CompileError::new("internal error: invalid call-hoist preheader"))?;
    preheader_block.statements.extend(guard.statements);
    preheader_block.terminator = Terminator::SwitchBool {
        discr: guard.discr,
        false_target: if guard.false_enters_loop {
            call_block
        } else {
            header
        },
        true_target: if guard.true_enters_loop {
            call_block
        } else {
            header
        },
    };

    let call_site = function
        .blocks
        .get_mut(candidate.block)
        .ok_or_else(|| CompileError::new("internal error: invalid call-hoist site"))?;
    call_site.terminator = Terminator::Goto(candidate.target);
    Ok(())
}

fn local_place(place: &Place) -> Option<LocalId> {
    match place {
        Place::Local(local) => Some(*local),
        Place::Global(_) | Place::Deref(_) | Place::Index { .. } => None,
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
