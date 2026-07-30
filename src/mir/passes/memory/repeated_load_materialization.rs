use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::error::CompileError;
use crate::hir::types::ScalarType;
use crate::mir::analysis::alias::{AliasFacts, MemoryKey};
use crate::mir::analysis::memory_ssa::{MemoryLocation, MemorySsaLite, MemoryStamp};
use crate::mir::analysis::{Cfg, LoopInfo};
use crate::mir::core::cfg::{block_index, predecessor_counts, unique_block_successors};
use crate::mir::core::expr::copy_local;
use crate::mir::core::loop_facts::loop_local_def_counts;
use crate::mir::core::loop_shape::unique_goto_preheader;
use crate::mir::core::visit::{
    CopyLoadKind, map_operand_copy_loads, map_rvalue_copy_loads, map_terminator_copy_loads,
    visit_statement_copy_loads,
};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::counters::PassCounters;
use crate::mir::passes::framework::{
    AnalysisSnapshot, AnalysisUsage, ChangeSet, FunctionPassDriver, PassInfo,
};
use crate::mir::passes::memory_common::local_uses_in_place;
use crate::mir::{
    BasicBlock, BasicBlockId, LocalId, MirFunction, MirProgram, MirType, Operand, Place, Rvalue,
    Statement, Terminator,
};

pub struct MaterializeRepeatedLoads;

/// A load value number over both its address expression and complete
/// MemorySSA state. Memory writes need no pass-local alias kill: a may-alias
/// write changes `stamp`; scalar address operands remain explicitly tracked
/// because MIR locals are not themselves SSA-versioned here.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct LoadVersionKey {
    key: MemoryKey,
    stamp: MemoryStamp,
}

#[derive(Clone)]
struct CachedLoad {
    local: LocalId,
    uses: Vec<LocalId>,
}

#[derive(Clone)]
struct SeenLoad {
    uses: Vec<LocalId>,
    count: usize,
}

#[derive(Default)]
struct MaterializeStats {
    loads_materialized: usize,
    load_reuses: usize,
}

struct RewriteContext<'a> {
    location: MemoryLocation,
    eligible: &'a BTreeSet<LoadVersionKey>,
    cache: &'a mut BTreeMap<LoadVersionKey, CachedLoad>,
    out: &'a mut Vec<Statement>,
    alias: &'a AliasFacts,
    memory: &'a MemorySsaLite,
    stats: &'a mut MaterializeStats,
}

struct BlockRewriteState<'a> {
    eligible: &'a BTreeSet<LoadVersionKey>,
    cache: &'a mut BTreeMap<LoadVersionKey, CachedLoad>,
    alias: &'a AliasFacts,
    memory: &'a MemorySsaLite,
    stats: &'a mut MaterializeStats,
}

struct LoopEntryFacts {
    local_defs: HashMap<LocalId, usize>,
}

impl MirPass for MaterializeRepeatedLoads {
    fn info(&self) -> PassInfo {
        PassInfo::disabled_by(
            "repeated-load-materialization",
            "STARLIGHT_DISABLE_MATERIALIZE_REPEATED_LOADS",
        )
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        FunctionPassDriver::new(
            self.info(),
            AnalysisUsage {
                dom: true,
                loops: true,
                ..AnalysisUsage::memory()
            },
        )
        .run(program, ctx, |function, analyses, counters| {
            materialize_function(function, analyses, counters)
        })
    }
}

fn materialize_function(
    function: &mut MirFunction,
    analyses: &AnalysisSnapshot,
    counters: &mut PassCounters,
) -> Result<ChangeSet, CompileError> {
    let alias = analyses.alias();
    let memory = analyses.memory();
    if !memory.is_complete() {
        return Ok(ChangeSet::none());
    }
    let loop_entries = loop_entry_facts(function, analyses.cfg(), analyses.loops())?;
    let pred_count = predecessor_counts(function)?;
    let mut incoming = vec![None; function.blocks.len()];
    let block_ids = function.blocks.ids().collect::<Vec<_>>();
    let mut stats = MaterializeStats::default();
    for block_id in block_ids {
        let mut block = match function.blocks.get_mut(block_id) {
            Some(block) => std::mem::replace(
                block,
                BasicBlock {
                    statements: Vec::new(),
                    terminator: Terminator::Unreachable,
                },
            ),
            None => continue,
        };
        let eligible = repeated_stable_loads(
            function,
            block_id,
            &block,
            &pred_count,
            &loop_entries,
            alias,
            memory,
        );
        let mut cache = incoming[block_index(function, block_id)?]
            .take()
            .unwrap_or_default();
        let mut state = BlockRewriteState {
            eligible: &eligible,
            cache: &mut cache,
            alias,
            memory,
            stats: &mut stats,
        };
        materialize_block(function, block_id, &mut block, &mut state);
        let targets = materialize_forward_successors(block_id, &block, &pred_count, &loop_entries);
        if let Some(slot) = function.blocks.get_mut(block_id) {
            *slot = block;
        }
        for target in targets {
            let mut outgoing = cache.clone();
            if let Some(facts) = loop_entries.get(&(block_id, target)) {
                retain_loop_entry_cache(&mut outgoing, facts);
            }
            incoming[block_index(function, target)?] = Some(outgoing);
        }
    }
    counters.add("loads_materialized", stats.loads_materialized);
    counters.add("load_reuses", stats.load_reuses);
    Ok(if stats.loads_materialized > 0 || stats.load_reuses > 0 {
        ChangeSet::memory()
    } else {
        ChangeSet::none()
    })
}

fn materialize_block(
    function: &mut MirFunction,
    block_id: BasicBlockId,
    block: &mut BasicBlock,
    state: &mut BlockRewriteState<'_>,
) {
    let mut out = Vec::with_capacity(block.statements.len());
    for (index, mut statement) in block.statements.drain(..).enumerate() {
        let location = MemoryLocation::Statement {
            block: block_id.raw(),
            index,
        };
        match &mut statement {
            Statement::Assign { place, rvalue } => {
                let mut ctx = RewriteContext {
                    location,
                    eligible: state.eligible,
                    cache: &mut *state.cache,
                    out: &mut out,
                    alias: state.alias,
                    memory: state.memory,
                    stats: &mut *state.stats,
                };
                let handled = match place {
                    Place::Local(dst) => record_or_rewrite_local_load(*dst, rvalue, &mut ctx),
                    Place::Global(_) | Place::Deref(_) | Place::Index { .. } => false,
                };
                if !handled {
                    map_rvalue_copy_loads(rvalue, &mut |place, kind| {
                        materialize_place_load(function, place, kind, &mut ctx)
                    });
                    if let Place::Local(local) = place {
                        kill_local(*local, state.cache);
                    }
                }
            }
            Statement::Store { address, value, .. } => {
                let mut ctx = RewriteContext {
                    location,
                    eligible: state.eligible,
                    cache: &mut *state.cache,
                    out: &mut out,
                    alias: state.alias,
                    memory: state.memory,
                    stats: &mut *state.stats,
                };
                map_operand_copy_loads(address, &mut |place, kind| {
                    materialize_place_load(function, place, kind, &mut ctx)
                });
                map_operand_copy_loads(value, &mut |place, kind| {
                    materialize_place_load(function, place, kind, &mut ctx)
                });
            }
            Statement::ZeroInit { .. } => {}
        }
        out.push(statement);
    }
    {
        let mut ctx = RewriteContext {
            location: MemoryLocation::Terminator {
                block: block_id.raw(),
            },
            eligible: state.eligible,
            cache: &mut *state.cache,
            out: &mut out,
            alias: state.alias,
            memory: state.memory,
            stats: &mut *state.stats,
        };
        map_terminator_copy_loads(&mut block.terminator, &mut |place, kind| {
            materialize_place_load(function, place, kind, &mut ctx)
        });
        if matches!(block.terminator, Terminator::Call { .. }) {
            state.cache.clear();
        }
    }
    block.statements = out;
}

fn repeated_stable_loads(
    function: &MirFunction,
    block_id: BasicBlockId,
    block: &BasicBlock,
    pred_count: &[usize],
    loop_entries: &HashMap<(BasicBlockId, BasicBlockId), LoopEntryFacts>,
    alias: &AliasFacts,
    memory: &MemorySsaLite,
) -> BTreeSet<LoadVersionKey> {
    let mut active = BTreeMap::<LoadVersionKey, SeenLoad>::new();
    let mut eligible = BTreeSet::new();
    observe_block_loads(block_id, block, alias, memory, &mut active, &mut eligible);

    let mut stack = materialize_forward_successors(block_id, block, pred_count, loop_entries)
        .into_iter()
        .map(|target| (block_id, target, active.clone()))
        .collect::<Vec<_>>();
    let mut visited = BTreeSet::new();

    while let Some((pred, current_id, mut current_active)) = stack.pop() {
        if let Some(facts) = loop_entries.get(&(pred, current_id)) {
            retain_seen_loop_entry_loads(&mut current_active, facts);
        }
        if !visited.insert((pred, current_id)) {
            continue;
        }
        let Some(current_block) = function.blocks.get(current_id) else {
            continue;
        };
        observe_block_loads(
            current_id,
            current_block,
            alias,
            memory,
            &mut current_active,
            &mut eligible,
        );
        for target in
            materialize_forward_successors(current_id, current_block, pred_count, loop_entries)
        {
            stack.push((current_id, target, current_active.clone()));
        }
    }
    eligible
}

fn loop_entry_facts(
    function: &MirFunction,
    cfg: &Cfg,
    loops: &LoopInfo,
) -> Result<HashMap<(BasicBlockId, BasicBlockId), LoopEntryFacts>, CompileError> {
    let mut facts = HashMap::new();
    for natural_loop in &loops.loops {
        let Some(preheader) = unique_goto_preheader(function, cfg, natural_loop) else {
            continue;
        };
        let loop_blocks = natural_loop.blocks.iter().copied().collect();
        let local_defs = loop_local_def_counts(function, &loop_blocks)?;
        facts.insert(
            (preheader, natural_loop.header),
            LoopEntryFacts { local_defs },
        );
    }
    Ok(facts)
}

fn materialize_forward_successors(
    block_id: BasicBlockId,
    block: &BasicBlock,
    pred_count: &[usize],
    loop_entries: &HashMap<(BasicBlockId, BasicBlockId), LoopEntryFacts>,
) -> Vec<BasicBlockId> {
    unique_block_successors(block)
        .into_iter()
        .filter(|target| target.raw() > block_id.raw())
        .filter(|target| {
            loop_entries.contains_key(&(block_id, *target))
                || pred_count
                    .get(target.raw() as usize)
                    .is_some_and(|count| *count == 1)
        })
        .collect()
}

fn retain_loop_entry_cache(
    cache: &mut BTreeMap<LoadVersionKey, CachedLoad>,
    facts: &LoopEntryFacts,
) {
    // A cached load can be carried through a loop header only when the loaded
    // address and destination local stay invariant for every backedge visit.
    cache.retain(|_, cached| {
        !loop_defines_local(facts, cached.local)
            && cached
                .uses
                .iter()
                .all(|local| !loop_defines_local(facts, *local))
    });
}

fn retain_seen_loop_entry_loads(
    active: &mut BTreeMap<LoadVersionKey, SeenLoad>,
    facts: &LoopEntryFacts,
) {
    active.retain(|_, seen| {
        seen.uses
            .iter()
            .all(|local| !loop_defines_local(facts, *local))
    });
}

fn loop_defines_local(facts: &LoopEntryFacts, local: LocalId) -> bool {
    facts.local_defs.get(&local).copied().unwrap_or(0) > 0
}

fn observe_block_loads(
    block_id: BasicBlockId,
    block: &BasicBlock,
    alias: &AliasFacts,
    memory: &MemorySsaLite,
    active: &mut BTreeMap<LoadVersionKey, SeenLoad>,
    eligible: &mut BTreeSet<LoadVersionKey>,
) {
    for (index, statement) in block.statements.iter().enumerate() {
        let location = MemoryLocation::Statement {
            block: block_id.raw(),
            index,
        };
        visit_statement_copy_loads(statement, &mut |place, kind| {
            if kind != CopyLoadKind::OperandCopy {
                return false;
            }
            let Some((version, _)) = cacheable_load(place, location, alias, memory) else {
                return false;
            };
            let entry = active.entry(version.clone()).or_insert_with(|| SeenLoad {
                uses: local_uses_in_place(place),
                count: 0,
            });
            entry.count += 1;
            if entry.count > 1 {
                eligible.insert(version);
            }
            true
        });
        if let Statement::Assign {
            place: Place::Local(local),
            ..
        } = statement
        {
            kill_seen_local(*local, active);
        }
    }
}

fn kill_seen_local(local: LocalId, active: &mut BTreeMap<LoadVersionKey, SeenLoad>) {
    active.retain(|_, seen| !seen.uses.contains(&local));
}

fn record_or_rewrite_local_load(
    dst: LocalId,
    rvalue: &mut Rvalue,
    ctx: &mut RewriteContext<'_>,
) -> bool {
    let Rvalue::Use(Operand::Copy(place)) = rvalue else {
        return false;
    };
    let Some((version, _)) = cacheable_load(place, ctx.location, ctx.alias, ctx.memory) else {
        return false;
    };
    if let Some(cached) = ctx.cache.get(&version) {
        *rvalue = Rvalue::Use(copy_local(cached.local));
        kill_local(dst, ctx.cache);
        ctx.stats.load_reuses += 1;
        return true;
    }
    if !ctx.eligible.contains(&version) {
        return false;
    }
    kill_local(dst, ctx.cache);
    ctx.cache.insert(
        version.clone(),
        CachedLoad {
            local: dst,
            uses: local_uses_in_place(place),
        },
    );
    ctx.stats.loads_materialized += 1;
    true
}

fn materialize_place_load(
    function: &mut MirFunction,
    place: &Place,
    kind: CopyLoadKind,
    ctx: &mut RewriteContext<'_>,
) -> Option<LocalId> {
    if kind != CopyLoadKind::OperandCopy {
        return None;
    }
    let (version, scalar) = cacheable_load(place, ctx.location, ctx.alias, ctx.memory)?;
    if let Some(cached) = ctx.cache.get(&version) {
        ctx.stats.load_reuses += 1;
        return Some(cached.local);
    }
    if !ctx.eligible.contains(&version) {
        return None;
    }
    let local = function.push_named_temp("load.cse", MirType::from_scalar(scalar));
    ctx.out.push(Statement::Assign {
        place: Place::Local(local),
        rvalue: Rvalue::Use(Operand::Copy(Box::new(place.clone()))),
    });
    ctx.cache.insert(
        version.clone(),
        CachedLoad {
            local,
            uses: local_uses_in_place(place),
        },
    );
    ctx.stats.loads_materialized += 1;
    Some(local)
}

fn cacheable_load(
    place: &Place,
    location: MemoryLocation,
    alias: &AliasFacts,
    memory: &MemorySsaLite,
) -> Option<(LoadVersionKey, ScalarType)> {
    let scalar = place_element(place)?;
    let key = alias
        .precise_place_key(place)
        .or_else(|| alias.exact_place_key(place))?;
    let stamp = memory.use_stamp_at(location, &key)?.clone();
    Some((LoadVersionKey { key, stamp }, scalar))
}

fn place_element(place: &Place) -> Option<ScalarType> {
    match place {
        Place::Local(_) | Place::Deref(_) | Place::Global(_) => None,
        Place::Index { element, .. } => Some(*element),
    }
}

fn kill_local(local: LocalId, cache: &mut BTreeMap<LoadVersionKey, CachedLoad>) {
    cache.retain(|_, cached| cached.local != local && !cached.uses.contains(&local));
}
