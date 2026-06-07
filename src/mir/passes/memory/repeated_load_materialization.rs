use std::collections::{BTreeMap, BTreeSet};

use crate::error::CompileError;
use crate::hir::types::ScalarType;
use crate::mir::analysis::alias::{AliasFacts, MemoryKey};
use crate::mir::analysis::memory_ssa::{MemoryLocation, MemorySsaLite, ReachingMemoryDef};
use crate::mir::core::cfg::{block_index, predecessor_counts};
use crate::mir::core::expr::copy_local;
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::counters::PassCounters;
use crate::mir::passes::framework::{
    AnalysisSnapshot, AnalysisUsage, ChangeSet, FunctionPassDriver, PassInfo,
};
use crate::mir::passes::memory_common::{
    forward_successors, local_uses_in_operand, local_uses_in_place, unique_forward_successor,
};
use crate::mir::{
    BasicBlock, BasicBlockId, LocalDecl, LocalId, LocalKind, MirFunction, MirProgram, MirType,
    Operand, Place, Rvalue, Statement, Terminator,
};

pub struct MaterializeRepeatedLoads;

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct LoadVersionKey {
    key: MemoryKey,
    key_def: ReachingMemoryDef,
}

#[derive(Clone)]
struct CachedLoad {
    local: LocalId,
    version: LoadVersionKey,
    uses: Vec<LocalId>,
}

#[derive(Clone)]
struct SeenLoad {
    version: LoadVersionKey,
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
        FunctionPassDriver::new(self.info(), AnalysisUsage::memory()).run(
            program,
            ctx,
            |function, analyses, counters| materialize_function(function, analyses, counters),
        )
    }
}

fn materialize_function(
    function: &mut MirFunction,
    analyses: &AnalysisSnapshot,
    counters: &mut PassCounters,
) -> Result<ChangeSet, CompileError> {
    let alias = analyses.alias();
    let memory = analyses.memory();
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
        let eligible =
            repeated_stable_loads(function, block_id, &block, &pred_count, alias, memory);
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
        let targets = forward_successors(block_id, &block, &pred_count);
        if let Some(slot) = function.blocks.get_mut(block_id) {
            *slot = block;
        }
        for target in targets {
            incoming[block_index(function, target)?] = Some(cache.clone());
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
                    rewrite_rvalue_loads(function, rvalue, &mut ctx);
                    kill_place_write(place, state.cache, state.alias);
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
                rewrite_operand_load(function, address, &mut ctx);
                rewrite_operand_load(function, value, &mut ctx);
                kill_address_write(address, state.cache, state.alias);
            }
            Statement::ZeroInit { place, .. } => {
                kill_place_write(place, state.cache, state.alias);
            }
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
        rewrite_terminator_loads(function, &mut block.terminator, &mut ctx);
    }
    block.statements = out;
}

fn repeated_stable_loads(
    function: &MirFunction,
    block_id: BasicBlockId,
    block: &BasicBlock,
    pred_count: &[usize],
    alias: &AliasFacts,
    memory: &MemorySsaLite,
) -> BTreeSet<LoadVersionKey> {
    let mut active = BTreeMap::<LoadVersionKey, SeenLoad>::new();
    let mut eligible = BTreeSet::new();
    observe_block_loads(block_id, block, alias, memory, &mut active, &mut eligible);

    let mut current_id = block_id;
    let mut next = unique_forward_successor(current_id, block, pred_count);
    while let Some(target) = next {
        let Some(target_block) = function.blocks.get(target) else {
            break;
        };
        observe_block_loads(
            target,
            target_block,
            alias,
            memory,
            &mut active,
            &mut eligible,
        );
        current_id = target;
        next = unique_forward_successor(current_id, target_block, pred_count);
    }
    eligible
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
        observe_statement_loads(statement, location, alias, memory, active, eligible);
        match statement {
            Statement::Assign { place, .. } => kill_seen_place_write(place, active, alias),
            Statement::Store { address, .. } => kill_seen_address_write(address, active, alias),
            Statement::ZeroInit { place, .. } => kill_seen_place_write(place, active, alias),
        }
    }
}

fn observe_statement_loads(
    statement: &Statement,
    location: MemoryLocation,
    alias: &AliasFacts,
    memory: &MemorySsaLite,
    active: &mut BTreeMap<LoadVersionKey, SeenLoad>,
    eligible: &mut BTreeSet<LoadVersionKey>,
) {
    match statement {
        Statement::Assign { rvalue, .. } => {
            observe_rvalue_loads(rvalue, location, alias, memory, active, eligible)
        }
        Statement::Store { address, value, .. } => {
            observe_operand_loads(address, location, alias, memory, active, eligible);
            observe_operand_loads(value, location, alias, memory, active, eligible);
        }
        Statement::ZeroInit { .. } => {}
    }
}

fn observe_rvalue_loads(
    rvalue: &Rvalue,
    location: MemoryLocation,
    alias: &AliasFacts,
    memory: &MemorySsaLite,
    active: &mut BTreeMap<LoadVersionKey, SeenLoad>,
    eligible: &mut BTreeSet<LoadVersionKey>,
) {
    match rvalue {
        Rvalue::Use(operand) => {
            observe_operand_loads(operand, location, alias, memory, active, eligible)
        }
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => {
            observe_operand_loads(arg, location, alias, memory, active, eligible);
        }
        Rvalue::Binary { lhs, rhs, .. } => {
            observe_operand_loads(lhs, location, alias, memory, active, eligible);
            observe_operand_loads(rhs, location, alias, memory, active, eligible);
        }
        Rvalue::AddressOf(place) | Rvalue::Load(place) => {
            observe_place_address_loads(place, location, alias, memory, active, eligible);
        }
    }
}

fn observe_operand_loads(
    operand: &Operand,
    location: MemoryLocation,
    alias: &AliasFacts,
    memory: &MemorySsaLite,
    active: &mut BTreeMap<LoadVersionKey, SeenLoad>,
    eligible: &mut BTreeSet<LoadVersionKey>,
) {
    let Operand::Copy(place) = operand else {
        return;
    };
    if let Some((version, _)) = cacheable_load(place, location, alias, memory) {
        let entry = active.entry(version.clone()).or_insert_with(|| SeenLoad {
            version,
            uses: local_uses_in_place(place),
            count: 0,
        });
        entry.count += 1;
        if entry.count > 1 {
            eligible.insert(entry.version.clone());
        }
        return;
    }
    observe_place_address_loads(place, location, alias, memory, active, eligible);
}

fn observe_place_address_loads(
    place: &Place,
    location: MemoryLocation,
    alias: &AliasFacts,
    memory: &MemorySsaLite,
    active: &mut BTreeMap<LoadVersionKey, SeenLoad>,
    eligible: &mut BTreeSet<LoadVersionKey>,
) {
    if let Place::Index { base, index, .. } = place {
        observe_place_address_loads(base, location, alias, memory, active, eligible);
        observe_operand_loads(index, location, alias, memory, active, eligible);
    }
}

fn kill_seen_place_write(
    place: &Place,
    active: &mut BTreeMap<LoadVersionKey, SeenLoad>,
    alias: &AliasFacts,
) {
    if let Place::Local(local) = place {
        kill_seen_local(*local, active);
        return;
    }
    let locals = local_uses_in_place(place);
    active.retain(|_, seen| {
        let killed_by_local = seen.uses.iter().any(|local| locals.contains(local));
        let killed_by_alias = alias.key_may_alias_place(&seen.version.key, place);
        !killed_by_local && !killed_by_alias
    });
}

fn kill_seen_local(local: LocalId, active: &mut BTreeMap<LoadVersionKey, SeenLoad>) {
    active.retain(|_, seen| !seen.uses.contains(&local));
}

fn kill_seen_address_write(
    address: &Operand,
    active: &mut BTreeMap<LoadVersionKey, SeenLoad>,
    alias: &AliasFacts,
) {
    let locals = local_uses_in_operand(address);
    active.retain(|_, seen| {
        let killed_by_local = seen.uses.iter().any(|local| locals.contains(local));
        let killed_by_alias = alias.key_may_alias_address(&seen.version.key, address);
        !killed_by_local && !killed_by_alias
    });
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
            version,
            uses: local_uses_in_place(place),
        },
    );
    ctx.stats.loads_materialized += 1;
    true
}

fn rewrite_rvalue_loads(
    function: &mut MirFunction,
    rvalue: &mut Rvalue,
    ctx: &mut RewriteContext<'_>,
) {
    match rvalue {
        Rvalue::Use(operand) => rewrite_operand_load(function, operand, ctx),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => {
            rewrite_operand_load(function, arg, ctx);
        }
        Rvalue::Binary { lhs, rhs, .. } => {
            rewrite_operand_load(function, lhs, ctx);
            rewrite_operand_load(function, rhs, ctx);
        }
        Rvalue::AddressOf(place) | Rvalue::Load(place) => {
            rewrite_place_address_loads(function, place, ctx);
        }
    }
}

fn rewrite_terminator_loads(
    function: &mut MirFunction,
    terminator: &mut Terminator,
    ctx: &mut RewriteContext<'_>,
) {
    match terminator {
        Terminator::SwitchBool { discr, .. } => {
            rewrite_operand_load(function, discr, ctx);
        }
        Terminator::SwitchInt { discr, .. } => {
            rewrite_operand_load(function, discr, ctx);
        }
        Terminator::Call {
            args, destination, ..
        } => {
            for arg in args {
                rewrite_operand_load(function, arg, ctx);
            }
            if let Some(destination) = destination {
                rewrite_place_address_loads(function, destination, ctx);
            }
            ctx.cache.clear();
        }
        Terminator::Return(Some(value)) => {
            rewrite_operand_load(function, value, ctx);
        }
        Terminator::Goto(_) | Terminator::Return(None) | Terminator::Unreachable => {}
    }
}

fn rewrite_operand_load(
    function: &mut MirFunction,
    operand: &mut Operand,
    ctx: &mut RewriteContext<'_>,
) {
    let Operand::Copy(place) = operand else {
        return;
    };
    if let Some((version, scalar)) = cacheable_load(place, ctx.location, ctx.alias, ctx.memory) {
        if let Some(cached) = ctx.cache.get(&version) {
            *operand = copy_local(cached.local);
            ctx.stats.load_reuses += 1;
            return;
        }
        if !ctx.eligible.contains(&version) {
            rewrite_place_address_loads(function, place, ctx);
            return;
        }
        let local = push_temp(function, "load.cse", scalar);
        ctx.out.push(Statement::Assign {
            place: Place::Local(local),
            rvalue: Rvalue::Use(Operand::Copy(place.clone())),
        });
        ctx.cache.insert(
            version.clone(),
            CachedLoad {
                local,
                version,
                uses: local_uses_in_place(place),
            },
        );
        *operand = copy_local(local);
        ctx.stats.loads_materialized += 1;
        return;
    }
    rewrite_place_address_loads(function, place, ctx);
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
    let key_def = memory.key_use_def_at(location, &key)?;
    Some((LoadVersionKey { key, key_def }, scalar))
}

fn place_element(place: &Place) -> Option<ScalarType> {
    match place {
        Place::Local(_) | Place::Deref(_) | Place::Global(_) => None,
        Place::Index { element, .. } => Some(*element),
    }
}

fn rewrite_place_address_loads(
    function: &mut MirFunction,
    place: &mut Place,
    ctx: &mut RewriteContext<'_>,
) {
    match place {
        Place::Index { base, index, .. } => {
            rewrite_place_address_loads(function, base, ctx);
            rewrite_operand_load(function, index, ctx);
        }
        Place::Local(_) | Place::Global(_) | Place::Deref(_) => {}
    }
}

fn kill_place_write(
    place: &Place,
    cache: &mut BTreeMap<LoadVersionKey, CachedLoad>,
    alias: &AliasFacts,
) {
    if let Place::Local(local) = place {
        kill_local(*local, cache);
        return;
    }
    let locals = local_uses_in_place(place);
    cache.retain(|_, cached| {
        let killed_by_local = cached.uses.iter().any(|local| locals.contains(local));
        let killed_by_alias = alias.key_may_alias_place(&cached.version.key, place);
        !killed_by_local && !killed_by_alias
    });
}

fn kill_local(local: LocalId, cache: &mut BTreeMap<LoadVersionKey, CachedLoad>) {
    cache.retain(|_, cached| cached.local != local && !cached.uses.contains(&local));
}

fn kill_address_write(
    address: &Operand,
    cache: &mut BTreeMap<LoadVersionKey, CachedLoad>,
    alias: &AliasFacts,
) {
    let locals = local_uses_in_operand(address);
    cache.retain(|_, cached| {
        let killed_by_local = cached.uses.iter().any(|local| locals.contains(local));
        let killed_by_alias = alias.key_may_alias_address(&cached.version.key, address);
        !killed_by_local && !killed_by_alias
    });
}

fn push_temp(function: &mut MirFunction, name: &str, scalar: ScalarType) -> LocalId {
    function.locals.push(LocalDecl {
        name: Some(name.to_string()),
        ty: match scalar {
            ScalarType::I32 => MirType::I32,
            ScalarType::F32 => MirType::F32,
        },
        object: None,
        kind: LocalKind::Temp,
    })
}
