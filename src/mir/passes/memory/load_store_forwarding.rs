use std::collections::BTreeMap;

use crate::error::CompileError;
use crate::mir::analysis::alias::{AliasFacts, MemoryKey};
use crate::mir::analysis::memory_ssa::{MemoryLocation, MemorySsaLite, ReachingMemoryDef};
use crate::mir::core::cfg::{block_index, forward_successors, predecessor_counts};
use crate::mir::core::expr::copy_local;
use crate::mir::core::visit::{
    visit_operand_uses_mut, visit_place_operands_mut, visit_rvalue_operands_mut,
    visit_terminator_operands_mut,
};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::counters::PassCounters;
use crate::mir::passes::framework::{
    AnalysisSnapshot, AnalysisUsage, ChangeSet, FunctionPassDriver, PassInfo,
};
use crate::mir::passes::memory_common::{
    local_uses_in_operand, local_uses_in_place, operand_mentions_local,
};
use crate::mir::{
    BasicBlock, BasicBlockId, LocalId, MirFunction, MirProgram, Operand, Place, Rvalue, Statement,
    Terminator,
};

pub struct LoadStoreForward;

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct LoadVersionKey {
    key: MemoryKey,
    key_def: ReachingMemoryDef,
}

#[derive(Debug, Clone)]
struct CachedValue {
    value: Operand,
    uses: Vec<LocalId>,
    loaded_from: Option<Place>,
}

impl MirPass for LoadStoreForward {
    fn info(&self) -> PassInfo {
        PassInfo::disabled_by(
            "load-store-forwarding",
            "STARLIGHT_DISABLE_LOAD_STORE_FORWARD",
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
            |function, analyses, counters| forward_function(function, analyses, counters),
        )
    }
}

fn forward_function(
    function: &mut MirFunction,
    analyses: &AnalysisSnapshot,
    counters: &mut PassCounters,
) -> Result<ChangeSet, CompileError> {
    let alias = analyses.alias();
    let memory = analyses.memory();
    let pred_count = predecessor_counts(function)?;
    let mut incoming = vec![None; function.blocks.len()];
    let block_ids = function.blocks.ids().collect::<Vec<_>>();
    let mut changed = false;
    let mut stores_removed = 0;
    for block_id in block_ids {
        let index = block_index(function, block_id)?;
        let mut cache = incoming[index].take().unwrap_or_default();
        let targets = {
            let Some(block) = function.blocks.get_mut(block_id) else {
                return Err(CompileError::new("internal error: missing MIR block"));
            };
            let (block_changed, block_stores_removed) =
                forward_block(block_id, block, &mut cache, alias, memory);
            changed |= block_changed;
            stores_removed += block_stores_removed;
            forward_successors(block)
        };
        for target in targets {
            let target_index = block_index(function, target)?;
            if pred_count[target_index] == 1 && target.raw() > block_id.raw() {
                incoming[target_index] = Some(cache.clone());
            }
        }
    }
    counters.add("stores_removed", stores_removed);
    Ok(if changed {
        ChangeSet::memory()
    } else {
        ChangeSet::none()
    })
}

fn forward_block(
    block_id: BasicBlockId,
    block: &mut BasicBlock,
    cache: &mut BTreeMap<LoadVersionKey, CachedValue>,
    alias: &AliasFacts,
    memory: &MemorySsaLite,
) -> (bool, usize) {
    let mut changed = false;
    let mut stores_removed = 0;
    let mut remove = vec![false; block.statements.len()];
    for (index, statement) in block.statements.iter_mut().enumerate() {
        let before = statement.clone();
        let location = MemoryLocation::Statement {
            block: block_id.raw(),
            index,
        };
        match statement {
            Statement::Assign { place, rvalue } => {
                visit_rvalue_operands_mut(rvalue, &mut |operand| {
                    rewrite_operand(operand, location, cache, alias, memory);
                });
                // PERF: In the 60-case suite, exact load/store-back pairs cost
                // an address chain and store in every affected loop iteration.
                // The live MemorySSA-keyed cache entry and unchanged Place
                // prove the write restores the value already at that address.
                if !matches!(place, Place::Local(_)) && redundant_store_back(place, rvalue, cache) {
                    remove[index] = true;
                    stores_removed += 1;
                    changed = true;
                    continue;
                }
                visit_place_operands_mut(place, &mut |operand| {
                    rewrite_operand(operand, location, cache, alias, memory);
                });
                match place {
                    Place::Local(local) => {
                        kill_local(*local, cache);
                        record_local_load(*local, rvalue, location, cache, alias, memory);
                    }
                    Place::Global(_) | Place::Deref(_) | Place::Index { .. } => {
                        kill_may_alias_place(place, stored_value(rvalue), cache, alias);
                        record_memory_write(place, rvalue, location, cache, alias, memory);
                    }
                }
            }
            Statement::Store { address, value, .. } => {
                visit_operand_uses_mut(address, &mut |operand| {
                    rewrite_operand(operand, location, cache, alias, memory);
                });
                visit_operand_uses_mut(value, &mut |operand| {
                    rewrite_operand(operand, location, cache, alias, memory);
                });
                kill_may_alias_address(address, Some(value), cache, alias);
            }
            Statement::ZeroInit { place, .. } => {
                visit_place_operands_mut(place, &mut |operand| {
                    rewrite_operand(operand, location, cache, alias, memory);
                });
                kill_may_alias_place(place, None, cache, alias);
            }
        }
        changed |= *statement != before;
    }
    let before = block.terminator.clone();
    rewrite_terminator(
        &mut block.terminator,
        MemoryLocation::Terminator {
            block: block_id.raw(),
        },
        cache,
        alias,
        memory,
    );
    changed |= block.terminator != before;
    let mut index = 0;
    block.statements.retain(|_| {
        let keep = !remove[index];
        index += 1;
        keep
    });
    (changed, stores_removed)
}

fn record_local_load(
    local: LocalId,
    rvalue: &Rvalue,
    location: MemoryLocation,
    cache: &mut BTreeMap<LoadVersionKey, CachedValue>,
    alias: &AliasFacts,
    memory: &MemorySsaLite,
) {
    match rvalue {
        Rvalue::Use(Operand::Copy(place)) => {
            // Invariant: after `local = place`, every later spelling of
            // `place` observes the new value of `local`. If `local` helped
            // form the loaded address, the just-loaded value belongs to the
            // old address expression and cannot be cached for the new one.
            if local_uses_in_place(place).contains(&local)
                || !local_value_is_cacheable(local, alias)
            {
                return;
            }
            if let Some(version) = load_version_key(place, location, alias, memory) {
                cache.insert(version, cached_copy_local_load(local, place));
            }
        }
        Rvalue::Load(place) => {
            // Same address-stability boundary as copy loads: the destination
            // cannot also be an address input for the cached dynamic place.
            if local_uses_in_place(place).contains(&local)
                || !local_value_is_cacheable(local, alias)
            {
                return;
            }
            if let Some(version) = load_version_key(place, location, alias, memory) {
                cache.insert(version, cached_copy_local_load(local, place));
            }
        }
        Rvalue::Use(_) | Rvalue::Unary { .. } | Rvalue::Binary { .. } | Rvalue::Cast { .. } => {}
        Rvalue::AddressOf(_) => {}
    }
}

fn record_memory_write(
    place: &Place,
    rvalue: &Rvalue,
    location: MemoryLocation,
    cache: &mut BTreeMap<LoadVersionKey, CachedValue>,
    alias: &AliasFacts,
    memory: &MemorySsaLite,
) {
    let Some(version) = store_version_key(place, location, alias, memory) else {
        return;
    };
    let Rvalue::Use(value) = rvalue else {
        return;
    };
    if is_cacheable_value(value, alias) {
        cache.insert(
            version,
            CachedValue {
                value: value.clone(),
                uses: local_uses_in_place(place)
                    .into_iter()
                    .chain(local_uses_in_operand(value))
                    .collect(),
                loaded_from: None,
            },
        );
    }
}

fn rewrite_terminator(
    terminator: &mut Terminator,
    location: MemoryLocation,
    cache: &mut BTreeMap<LoadVersionKey, CachedValue>,
    alias: &AliasFacts,
    memory: &MemorySsaLite,
) {
    visit_terminator_operands_mut(terminator, &mut |operand| {
        rewrite_operand(operand, location, cache, alias, memory);
    });
    if matches!(terminator, Terminator::Call { .. }) {
        cache.clear();
    }
}

fn rewrite_operand(
    operand: &mut Operand,
    location: MemoryLocation,
    cache: &BTreeMap<LoadVersionKey, CachedValue>,
    alias: &AliasFacts,
    memory: &MemorySsaLite,
) {
    let Operand::Copy(place) = operand else {
        return;
    };
    if let Some(version) = load_version_key(place, location, alias, memory) {
        if let Some(cached) = cache.get(&version) {
            *operand = cached.value.clone();
        }
    }
}

fn kill_local(local: LocalId, cache: &mut BTreeMap<LoadVersionKey, CachedValue>) {
    cache.retain(|_, cached| {
        !cached.uses.contains(&local) && !operand_mentions_local(&cached.value, local)
    });
}

fn cached_copy_local_load(local: LocalId, loaded_place: &Place) -> CachedValue {
    let mut uses = local_uses_in_place(loaded_place);
    if !uses.contains(&local) {
        uses.push(local);
    }
    CachedValue {
        value: copy_local(local),
        // A dynamic address is identified by both its MemoryKey and the
        // current values of its local address operands. Invalidating on those
        // local definitions prevents reusing `a[i]` after `i` changes.
        uses,
        loaded_from: Some(loaded_place.clone()),
    }
}

fn redundant_store_back(
    place: &Place,
    rvalue: &Rvalue,
    cache: &BTreeMap<LoadVersionKey, CachedValue>,
) -> bool {
    let Rvalue::Use(value) = rvalue else {
        return false;
    };
    cache
        .values()
        .any(|cached| cached.loaded_from.as_ref() == Some(place) && cached.value == *value)
}

fn stored_value(rvalue: &Rvalue) -> Option<&Operand> {
    let Rvalue::Use(value) = rvalue else {
        return None;
    };
    Some(value)
}

fn load_cache_key(place: &Place, alias: &AliasFacts) -> Option<MemoryKey> {
    alias
        .precise_place_key(place)
        .or_else(|| alias.locally_stable_exact_place_key(place))
}

fn load_version_key(
    place: &Place,
    location: MemoryLocation,
    alias: &AliasFacts,
    memory: &MemorySsaLite,
) -> Option<LoadVersionKey> {
    let key = load_cache_key(place, alias)?;
    let key_def = memory.key_use_def_at(location, &key)?;
    Some(LoadVersionKey { key, key_def })
}

fn store_version_key(
    place: &Place,
    location: MemoryLocation,
    alias: &AliasFacts,
    memory: &MemorySsaLite,
) -> Option<LoadVersionKey> {
    let key = load_cache_key(place, alias)?;
    let key_def = memory.key_def_at(location, &key)?;
    Some(LoadVersionKey { key, key_def })
}

fn kill_may_alias_place(
    place: &Place,
    stored_value: Option<&Operand>,
    cache: &mut BTreeMap<LoadVersionKey, CachedValue>,
    alias: &AliasFacts,
) {
    cache.retain(|version, cached| {
        !alias.key_may_alias_place(&version.key, place)
            || stored_value.is_some_and(|value| value == &cached.value)
    });
}

fn kill_may_alias_address(
    address: &Operand,
    stored_value: Option<&Operand>,
    cache: &mut BTreeMap<LoadVersionKey, CachedValue>,
    alias: &AliasFacts,
) {
    cache.retain(|version, cached| {
        !alias.key_may_alias_address(&version.key, address)
            || stored_value.is_some_and(|value| value == &cached.value)
    });
}

fn is_cacheable_value(value: &Operand, alias: &AliasFacts) -> bool {
    match value {
        Operand::Const(_) => true,
        // Invariant: a store-to-load cache records the value at the store,
        // not an expression to evaluate again at the later load. A copied
        // plain local is a stable value only while no indirect write can
        // change its storage; `precise_place_key` proves that boundary.
        Operand::Copy(place) => {
            matches!(place.as_ref(), Place::Local(_)) && alias.precise_place_key(place).is_some()
        }
        Operand::Move(_) => false,
    }
}

fn local_value_is_cacheable(local: LocalId, alias: &AliasFacts) -> bool {
    // A cached load is represented by a copy of its destination local. That
    // copy remains the originally loaded value only when the local cannot be
    // changed through an unmodelled indirect write.
    matches!(
        alias.precise_place_key(&Place::Local(local)),
        Some(MemoryKey::Local(raw)) if raw == local.raw()
    )
}
