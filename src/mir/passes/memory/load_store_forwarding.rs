use std::collections::BTreeMap;

use crate::error::CompileError;
use crate::mir::analysis::alias::{AliasFacts, MemoryKey};
use crate::mir::analysis::memory_ssa::{MemoryLocation, MemorySsaLite, ReachingMemoryDef};
use crate::mir::core::cfg::{block_index, forward_successors, predecessor_counts};
use crate::mir::core::expr::copy_local;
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
    _counters: &mut PassCounters,
) -> Result<ChangeSet, CompileError> {
    let alias = analyses.alias();
    let memory = analyses.memory();
    let pred_count = predecessor_counts(function)?;
    let mut incoming = vec![None; function.blocks.len()];
    let block_ids = function.blocks.ids().collect::<Vec<_>>();
    let mut changed = false;
    for block_id in block_ids {
        let index = block_index(function, block_id)?;
        let mut cache = incoming[index].take().unwrap_or_default();
        let targets = {
            let Some(block) = function.blocks.get_mut(block_id) else {
                return Err(CompileError::new("internal error: missing MIR block"));
            };
            changed |= forward_block(block_id, block, &mut cache, alias, memory);
            forward_successors(block)
        };
        for target in targets {
            let target_index = block_index(function, target)?;
            if pred_count[target_index] == 1 && target.raw() > block_id.raw() {
                incoming[target_index] = Some(cache.clone());
            }
        }
    }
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
) -> bool {
    let mut changed = false;
    for (index, statement) in block.statements.iter_mut().enumerate() {
        let before = statement.clone();
        let location = MemoryLocation::Statement {
            block: block_id.raw(),
            index,
        };
        match statement {
            Statement::Assign { place, rvalue } => {
                rewrite_place_operands(place, location, cache, alias, memory);
                rewrite_rvalue_operands(rvalue, location, cache, alias, memory);
                match place {
                    Place::Local(local) => {
                        kill_local(*local, cache);
                        record_local_load(*local, rvalue, location, cache, alias, memory);
                    }
                    Place::Global(_) | Place::Deref(_) | Place::Index { .. } => {
                        kill_may_alias_place(place, cache, alias);
                        record_memory_write(place, rvalue, location, cache, alias, memory);
                    }
                }
            }
            Statement::Store { address, value, .. } => {
                rewrite_operand(address, location, cache, alias, memory);
                rewrite_operand(value, location, cache, alias, memory);
                kill_may_alias_address(address, cache, alias);
            }
            Statement::ZeroInit { place, .. } => {
                rewrite_place_operands(place, location, cache, alias, memory);
                kill_may_alias_place(place, cache, alias);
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
    changed || block.terminator != before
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
            if let Some(version) = load_version_key(place, location, alias, memory) {
                cache.insert(version, cached_copy_local_load(local, place));
            }
        }
        Rvalue::Load(place) => {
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
    if is_cacheable_value(value) {
        cache.insert(
            version,
            CachedValue {
                value: value.clone(),
                uses: local_uses_in_place(place)
                    .into_iter()
                    .chain(local_uses_in_operand(value))
                    .collect(),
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
    match terminator {
        Terminator::Goto(_) | Terminator::Unreachable => {}
        Terminator::SwitchBool { discr, .. } => {
            rewrite_operand(discr, location, cache, alias, memory)
        }
        Terminator::SwitchInt { discr, .. } => {
            rewrite_operand(discr, location, cache, alias, memory)
        }
        Terminator::Call {
            args, destination, ..
        } => {
            for arg in args {
                rewrite_operand(arg, location, cache, alias, memory);
            }
            if let Some(destination) = destination {
                rewrite_place_operands(destination, location, cache, alias, memory);
            }
            cache.clear();
        }
        Terminator::Return(Some(value)) => rewrite_operand(value, location, cache, alias, memory),
        Terminator::Return(None) => {}
    }
}

fn rewrite_rvalue_operands(
    rvalue: &mut Rvalue,
    location: MemoryLocation,
    cache: &BTreeMap<LoadVersionKey, CachedValue>,
    alias: &AliasFacts,
    memory: &MemorySsaLite,
) {
    match rvalue {
        Rvalue::Use(operand) => rewrite_operand(operand, location, cache, alias, memory),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => {
            rewrite_operand(arg, location, cache, alias, memory)
        }
        Rvalue::Binary { lhs, rhs, .. } => {
            rewrite_operand(lhs, location, cache, alias, memory);
            rewrite_operand(rhs, location, cache, alias, memory);
        }
        Rvalue::AddressOf(place) | Rvalue::Load(place) => {
            rewrite_place_operands(place, location, cache, alias, memory)
        }
    }
}

fn rewrite_operand(
    operand: &mut Operand,
    location: MemoryLocation,
    cache: &BTreeMap<LoadVersionKey, CachedValue>,
    alias: &AliasFacts,
    memory: &MemorySsaLite,
) {
    match operand {
        Operand::Const(_) | Operand::Move(_) => {}
        Operand::Copy(place) => {
            if let Some(version) = load_version_key(place, location, alias, memory) {
                if let Some(cached) = cache.get(&version) {
                    *operand = cached.value.clone();
                    return;
                }
            }
            rewrite_place_operands(place, location, cache, alias, memory);
        }
    }
}

fn rewrite_place_operands(
    place: &mut Place,
    location: MemoryLocation,
    cache: &BTreeMap<LoadVersionKey, CachedValue>,
    alias: &AliasFacts,
    memory: &MemorySsaLite,
) {
    match place {
        Place::Local(_) | Place::Global(_) | Place::Deref(_) => {}
        Place::Index { base, index, .. } => {
            rewrite_place_operands(base, location, cache, alias, memory);
            rewrite_operand(index, location, cache, alias, memory);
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
    }
}

fn load_cache_key(place: &Place, alias: &AliasFacts) -> Option<MemoryKey> {
    alias
        .precise_place_key(place)
        .or_else(|| alias.exact_place_key(place))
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
    cache: &mut BTreeMap<LoadVersionKey, CachedValue>,
    alias: &AliasFacts,
) {
    cache.retain(|version, _| !alias.key_may_alias_place(&version.key, place));
}

fn kill_may_alias_address(
    address: &Operand,
    cache: &mut BTreeMap<LoadVersionKey, CachedValue>,
    alias: &AliasFacts,
) {
    cache.retain(|version, _| !alias.key_may_alias_address(&version.key, address));
}

fn is_cacheable_value(value: &Operand) -> bool {
    matches!(value, Operand::Const(_) | Operand::Copy(_))
}
