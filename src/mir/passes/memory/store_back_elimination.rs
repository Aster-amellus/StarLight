use crate::error::CompileError;
use crate::mir::analysis::alias::{AliasFacts, AliasResult, MemoryKey};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::counters::PassCounters;
use crate::mir::passes::framework::{
    AnalysisSnapshot, AnalysisUsage, ChangeSet, FunctionPassDriver, PassInfo,
};
use crate::mir::passes::memory_common::{local_uses_in_place, place_mentions_local};
use crate::mir::{LocalId, MirFunction, MirProgram, Operand, Place, Rvalue, Statement};

pub struct RedundantStoreBackElim;

#[derive(Debug, Clone)]
struct LoadedValue {
    source: Place,
    key: MemoryKey,
    deps: Vec<LocalId>,
}

#[derive(Debug, Clone)]
struct TrackedLoad {
    local: LocalId,
    value: LoadedValue,
}

impl MirPass for RedundantStoreBackElim {
    fn info(&self) -> PassInfo {
        PassInfo::disabled_by(
            "store-back-elimination",
            "STARLIGHT_DISABLE_REDUNDANT_STORE_BACK_ELIM",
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
                alias: true,
                ..AnalysisUsage::none()
            },
        )
        .run(program, ctx, |function, analyses, counters| {
            eliminate_function(function, analyses, counters)
        })
    }
}

fn eliminate_function(
    function: &mut MirFunction,
    analyses: &AnalysisSnapshot,
    counters: &mut PassCounters,
) -> Result<ChangeSet, CompileError> {
    let alias = analyses.alias();
    let mut stores_removed = 0usize;
    let mut load_forwards = 0usize;
    for block_id in function.blocks.ids().collect::<Vec<_>>() {
        let Some(block) = function.blocks.get_mut(block_id) else {
            continue;
        };
        let mut loaded = Vec::new();
        let mut remove = vec![false; block.statements.len()];
        for (index, statement) in block.statements.iter_mut().enumerate() {
            match statement {
                Statement::Assign {
                    place: Place::Local(local),
                    rvalue,
                } => {
                    kill_local_def(*local, &mut loaded);
                    record_loaded_value(*local, rvalue, &mut loaded, alias);
                }
                Statement::Assign { place, rvalue } => {
                    // If the store value is a tracked source load, use the local
                    // so same-value alias stores do not kill the load fact.
                    if let Some(value_local) = loaded_value_for_source(rvalue, &loaded, alias) {
                        *rvalue = Rvalue::Use(local_operand(value_local));
                        load_forwards += 1;
                    }
                    if redundant_store_back(place, rvalue, &loaded, alias) {
                        remove[index] = true;
                        stores_removed += 1;
                    } else {
                        apply_memory_write(place, rvalue_value_local(rvalue), &mut loaded, alias);
                    }
                }
                Statement::Store { address, value, .. } => {
                    apply_address_store(address, operand_value_local(value), &mut loaded, alias);
                }
                Statement::ZeroInit { place, .. } => {
                    apply_memory_write(place, None, &mut loaded, alias);
                }
            }
        }
        let mut statement_index = 0usize;
        block.statements.retain(|_| {
            let keep = !remove[statement_index];
            statement_index += 1;
            keep
        });
    }
    counters.add("stores_removed", stores_removed);
    counters.add("load_forwards", load_forwards);
    Ok(if stores_removed > 0 || load_forwards > 0 {
        ChangeSet::memory()
    } else {
        ChangeSet::none()
    })
}

fn record_loaded_value(
    local: LocalId,
    rvalue: &Rvalue,
    loaded: &mut Vec<TrackedLoad>,
    alias: &AliasFacts,
) {
    let Some(source) = loaded_source_place(rvalue) else {
        return;
    };
    if !is_memory_place(source) || place_mentions_local(source, local) {
        return;
    }
    let Some(key) = memory_key(source, alias) else {
        return;
    };
    loaded.push(TrackedLoad {
        local,
        value: LoadedValue {
            source: source.clone(),
            key,
            deps: local_uses_in_place(source),
        },
    });
}

fn loaded_source_place(rvalue: &Rvalue) -> Option<&Place> {
    match rvalue {
        Rvalue::Use(Operand::Copy(place)) => Some(place),
        Rvalue::Load(place) => Some(place),
        Rvalue::Use(_) | Rvalue::Unary { .. } | Rvalue::Binary { .. } | Rvalue::Cast { .. } => None,
        Rvalue::AddressOf(_) => None,
    }
}

fn redundant_store_back(
    place: &Place,
    rvalue: &Rvalue,
    loaded: &[TrackedLoad],
    alias: &AliasFacts,
) -> bool {
    let Some(value_local) = rvalue_value_local(rvalue) else {
        return false;
    };
    let Some(candidate) = loaded
        .iter()
        .find(|candidate| candidate.local == value_local)
        .map(|candidate| &candidate.value)
    else {
        return false;
    };
    if place != &candidate.source {
        let Some(key) = memory_key(place, alias) else {
            return false;
        };
        return alias.keys_alias(&candidate.key, &key) == AliasResult::MustAlias;
    }
    true
}

fn loaded_value_for_source(
    rvalue: &Rvalue,
    loaded: &[TrackedLoad],
    alias: &AliasFacts,
) -> Option<LocalId> {
    let source = loaded_source_place(rvalue)?;
    loaded
        .iter()
        .find(|candidate| source_matches_loaded_value(source, &candidate.value, alias))
        .map(|candidate| candidate.local)
}

fn source_matches_loaded_value(source: &Place, loaded: &LoadedValue, alias: &AliasFacts) -> bool {
    if source == &loaded.source {
        return true;
    }
    let Some(key) = memory_key(source, alias) else {
        return false;
    };
    alias.keys_alias(&loaded.key, &key) == AliasResult::MustAlias
}

fn apply_memory_write(
    place: &Place,
    value_local: Option<LocalId>,
    loaded: &mut Vec<TrackedLoad>,
    alias: &AliasFacts,
) {
    loaded.retain(|candidate| {
        if !alias.key_may_alias_place(&candidate.value.key, place) {
            return true;
        }
        value_local == Some(candidate.local)
    });
}

fn apply_address_store(
    address: &Operand,
    value_local: Option<LocalId>,
    loaded: &mut Vec<TrackedLoad>,
    alias: &AliasFacts,
) {
    loaded.retain(|candidate| {
        if !alias.key_may_alias_address(&candidate.value.key, address) {
            return true;
        }
        value_local == Some(candidate.local)
    });
}

fn kill_local_def(local: LocalId, loaded: &mut Vec<TrackedLoad>) {
    loaded.retain(|candidate| candidate.local != local && !candidate.value.deps.contains(&local));
}

fn rvalue_value_local(rvalue: &Rvalue) -> Option<LocalId> {
    match rvalue {
        Rvalue::Use(operand) => operand_value_local(operand),
        Rvalue::Unary { .. }
        | Rvalue::Binary { .. }
        | Rvalue::Cast { .. }
        | Rvalue::AddressOf(_)
        | Rvalue::Load(_) => None,
    }
}

fn operand_value_local(operand: &Operand) -> Option<LocalId> {
    match operand {
        Operand::Copy(place) => match place.as_ref() {
            Place::Local(local) => Some(*local),
            Place::Global(_) | Place::Deref(_) | Place::Index { .. } => None,
        },
        Operand::Const(_) | Operand::Move(_) => None,
    }
}

fn local_operand(local: LocalId) -> Operand {
    Operand::Copy(Box::new(Place::Local(local)))
}

fn memory_key(place: &Place, alias: &AliasFacts) -> Option<MemoryKey> {
    alias
        .precise_place_key(place)
        .or_else(|| alias.exact_place_key(place))
}

fn is_memory_place(place: &Place) -> bool {
    matches!(
        place,
        Place::Global(_) | Place::Deref(_) | Place::Index { .. }
    )
}
