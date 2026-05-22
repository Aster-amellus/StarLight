use crate::error::CompileError;
use crate::mir::analysis::alias::{AliasFacts, AliasResult, MemoryKey};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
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

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct StoreBackStats {
    stores_removed: usize,
}

impl MirPass for RedundantStoreBackElim {
    fn name(&self) -> &'static str {
        "redundant-store-back-elim"
    }

    fn run(&mut self, program: &mut MirProgram) -> Result<(), CompileError> {
        for function in &mut program.functions {
            eliminate_function(function);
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
            .map(|function| (function.symbol, ctx.analyses.alias_facts(function).clone()))
            .collect::<Vec<_>>();

        let mut total = StoreBackStats::default();
        for function in &mut program.functions {
            let Some((_, alias)) = analyses
                .iter()
                .find(|(symbol, _)| *symbol == function.symbol)
            else {
                unreachable!("store-back analyses were built for every function");
            };
            let stats = eliminate_function_with_alias(function, alias);
            total.stores_removed += stats.stores_removed;
        }
        if total.stores_removed > 0 {
            ctx.stats
                .inc(self.name(), "stores_removed", total.stores_removed);
            Ok(PreservedAnalyses::None)
        } else {
            Ok(PreservedAnalyses::All)
        }
    }
}

fn eliminate_function(function: &mut MirFunction) -> StoreBackStats {
    let alias = AliasFacts::new(function);
    eliminate_function_with_alias(function, &alias)
}

fn eliminate_function_with_alias(function: &mut MirFunction, alias: &AliasFacts) -> StoreBackStats {
    let mut stats = StoreBackStats::default();
    for block_id in function.blocks.ids().collect::<Vec<_>>() {
        let Some(block) = function.blocks.get_mut(block_id) else {
            continue;
        };
        let mut loaded = Vec::new();
        let mut remove = vec![false; block.statements.len()];
        for (index, statement) in block.statements.iter().enumerate() {
            match statement {
                Statement::Assign {
                    place: Place::Local(local),
                    rvalue,
                } => {
                    kill_local_def(*local, &mut loaded);
                    record_loaded_value(*local, rvalue, &mut loaded, alias);
                }
                Statement::Assign { place, rvalue } => {
                    if redundant_store_back(place, rvalue, &loaded, alias) {
                        remove[index] = true;
                        stats.stores_removed += 1;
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
    stats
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

fn place_mentions_local(place: &Place, local: LocalId) -> bool {
    match place {
        Place::Local(candidate) | Place::Deref(candidate) => *candidate == local,
        Place::Global(_) => false,
        Place::Index { base, index, .. } => {
            place_mentions_local(base, local) || operand_mentions_local(index, local)
        }
    }
}

fn operand_mentions_local(operand: &Operand, local: LocalId) -> bool {
    match operand {
        Operand::Const(_) => false,
        Operand::Copy(place) | Operand::Move(place) => place_mentions_local(place, local),
    }
}

fn local_uses_in_place(place: &Place) -> Vec<LocalId> {
    let mut out = Vec::new();
    collect_place_uses(place, &mut out);
    out
}

fn collect_place_uses(place: &Place, out: &mut Vec<LocalId>) {
    match place {
        Place::Local(local) | Place::Deref(local) => out.push(*local),
        Place::Global(_) => {}
        Place::Index { base, index, .. } => {
            collect_place_uses(base, out);
            match index {
                Operand::Const(_) => {}
                Operand::Copy(place) | Operand::Move(place) => collect_place_uses(place, out),
            }
        }
    }
}
