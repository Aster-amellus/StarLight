use std::collections::BTreeMap;

use crate::error::CompileError;
use crate::hir::ScalarType;
use crate::mir::analysis::alias::{AliasFacts, MemoryKey};
use crate::mir::analysis::evaluation::{EvaluationFacts, EvaluationProof};
use crate::mir::analysis::memory_ssa::{MemoryLocation, MemorySsaLite, StoredValueFact};
use crate::mir::analysis::range::RangeState;
use crate::mir::core::cfg::{block_index, predecessor_counts};
use crate::mir::core::expr::{
    operand_evaluation_is_discardable, place_address_evaluation_is_discardable,
};
use crate::mir::core::visit::{visit_statement_read_places, visit_terminator_read_places};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::counters::PassCounters;
use crate::mir::passes::framework::{
    AnalysisSnapshot, AnalysisUsage, ChangeSet, FunctionPassDriver, PassInfo,
};
use crate::mir::passes::memory_common::forward_successors;
use crate::mir::{
    BasicBlock, BasicBlockId, MirFunction, MirProgram, Operand, Place, Rvalue, Statement,
    Terminator,
};

pub struct DeadStoreElim;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct StoreLocation {
    block: BasicBlockId,
    index: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WriteCoverage {
    Scalar,
    ZeroInit {
        elements: usize,
        element: ScalarType,
    },
}

#[derive(Debug, Clone, Copy)]
struct PendingWrite {
    location: StoreLocation,
    coverage: WriteCoverage,
    evaluation_is_discardable: bool,
}

impl MirPass for DeadStoreElim {
    fn info(&self) -> PassInfo {
        PassInfo::disabled_by(
            "dead-store-elimination",
            "STARLIGHT_DISABLE_DEAD_STORE_ELIM",
        )
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        let usage = AnalysisUsage {
            range: true,
            ..AnalysisUsage::memory()
        };
        FunctionPassDriver::new(self.info(), usage).run(
            program,
            ctx,
            |function, analyses, counters| eliminate_function(function, analyses, counters),
        )
    }
}

fn eliminate_function(
    function: &mut MirFunction,
    analyses: &AnalysisSnapshot,
    counters: &mut PassCounters,
) -> Result<ChangeSet, CompileError> {
    let alias = analyses.alias();
    let memory = analyses.memory();
    let range = analyses.range();
    let pred_count = predecessor_counts(function)?;
    let mut incoming = vec![None; function.blocks.len()];
    let mut remove = function
        .blocks
        .iter()
        .map(|(_, block)| vec![false; block.statements.len()])
        .collect::<Vec<_>>();
    let mut stores_removed = 0usize;
    let block_ids = function.blocks.ids().collect::<Vec<_>>();

    for block_id in block_ids {
        let Some(block) = function.blocks.get(block_id) else {
            continue;
        };
        let mut last_write = incoming[block_index(function, block_id)?]
            .take()
            .unwrap_or_default();
        let range_state = range.in_state(block_id).cloned();
        eliminate_block(
            block_id,
            block,
            &mut last_write,
            &mut remove,
            alias,
            memory,
            range_state,
            &mut stores_removed,
        );
        for target in forward_successors(block_id, block, &pred_count) {
            incoming[block_index(function, target)?] = Some(last_write.clone());
        }
    }

    for block_id in function.blocks.ids().collect::<Vec<_>>() {
        let index = block_index(function, block_id)?;
        let Some(block) = function.blocks.get_mut(block_id) else {
            continue;
        };
        let mut statement_index = 0usize;
        block.statements.retain(|_| {
            let keep = !remove[index][statement_index];
            statement_index += 1;
            keep
        });
    }
    counters.add("stores_removed", stores_removed);
    Ok(if stores_removed > 0 {
        ChangeSet::memory()
    } else {
        ChangeSet::none()
    })
}

fn eliminate_block(
    block_id: BasicBlockId,
    block: &BasicBlock,
    last_write: &mut BTreeMap<MemoryKey, PendingWrite>,
    remove: &mut [Vec<bool>],
    alias: &AliasFacts,
    memory: &MemorySsaLite,
    mut range_state: Option<RangeState>,
    stores_removed: &mut usize,
) {
    for (index, statement) in block.statements.iter().enumerate() {
        visit_statement_read_places(statement, &mut |place| {
            kill_may_alias_place(place, last_write, alias);
        });
        let location = StoreLocation {
            block: block_id,
            index,
        };
        let rvalue_is_discardable = match statement {
            Statement::Assign { rvalue, .. } => matches!(
                EvaluationFacts::new(range_state.as_ref()).can_discard(rvalue),
                EvaluationProof::Proven
            ),
            Statement::Store { .. }
            | Statement::StorePointer { .. }
            | Statement::ZeroInit { .. } => false,
        };
        match statement {
            Statement::Assign { place, rvalue } => {
                record_assignment(
                    location,
                    place,
                    rvalue,
                    last_write,
                    remove,
                    alias,
                    memory,
                    rvalue_is_discardable,
                    stores_removed,
                );
            }
            Statement::Store { address, value, .. } => {
                record_store(
                    location,
                    address,
                    value,
                    last_write,
                    remove,
                    alias,
                    stores_removed,
                );
            }
            Statement::StorePointer { place, .. } => {
                kill_may_alias_place(place, last_write, alias);
            }
            Statement::ZeroInit {
                place,
                elements,
                element,
            } => {
                record_zero_init(
                    location,
                    place,
                    *elements,
                    *element,
                    last_write,
                    remove,
                    alias,
                    stores_removed,
                );
            }
        }
        if let Some(state) = &mut range_state {
            state.transfer_statement(statement);
        }
    }
    visit_terminator_read_places(&block.terminator, &mut |place| {
        kill_may_alias_place(place, last_write, alias);
    });
    if matches!(block.terminator, Terminator::Call { .. }) {
        last_write.clear();
    }
}

fn record_assignment(
    location: StoreLocation,
    place: &Place,
    rvalue: &Rvalue,
    last_write: &mut BTreeMap<MemoryKey, PendingWrite>,
    remove: &mut [Vec<bool>],
    alias: &AliasFacts,
    memory: &MemorySsaLite,
    rvalue_is_discardable: bool,
    stores_removed: &mut usize,
) {
    if let Place::Local(local) = place {
        // An exact dynamic address key names the values used to compute that
        // address. Redefining one of those values ends the key's lifetime even
        // when the pointed-to memory itself is untouched.
        invalidate_address_keys(*local, last_write, alias);
    }
    let Some(key) = alias.precise_place_key(place).or_else(|| {
        // PERF: fused producer/consumer bodies keep equal dynamic Place trees
        // in one acyclic block. Tracking that exact expression lets DSE remove
        // the forwarded producer store; the alias API admits only operands for
        // which direct local redefinition is a complete invalidator.
        alias.locally_stable_exact_place_key(place)
    }) else {
        kill_may_alias_place(place, last_write, alias);
        return;
    };
    if let Rvalue::Use(Operand::Const(value)) = rvalue {
        if memory.stored_value_before(
            alias,
            place,
            MemoryLocation::Statement {
                block: location.block.raw(),
                index: location.index,
            },
        ) == StoredValueFact::Proven(*value)
            && rvalue_is_discardable
            && place_address_evaluation_is_discardable(place)
        {
            // PERF: A same-value MemorySSA meet removes the join store without
            // extending a scalar live range or adding control flow.
            mark_removed(location, remove, stores_removed);
            return;
        }
    }
    record_write(
        key,
        PendingWrite {
            location,
            coverage: WriteCoverage::Scalar,
            evaluation_is_discardable: rvalue_is_discardable
                && place_address_evaluation_is_discardable(place),
        },
        last_write,
        remove,
        stores_removed,
    );
}

fn invalidate_address_keys(
    local: crate::mir::LocalId,
    writes: &mut BTreeMap<MemoryKey, PendingWrite>,
    alias: &AliasFacts,
) {
    writes.retain(|key, _| !alias.key_address_depends_on_local(key, local));
}

fn record_zero_init(
    location: StoreLocation,
    place: &Place,
    elements: usize,
    element: ScalarType,
    last_write: &mut BTreeMap<MemoryKey, PendingWrite>,
    remove: &mut [Vec<bool>],
    alias: &AliasFacts,
    stores_removed: &mut usize,
) {
    if let Place::Local(local) = place {
        invalidate_address_keys(*local, last_write, alias);
    }
    // A MemoryKey does not encode ZeroInit's element count. Dynamic exact
    // keys therefore cannot prove that two bulk ranges cover one another.
    let Some(key) = alias.precise_place_key(place) else {
        kill_may_alias_place(place, last_write, alias);
        return;
    };
    record_write(
        key,
        PendingWrite {
            location,
            coverage: WriteCoverage::ZeroInit { elements, element },
            evaluation_is_discardable: place_address_evaluation_is_discardable(place),
        },
        last_write,
        remove,
        stores_removed,
    );
}

fn record_store(
    location: StoreLocation,
    address: &Operand,
    value: &Operand,
    last_write: &mut BTreeMap<MemoryKey, PendingWrite>,
    remove: &mut [Vec<bool>],
    alias: &AliasFacts,
    stores_removed: &mut usize,
) {
    let Some(key) = alias.precise_address_key(address) else {
        kill_may_alias_address(address, last_write, alias);
        return;
    };
    record_write(
        key,
        PendingWrite {
            location,
            coverage: WriteCoverage::Scalar,
            evaluation_is_discardable: operand_evaluation_is_discardable(address)
                && operand_evaluation_is_discardable(value),
        },
        last_write,
        remove,
        stores_removed,
    );
}

fn record_write(
    key: MemoryKey,
    write: PendingWrite,
    last_write: &mut BTreeMap<MemoryKey, PendingWrite>,
    remove: &mut [Vec<bool>],
    stores_removed: &mut usize,
) {
    let Some(old_write) = last_write.insert(key, write) else {
        return;
    };
    // The later write must cover exactly the same byte range, and deleting the
    // old statement must not discard a partial operation, explicit load,
    // consuming Move, or memory-valued address computation.
    if old_write.coverage == write.coverage && old_write.evaluation_is_discardable {
        mark_removed(old_write.location, remove, stores_removed);
    }
}

fn mark_removed(location: StoreLocation, remove: &mut [Vec<bool>], stores_removed: &mut usize) {
    let Some(block_remove) = remove.get_mut(location.block.raw() as usize) else {
        return;
    };
    let Some(slot) = block_remove.get_mut(location.index) else {
        return;
    };
    if !*slot {
        *slot = true;
        *stores_removed += 1;
    }
}

fn kill_may_alias_place(
    place: &Place,
    last_write: &mut BTreeMap<MemoryKey, PendingWrite>,
    alias: &AliasFacts,
) {
    last_write.retain(|key, _| !alias.key_may_alias_place(key, place));
}

fn kill_may_alias_address(
    address: &Operand,
    last_write: &mut BTreeMap<MemoryKey, PendingWrite>,
    alias: &AliasFacts,
) {
    last_write.retain(|key, _| !alias.key_may_alias_address(key, address));
}
