use std::collections::BTreeMap;

use crate::error::CompileError;
use crate::mir::analysis::alias::{AliasFacts, MemoryKey};
use crate::mir::core::cfg::{block_index, predecessor_counts};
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
        // PERF: DSE maintains its own forward last-write map and only asks AA
        // whether intervening reads may alias it. Requesting MemorySSA here
        // rebuilt an otherwise-unused O(B*A) analysis for every function.
        let usage = AnalysisUsage {
            alias: true,
            ..AnalysisUsage::none()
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
        eliminate_block(
            block_id,
            block,
            &mut last_write,
            &mut remove,
            alias,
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
    last_write: &mut BTreeMap<MemoryKey, StoreLocation>,
    remove: &mut [Vec<bool>],
    alias: &AliasFacts,
    stores_removed: &mut usize,
) {
    for (index, statement) in block.statements.iter().enumerate() {
        kill_reads(statement, last_write, alias);
        let location = StoreLocation {
            block: block_id,
            index,
        };
        match statement {
            Statement::Assign { place, .. } => {
                record_assignment(location, place, last_write, remove, alias, stores_removed);
            }
            Statement::Store { address, .. } => {
                record_store(location, address, last_write, remove, alias, stores_removed);
            }
            Statement::ZeroInit { place, .. } => {
                record_zero_init(location, place, last_write, remove, alias, stores_removed);
            }
        }
    }
    kill_terminator_reads(&block.terminator, last_write, alias);
}

fn record_assignment(
    location: StoreLocation,
    place: &Place,
    last_write: &mut BTreeMap<MemoryKey, StoreLocation>,
    remove: &mut [Vec<bool>],
    alias: &AliasFacts,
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
    if let Some(old_location) = last_write.insert(key, location) {
        mark_removed(old_location, remove, stores_removed);
    }
}

fn invalidate_address_keys(
    local: crate::mir::LocalId,
    writes: &mut BTreeMap<MemoryKey, StoreLocation>,
    alias: &AliasFacts,
) {
    writes.retain(|key, _| !alias.key_address_depends_on_local(key, local));
}

fn record_zero_init(
    location: StoreLocation,
    place: &Place,
    last_write: &mut BTreeMap<MemoryKey, StoreLocation>,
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
    if let Some(old_location) = last_write.insert(key, location) {
        mark_removed(old_location, remove, stores_removed);
    }
}

fn record_store(
    location: StoreLocation,
    address: &Operand,
    last_write: &mut BTreeMap<MemoryKey, StoreLocation>,
    remove: &mut [Vec<bool>],
    alias: &AliasFacts,
    stores_removed: &mut usize,
) {
    let Some(key) = alias.precise_address_key(address) else {
        kill_may_alias_address(address, last_write, alias);
        return;
    };
    if let Some(old_location) = last_write.insert(key, location) {
        mark_removed(old_location, remove, stores_removed);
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

fn kill_reads(
    statement: &Statement,
    last_write: &mut BTreeMap<MemoryKey, StoreLocation>,
    alias: &AliasFacts,
) {
    match statement {
        Statement::Assign { place, rvalue } => {
            kill_place_address_reads(place, last_write, alias);
            kill_rvalue_reads(rvalue, last_write, alias);
        }
        Statement::Store { address, value, .. } => {
            kill_operand_reads(address, last_write, alias);
            kill_operand_reads(value, last_write, alias);
        }
        Statement::ZeroInit { place, .. } => {
            kill_place_address_reads(place, last_write, alias);
        }
    }
}

fn kill_terminator_reads(
    terminator: &Terminator,
    last_write: &mut BTreeMap<MemoryKey, StoreLocation>,
    alias: &AliasFacts,
) {
    match terminator {
        Terminator::SwitchBool { discr, .. } => {
            kill_operand_reads(discr, last_write, alias);
        }
        Terminator::SwitchInt { discr, .. } => {
            kill_operand_reads(discr, last_write, alias);
        }
        Terminator::Call {
            args, destination, ..
        } => {
            for arg in args {
                kill_operand_reads(arg, last_write, alias);
            }
            if let Some(destination) = destination {
                kill_place_address_reads(destination, last_write, alias);
            }
            last_write.clear();
        }
        Terminator::Return(Some(value)) => {
            kill_operand_reads(value, last_write, alias);
        }
        Terminator::Goto(_) | Terminator::Return(None) | Terminator::Unreachable => {}
    }
}

fn kill_rvalue_reads(
    rvalue: &Rvalue,
    last_write: &mut BTreeMap<MemoryKey, StoreLocation>,
    alias: &AliasFacts,
) {
    match rvalue {
        Rvalue::Use(operand) => kill_operand_reads(operand, last_write, alias),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => {
            kill_operand_reads(arg, last_write, alias);
        }
        Rvalue::Binary { lhs, rhs, .. } => {
            kill_operand_reads(lhs, last_write, alias);
            kill_operand_reads(rhs, last_write, alias);
        }
        Rvalue::AddressOf(place) => kill_place_address_reads(place, last_write, alias),
        Rvalue::Load(place) => kill_place_value_reads(place, last_write, alias),
    }
}

fn kill_operand_reads(
    operand: &Operand,
    last_write: &mut BTreeMap<MemoryKey, StoreLocation>,
    alias: &AliasFacts,
) {
    match operand {
        Operand::Const(_) => {}
        Operand::Copy(place) | Operand::Move(place) => {
            kill_place_value_reads(place, last_write, alias);
        }
    }
}

fn kill_place_value_reads(
    place: &Place,
    last_write: &mut BTreeMap<MemoryKey, StoreLocation>,
    alias: &AliasFacts,
) {
    kill_may_alias_place(place, last_write, alias);
    kill_place_address_reads(place, last_write, alias);
}

fn kill_place_address_reads(
    place: &Place,
    last_write: &mut BTreeMap<MemoryKey, StoreLocation>,
    alias: &AliasFacts,
) {
    match place {
        Place::Index { base, index, .. } => {
            kill_place_address_reads(base, last_write, alias);
            kill_operand_reads(index, last_write, alias);
        }
        Place::Deref(local) => {
            last_write.remove(&MemoryKey::Local(local.raw()));
        }
        Place::Local(_) | Place::Global(_) => {}
    }
}

fn kill_may_alias_place(
    place: &Place,
    last_write: &mut BTreeMap<MemoryKey, StoreLocation>,
    alias: &AliasFacts,
) {
    last_write.retain(|key, _| !alias.key_may_alias_place(key, place));
}

fn kill_may_alias_address(
    address: &Operand,
    last_write: &mut BTreeMap<MemoryKey, StoreLocation>,
    alias: &AliasFacts,
) {
    last_write.retain(|key, _| !alias.key_may_alias_address(key, address));
}
