use std::collections::BTreeMap;

use crate::error::CompileError;
use crate::mir::analysis::alias::{AliasFacts, MemoryKey};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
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

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct DeadStoreStats {
    stores_removed: usize,
}

impl MirPass for DeadStoreElim {
    fn name(&self) -> &'static str {
        "dead-store-elim"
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

        let mut total = DeadStoreStats::default();
        for function in &mut program.functions {
            let Some((_, alias)) = analyses
                .iter()
                .find(|(symbol, _)| *symbol == function.symbol)
            else {
                unreachable!("dead-store analyses were built for every function");
            };
            let stats = eliminate_function_with_alias(function, alias);
            total.stores_removed += stats.stores_removed;
        }
        if total.stores_removed > 0 {
            ctx.stats
                .inc(self.name(), "stores_removed", total.stores_removed);
        }
        Ok(PreservedAnalyses::None)
    }
}

fn eliminate_function(function: &mut MirFunction) -> DeadStoreStats {
    let alias = AliasFacts::new(function);
    eliminate_function_with_alias(function, &alias)
}

fn eliminate_function_with_alias(function: &mut MirFunction, alias: &AliasFacts) -> DeadStoreStats {
    let pred_count = predecessor_counts(function);
    let mut incoming = vec![None; function.blocks.len()];
    let mut remove = function
        .blocks
        .iter()
        .map(|(_, block)| vec![false; block.statements.len()])
        .collect::<Vec<_>>();
    let mut stats = DeadStoreStats::default();
    let block_ids = function.blocks.ids().collect::<Vec<_>>();

    for block_id in block_ids {
        let Some(block) = function.blocks.get(block_id) else {
            continue;
        };
        let mut last_write = block_index(function, block_id)
            .and_then(|index| incoming[index].take())
            .unwrap_or_default();
        eliminate_block(
            block_id,
            block,
            &mut last_write,
            &mut remove,
            alias,
            &mut stats,
        );
        for target in forward_successors(block_id, block, &pred_count) {
            if let Some(index) = block_index(function, target) {
                incoming[index] = Some(last_write.clone());
            }
        }
    }

    for block_id in function.blocks.ids().collect::<Vec<_>>() {
        let Some(index) = block_index(function, block_id) else {
            continue;
        };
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
    stats
}

fn eliminate_block(
    block_id: BasicBlockId,
    block: &BasicBlock,
    last_write: &mut BTreeMap<MemoryKey, StoreLocation>,
    remove: &mut [Vec<bool>],
    alias: &AliasFacts,
    stats: &mut DeadStoreStats,
) {
    for (index, statement) in block.statements.iter().enumerate() {
        kill_reads(statement, last_write, alias);
        let location = StoreLocation {
            block: block_id,
            index,
        };
        match statement {
            Statement::Assign { place, .. } => {
                record_write(location, place, last_write, remove, alias, stats);
            }
            Statement::Store { address, .. } => {
                record_store(location, address, last_write, remove, alias, stats);
            }
            Statement::ZeroInit { place, .. } => {
                record_write(location, place, last_write, remove, alias, stats);
            }
        }
    }
    kill_terminator_reads(&block.terminator, last_write, alias);
}

fn record_write(
    location: StoreLocation,
    place: &Place,
    last_write: &mut BTreeMap<MemoryKey, StoreLocation>,
    remove: &mut [Vec<bool>],
    alias: &AliasFacts,
    stats: &mut DeadStoreStats,
) {
    let Some(key) = alias.precise_place_key(place) else {
        kill_may_alias_place(place, last_write, alias);
        return;
    };
    if let Some(old_location) = last_write.insert(key, location) {
        mark_removed(old_location, remove, stats);
    }
}

fn record_store(
    location: StoreLocation,
    address: &Operand,
    last_write: &mut BTreeMap<MemoryKey, StoreLocation>,
    remove: &mut [Vec<bool>],
    alias: &AliasFacts,
    stats: &mut DeadStoreStats,
) {
    let Some(key) = alias.precise_address_key(address) else {
        kill_may_alias_address(address, last_write, alias);
        return;
    };
    if let Some(old_location) = last_write.insert(key, location) {
        mark_removed(old_location, remove, stats);
    }
}

fn mark_removed(location: StoreLocation, remove: &mut [Vec<bool>], stats: &mut DeadStoreStats) {
    let Some(block_remove) = remove.get_mut(location.block.raw() as usize) else {
        return;
    };
    let Some(slot) = block_remove.get_mut(location.index) else {
        return;
    };
    if !*slot {
        *slot = true;
        stats.stores_removed += 1;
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

fn predecessor_counts(function: &MirFunction) -> Vec<usize> {
    let mut pred_count = vec![0; function.blocks.len()];
    for (_, block) in function.blocks.iter() {
        for target in successors(block) {
            if let Some(count) = pred_count.get_mut(target.raw() as usize) {
                *count += 1;
            }
        }
    }
    pred_count
}

fn successors(block: &BasicBlock) -> Vec<BasicBlockId> {
    match &block.terminator {
        Terminator::Goto(target) | Terminator::Call { target, .. } => vec![*target],
        Terminator::SwitchBool {
            false_target,
            true_target,
            ..
        } => vec![*false_target, *true_target],
        Terminator::Return(_) | Terminator::Unreachable => Vec::new(),
    }
}

fn forward_successors(
    block_id: BasicBlockId,
    block: &BasicBlock,
    pred_count: &[usize],
) -> Vec<BasicBlockId> {
    let Terminator::Goto(target) = block.terminator else {
        return Vec::new();
    };
    if target.raw() <= block_id.raw() {
        return Vec::new();
    }
    if pred_count
        .get(target.raw() as usize)
        .is_some_and(|count| *count == 1)
    {
        vec![target]
    } else {
        Vec::new()
    }
}

fn block_index(function: &MirFunction, block_id: BasicBlockId) -> Option<usize> {
    let index = block_id.raw() as usize;
    (index < function.blocks.len()).then_some(index)
}
