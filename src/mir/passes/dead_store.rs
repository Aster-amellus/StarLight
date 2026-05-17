use std::collections::BTreeMap;

use crate::error::CompileError;
use crate::mir::analysis::alias::{AliasFacts, MemoryKey};
use crate::mir::passes::MirPass;
use crate::mir::{
    BasicBlock, MirFunction, MirProgram, Operand, Place, Rvalue, Statement, Terminator,
};

pub struct DeadStoreElim;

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
}

fn eliminate_function(function: &mut MirFunction) {
    let alias = AliasFacts::new(function);
    for (_, block) in function.blocks.iter_mut() {
        eliminate_block(block, &alias);
    }
}

fn eliminate_block(block: &mut BasicBlock, alias: &AliasFacts) {
    let mut last_write = BTreeMap::<MemoryKey, usize>::new();
    let mut remove = vec![false; block.statements.len()];

    for (index, statement) in block.statements.iter().enumerate() {
        kill_reads(statement, &mut last_write, alias);
        match statement {
            Statement::Assign { place, .. } => {
                record_write(index, place, &mut last_write, &mut remove, alias);
            }
            Statement::Store { address, .. } => {
                record_store(index, address, &mut last_write, &mut remove, alias);
            }
            Statement::ZeroInit { place, .. } => {
                record_write(index, place, &mut last_write, &mut remove, alias);
            }
        }
    }
    kill_terminator_reads(&block.terminator, &mut last_write, alias);

    let mut index = 0usize;
    block.statements.retain(|_| {
        let keep = !remove[index];
        index += 1;
        keep
    });
}

fn record_write(
    index: usize,
    place: &Place,
    last_write: &mut BTreeMap<MemoryKey, usize>,
    remove: &mut [bool],
    alias: &AliasFacts,
) {
    let Some(key) = alias.precise_place_key(place) else {
        kill_may_alias_place(place, last_write, alias);
        return;
    };
    if let Some(old_index) = last_write.insert(key, index) {
        remove[old_index] = true;
    }
}

fn record_store(
    index: usize,
    address: &Operand,
    last_write: &mut BTreeMap<MemoryKey, usize>,
    remove: &mut [bool],
    alias: &AliasFacts,
) {
    let Some(key) = alias.precise_address_key(address) else {
        kill_may_alias_address(address, last_write, alias);
        return;
    };
    if let Some(old_index) = last_write.insert(key, index) {
        remove[old_index] = true;
    }
}

fn kill_reads(
    statement: &Statement,
    last_write: &mut BTreeMap<MemoryKey, usize>,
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
    last_write: &mut BTreeMap<MemoryKey, usize>,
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
    last_write: &mut BTreeMap<MemoryKey, usize>,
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
    last_write: &mut BTreeMap<MemoryKey, usize>,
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
    last_write: &mut BTreeMap<MemoryKey, usize>,
    alias: &AliasFacts,
) {
    kill_may_alias_place(place, last_write, alias);
    kill_place_address_reads(place, last_write, alias);
}

fn kill_place_address_reads(
    place: &Place,
    last_write: &mut BTreeMap<MemoryKey, usize>,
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
    last_write: &mut BTreeMap<MemoryKey, usize>,
    alias: &AliasFacts,
) {
    last_write.retain(|key, _| !alias.key_may_alias_place(key, place));
}

fn kill_may_alias_address(
    address: &Operand,
    last_write: &mut BTreeMap<MemoryKey, usize>,
    alias: &AliasFacts,
) {
    last_write.retain(|key, _| !alias.key_may_alias_address(key, address));
}
