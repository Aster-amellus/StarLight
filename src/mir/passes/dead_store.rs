use std::collections::{BTreeMap, HashSet};

use crate::error::CompileError;
use crate::mir::passes::MirPass;
use crate::mir::{
    BasicBlock, LocalId, LocalKind, MirFunction, MirProgram, MirType, Operand, Place, Rvalue,
    Statement, Terminator,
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
    let local_info = function
        .locals
        .iter()
        .map(|(_, local)| LocalInfo {
            kind: local.kind,
            ty: local.ty,
            object: local.object.is_some(),
        })
        .collect::<Vec<_>>();
    let address_taken = address_taken_locals(function);
    for (_, block) in function.blocks.iter_mut() {
        eliminate_block(block, &local_info, &address_taken);
    }
}

#[derive(Debug, Clone, Copy)]
struct LocalInfo {
    kind: LocalKind,
    ty: MirType,
    object: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum StoreKey {
    Local(u32),
    Global(u32),
    DerefLocal(u32),
    ConstIndex(String),
}

fn eliminate_block(
    block: &mut BasicBlock,
    local_info: &[LocalInfo],
    address_taken: &HashSet<LocalId>,
) {
    let mut last_write = BTreeMap::<StoreKey, usize>::new();
    let mut remove = vec![false; block.statements.len()];

    for (index, statement) in block.statements.iter().enumerate() {
        kill_reads(statement, &mut last_write, local_info, address_taken);
        match statement {
            Statement::Assign { place, rvalue } => {
                if !rvalue_is_side_effect_free(rvalue) {
                    last_write.clear();
                    continue;
                }
                record_write(
                    index,
                    place,
                    &mut last_write,
                    &mut remove,
                    local_info,
                    address_taken,
                );
            }
            Statement::Store { address, .. } => {
                if !record_store(index, address, &mut last_write, &mut remove) {
                    last_write.retain(|key, _| matches!(key, StoreKey::Local(_)));
                }
            }
            Statement::ZeroInit { place, .. } => {
                record_write(
                    index,
                    place,
                    &mut last_write,
                    &mut remove,
                    local_info,
                    address_taken,
                );
            }
        }
    }
    kill_terminator_reads(
        &block.terminator,
        &mut last_write,
        local_info,
        address_taken,
    );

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
    last_write: &mut BTreeMap<StoreKey, usize>,
    remove: &mut [bool],
    local_info: &[LocalInfo],
    address_taken: &HashSet<LocalId>,
) {
    let Some(key) = precise_place_key(place, local_info, address_taken) else {
        last_write.clear();
        return;
    };
    if let Some(old_index) = last_write.insert(key, index) {
        remove[old_index] = true;
    }
}

fn record_store(
    index: usize,
    address: &Operand,
    last_write: &mut BTreeMap<StoreKey, usize>,
    remove: &mut [bool],
) -> bool {
    let Some(key) = precise_address_key(address) else {
        return false;
    };
    if let Some(old_index) = last_write.insert(key, index) {
        remove[old_index] = true;
    }
    true
}

fn kill_reads(
    statement: &Statement,
    last_write: &mut BTreeMap<StoreKey, usize>,
    local_info: &[LocalInfo],
    address_taken: &HashSet<LocalId>,
) {
    match statement {
        Statement::Assign { place, rvalue } => {
            kill_place_address_reads(place, last_write, local_info, address_taken);
            kill_rvalue_reads(rvalue, last_write, local_info, address_taken);
        }
        Statement::Store { address, value, .. } => {
            kill_operand_reads(address, last_write, local_info, address_taken);
            kill_operand_reads(value, last_write, local_info, address_taken);
        }
        Statement::ZeroInit { place, .. } => {
            kill_place_address_reads(place, last_write, local_info, address_taken);
        }
    }
}

fn kill_terminator_reads(
    terminator: &Terminator,
    last_write: &mut BTreeMap<StoreKey, usize>,
    local_info: &[LocalInfo],
    address_taken: &HashSet<LocalId>,
) {
    match terminator {
        Terminator::SwitchBool { discr, .. } => {
            kill_operand_reads(discr, last_write, local_info, address_taken);
        }
        Terminator::Call {
            args, destination, ..
        } => {
            for arg in args {
                kill_operand_reads(arg, last_write, local_info, address_taken);
            }
            if let Some(destination) = destination {
                kill_place_address_reads(destination, last_write, local_info, address_taken);
            }
            last_write.clear();
        }
        Terminator::Return(Some(value)) => {
            kill_operand_reads(value, last_write, local_info, address_taken);
        }
        Terminator::Goto(_) | Terminator::Return(None) | Terminator::Unreachable => {}
    }
}

fn kill_rvalue_reads(
    rvalue: &Rvalue,
    last_write: &mut BTreeMap<StoreKey, usize>,
    local_info: &[LocalInfo],
    address_taken: &HashSet<LocalId>,
) {
    match rvalue {
        Rvalue::Use(operand) => kill_operand_reads(operand, last_write, local_info, address_taken),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => {
            kill_operand_reads(arg, last_write, local_info, address_taken);
        }
        Rvalue::Binary { lhs, rhs, .. } => {
            kill_operand_reads(lhs, last_write, local_info, address_taken);
            kill_operand_reads(rhs, last_write, local_info, address_taken);
        }
        Rvalue::AddressOf(place) => {
            kill_place_address_reads(place, last_write, local_info, address_taken)
        }
        Rvalue::Load(place) => kill_place_value_reads(place, last_write, local_info, address_taken),
    }
}

fn kill_operand_reads(
    operand: &Operand,
    last_write: &mut BTreeMap<StoreKey, usize>,
    local_info: &[LocalInfo],
    address_taken: &HashSet<LocalId>,
) {
    match operand {
        Operand::Const(_) => {}
        Operand::Copy(place) | Operand::Move(place) => {
            kill_place_value_reads(place, last_write, local_info, address_taken);
        }
    }
}

fn kill_place_value_reads(
    place: &Place,
    last_write: &mut BTreeMap<StoreKey, usize>,
    local_info: &[LocalInfo],
    address_taken: &HashSet<LocalId>,
) {
    if let Some(key) = precise_place_key(place, local_info, address_taken) {
        last_write.remove(&key);
    } else {
        last_write.clear();
    }
    kill_place_address_reads(place, last_write, local_info, address_taken);
}

fn kill_place_address_reads(
    place: &Place,
    last_write: &mut BTreeMap<StoreKey, usize>,
    local_info: &[LocalInfo],
    address_taken: &HashSet<LocalId>,
) {
    match place {
        Place::Index { base, index, .. } => {
            kill_place_address_reads(base, last_write, local_info, address_taken);
            kill_operand_reads(index, last_write, local_info, address_taken);
        }
        Place::Deref(local) => {
            last_write.remove(&StoreKey::Local(local.raw()));
        }
        Place::Local(_) | Place::Global(_) => {}
    }
}

fn precise_place_key(
    place: &Place,
    local_info: &[LocalInfo],
    address_taken: &HashSet<LocalId>,
) -> Option<StoreKey> {
    match place {
        Place::Local(local) if local_is_scalar_value(local_info, address_taken, *local) => {
            Some(StoreKey::Local(local.raw()))
        }
        Place::Global(symbol) => Some(StoreKey::Global(symbol.raw())),
        Place::Index { .. } if place_has_const_index_path(place) => {
            Some(StoreKey::ConstIndex(format!("{place:?}")))
        }
        Place::Local(_) | Place::Deref(_) | Place::Index { .. } => None,
    }
}

fn precise_address_key(address: &Operand) -> Option<StoreKey> {
    let Operand::Copy(place) = address else {
        return None;
    };
    let Place::Local(local) = place.as_ref() else {
        return None;
    };
    Some(StoreKey::DerefLocal(local.raw()))
}

fn local_is_scalar_value(
    local_info: &[LocalInfo],
    address_taken: &HashSet<LocalId>,
    local: LocalId,
) -> bool {
    local_info.get(local.raw() as usize).is_some_and(|info| {
        !info.object
            && matches!(
                info.ty,
                MirType::I32 | MirType::F32 | MirType::Pointer { .. }
            )
            && !address_taken.contains(&local)
            && matches!(
                info.kind,
                LocalKind::Source | LocalKind::Temp | LocalKind::Param
            )
    })
}

fn place_has_const_index_path(place: &Place) -> bool {
    match place {
        Place::Global(_) => true,
        Place::Local(_) => true,
        Place::Index { base, index, .. } => {
            matches!(index, Operand::Const(_)) && place_has_const_index_path(base)
        }
        Place::Deref(_) => false,
    }
}

fn rvalue_is_side_effect_free(rvalue: &Rvalue) -> bool {
    !matches!(rvalue, Rvalue::Load(_))
}

fn address_taken_locals(function: &MirFunction) -> HashSet<LocalId> {
    let mut out = HashSet::new();
    for (_, block) in function.blocks.iter() {
        for statement in &block.statements {
            match statement {
                Statement::Assign {
                    rvalue: Rvalue::AddressOf(place),
                    ..
                }
                | Statement::ZeroInit { place, .. } => collect_address_taken_place(place, &mut out),
                Statement::Assign { .. } | Statement::Store { .. } => {}
            }
        }
    }
    out
}

fn collect_address_taken_place(place: &Place, out: &mut HashSet<LocalId>) {
    match place {
        Place::Local(local) => {
            out.insert(*local);
        }
        Place::Index { base, .. } => collect_address_taken_place(base, out),
        Place::Global(_) | Place::Deref(_) => {}
    }
}
