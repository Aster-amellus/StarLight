use std::collections::BTreeMap;

use crate::error::CompileError;
use crate::mir::passes::MirPass;
use crate::mir::{BasicBlock, LocalId, MirProgram, Operand, Place, Rvalue, Statement, Terminator};

pub struct LoadStoreForward;

#[derive(Debug, Clone)]
struct CachedValue {
    value: Operand,
    uses: Vec<LocalId>,
}

impl MirPass for LoadStoreForward {
    fn name(&self) -> &'static str {
        "load-store-forward"
    }

    fn run(&mut self, program: &mut MirProgram) -> Result<(), CompileError> {
        for function in &mut program.functions {
            for (_, block) in function.blocks.iter_mut() {
                forward_block(block);
            }
        }
        Ok(())
    }
}

fn forward_block(block: &mut BasicBlock) {
    let mut memory = BTreeMap::<String, CachedValue>::new();
    for statement in &mut block.statements {
        match statement {
            Statement::Assign { place, rvalue } => {
                rewrite_place_operands(place, &memory);
                rewrite_rvalue_operands(rvalue, &memory);
                match place {
                    Place::Local(local) => {
                        kill_local(*local, &mut memory);
                        record_local_load(*local, rvalue, &mut memory);
                    }
                    Place::Global(_) | Place::Deref(_) | Place::Index { .. } => {
                        memory.clear();
                        record_memory_write(place, rvalue, &mut memory);
                    }
                }
            }
            Statement::Store { address, value, .. } => {
                rewrite_operand(address, &memory);
                rewrite_operand(value, &memory);
                memory.clear();
            }
            Statement::ZeroInit { place, .. } => {
                rewrite_place_operands(place, &memory);
                memory.clear();
            }
        }
    }
    rewrite_terminator(&mut block.terminator, &mut memory);
}

fn record_local_load(local: LocalId, rvalue: &Rvalue, memory: &mut BTreeMap<String, CachedValue>) {
    match rvalue {
        Rvalue::Use(Operand::Copy(place)) => {
            if let Some(key) = memory_place_key(place) {
                memory.insert(key, cached_copy_local(local));
            }
        }
        Rvalue::Load(place) => {
            if let Some(key) = memory_place_key(place) {
                memory.insert(key, cached_copy_local(local));
            }
        }
        Rvalue::Use(_) | Rvalue::Unary { .. } | Rvalue::Binary { .. } | Rvalue::Cast { .. } => {}
        Rvalue::AddressOf(_) => {}
    }
}

fn record_memory_write(place: &Place, rvalue: &Rvalue, memory: &mut BTreeMap<String, CachedValue>) {
    let Some(key) = memory_place_key(place) else {
        return;
    };
    let Rvalue::Use(value) = rvalue else {
        return;
    };
    if is_cacheable_value(value) {
        memory.insert(
            key,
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

fn rewrite_terminator(terminator: &mut Terminator, memory: &mut BTreeMap<String, CachedValue>) {
    match terminator {
        Terminator::Goto(_) | Terminator::Unreachable => {}
        Terminator::SwitchBool { discr, .. } => rewrite_operand(discr, memory),
        Terminator::Call {
            args, destination, ..
        } => {
            for arg in args {
                rewrite_operand(arg, memory);
            }
            if let Some(destination) = destination {
                rewrite_place_operands(destination, memory);
            }
            memory.clear();
        }
        Terminator::Return(Some(value)) => rewrite_operand(value, memory),
        Terminator::Return(None) => {}
    }
}

fn rewrite_rvalue_operands(rvalue: &mut Rvalue, memory: &BTreeMap<String, CachedValue>) {
    match rvalue {
        Rvalue::Use(operand) => rewrite_operand(operand, memory),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => rewrite_operand(arg, memory),
        Rvalue::Binary { lhs, rhs, .. } => {
            rewrite_operand(lhs, memory);
            rewrite_operand(rhs, memory);
        }
        Rvalue::AddressOf(place) | Rvalue::Load(place) => rewrite_place_operands(place, memory),
    }
}

fn rewrite_operand(operand: &mut Operand, memory: &BTreeMap<String, CachedValue>) {
    match operand {
        Operand::Const(_) | Operand::Move(_) => {}
        Operand::Copy(place) => {
            if let Some(key) = memory_place_key(place) {
                if let Some(cached) = memory.get(&key) {
                    *operand = cached.value.clone();
                    return;
                }
            }
            rewrite_place_operands(place, memory);
        }
    }
}

fn rewrite_place_operands(place: &mut Place, memory: &BTreeMap<String, CachedValue>) {
    match place {
        Place::Local(_) | Place::Global(_) | Place::Deref(_) => {}
        Place::Index { base, index, .. } => {
            rewrite_place_operands(base, memory);
            rewrite_operand(index, memory);
        }
    }
}

fn kill_local(local: LocalId, memory: &mut BTreeMap<String, CachedValue>) {
    memory.retain(|_, cached| {
        !cached.uses.contains(&local) && !operand_mentions_local(&cached.value, local)
    });
}

fn cached_copy_local(local: LocalId) -> CachedValue {
    CachedValue {
        value: Operand::Copy(Box::new(Place::Local(local))),
        uses: vec![local],
    }
}

fn memory_place_key(place: &Place) -> Option<String> {
    match place {
        Place::Local(_) => None,
        Place::Global(_) | Place::Deref(_) | Place::Index { .. } => Some(format!("{place:?}")),
    }
}

fn is_cacheable_value(value: &Operand) -> bool {
    matches!(value, Operand::Const(_) | Operand::Copy(_))
}

fn operand_mentions_local(operand: &Operand, local: LocalId) -> bool {
    match operand {
        Operand::Const(_) => false,
        Operand::Copy(place) | Operand::Move(place) => place_mentions_local(place, local),
    }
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

fn local_uses_in_operand(operand: &Operand) -> Vec<LocalId> {
    let mut out = Vec::new();
    match operand {
        Operand::Const(_) => {}
        Operand::Copy(place) | Operand::Move(place) => collect_place_uses(place, &mut out),
    }
    out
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
