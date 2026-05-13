use std::collections::{BTreeMap, BTreeSet};

use crate::error::CompileError;
use crate::mir::passes::MirPass;
use crate::mir::{
    BasicBlock, LocalId, MirFunction, MirProgram, Operand, Place, Rvalue, Statement, Terminator,
};

pub struct CopyProp;

impl MirPass for CopyProp {
    fn name(&self) -> &'static str {
        "copy-prop"
    }

    fn run(&mut self, program: &mut MirProgram) -> Result<(), CompileError> {
        for function in &mut program.functions {
            propagate_function(function);
        }
        Ok(())
    }
}

fn propagate_function(function: &mut MirFunction) {
    let address_taken = address_taken_locals(function);
    for (_, block) in function.blocks.iter_mut() {
        propagate_block(block, &address_taken);
    }
}

fn propagate_block(block: &mut BasicBlock, address_taken: &BTreeSet<u32>) {
    let mut copies = BTreeMap::<u32, Operand>::new();
    for statement in &mut block.statements {
        match statement {
            Statement::Assign { place, rvalue } => {
                rewrite_place_operands(place, &copies);
                rewrite_rvalue_operands(rvalue, &copies);
                if let Place::Local(local) = place {
                    kill_local(*local, &mut copies);
                    if !address_taken.contains(&local.raw()) {
                        if let Rvalue::Use(operand) = rvalue {
                            if let Some(operand) =
                                simple_replacement(operand, *local, address_taken)
                            {
                                copies.insert(local.raw(), operand);
                            }
                        }
                    }
                } else {
                    retain_safe_across_memory_write(&mut copies, address_taken);
                }
            }
            Statement::Store { address, value, .. } => {
                rewrite_operand(address, &copies);
                rewrite_operand(value, &copies);
                retain_safe_across_memory_write(&mut copies, address_taken);
            }
            Statement::ZeroInit { place, .. } => {
                rewrite_place_operands(place, &copies);
                retain_safe_across_memory_write(&mut copies, address_taken);
            }
        }
    }
    rewrite_terminator(&mut block.terminator, &mut copies);
}

fn rewrite_terminator(terminator: &mut Terminator, copies: &mut BTreeMap<u32, Operand>) {
    match terminator {
        Terminator::Goto(_) | Terminator::Unreachable => {}
        Terminator::SwitchBool { discr, .. } => rewrite_operand(discr, copies),
        Terminator::Call {
            args, destination, ..
        } => {
            for arg in args {
                rewrite_operand(arg, copies);
            }
            if let Some(destination) = destination {
                rewrite_place_operands(destination, copies);
            }
            copies.clear();
        }
        Terminator::Return(Some(value)) => rewrite_operand(value, copies),
        Terminator::Return(None) => {}
    }
}

fn rewrite_rvalue_operands(rvalue: &mut Rvalue, copies: &BTreeMap<u32, Operand>) {
    match rvalue {
        Rvalue::Use(operand) => rewrite_operand(operand, copies),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => rewrite_operand(arg, copies),
        Rvalue::Binary { lhs, rhs, .. } => {
            rewrite_operand(lhs, copies);
            rewrite_operand(rhs, copies);
        }
        Rvalue::AddressOf(place) | Rvalue::Load(place) => rewrite_place_operands(place, copies),
    }
}

fn rewrite_operand(operand: &mut Operand, copies: &BTreeMap<u32, Operand>) {
    let mut current = operand.clone();
    for _ in 0..16 {
        let (Operand::Copy(place) | Operand::Move(place)) = &current else {
            break;
        };
        let Place::Local(local) = place.as_ref() else {
            break;
        };
        let Some(next) = copies.get(&local.raw()).cloned() else {
            break;
        };
        if next == current {
            break;
        }
        current = next;
    }
    *operand = current;
    if let Operand::Copy(place) | Operand::Move(place) = operand {
        rewrite_place_operands(place, copies);
    }
}

fn rewrite_place_operands(place: &mut Place, copies: &BTreeMap<u32, Operand>) {
    match place {
        Place::Local(_) | Place::Global(_) | Place::Deref(_) => {}
        Place::Index { base, index, .. } => {
            rewrite_place_operands(base, copies);
            rewrite_operand(index, copies);
        }
    }
}

fn simple_replacement(
    operand: &Operand,
    assigned: LocalId,
    address_taken: &BTreeSet<u32>,
) -> Option<Operand> {
    match operand {
        Operand::Const(_) => Some(operand.clone()),
        Operand::Copy(place) => match place.as_ref() {
            Place::Local(local) if *local != assigned && !address_taken.contains(&local.raw()) => {
                Some(operand.clone())
            }
            _ => None,
        },
        Operand::Move(_) => None,
    }
}

fn retain_safe_across_memory_write(
    copies: &mut BTreeMap<u32, Operand>,
    address_taken: &BTreeSet<u32>,
) {
    copies.retain(|assigned, operand| {
        !address_taken.contains(assigned)
            && operand_safe_across_memory_write(operand, address_taken)
    });
}

fn operand_safe_across_memory_write(operand: &Operand, address_taken: &BTreeSet<u32>) -> bool {
    match operand {
        Operand::Const(_) => true,
        Operand::Copy(place) => matches!(
            place.as_ref(),
            Place::Local(local) if !address_taken.contains(&local.raw())
        ),
        Operand::Move(_) => false,
    }
}

fn address_taken_locals(function: &MirFunction) -> BTreeSet<u32> {
    let mut locals = BTreeSet::new();
    for (_, block) in function.blocks.iter() {
        for statement in &block.statements {
            if let Statement::Assign {
                rvalue: Rvalue::AddressOf(place),
                ..
            } = statement
            {
                mark_addressed_place(place, &mut locals);
            }
        }
    }
    locals
}

fn mark_addressed_place(place: &Place, out: &mut BTreeSet<u32>) {
    match place {
        Place::Local(local) => {
            out.insert(local.raw());
        }
        Place::Global(_) | Place::Deref(_) => {}
        Place::Index { base, .. } => mark_addressed_place(base, out),
    }
}

fn kill_local(local: LocalId, copies: &mut BTreeMap<u32, Operand>) {
    copies.remove(&local.raw());
    copies.retain(|_, operand| !operand_mentions_local(operand, local));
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
