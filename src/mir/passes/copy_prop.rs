use std::collections::{BTreeMap, BTreeSet};

use crate::error::CompileError;
use crate::mir::core::visit::operand_value_uses_local;
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::counters::{PassCounters, RejectClass, RejectReason};
use crate::mir::passes::framework::{AnalysisUsage, ChangeSet, FunctionPassDriver, PassInfo};
use crate::mir::{
    BasicBlock, LocalId, MirFunction, MirProgram, Operand, Place, Rvalue, Statement, Terminator,
};

pub struct CopyProp;

impl MirPass for CopyProp {
    fn info(&self) -> PassInfo {
        PassInfo::new("copy-propagation")
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        FunctionPassDriver::new(self.info(), AnalysisUsage::none()).run(
            program,
            ctx,
            |function, _analyses, counters| Ok(propagate_function(function, counters)),
        )
    }
}

fn propagate_function(function: &mut MirFunction, counters: &mut PassCounters) -> ChangeSet {
    let address_taken = address_taken_locals(function);
    let mut changed = false;
    for (_, block) in function.blocks.iter_mut() {
        changed |= propagate_block(block, &address_taken, counters);
    }
    if changed {
        ChangeSet::address_values()
    } else {
        ChangeSet::none()
    }
}

fn propagate_block(
    block: &mut BasicBlock,
    address_taken: &BTreeSet<LocalId>,
    counters: &mut PassCounters,
) -> bool {
    let mut changed = false;
    let mut copies = BTreeMap::<LocalId, Operand>::new();
    for statement in &mut block.statements {
        let before = statement.clone();
        match statement {
            Statement::Assign { place, rvalue } => {
                rewrite_place_operands(place, &copies);
                rewrite_rvalue_operands(rvalue, &copies);
                canonicalize_address_of_deref(rvalue, counters);
                if let Place::Local(local) = place {
                    kill_local(*local, &mut copies);
                    if !address_taken.contains(local) {
                        if let Rvalue::Use(operand) = rvalue {
                            counters.inc("candidates");
                            if let Some(operand) =
                                simple_replacement(operand, *local, address_taken)
                            {
                                copies.insert(*local, operand);
                            } else {
                                counters.reject(CopyPropReject::UnsupportedValue);
                            }
                        } else {
                            counters.reject(CopyPropReject::UnsupportedValue);
                        }
                    } else {
                        counters.reject(CopyPropReject::AddressTaken);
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
        if *statement != before {
            counters.inc("applied");
            changed = true;
        }
    }
    let before = block.terminator.clone();
    rewrite_terminator(&mut block.terminator, &mut copies);
    if block.terminator != before {
        counters.inc("applied");
        changed = true;
    }
    changed
}

fn rewrite_terminator(terminator: &mut Terminator, copies: &mut BTreeMap<LocalId, Operand>) {
    match terminator {
        Terminator::Goto(_) | Terminator::Unreachable => {}
        Terminator::SwitchBool { discr, .. } => rewrite_operand(discr, copies),
        Terminator::SwitchInt { discr, .. } => rewrite_operand(discr, copies),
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

fn rewrite_rvalue_operands(rvalue: &mut Rvalue, copies: &BTreeMap<LocalId, Operand>) {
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

fn rewrite_operand(operand: &mut Operand, copies: &BTreeMap<LocalId, Operand>) {
    let mut current = operand.clone();
    for _ in 0..16 {
        let (Operand::Copy(place) | Operand::Move(place)) = &current else {
            break;
        };
        let Place::Local(local) = place.as_ref() else {
            break;
        };
        let Some(next) = copies.get(local).cloned() else {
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

fn rewrite_place_operands(place: &mut Place, copies: &BTreeMap<LocalId, Operand>) {
    match place {
        Place::Local(_) | Place::Global(_) => {}
        Place::Deref(pointer) => {
            let mut operand = Operand::Copy(Box::new(Place::Local(*pointer)));
            rewrite_operand(&mut operand, copies);
            let Operand::Copy(replacement) = operand else {
                return;
            };
            let Place::Local(replacement) = replacement.as_ref() else {
                return;
            };
            *pointer = *replacement;
        }
        Place::Index { base, index, .. } => {
            rewrite_place_operands(base, copies);
            rewrite_operand(index, copies);
        }
    }
}

fn canonicalize_address_of_deref(rvalue: &mut Rvalue, counters: &mut PassCounters) {
    let Rvalue::AddressOf(Place::Deref(pointer)) = rvalue else {
        return;
    };
    let pointer = *pointer;
    // PERF: `&*pointer` only reproduces the pointer value; it does not access
    // memory. Exposing the identity as a copy lets this pass forward loop
    // cursors into loads/stores instead of leaving a dynamic backend `mv`.
    *rvalue = Rvalue::Use(Operand::Copy(Box::new(Place::Local(pointer))));
    counters.inc("folded_address_of_deref");
}

fn simple_replacement(
    operand: &Operand,
    assigned: LocalId,
    address_taken: &BTreeSet<LocalId>,
) -> Option<Operand> {
    match operand {
        Operand::Const(_) => Some(operand.clone()),
        Operand::Copy(place) => match place.as_ref() {
            Place::Local(local) if *local != assigned && !address_taken.contains(local) => {
                Some(operand.clone())
            }
            _ => None,
        },
        Operand::Move(_) => None,
    }
}

fn retain_safe_across_memory_write(
    copies: &mut BTreeMap<LocalId, Operand>,
    address_taken: &BTreeSet<LocalId>,
) {
    copies.retain(|assigned, operand| {
        !address_taken.contains(assigned)
            && operand_safe_across_memory_write(operand, address_taken)
    });
}

fn operand_safe_across_memory_write(operand: &Operand, address_taken: &BTreeSet<LocalId>) -> bool {
    match operand {
        Operand::Const(_) => true,
        Operand::Copy(place) => matches!(
            place.as_ref(),
            Place::Local(local) if !address_taken.contains(local)
        ),
        Operand::Move(_) => false,
    }
}

fn address_taken_locals(function: &MirFunction) -> BTreeSet<LocalId> {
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

fn mark_addressed_place(place: &Place, out: &mut BTreeSet<LocalId>) {
    match place {
        Place::Local(local) => {
            out.insert(*local);
        }
        Place::Global(_) | Place::Deref(_) => {}
        Place::Index { base, .. } => mark_addressed_place(base, out),
    }
}

fn kill_local(local: LocalId, copies: &mut BTreeMap<LocalId, Operand>) {
    copies.remove(&local);
    copies.retain(|_, operand| !operand_value_uses_local(operand, local));
}

#[derive(Clone, Copy)]
enum CopyPropReject {
    AddressTaken,
    UnsupportedValue,
}

impl RejectReason for CopyPropReject {
    fn class(self) -> RejectClass {
        match self {
            Self::AddressTaken | Self::UnsupportedValue => RejectClass::Capability,
        }
    }

    fn counter_name(self) -> &'static str {
        match self {
            Self::AddressTaken => "rejected_address_taken",
            Self::UnsupportedValue => "rejected_value",
        }
    }
}
