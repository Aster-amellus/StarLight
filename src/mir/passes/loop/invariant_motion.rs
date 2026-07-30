use std::collections::HashSet;

use crate::mir::{
    BasicBlockId, LocalId, MirFunction, Operand, Place, Rvalue, Statement, Terminator,
};

pub(crate) fn outside_local_uses(
    function: &MirFunction,
    loop_blocks: &HashSet<BasicBlockId>,
) -> HashSet<LocalId> {
    let mut uses = HashSet::new();
    for (block_id, block) in function.blocks.iter() {
        if loop_blocks.contains(&block_id) {
            continue;
        }
        for statement in &block.statements {
            collect_statement_uses(statement, &mut uses);
        }
        collect_terminator_uses(&block.terminator, &mut uses);
    }
    uses
}

fn collect_statement_uses(statement: &Statement, out: &mut HashSet<LocalId>) {
    match statement {
        Statement::Assign { place, rvalue } => {
            collect_rvalue_uses(rvalue, out);
            collect_place_address_uses(place, out);
        }
        Statement::Store { address, value, .. } => {
            collect_operand_uses(address, out);
            collect_operand_uses(value, out);
        }
        Statement::ZeroInit { place, .. } => collect_place_address_uses(place, out),
    }
}

fn collect_terminator_uses(terminator: &Terminator, out: &mut HashSet<LocalId>) {
    match terminator {
        Terminator::SwitchBool { discr, .. } => collect_operand_uses(discr, out),
        Terminator::SwitchInt { discr, .. } => collect_operand_uses(discr, out),
        Terminator::Call {
            args, destination, ..
        } => {
            for arg in args {
                collect_operand_uses(arg, out);
            }
            if let Some(destination) = destination {
                collect_place_address_uses(destination, out);
            }
        }
        Terminator::Return(Some(value)) => collect_operand_uses(value, out),
        Terminator::Goto(_) | Terminator::Return(None) | Terminator::Unreachable => {}
    }
}

fn collect_rvalue_uses(rvalue: &Rvalue, out: &mut HashSet<LocalId>) {
    match rvalue {
        Rvalue::Use(operand) => collect_operand_uses(operand, out),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => collect_operand_uses(arg, out),
        Rvalue::Binary { lhs, rhs, .. } => {
            collect_operand_uses(lhs, out);
            collect_operand_uses(rhs, out);
        }
        Rvalue::AddressOf(place) | Rvalue::Load(place) => collect_place_address_uses(place, out),
    }
}

fn collect_operand_uses(operand: &Operand, out: &mut HashSet<LocalId>) {
    match operand {
        Operand::Copy(place) | Operand::Move(place) => collect_place_value_uses(place, out),
        Operand::Const(_) => {}
    }
}

fn collect_place_value_uses(place: &Place, out: &mut HashSet<LocalId>) {
    match place {
        Place::Local(local) | Place::Deref(local) => {
            out.insert(*local);
        }
        Place::Index { base, index, .. } => {
            collect_place_address_uses(base, out);
            collect_operand_uses(index, out);
        }
        Place::Global(_) => {}
    }
}

fn collect_place_address_uses(place: &Place, out: &mut HashSet<LocalId>) {
    match place {
        Place::Deref(local) => {
            out.insert(*local);
        }
        Place::Index { base, index, .. } => {
            collect_place_address_uses(base, out);
            collect_operand_uses(index, out);
        }
        Place::Local(_) | Place::Global(_) => {}
    }
}
