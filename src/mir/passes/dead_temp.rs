use crate::error::CompileError;
use crate::mir::passes::MirPass;
use crate::mir::{
    LocalId, LocalKind, MirFunction, MirProgram, Operand, Place, Rvalue, Statement, Terminator,
};

pub struct DeadTempElim;

impl MirPass for DeadTempElim {
    fn name(&self) -> &'static str {
        "dead-temp-elim"
    }

    fn run(&mut self, program: &mut MirProgram) -> Result<(), CompileError> {
        for function in &mut program.functions {
            eliminate_function(function)?;
        }
        Ok(())
    }
}

fn eliminate_function(function: &mut MirFunction) -> Result<(), CompileError> {
    let local_kinds = function
        .locals
        .iter()
        .map(|(_, local)| local.kind)
        .collect::<Vec<_>>();

    loop {
        let use_counts = count_uses(function)?;
        let mut changed = false;
        for (_, block) in function.blocks.iter_mut() {
            let before = block.statements.len();
            block
                .statements
                .retain(|statement| !is_dead_temp_assignment(statement, &local_kinds, &use_counts));
            changed |= block.statements.len() != before;
        }
        if !changed {
            break;
        }
    }

    Ok(())
}

fn count_uses(function: &MirFunction) -> Result<Vec<usize>, CompileError> {
    let mut counts = vec![0; function.locals.len()];
    for (_, block) in function.blocks.iter() {
        for statement in &block.statements {
            count_statement_uses(statement, &mut counts)?;
        }
        count_terminator_uses(&block.terminator, &mut counts)?;
    }
    Ok(counts)
}

fn count_statement_uses(statement: &Statement, counts: &mut [usize]) -> Result<(), CompileError> {
    match statement {
        Statement::Assign { place, rvalue } => {
            count_place_write_uses(place, counts)?;
            count_rvalue_uses(rvalue, counts)
        }
        Statement::Store { address, value, .. } => {
            count_operand_uses(address, counts)?;
            count_operand_uses(value, counts)
        }
        Statement::ZeroInit { place, .. } => count_place_write_uses(place, counts),
    }
}

fn count_terminator_uses(
    terminator: &Terminator,
    counts: &mut [usize],
) -> Result<(), CompileError> {
    match terminator {
        Terminator::Goto(_) | Terminator::Unreachable => Ok(()),
        Terminator::SwitchBool { discr, .. } => count_operand_uses(discr, counts),
        Terminator::Call {
            args, destination, ..
        } => {
            for arg in args {
                count_operand_uses(arg, counts)?;
            }
            if let Some(destination) = destination {
                count_place_write_uses(destination, counts)?;
            }
            Ok(())
        }
        Terminator::Return(value) => {
            if let Some(value) = value {
                count_operand_uses(value, counts)?;
            }
            Ok(())
        }
    }
}

fn count_rvalue_uses(rvalue: &Rvalue, counts: &mut [usize]) -> Result<(), CompileError> {
    match rvalue {
        Rvalue::Use(operand) => count_operand_uses(operand, counts),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => count_operand_uses(arg, counts),
        Rvalue::Binary { lhs, rhs, .. } => {
            count_operand_uses(lhs, counts)?;
            count_operand_uses(rhs, counts)
        }
        Rvalue::AddressOf(place) | Rvalue::Load(place) => count_place_read_uses(place, counts),
    }
}

fn count_operand_uses(operand: &Operand, counts: &mut [usize]) -> Result<(), CompileError> {
    match operand {
        Operand::Const(_) => Ok(()),
        Operand::Copy(place) | Operand::Move(place) => count_place_read_uses(place, counts),
    }
}

fn count_place_read_uses(place: &Place, counts: &mut [usize]) -> Result<(), CompileError> {
    match place {
        Place::Local(local) | Place::Deref(local) => count_local_use(*local, counts),
        Place::Global(_) => Ok(()),
        Place::Index { base, index, .. } => {
            count_place_read_uses(base, counts)?;
            count_operand_uses(index, counts)
        }
    }
}

fn count_place_write_uses(place: &Place, counts: &mut [usize]) -> Result<(), CompileError> {
    match place {
        Place::Local(_) | Place::Global(_) => Ok(()),
        Place::Deref(local) => count_local_use(*local, counts),
        Place::Index { base, index, .. } => {
            count_place_read_uses(base, counts)?;
            count_operand_uses(index, counts)
        }
    }
}

fn count_local_use(local: LocalId, counts: &mut [usize]) -> Result<(), CompileError> {
    let Some(count) = counts.get_mut(local.raw() as usize) else {
        return Err(CompileError::new(format!(
            "internal error: MIR local %{} is out of range",
            local.raw()
        )));
    };
    *count += 1;
    Ok(())
}

fn is_dead_temp_assignment(
    statement: &Statement,
    local_kinds: &[LocalKind],
    use_counts: &[usize],
) -> bool {
    let Statement::Assign {
        place: Place::Local(local),
        rvalue,
    } = statement
    else {
        return false;
    };

    is_temp(local_kinds, *local)
        && use_counts
            .get(local.raw() as usize)
            .is_some_and(|count| *count == 0)
        && rvalue_is_side_effect_free(rvalue)
}

fn rvalue_is_side_effect_free(rvalue: &Rvalue) -> bool {
    match rvalue {
        Rvalue::Use(_)
        | Rvalue::Unary { .. }
        | Rvalue::Binary { .. }
        | Rvalue::Cast { .. }
        | Rvalue::AddressOf(_) => true,
        Rvalue::Load(_) => false,
    }
}

fn is_temp(local_kinds: &[LocalKind], local: LocalId) -> bool {
    local_kinds
        .get(local.raw() as usize)
        .is_some_and(|kind| *kind == LocalKind::Temp)
}
