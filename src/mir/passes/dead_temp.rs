use crate::error::CompileError;
use crate::mir::core::expr::binary_operation_is_total;
use crate::mir::core::visit::{
    place_address_reads_memory, visit_rvalue_locals, visit_statement_use_locals,
    visit_terminator_use_locals,
};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::counters::PassCounters;
use crate::mir::passes::framework::{AnalysisUsage, ChangeSet, FunctionPassDriver, PassInfo};
use crate::mir::{LocalId, LocalKind, MirFunction, MirProgram, Place, Rvalue, Statement};

pub struct DeadTempElim;

impl MirPass for DeadTempElim {
    fn info(&self) -> PassInfo {
        PassInfo::new("dead-temp-elimination")
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        FunctionPassDriver::new(self.info(), AnalysisUsage::none()).run(
            program,
            ctx,
            |function, _analyses, counters| eliminate_function(function, counters),
        )
    }
}

fn eliminate_function(
    function: &mut MirFunction,
    counters: &mut PassCounters,
) -> Result<ChangeSet, CompileError> {
    let local_kinds = function
        .locals
        .iter()
        .map(|(_, local)| local.kind)
        .collect::<Vec<_>>();

    let mut total_removed = 0usize;
    loop {
        let use_counts = count_uses(function)?;
        let mut changed = false;
        for (_, block) in function.blocks.iter_mut() {
            let before = block.statements.len();
            block
                .statements
                .retain(|statement| !is_dead_temp_assignment(statement, &local_kinds, &use_counts));
            let removed = before - block.statements.len();
            if removed != 0 {
                counters.add("removed_assignments", removed);
                total_removed += removed;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    if total_removed == 0 {
        Ok(ChangeSet::none())
    } else {
        Ok(ChangeSet::scalar_values())
    }
}

fn count_uses(function: &MirFunction) -> Result<Vec<usize>, CompileError> {
    let mut counts = vec![0; function.locals.len()];
    for (_, block) in function.blocks.iter() {
        for statement in &block.statements {
            let mut err = None;
            visit_statement_uses_for_dead_temp(statement, &mut |local| {
                if err.is_none() {
                    err = count_local_use(local, &mut counts).err();
                }
            });
            if let Some(err) = err {
                return Err(err);
            }
        }
        let mut err = None;
        visit_terminator_use_locals(&block.terminator, &mut |local| {
            if err.is_none() {
                err = count_local_use(local, &mut counts).err();
            }
        });
        if let Some(err) = err {
            return Err(err);
        }
    }
    Ok(counts)
}

fn visit_statement_uses_for_dead_temp(statement: &Statement, f: &mut impl FnMut(LocalId)) {
    let Statement::Assign {
        place: Place::Local(def),
        rvalue,
    } = statement
    else {
        visit_statement_use_locals(statement, f);
        return;
    };

    visit_rvalue_locals(rvalue, &mut |local| {
        if local != *def {
            f(local);
        }
    });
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
        Rvalue::Use(_) | Rvalue::Unary { .. } | Rvalue::Cast { .. } => true,
        Rvalue::Binary { op, rhs, ty, .. } => binary_operation_is_total(*op, *ty, rhs),
        // Ordinary Copy/Move loads are replaceable value reads in MIR; an
        // AddressOf with memory-valued address operands is not a replacement
        // site, so without a totality proof for those operands it stays live.
        Rvalue::AddressOf(place) => !place_address_reads_memory(place),
        Rvalue::Load(_) => false,
    }
}

fn is_temp(local_kinds: &[LocalKind], local: LocalId) -> bool {
    local_kinds
        .get(local.raw() as usize)
        .is_some_and(|kind| *kind == LocalKind::Temp)
}
