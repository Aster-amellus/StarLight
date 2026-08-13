use crate::error::CompileError;
use crate::mir::analysis::evaluation::{EvaluationFacts, EvaluationProof};
use crate::mir::analysis::range::RangeState;
use crate::mir::core::visit::{
    visit_rvalue_locals, visit_statement_use_locals, visit_terminator_use_locals,
};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::counters::PassCounters;
use crate::mir::passes::framework::{
    AnalysisSnapshot, AnalysisUsage, ChangeSet, FunctionPassDriver, PassInfo,
};
use crate::mir::{LocalId, LocalKind, MirFunction, MirProgram, Place, Statement};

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
        FunctionPassDriver::new(
            self.info(),
            AnalysisUsage {
                range: true,
                ..AnalysisUsage::none()
            },
        )
        .run(program, ctx, |function, analyses, counters| {
            eliminate_function(function, analyses, counters)
        })
    }
}

fn eliminate_function(
    function: &mut MirFunction,
    analyses: &AnalysisSnapshot,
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
        let range_entries = function
            .blocks
            .ids()
            .filter_map(|block| {
                analyses
                    .range()
                    .in_state(block)
                    .cloned()
                    .map(|state| (block, state))
            })
            .collect::<std::collections::BTreeMap<_, _>>();
        for (block_id, block) in function.blocks.iter_mut() {
            let before = block.statements.len();
            let mut range_state = range_entries.get(&block_id).cloned();
            block.statements.retain(|statement| {
                let remove = is_dead_temp_assignment(
                    statement,
                    &local_kinds,
                    &use_counts,
                    range_state.as_ref(),
                );
                if !remove {
                    if let Some(state) = &mut range_state {
                        state.transfer_statement(statement);
                    }
                }
                !remove
            });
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
    range_state: Option<&RangeState>,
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
        && matches!(
            EvaluationFacts::new(range_state).can_discard(rvalue),
            EvaluationProof::Proven
        )
}

fn is_temp(local_kinds: &[LocalKind], local: LocalId) -> bool {
    local_kinds
        .get(local.raw() as usize)
        .is_some_and(|kind| *kind == LocalKind::Temp)
}
