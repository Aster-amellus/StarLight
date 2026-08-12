use std::collections::BTreeMap;

use super::{AvailableScalarDefs, enabled_rules, function_context};
use crate::error::CompileError;
use crate::mir::BasicBlockId;
use crate::mir::analysis::range::RangeState;
use crate::mir::core::visit::rvalue_contains_move;
use crate::mir::passes::counters::PassCounters;
use crate::mir::passes::framework::{AnalysisSnapshot, ChangeSet};
use crate::mir::{MirFunction, Rvalue, Statement};

const MAX_RVALUE_REWRITE_STEPS: usize = 8;

pub(super) fn run_function(
    function: &mut MirFunction,
    analyses: Option<&AnalysisSnapshot>,
    counters: &mut PassCounters,
) -> Result<ChangeSet, CompileError> {
    let mut changed = false;
    let range_entries = range_entries(function, analyses);
    for (block_id, block) in function.blocks.iter_mut() {
        let mut local_defs = AvailableScalarDefs::default();
        let mut range_state = range_entries
            .as_ref()
            .and_then(|states| states.get(&block_id).cloned());
        for statement in &mut block.statements {
            let Statement::Assign { rvalue, .. } = statement else {
                local_defs.clear();
                if let Some(state) = &mut range_state {
                    state.transfer_statement(statement);
                }
                continue;
            };

            counters.inc("candidates");
            if let Some(rewritten) =
                rewrite_rvalue(rvalue, &local_defs, range_state.as_ref(), counters)
            {
                *rvalue = rewritten;
                changed = true;
            }
            local_defs.update_after_statement(statement);
            if let Some(state) = &mut range_state {
                state.transfer_statement(statement);
            }
        }
    }

    if changed {
        Ok(ChangeSet::scalar_values())
    } else {
        Ok(ChangeSet::none())
    }
}

fn rewrite_rvalue(
    rvalue: &Rvalue,
    local_defs: &AvailableScalarDefs,
    range_state: Option<&RangeState>,
    counters: &mut PassCounters,
) -> Option<Rvalue> {
    // Invariant: scalar rules prove value identities only. They do not model
    // storage consumption, so no rule may rewrite an rvalue containing Move.
    if rvalue_contains_move(rvalue) {
        counters.inc("rejected_move");
        return None;
    }
    let context = function_context(local_defs, range_state);
    let mut current = rvalue.clone();
    let mut changed = false;
    for _ in 0..MAX_RVALUE_REWRITE_STEPS {
        let Some((rule_name, rewritten)) = enabled_rules().find_map(|rule| {
            (rule.apply)(&context, &current).map(|rewritten| (rule.name, rewritten))
        }) else {
            break;
        };
        if rewritten == current {
            break;
        }
        counters.inc("applied");
        counters.inc("rewrite_steps");
        counters.inc(rule_name);
        current = rewritten;
        changed = true;
    }
    changed.then_some(current)
}

fn range_entries(
    function: &MirFunction,
    analyses: Option<&AnalysisSnapshot>,
) -> Option<BTreeMap<BasicBlockId, RangeState>> {
    let range = analyses?.range.as_ref()?;
    Some(
        function
            .blocks
            .ids()
            .filter_map(|block| range.in_state(block).cloned().map(|state| (block, state)))
            .collect(),
    )
}
