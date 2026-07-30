use std::collections::BTreeSet;

use crate::mir::analysis::Cfg;
use crate::mir::{BasicBlockId, MirFunction, Operand, Terminator};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BoolCombine {
    And,
    Or,
}

#[derive(Debug, Clone)]
pub(crate) enum ConditionalPredicate {
    Direct {
        condition: Operand,
        update_on_true: bool,
    },
    ShortCircuit {
        kind: BoolCombine,
        second: BasicBlockId,
        first_condition: Operand,
        second_condition: Operand,
    },
}

impl ConditionalPredicate {
    pub(crate) fn extra_block(&self) -> Option<BasicBlockId> {
        match self {
            Self::Direct { .. } => None,
            Self::ShortCircuit { second, .. } => Some(*second),
        }
    }
}

/// Exact single-entry conditional region whose selected arm reaches one join.
///
/// The descriptor proves only CFG closure. Consumers decide whether predicate
/// evaluation and the selected arm are safe to speculate or rewrite.
#[derive(Debug, Clone)]
pub(crate) struct ScalarConditionalRegion {
    pub(crate) entry: BasicBlockId,
    pub(crate) update: BasicBlockId,
    pub(crate) join: BasicBlockId,
    pub(crate) predicate: ConditionalPredicate,
}

impl ScalarConditionalRegion {
    pub(crate) fn analyze(function: &MirFunction, cfg: &Cfg, entry: BasicBlockId) -> Option<Self> {
        Self::direct(function, cfg, entry).or_else(|| Self::short_circuit(function, cfg, entry))
    }

    fn direct(function: &MirFunction, cfg: &Cfg, entry: BasicBlockId) -> Option<Self> {
        let Terminator::SwitchBool {
            discr,
            false_target,
            true_target,
        } = &function.blocks.get(entry)?.terminator
        else {
            return None;
        };
        let (update, join, update_on_true) =
            if goto_target(function, *true_target) == Some(*false_target) {
                (*true_target, *false_target, true)
            } else if goto_target(function, *false_target) == Some(*true_target) {
                (*false_target, *true_target, false)
            } else {
                return None;
            };
        if !distinct(&[entry, update, join])
            || !exact_predecessors(cfg, update, &[entry])
            || !exact_predecessors(cfg, join, &[entry, update])
        {
            return None;
        }
        Some(Self {
            entry,
            update,
            join,
            predicate: ConditionalPredicate::Direct {
                condition: discr.clone(),
                update_on_true,
            },
        })
    }

    fn short_circuit(function: &MirFunction, cfg: &Cfg, entry: BasicBlockId) -> Option<Self> {
        let Terminator::SwitchBool {
            discr: first_condition,
            false_target: first_false,
            true_target: first_true,
        } = &function.blocks.get(entry)?.terminator
        else {
            return None;
        };
        let (kind, second, update, join, second_condition) =
            if let Some((second_condition, second_false, second_true)) =
                bool_targets(function, *first_true)
            {
                (second_false == *first_false).then_some((
                    BoolCombine::And,
                    *first_true,
                    second_true,
                    *first_false,
                    second_condition,
                ))
            } else {
                None
            }
            .or_else(|| {
                let (condition, second_false, second_true) = bool_targets(function, *first_false)?;
                (second_true == *first_true).then_some((
                    BoolCombine::Or,
                    *first_false,
                    *first_true,
                    second_false,
                    condition,
                ))
            })?;
        let update_predecessors_match = match kind {
            BoolCombine::And => exact_predecessors(cfg, update, &[second]),
            BoolCombine::Or => exact_predecessors(cfg, update, &[entry, second]),
        };
        if !distinct(&[entry, second, update, join])
            || goto_target(function, update) != Some(join)
            || !exact_predecessors(cfg, second, &[entry])
            || !update_predecessors_match
        {
            return None;
        }
        Some(Self {
            entry,
            update,
            join,
            predicate: ConditionalPredicate::ShortCircuit {
                kind,
                second,
                first_condition: first_condition.clone(),
                second_condition,
            },
        })
    }
}

fn goto_target(function: &MirFunction, block: BasicBlockId) -> Option<BasicBlockId> {
    let Terminator::Goto(target) = function.blocks.get(block)?.terminator else {
        return None;
    };
    Some(target)
}

fn bool_targets(
    function: &MirFunction,
    block: BasicBlockId,
) -> Option<(Operand, BasicBlockId, BasicBlockId)> {
    let Terminator::SwitchBool {
        discr,
        false_target,
        true_target,
    } = &function.blocks.get(block)?.terminator
    else {
        return None;
    };
    Some((discr.clone(), *false_target, *true_target))
}

fn exact_predecessors(cfg: &Cfg, block: BasicBlockId, expected: &[BasicBlockId]) -> bool {
    cfg.predecessors(block)
        .iter()
        .copied()
        .collect::<BTreeSet<_>>()
        == expected.iter().copied().collect()
}

fn distinct(blocks: &[BasicBlockId]) -> bool {
    blocks.iter().copied().collect::<BTreeSet<_>>().len() == blocks.len()
}
