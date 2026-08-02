use std::collections::BTreeMap;

use crate::mir::core::liveness::LoopTransformAssessment;
use crate::mir::pass_manager::MirPassContext;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PassCounters {
    counters: BTreeMap<&'static str, usize>,
}

impl PassCounters {
    pub fn inc(&mut self, name: &'static str) {
        self.add(name, 1);
    }

    pub fn add(&mut self, name: &'static str, value: usize) {
        if value != 0 {
            *self.counters.entry(name).or_default() += value;
        }
    }

    pub(crate) fn record_loop_transform_budget(&mut self, budget: LoopTransformAssessment) {
        self.add(
            "budget_integer_pressure_before",
            budget.original_pressure.integer,
        );
        self.add(
            "budget_integer_pressure_after",
            budget.candidate_pressure.integer,
        );
        self.add(
            "budget_float_pressure_before",
            budget.original_pressure.float,
        );
        self.add(
            "budget_float_pressure_after",
            budget.candidate_pressure.float,
        );
        self.add("budget_cloned_statements", budget.cloned_statements);
        self.add("budget_added_blocks", budget.added_blocks);
        self.add("budget_original_loads_per_group", budget.original.loads);
        self.add("budget_candidate_loads_per_group", budget.candidate.loads);
        self.add(
            "budget_shared_loads_per_group",
            budget.candidate.shared_loads,
        );
        self.add("budget_original_stores_per_group", budget.original.stores);
        self.add("budget_candidate_stores_per_group", budget.candidate.stores);
        self.add(
            "budget_original_branches_per_group",
            budget.original.branches,
        );
        self.add(
            "budget_candidate_branches_per_group",
            budget.candidate.branches,
        );
        self.add(
            "budget_loads_saved_per_group",
            budget.loads_saved_per_group(),
        );
        self.add(
            "budget_branches_saved_per_group",
            budget.branches_saved_per_group(),
        );
        self.add(
            "budget_independent_chains",
            budget.candidate.independent_chains,
        );
        self.add(
            "budget_loop_carried_dependency_height",
            budget.candidate.loop_carried_dependency_height,
        );
    }

    pub fn reject<R: RejectReason>(&mut self, reason: R) {
        let reason_counter = reason.counter_name();
        let class_counter = reason.class().counter_name();
        self.inc(reason_counter);
        if class_counter != reason_counter {
            self.inc(class_counter);
        }
    }

    pub fn merge(&mut self, other: Self) {
        for (name, value) in other.counters {
            self.add(name, value);
        }
    }

    pub fn record(self, pass_name: &str, ctx: &mut MirPassContext) {
        for (counter, value) in self.counters {
            ctx.stats.inc(pass_name, counter, value);
        }
    }
}

pub trait RejectReason: Copy {
    fn class(self) -> RejectClass;
    fn counter_name(self) -> &'static str;
}

/// Declares a typed pass-rejection schema and its stable statistics mapping.
///
/// Keeping the classification beside each reason prevents the capability and
/// profitability matches from drifting apart as a pass evolves.
macro_rules! rejection_reasons {
    (
        $(#[$meta:meta])*
        $visibility:vis enum $name:ident {
            $(
                $variant:ident => $class:ident, $counter:literal
            ),+ $(,)?
        }
    ) => {
        $(#[$meta])*
        $visibility enum $name {
            $($variant),+
        }

        impl $name {
            const fn rejection_class(self) -> $crate::mir::passes::counters::RejectClass {
                match self {
                    $(
                        Self::$variant => $crate::mir::passes::counters::RejectClass::$class
                    ),+
                }
            }

            const fn counter_name(self) -> &'static str {
                match self {
                    $(Self::$variant => $counter),+
                }
            }
        }

        impl $crate::mir::passes::counters::RejectReason for $name {
            fn class(self) -> $crate::mir::passes::counters::RejectClass {
                self.rejection_class()
            }

            fn counter_name(self) -> &'static str {
                self.counter_name()
            }
        }
    };
}

pub(crate) use rejection_reasons;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RejectClass {
    Capability,
    Profitability,
}

impl RejectClass {
    pub const fn counter_name(self) -> &'static str {
        match self {
            Self::Capability => "rejected_capability",
            Self::Profitability => "rejected_profitability",
        }
    }
}
