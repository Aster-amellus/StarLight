use std::collections::BTreeMap;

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
