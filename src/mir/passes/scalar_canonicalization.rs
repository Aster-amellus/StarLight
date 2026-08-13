#[path = "scalar_canonicalization/arithmetic.rs"]
mod arithmetic;
#[path = "scalar_canonicalization/bitwise.rs"]
mod bitwise;
#[path = "scalar_canonicalization/boolean.rs"]
mod boolean;
#[path = "scalar_canonicalization/divisibility.rs"]
mod divisibility;
#[path = "scalar_canonicalization/engine.rs"]
mod engine;
#[path = "scalar_canonicalization/linear.rs"]
mod linear;

use std::collections::BTreeMap;

use crate::error::CompileError;
use crate::mir::analysis::range::RangeState;
use crate::mir::core::visit::{rvalue_contains_move, rvalue_uses_local};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::framework::{AnalysisUsage, FunctionPassDriver, PassInfo};
use crate::mir::{LocalId, MirProgram, Operand, Place, Rvalue, Statement};

#[derive(Debug, Default, Clone, PartialEq)]
pub(super) struct AvailableScalarDefs {
    defs: BTreeMap<LocalId, Rvalue>,
}

impl AvailableScalarDefs {
    fn clear(&mut self) {
        self.defs.clear();
    }

    fn get(&self, local: LocalId) -> Option<&Rvalue> {
        self.defs.get(&local)
    }

    fn kill_local(&mut self, local: LocalId) {
        self.defs.remove(&local);
        self.defs
            .retain(|_, existing| !rvalue_uses_local(existing, local));
    }

    fn update_after_statement(&mut self, statement: &Statement) {
        let Statement::Assign {
            place: Place::Local(local),
            rvalue,
        } = statement
        else {
            self.clear();
            return;
        };

        self.kill_local(*local);
        // Available definitions may be expanded into a later rvalue. A
        // Move-bearing definition is not reusable: expansion would execute
        // its storage consumption again while the original definition stays.
        if rvalue_contains_move(rvalue) {
            return;
        }
        self.defs.insert(*local, rvalue.clone());
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct ScalarRuleContext<'a> {
    available_defs: &'a AvailableScalarDefs,
    range_state: Option<&'a RangeState>,
}

impl<'a> ScalarRuleContext<'a> {
    pub(super) fn local_def(&self, operand: &Operand) -> Option<&'a Rvalue> {
        let Operand::Copy(place) = operand else {
            return None;
        };
        let Place::Local(local) = place.as_ref() else {
            return None;
        };
        self.available_defs.get(*local)
    }

    pub(super) fn proves_boolean(&self, operand: &Operand) -> bool {
        // PERF: Reusing the shared {0,1} fact removes redundant RV64GC boolean
        // normalizations even when the proof crosses a CFG join.
        self.range_state
            .is_some_and(|range| range.proves_boolean(operand))
    }
}

#[derive(Clone, Copy)]
pub(super) struct ScalarRule {
    name: &'static str,
    apply: fn(&ScalarRuleContext<'_>, &Rvalue) -> Option<Rvalue>,
}

impl ScalarRule {
    pub(super) const fn new(
        name: &'static str,
        apply: fn(&ScalarRuleContext<'_>, &Rvalue) -> Option<Rvalue>,
    ) -> Self {
        Self { name, apply }
    }
}

pub struct ScalarCanonicalization;

impl MirPass for ScalarCanonicalization {
    fn info(&self) -> PassInfo {
        PassInfo::disabled_by(
            "scalar-canonicalization",
            "STARLIGHT_DISABLE_SCALAR_CANONICALIZATION",
        )
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        FunctionPassDriver::new(self.info(), self.analysis_usage()).run(
            program,
            ctx,
            |function, analyses, counters| engine::run_function(function, Some(analyses), counters),
        )
    }
}

impl ScalarCanonicalization {
    fn analysis_usage(&self) -> AnalysisUsage {
        AnalysisUsage {
            range: true,
            ..AnalysisUsage::none()
        }
    }
}

pub(super) fn enabled_rules() -> impl Iterator<Item = &'static ScalarRule> {
    arithmetic::rules()
        .iter()
        .chain(bitwise::rules())
        .chain(boolean::rules())
        .chain(divisibility::rules())
        .chain(linear::rules())
}

pub(super) fn function_context<'a>(
    available_defs: &'a AvailableScalarDefs,
    range_state: Option<&'a RangeState>,
) -> ScalarRuleContext<'a> {
    ScalarRuleContext {
        available_defs,
        range_state,
    }
}
