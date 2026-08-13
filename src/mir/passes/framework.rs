use std::collections::BTreeMap;

use crate::error::CompileError;
use crate::mir::analysis::alias::AliasFacts;
use crate::mir::analysis::memory_ssa::MemorySsaLite;
use crate::mir::analysis::range::RangeFacts;
use crate::mir::analysis::reaching_definition::ReachingDefinitionAnalysis;
use crate::mir::analysis::scev::ScevAnalysis;
use crate::mir::analysis::value_stability::ValueStabilityAnalysis;
use crate::mir::analysis::{Cfg, DominatorTree, LoopInfo, LoopNestAnalysis, NaturalLoop};
use crate::mir::core::loop_shape::{CountedLoop, analyze_counted_loop};
use crate::mir::pass_manager::{MirPassContext, PassOutcome};
use crate::mir::passes::counters::PassCounters;
use crate::mir::{MirFunction, MirProgram};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PassInfo {
    /// Canonical public pass ID used for stats, timing, and new dump filters.
    /// Keep this as a compiler concept name, not an implementation-status name.
    pub name: &'static str,
    pub disable_env: Option<&'static str>,
    /// Backward-compatible debug filter names. These allow old scripts to keep
    /// working while new diagnostics converge on LLVM-style pass IDs.
    pub legacy_names: &'static [&'static str],
    /// This pass only aggregates child passes run through the shared pass
    /// manager. Child outcomes therefore perform all required invalidation.
    pub nested_pipeline: bool,
}

impl PassInfo {
    pub const fn new(name: &'static str) -> Self {
        Self {
            name,
            disable_env: None,
            legacy_names: &[],
            nested_pipeline: false,
        }
    }

    pub const fn disabled_by(name: &'static str, env: &'static str) -> Self {
        Self {
            name,
            disable_env: Some(env),
            legacy_names: &[],
            nested_pipeline: false,
        }
    }

    pub const fn with_legacy_names(mut self, legacy_names: &'static [&'static str]) -> Self {
        self.legacy_names = legacy_names;
        self
    }

    pub const fn as_nested_pipeline(mut self) -> Self {
        self.nested_pipeline = true;
        self
    }

    pub fn matches(self, pattern: &str) -> bool {
        self.name == pattern || self.legacy_names.contains(&pattern)
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ChangeSet {
    pub cfg: bool,
    pub scalar_values: bool,
    pub address_values: bool,
    pub memory_effects: bool,
    pub locals: bool,
    pub function_list: bool,
}

impl ChangeSet {
    pub const fn none() -> Self {
        Self {
            cfg: false,
            scalar_values: false,
            address_values: false,
            memory_effects: false,
            locals: false,
            function_list: false,
        }
    }

    pub const fn scalar_values() -> Self {
        Self {
            scalar_values: true,
            ..Self::none()
        }
    }

    pub const fn address_values() -> Self {
        Self {
            address_values: true,
            ..Self::none()
        }
    }

    pub const fn memory() -> Self {
        Self {
            memory_effects: true,
            ..Self::none()
        }
    }

    pub const fn cfg() -> Self {
        Self {
            cfg: true,
            ..Self::none()
        }
    }

    pub const fn locals() -> Self {
        Self {
            locals: true,
            ..Self::none()
        }
    }

    pub const fn function_list() -> Self {
        Self {
            function_list: true,
            ..Self::none()
        }
    }

    pub const fn all() -> Self {
        Self {
            cfg: true,
            scalar_values: true,
            address_values: true,
            memory_effects: true,
            locals: true,
            function_list: true,
        }
    }

    pub const fn is_empty(self) -> bool {
        !self.cfg
            && !self.scalar_values
            && !self.address_values
            && !self.memory_effects
            && !self.locals
            && !self.function_list
    }

    pub const fn union(self, other: Self) -> Self {
        Self {
            cfg: self.cfg || other.cfg,
            scalar_values: self.scalar_values || other.scalar_values,
            address_values: self.address_values || other.address_values,
            memory_effects: self.memory_effects || other.memory_effects,
            locals: self.locals || other.locals,
            function_list: self.function_list || other.function_list,
        }
    }

    pub const fn preserved(self) -> PassOutcome {
        PassOutcome::program(self)
    }

    pub const fn preserved_if(self, changed: bool) -> PassOutcome {
        if changed {
            self.preserved()
        } else {
            PassOutcome::All
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AnalysisUsage {
    pub cfg: bool,
    pub dom: bool,
    pub loops: bool,
    pub loop_nest: bool,
    pub alias: bool,
    pub reaching: bool,
    pub range: bool,
    pub scev: bool,
    pub memory: bool,
    pub value_stability: bool,
}

impl AnalysisUsage {
    pub const fn none() -> Self {
        Self {
            cfg: false,
            dom: false,
            loops: false,
            loop_nest: false,
            alias: false,
            reaching: false,
            range: false,
            scev: false,
            memory: false,
            value_stability: false,
        }
    }

    pub const fn value_stability() -> Self {
        Self {
            value_stability: true,
            ..Self::none()
        }
    }

    pub const fn loops() -> Self {
        Self {
            cfg: true,
            dom: true,
            loops: true,
            ..Self::none()
        }
    }

    pub const fn loop_nest() -> Self {
        Self {
            cfg: true,
            dom: true,
            loops: true,
            loop_nest: true,
            ..Self::none()
        }
    }

    pub const fn memory() -> Self {
        Self {
            cfg: true,
            alias: true,
            memory: true,
            ..Self::none()
        }
    }

    pub const fn scev_loops() -> Self {
        Self {
            cfg: true,
            dom: true,
            loops: true,
            scev: true,
            ..Self::none()
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct AnalysisSnapshot {
    pub cfg: Option<Cfg>,
    pub dom: Option<DominatorTree>,
    pub loops: Option<LoopInfo>,
    pub loop_nest: Option<LoopNestAnalysis>,
    pub alias: Option<AliasFacts>,
    pub reaching: Option<ReachingDefinitionAnalysis>,
    pub range: Option<RangeFacts>,
    pub scev: Option<ScevAnalysis>,
    pub memory: Option<MemorySsaLite>,
    pub value_stability: Option<ValueStabilityAnalysis>,
}

impl AnalysisSnapshot {
    pub fn cfg(&self) -> &Cfg {
        self.cfg.as_ref().expect("pass requested cfg analysis")
    }

    pub fn dom(&self) -> &DominatorTree {
        self.dom
            .as_ref()
            .expect("pass requested dominator analysis")
    }

    pub fn loops(&self) -> &LoopInfo {
        self.loops.as_ref().expect("pass requested loop analysis")
    }

    pub fn loop_nest(&self) -> &LoopNestAnalysis {
        self.loop_nest
            .as_ref()
            .expect("pass requested loop nest analysis")
    }

    pub fn alias(&self) -> &AliasFacts {
        self.alias.as_ref().expect("pass requested alias analysis")
    }

    pub fn scev(&self) -> &ScevAnalysis {
        self.scev.as_ref().expect("pass requested scev analysis")
    }

    pub fn range(&self) -> &RangeFacts {
        self.range.as_ref().expect("pass requested range analysis")
    }

    pub fn counted_loop(
        &self,
        function: &MirFunction,
        natural_loop: &NaturalLoop,
    ) -> Option<CountedLoop> {
        analyze_counted_loop(function, self.cfg(), natural_loop, self.scev())
    }

    pub fn forward_lt_loop(
        &self,
        function: &MirFunction,
        natural_loop: &NaturalLoop,
    ) -> Option<CountedLoop> {
        let counted = self.counted_loop(function, natural_loop)?;
        counted.has_forward_lt_guard().then_some(counted)
    }

    pub fn exact_forward_lt_loop(
        &self,
        function: &MirFunction,
        natural_loop: &NaturalLoop,
    ) -> Option<CountedLoop> {
        let counted = self.forward_lt_loop(function, natural_loop)?;
        counted.has_exact_forward_lt_guard().then_some(counted)
    }

    pub fn memory(&self) -> &MemorySsaLite {
        self.memory
            .as_ref()
            .expect("pass requested memory ssa analysis")
    }

    pub fn try_value_stability(&self) -> Option<&ValueStabilityAnalysis> {
        self.value_stability.as_ref()
    }
}

#[derive(Debug, Clone, Copy)]
pub struct FunctionPassDriver {
    pass_info: PassInfo,
    usage: AnalysisUsage,
}

impl FunctionPassDriver {
    pub const fn new(pass_info: PassInfo, usage: AnalysisUsage) -> Self {
        Self { pass_info, usage }
    }

    pub fn run(
        self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
        mut run_function: impl FnMut(
            &mut MirFunction,
            &AnalysisSnapshot,
            &mut PassCounters,
        ) -> Result<ChangeSet, CompileError>,
    ) -> Result<PassOutcome, CompileError> {
        let mut changes = BTreeMap::new();
        let mut counters = PassCounters::default();

        for function in &mut program.functions {
            let snapshot = ctx.snapshot_function(function, self.usage);
            let change = run_function(function, &snapshot, &mut counters)?;
            if !change.is_empty() {
                changes.insert(function.symbol, change);
            }
        }

        counters.record(self.pass_info.name, ctx);
        Ok(PassOutcome::functions(changes))
    }
}
