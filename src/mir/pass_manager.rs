use std::collections::{BTreeMap, BTreeSet};
use std::time::{Duration, Instant};

use crate::error::CompileError;
use crate::hir::SymbolId;
use crate::mir::analysis::alias::AliasFacts;
use crate::mir::analysis::memory_ssa::MemorySsaLite;
use crate::mir::analysis::range::RangeFacts;
use crate::mir::analysis::reaching_definition::ReachingDefinitionAnalysis;
use crate::mir::analysis::scev::ScevAnalysis;
use crate::mir::analysis::value_stability::ValueStabilityAnalysis;
use crate::mir::analysis::{Cfg, DominatorTree, LoopInfo, LoopNestAnalysis};
use crate::mir::dump_mir;
use crate::mir::passes::MirPass;
use crate::mir::passes::framework::{AnalysisSnapshot, AnalysisUsage, ChangeSet, PassInfo};
use crate::mir::verify_mir_program;
use crate::mir::{MirFunction, MirProgram};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum MirAnalysisKind {
    Cfg,
    DominatorTree,
    LoopInfo,
    LoopNest,
    AliasFacts,
    ReachingDefinition,
    RangeFacts,
    Scev,
    MemorySsa,
    ValueStability,
}

impl MirAnalysisKind {
    fn stat_name(self) -> &'static str {
        match self {
            Self::Cfg => "cfg",
            Self::DominatorTree => "dom",
            Self::LoopInfo => "loop-info",
            Self::LoopNest => "loop-nest",
            Self::AliasFacts => "alias",
            Self::ReachingDefinition => "reaching-def",
            Self::RangeFacts => "range",
            Self::Scev => "scev",
            Self::MemorySsa => "memory-ssa",
            Self::ValueStability => "value-stability",
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AnalysisSet {
    kinds: BTreeSet<MirAnalysisKind>,
}

impl AnalysisSet {
    pub fn new(kinds: impl IntoIterator<Item = MirAnalysisKind>) -> Self {
        Self {
            kinds: kinds.into_iter().collect(),
        }
    }

    pub fn contains(&self, kind: MirAnalysisKind) -> bool {
        self.kinds.contains(&kind)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PassOutcome {
    Program(ChangeSet),
    Functions(BTreeMap<SymbolId, ChangeSet>),
}

impl Default for PassOutcome {
    fn default() -> Self {
        Self::All
    }
}

impl PassOutcome {
    #[allow(non_upper_case_globals)]
    pub const All: Self = Self::Program(ChangeSet::none());
    #[allow(non_upper_case_globals)]
    pub const None: Self = Self::Program(ChangeSet::all());

    pub const fn program(change: ChangeSet) -> Self {
        Self::Program(change)
    }

    pub fn functions(changes: BTreeMap<SymbolId, ChangeSet>) -> Self {
        Self::Functions(changes)
    }

    pub fn changed(&self) -> bool {
        match self {
            Self::Program(change) => !change.is_empty(),
            Self::Functions(changes) => changes.values().any(|change| !change.is_empty()),
        }
    }

    pub fn aggregate_change(&self) -> ChangeSet {
        match self {
            Self::Program(change) => *change,
            Self::Functions(changes) => changes
                .values()
                .copied()
                .fold(ChangeSet::none(), ChangeSet::union),
        }
    }

    pub fn preserved_analyses(&self) -> PreservedAnalysisSet {
        preserved_analyses_for(self.aggregate_change())
    }
}

/// Compatibility name for pass implementations while callers migrate to
/// `PassOutcome`. It denotes an explicit change outcome, not hand-authored
/// preservation.
pub type PreservedAnalyses = PassOutcome;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum PreservedAnalysisSet {
    All,
    #[default]
    None,
    Some(AnalysisSet),
}

#[derive(Debug, Clone, Default)]
pub struct MirAnalysisManager {
    program_epochs: BTreeMap<MirAnalysisKind, usize>,
    function_epochs: BTreeMap<(u32, MirAnalysisKind), usize>,
    stats: AnalysisCacheStats,
    cfg: BTreeMap<u32, CachedAnalysis<Cfg>>,
    dominators: BTreeMap<u32, CachedAnalysis<DominatorTree>>,
    loops: BTreeMap<u32, CachedAnalysis<LoopInfo>>,
    loop_nests: BTreeMap<u32, CachedAnalysis<LoopNestAnalysis>>,
    alias_facts: BTreeMap<u32, CachedAnalysis<AliasFacts>>,
    reaching_definitions: BTreeMap<u32, CachedAnalysis<ReachingDefinitionAnalysis>>,
    range_facts: BTreeMap<u32, CachedAnalysis<RangeFacts>>,
    scev: BTreeMap<u32, CachedAnalysis<ScevAnalysis>>,
    memory_ssa: BTreeMap<u32, CachedAnalysis<MemorySsaLite>>,
    value_stability: BTreeMap<u32, CachedAnalysis<ValueStabilityAnalysis>>,
}

#[derive(Debug, Clone, Default)]
pub struct AnalysisCacheStats {
    builds: BTreeMap<MirAnalysisKind, usize>,
    hits: BTreeMap<MirAnalysisKind, usize>,
    misses: BTreeMap<MirAnalysisKind, usize>,
}

impl AnalysisCacheStats {
    fn record_build(&mut self, kind: MirAnalysisKind) {
        *self.builds.entry(kind).or_insert(0) += 1;
    }

    fn record_hit(&mut self, kind: MirAnalysisKind) {
        *self.hits.entry(kind).or_insert(0) += 1;
    }

    fn record_miss(&mut self, kind: MirAnalysisKind) {
        *self.misses.entry(kind).or_insert(0) += 1;
    }

    pub fn build_count(&self, kind: MirAnalysisKind) -> usize {
        self.builds.get(&kind).copied().unwrap_or(0)
    }

    pub fn hit_count(&self, kind: MirAnalysisKind) -> usize {
        self.hits.get(&kind).copied().unwrap_or(0)
    }

    pub fn miss_count(&self, kind: MirAnalysisKind) -> usize {
        self.misses.get(&kind).copied().unwrap_or(0)
    }

    fn print_to_stderr(&self) {
        eprintln!("mir-analysis-stats:");
        for kind in ALL_ANALYSES {
            let builds = self.build_count(kind);
            let hits = self.hit_count(kind);
            let misses = self.miss_count(kind);
            if builds == 0 && hits == 0 && misses == 0 {
                continue;
            }
            let name = kind.stat_name();
            eprintln!("  analysis-builds.{name}={builds}");
            eprintln!("  analysis-cache-hits.{name}={hits}");
            eprintln!("  analysis-cache-misses.{name}={misses}");
        }
    }
}

#[derive(Debug, Clone)]
struct CachedAnalysis<T> {
    epoch: AnalysisEpoch,
    value: T,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct AnalysisEpoch {
    program: usize,
    function: usize,
}

impl MirAnalysisManager {
    pub fn invalidate(&mut self, outcome: &PassOutcome) {
        match outcome {
            PassOutcome::Program(change) => self.invalidate_program(*change),
            PassOutcome::Functions(changes) => {
                for (symbol, change) in changes {
                    self.invalidate_function(*symbol, *change);
                }
            }
        }
    }

    pub fn epoch(&self, kind: MirAnalysisKind) -> usize {
        self.program_epochs.get(&kind).copied().unwrap_or(0)
    }

    pub fn function_epoch(&self, symbol: SymbolId, kind: MirAnalysisKind) -> usize {
        self.function_epochs
            .get(&(symbol.raw(), kind))
            .copied()
            .unwrap_or(0)
    }

    pub fn stats(&self) -> &AnalysisCacheStats {
        &self.stats
    }

    pub fn cfg(&mut self, function: &MirFunction) -> &Cfg {
        const KIND: MirAnalysisKind = MirAnalysisKind::Cfg;
        let key = function_key(function.symbol);
        let epoch = self.analysis_epoch(function.symbol, KIND);
        cached_analysis(&mut self.cfg, &mut self.stats, key, KIND, epoch, || {
            Cfg::new(function)
        })
    }

    pub fn dominator_tree(&mut self, function: &MirFunction) -> &DominatorTree {
        const KIND: MirAnalysisKind = MirAnalysisKind::DominatorTree;
        let key = function_key(function.symbol);
        let epoch = self.analysis_epoch(function.symbol, KIND);
        let cfg = self.cfg(function).clone();
        cached_analysis(
            &mut self.dominators,
            &mut self.stats,
            key,
            KIND,
            epoch,
            || DominatorTree::new(function, &cfg),
        )
    }

    pub fn loop_info(&mut self, function: &MirFunction) -> &LoopInfo {
        const KIND: MirAnalysisKind = MirAnalysisKind::LoopInfo;
        let key = function_key(function.symbol);
        let epoch = self.analysis_epoch(function.symbol, KIND);
        let cfg = self.cfg(function).clone();
        let doms = self.dominator_tree(function).clone();
        cached_analysis(&mut self.loops, &mut self.stats, key, KIND, epoch, || {
            LoopInfo::new(function, &cfg, &doms)
        })
    }

    pub fn loop_nest(&mut self, function: &MirFunction) -> &LoopNestAnalysis {
        const KIND: MirAnalysisKind = MirAnalysisKind::LoopNest;
        let key = function_key(function.symbol);
        let epoch = self.analysis_epoch(function.symbol, KIND);
        let loops = self.loop_info(function).clone();
        cached_analysis(
            &mut self.loop_nests,
            &mut self.stats,
            key,
            KIND,
            epoch,
            || LoopNestAnalysis::new(&loops),
        )
    }

    pub fn alias_facts(&mut self, function: &MirFunction) -> &AliasFacts {
        const KIND: MirAnalysisKind = MirAnalysisKind::AliasFacts;
        let key = function_key(function.symbol);
        let epoch = self.analysis_epoch(function.symbol, KIND);
        cached_analysis(
            &mut self.alias_facts,
            &mut self.stats,
            key,
            KIND,
            epoch,
            || AliasFacts::new(function),
        )
    }

    pub fn range_facts(&mut self, function: &MirFunction) -> &RangeFacts {
        const KIND: MirAnalysisKind = MirAnalysisKind::RangeFacts;
        let key = function_key(function.symbol);
        let epoch = self.analysis_epoch(function.symbol, KIND);
        cached_analysis(
            &mut self.range_facts,
            &mut self.stats,
            key,
            KIND,
            epoch,
            || RangeFacts::new(function),
        )
    }

    pub fn reaching_definitions(&mut self, function: &MirFunction) -> &ReachingDefinitionAnalysis {
        const KIND: MirAnalysisKind = MirAnalysisKind::ReachingDefinition;
        let key = function_key(function.symbol);
        let epoch = self.analysis_epoch(function.symbol, KIND);
        let cfg = self.cfg(function).clone();
        let alias = self.alias_facts(function).clone();
        cached_analysis(
            &mut self.reaching_definitions,
            &mut self.stats,
            key,
            KIND,
            epoch,
            || ReachingDefinitionAnalysis::new(function, &cfg, &alias),
        )
    }

    pub fn memory_ssa(&mut self, function: &MirFunction) -> &MemorySsaLite {
        const KIND: MirAnalysisKind = MirAnalysisKind::MemorySsa;
        let key = function_key(function.symbol);
        let epoch = self.analysis_epoch(function.symbol, KIND);
        let alias = self.alias_facts(function).clone();
        cached_analysis(
            &mut self.memory_ssa,
            &mut self.stats,
            key,
            KIND,
            epoch,
            || MemorySsaLite::new(function, &alias),
        )
    }

    pub fn scev(&mut self, function: &MirFunction) -> &ScevAnalysis {
        const KIND: MirAnalysisKind = MirAnalysisKind::Scev;
        let key = function_key(function.symbol);
        let epoch = self.analysis_epoch(function.symbol, KIND);
        let cfg = self.cfg(function).clone();
        let loops = self.loop_info(function).clone();
        cached_analysis(&mut self.scev, &mut self.stats, key, KIND, epoch, || {
            ScevAnalysis::new_with_loop_info(function, &cfg, &loops)
        })
    }

    pub fn value_stability(&mut self, function: &MirFunction) -> &ValueStabilityAnalysis {
        const KIND: MirAnalysisKind = MirAnalysisKind::ValueStability;
        let key = function_key(function.symbol);
        let epoch = self.analysis_epoch(function.symbol, KIND);
        let cfg = self.cfg(function).clone();
        let alias = self.alias_facts(function).clone();
        let reaching = self.reaching_definitions(function).clone();
        let memory = self.memory_ssa(function).clone();
        cached_analysis(
            &mut self.value_stability,
            &mut self.stats,
            key,
            KIND,
            epoch,
            || ValueStabilityAnalysis::new(function, &cfg, &alias, &reaching, &memory),
        )
    }

    fn analysis_epoch(&self, symbol: SymbolId, kind: MirAnalysisKind) -> AnalysisEpoch {
        AnalysisEpoch {
            program: self.epoch(kind),
            function: self.function_epoch(symbol, kind),
        }
    }

    fn invalidate_program(&mut self, change: ChangeSet) {
        let preserved = preserved_analyses_for(change);
        for kind in ALL_ANALYSES {
            if !analysis_is_preserved(kind, &preserved) {
                *self.program_epochs.entry(kind).or_insert(0) += 1;
            }
        }
    }

    fn invalidate_function(&mut self, symbol: SymbolId, change: ChangeSet) {
        let preserved = preserved_analyses_for(change);
        for kind in ALL_ANALYSES {
            if !analysis_is_preserved(kind, &preserved) {
                *self
                    .function_epochs
                    .entry((symbol.raw(), kind))
                    .or_insert(0) += 1;
            }
        }
    }
}

fn function_key(symbol: SymbolId) -> u32 {
    symbol.raw()
}

fn cached_analysis<'a, T>(
    cache: &'a mut BTreeMap<u32, CachedAnalysis<T>>,
    stats: &mut AnalysisCacheStats,
    key: u32,
    kind: MirAnalysisKind,
    epoch: AnalysisEpoch,
    build: impl FnOnce() -> T,
) -> &'a T {
    if cache.get(&key).is_some_and(|cached| cached.epoch == epoch) {
        stats.record_hit(kind);
    } else {
        stats.record_miss(kind);
        cache.insert(
            key,
            CachedAnalysis {
                epoch,
                value: build(),
            },
        );
        stats.record_build(kind);
    }
    &cache
        .get(&key)
        .expect("analysis cache entry was just inserted")
        .value
}

const ALL_ANALYSES: [MirAnalysisKind; 10] = [
    MirAnalysisKind::Cfg,
    MirAnalysisKind::DominatorTree,
    MirAnalysisKind::LoopInfo,
    MirAnalysisKind::LoopNest,
    MirAnalysisKind::AliasFacts,
    MirAnalysisKind::ReachingDefinition,
    MirAnalysisKind::RangeFacts,
    MirAnalysisKind::Scev,
    MirAnalysisKind::MemorySsa,
    MirAnalysisKind::ValueStability,
];

fn analysis_preserved_with_dependencies(kind: MirAnalysisKind, set: &AnalysisSet) -> bool {
    set.contains(kind)
        && analysis_dependencies(kind)
            .iter()
            .copied()
            .all(|dependency| analysis_preserved_with_dependencies(dependency, set))
}

fn analysis_is_preserved(kind: MirAnalysisKind, preserved: &PreservedAnalysisSet) -> bool {
    match preserved {
        PreservedAnalysisSet::All => true,
        PreservedAnalysisSet::None => false,
        PreservedAnalysisSet::Some(set) => analysis_preserved_with_dependencies(kind, set),
    }
}

fn preserved_analyses_for(change: ChangeSet) -> PreservedAnalysisSet {
    if change.is_empty() {
        return PreservedAnalysisSet::All;
    }
    if change.cfg || change.function_list {
        return PreservedAnalysisSet::None;
    }

    let mut preserved = vec![
        MirAnalysisKind::Cfg,
        MirAnalysisKind::DominatorTree,
        MirAnalysisKind::LoopInfo,
        MirAnalysisKind::LoopNest,
    ];
    // AliasFacts depends on local declarations and address-producing values,
    // not on adding/removing memory reads or writes. A pass that also changes
    // either of those structural inputs must still invalidate it explicitly.
    if !change.address_values && !change.locals {
        preserved.push(MirAnalysisKind::AliasFacts);
    }
    PreservedAnalysisSet::Some(AnalysisSet::new(preserved))
}

fn analysis_dependencies(kind: MirAnalysisKind) -> &'static [MirAnalysisKind] {
    match kind {
        MirAnalysisKind::DominatorTree => &[MirAnalysisKind::Cfg],
        MirAnalysisKind::LoopInfo => &[MirAnalysisKind::Cfg, MirAnalysisKind::DominatorTree],
        MirAnalysisKind::LoopNest => &[MirAnalysisKind::LoopInfo],
        MirAnalysisKind::RangeFacts => &[MirAnalysisKind::Cfg],
        MirAnalysisKind::Scev => &[
            MirAnalysisKind::Cfg,
            MirAnalysisKind::DominatorTree,
            MirAnalysisKind::LoopInfo,
        ],
        MirAnalysisKind::MemorySsa => &[MirAnalysisKind::Cfg, MirAnalysisKind::AliasFacts],
        MirAnalysisKind::ReachingDefinition => &[MirAnalysisKind::Cfg, MirAnalysisKind::AliasFacts],
        MirAnalysisKind::ValueStability => &[
            MirAnalysisKind::Cfg,
            MirAnalysisKind::AliasFacts,
            MirAnalysisKind::ReachingDefinition,
            MirAnalysisKind::MemorySsa,
        ],
        MirAnalysisKind::Cfg | MirAnalysisKind::AliasFacts => &[],
    }
}

#[derive(Debug, Clone, Default)]
pub struct MirPassDebugOptions {
    pub verify_each: bool,
    pub dump_before: Vec<String>,
    pub dump_after: Vec<String>,
    pub print_pass_stats: bool,
    pub time_passes: bool,
}

impl MirPassDebugOptions {
    pub fn should_dump_before(&self, pass_info: PassInfo) -> bool {
        pass_matches(&self.dump_before, pass_info)
    }

    pub fn should_dump_after(&self, pass_info: PassInfo) -> bool {
        pass_matches(&self.dump_after, pass_info)
    }
}

#[derive(Debug, Clone, Default)]
pub struct PassStats {
    runs: Vec<PassRunStat>,
    counters: BTreeMap<String, BTreeMap<String, usize>>,
    recorded_counters: BTreeMap<String, BTreeMap<String, usize>>,
}

impl PassStats {
    pub fn record_run(&mut self, name: &str, elapsed: Duration) {
        let totals = self.counters.get(name).cloned().unwrap_or_default();
        let previous = self.recorded_counters.entry(name.to_string()).or_default();
        let deltas = totals
            .iter()
            .filter_map(|(counter, value)| {
                let delta = value.saturating_sub(previous.get(counter).copied().unwrap_or(0));
                (delta != 0).then(|| (counter.clone(), delta))
            })
            .collect();
        *previous = totals;
        self.runs.push(PassRunStat {
            name: name.to_string(),
            elapsed,
            counters: deltas,
        });
    }

    pub fn inc(&mut self, pass: &str, counter: &str, amount: usize) {
        *self
            .counters
            .entry(pass.to_string())
            .or_default()
            .entry(counter.to_string())
            .or_insert(0) += amount;
    }

    pub fn pass_count(&self, name: &str) -> usize {
        self.runs.iter().filter(|run| run.name == name).count()
    }

    pub fn counter(&self, pass: &str, counter: &str) -> usize {
        self.counters
            .get(pass)
            .and_then(|counters| counters.get(counter))
            .copied()
            .unwrap_or(0)
    }

    pub fn runs(&self) -> &[PassRunStat] {
        &self.runs
    }

    pub fn print_to_stderr(&self, include_time: bool) {
        self.print_named_to_stderr("mir-pass-stats", include_time);
    }

    pub(crate) fn print_named_to_stderr(&self, name: &str, include_time: bool) {
        eprintln!("{name}:");
        for run in &self.runs {
            if include_time {
                eprintln!("  {}\t{}us", run.name, run.elapsed.as_micros());
            } else {
                eprintln!("  {}", run.name);
            }
            for (counter, value) in &run.counters {
                eprintln!("    {counter}={value}");
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct PassRunStat {
    pub name: String,
    pub elapsed: Duration,
    pub counters: BTreeMap<String, usize>,
}

#[derive(Debug, Clone, Default)]
pub struct MirPassContext {
    pub analyses: MirAnalysisManager,
    pub stats: PassStats,
    pub debug: MirPassDebugOptions,
}

impl MirPassContext {
    pub fn new(debug: MirPassDebugOptions) -> Self {
        Self {
            debug,
            ..Self::default()
        }
    }

    pub fn snapshot_function(
        &mut self,
        function: &MirFunction,
        usage: AnalysisUsage,
    ) -> AnalysisSnapshot {
        AnalysisSnapshot {
            cfg: usage.cfg.then(|| self.analyses.cfg(function).clone()),
            dom: usage
                .dom
                .then(|| self.analyses.dominator_tree(function).clone()),
            loops: usage
                .loops
                .then(|| self.analyses.loop_info(function).clone()),
            loop_nest: usage
                .loop_nest
                .then(|| self.analyses.loop_nest(function).clone()),
            alias: usage
                .alias
                .then(|| self.analyses.alias_facts(function).clone()),
            reaching: usage
                .reaching
                .then(|| self.analyses.reaching_definitions(function).clone()),
            range: usage
                .range
                .then(|| self.analyses.range_facts(function).clone()),
            scev: usage.scev.then(|| self.analyses.scev(function).clone()),
            memory: usage
                .memory
                .then(|| self.analyses.memory_ssa(function).clone()),
            value_stability: usage
                .value_stability
                .then(|| self.analyses.value_stability(function).clone()),
        }
    }
}

pub fn run_mir_pipeline(
    program: &mut MirProgram,
    passes: &mut [Box<dyn MirPass>],
    ctx: &mut MirPassContext,
) -> Result<(), CompileError> {
    let max_passes = std::env::var("STARLIGHT_MIR_MAX_PASSES")
        .ok()
        .and_then(|value| value.parse::<usize>().ok());
    for (index, pass) in passes.iter_mut().enumerate() {
        if max_passes.is_some_and(|max_passes| index >= max_passes) {
            break;
        }
        run_one_mir_pass(program, pass.as_mut(), ctx)?;
    }

    if ctx.debug.print_pass_stats || ctx.debug.time_passes {
        ctx.stats.print_to_stderr(ctx.debug.time_passes);
        ctx.analyses.stats().print_to_stderr();
    }

    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MirPassRunOutcome {
    pub ran: bool,
    pub change: ChangeSet,
}

impl MirPassRunOutcome {
    pub fn changed(self) -> bool {
        !self.change.is_empty()
    }
}

pub(crate) fn run_one_mir_pass(
    program: &mut MirProgram,
    pass: &mut dyn MirPass,
    ctx: &mut MirPassContext,
) -> Result<MirPassRunOutcome, CompileError> {
    let info = pass.info();
    let name = info.name;
    if let Some(env) = info.disable_env {
        if std::env::var_os(env).is_some() {
            ctx.stats.inc(name, "skipped_disabled", 1);
            return Ok(MirPassRunOutcome {
                ran: false,
                change: ChangeSet::none(),
            });
        }
    }
    if ctx.debug.should_dump_before(info) {
        eprintln!("-- MIR before {name} --");
        eprintln!("{}", dump_mir(program));
    }

    let start = Instant::now();
    let outcome = pass.run_with_context(program, ctx)?;
    let elapsed = start.elapsed();
    let change = outcome.aggregate_change();
    ctx.stats.record_run(name, elapsed);
    invalidate_pass_analyses(&mut ctx.analyses, info, &outcome);

    if ctx.debug.verify_each {
        verify_mir_program(program)
            .map_err(|err| CompileError::new(format!("{err} after pass {name}")))?;
    }

    if ctx.debug.should_dump_after(info) {
        eprintln!("-- MIR after {name} --");
        eprintln!("{}", dump_mir(program));
    }

    Ok(MirPassRunOutcome { ran: true, change })
}

fn invalidate_pass_analyses(
    analyses: &mut MirAnalysisManager,
    info: PassInfo,
    outcome: &PassOutcome,
) {
    if !info.nested_pipeline {
        analyses.invalidate(outcome);
    }
}

fn pass_matches(patterns: &[String], pass_info: PassInfo) -> bool {
    patterns
        .iter()
        .any(|pattern| pattern == "*" || pass_info.matches(pattern.as_str()))
}

#[cfg(test)]
mod tests {
    use crate::mir::pass_manager::{MirAnalysisKind, MirAnalysisManager, invalidate_pass_analyses};
    use crate::mir::passes::framework::{ChangeSet, PassInfo};

    #[test]
    fn pass_info_matches_canonical_and_legacy_names() {
        let info = PassInfo::new("licm").with_legacy_names(&["loop-invariant-code-motion"]);

        assert!(info.matches("licm"));
        assert!(info.matches("loop-invariant-code-motion"));
        assert!(!info.matches("loop-reduce"));
    }

    #[test]
    fn nested_pipeline_does_not_invalidate_child_changes_twice() {
        let mut analyses = MirAnalysisManager::default();
        let outcome = ChangeSet::cfg().preserved();
        analyses.invalidate(&outcome);
        invalidate_pass_analyses(
            &mut analyses,
            PassInfo::new("nested-pipeline").as_nested_pipeline(),
            &outcome,
        );

        assert_eq!(analyses.epoch(MirAnalysisKind::Cfg), 1);
    }
}
