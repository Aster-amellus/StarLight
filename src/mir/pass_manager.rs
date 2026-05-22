use std::collections::{BTreeMap, BTreeSet};
use std::time::{Duration, Instant};

use crate::error::CompileError;
use crate::hir::SymbolId;
use crate::mir::analysis::alias::AliasFacts;
use crate::mir::analysis::memory_ssa::MemorySsaLite;
use crate::mir::analysis::range::RangeFacts;
use crate::mir::analysis::scev::ScevAnalysis;
use crate::mir::analysis::use_def::UseDef;
use crate::mir::analysis::{Cfg, DominatorTree, LoopInfo};
use crate::mir::dump_mir;
use crate::mir::passes::MirPass;
use crate::mir::scop::ScopAnalysis;
use crate::mir::verify_mir_program;
use crate::mir::{MirFunction, MirProgram};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum MirAnalysisKind {
    Cfg,
    DominatorTree,
    DominanceFrontier,
    LoopInfo,
    UseDef,
    AliasFacts,
    ScalarFacts,
    RangeFacts,
    Scev,
    MemorySsa,
    Scop,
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

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum PreservedAnalyses {
    All,
    #[default]
    None,
    Some(AnalysisSet),
}

#[derive(Debug, Clone, Default)]
pub struct MirAnalysisManager {
    invalidation_epochs: BTreeMap<MirAnalysisKind, usize>,
    cfg: BTreeMap<u32, CachedAnalysis<Cfg>>,
    dominators: BTreeMap<u32, CachedAnalysis<DominatorTree>>,
    loops: BTreeMap<u32, CachedAnalysis<LoopInfo>>,
    alias_facts: BTreeMap<u32, CachedAnalysis<AliasFacts>>,
    use_def: BTreeMap<u32, CachedAnalysis<UseDef>>,
    range_facts: BTreeMap<u32, CachedAnalysis<RangeFacts>>,
    scev: BTreeMap<u32, CachedAnalysis<ScevAnalysis>>,
    memory_ssa: BTreeMap<u32, CachedAnalysis<MemorySsaLite>>,
    scop: BTreeMap<u32, CachedAnalysis<ScopAnalysis>>,
}

#[derive(Debug, Clone)]
struct CachedAnalysis<T> {
    epoch: usize,
    value: T,
}

impl MirAnalysisManager {
    pub fn invalidate(&mut self, preserved: &PreservedAnalyses) {
        match preserved {
            PreservedAnalyses::All => {}
            PreservedAnalyses::None => {
                for kind in ALL_ANALYSES {
                    self.bump(kind);
                }
            }
            PreservedAnalyses::Some(set) => {
                for kind in ALL_ANALYSES {
                    if !analysis_preserved_with_dependencies(kind, set) {
                        self.bump(kind);
                    }
                }
            }
        }
    }

    pub fn epoch(&self, kind: MirAnalysisKind) -> usize {
        self.invalidation_epochs.get(&kind).copied().unwrap_or(0)
    }

    pub fn cfg(&mut self, function: &MirFunction) -> &Cfg {
        let key = function_key(function.symbol);
        let epoch = self.epoch(MirAnalysisKind::Cfg);
        if self
            .cfg
            .get(&key)
            .is_none_or(|cached| cached.epoch != epoch)
        {
            self.cfg.insert(
                key,
                CachedAnalysis {
                    epoch,
                    value: Cfg::new(function),
                },
            );
        }
        let Some(cached) = self.cfg.get(&key) else {
            unreachable!("cfg cache entry was just inserted");
        };
        &cached.value
    }

    pub fn dominator_tree(&mut self, function: &MirFunction) -> &DominatorTree {
        let key = function_key(function.symbol);
        let epoch = self.epoch(MirAnalysisKind::DominatorTree);
        if self
            .dominators
            .get(&key)
            .is_none_or(|cached| cached.epoch != epoch)
        {
            let cfg = self.cfg(function).clone();
            self.dominators.insert(
                key,
                CachedAnalysis {
                    epoch,
                    value: DominatorTree::new(function, &cfg),
                },
            );
        }
        let Some(cached) = self.dominators.get(&key) else {
            unreachable!("dominator cache entry was just inserted");
        };
        &cached.value
    }

    pub fn loop_info(&mut self, function: &MirFunction) -> &LoopInfo {
        let key = function_key(function.symbol);
        let epoch = self.epoch(MirAnalysisKind::LoopInfo);
        if self
            .loops
            .get(&key)
            .is_none_or(|cached| cached.epoch != epoch)
        {
            let cfg = self.cfg(function).clone();
            let doms = self.dominator_tree(function).clone();
            self.loops.insert(
                key,
                CachedAnalysis {
                    epoch,
                    value: LoopInfo::new(function, &cfg, &doms),
                },
            );
        }
        let Some(cached) = self.loops.get(&key) else {
            unreachable!("loop info cache entry was just inserted");
        };
        &cached.value
    }

    pub fn alias_facts(&mut self, function: &MirFunction) -> &AliasFacts {
        let key = function_key(function.symbol);
        let epoch = self.epoch(MirAnalysisKind::AliasFacts);
        if self
            .alias_facts
            .get(&key)
            .is_none_or(|cached| cached.epoch != epoch)
        {
            self.alias_facts.insert(
                key,
                CachedAnalysis {
                    epoch,
                    value: AliasFacts::new(function),
                },
            );
        }
        let Some(cached) = self.alias_facts.get(&key) else {
            unreachable!("alias facts cache entry was just inserted");
        };
        &cached.value
    }

    pub fn use_def(&mut self, function: &MirFunction) -> &UseDef {
        let key = function_key(function.symbol);
        let epoch = self.epoch(MirAnalysisKind::UseDef);
        if self
            .use_def
            .get(&key)
            .is_none_or(|cached| cached.epoch != epoch)
        {
            self.use_def.insert(
                key,
                CachedAnalysis {
                    epoch,
                    value: UseDef::new(function),
                },
            );
        }
        let Some(cached) = self.use_def.get(&key) else {
            unreachable!("use-def cache entry was just inserted");
        };
        &cached.value
    }

    pub fn range_facts(&mut self, function: &MirFunction) -> &RangeFacts {
        let key = function_key(function.symbol);
        let epoch = self.epoch(MirAnalysisKind::RangeFacts);
        if self
            .range_facts
            .get(&key)
            .is_none_or(|cached| cached.epoch != epoch)
        {
            self.range_facts.insert(
                key,
                CachedAnalysis {
                    epoch,
                    value: RangeFacts::new(function),
                },
            );
        }
        let Some(cached) = self.range_facts.get(&key) else {
            unreachable!("range facts cache entry was just inserted");
        };
        &cached.value
    }

    pub fn memory_ssa(&mut self, function: &MirFunction) -> &MemorySsaLite {
        let key = function_key(function.symbol);
        let epoch = self.epoch(MirAnalysisKind::MemorySsa);
        if self
            .memory_ssa
            .get(&key)
            .is_none_or(|cached| cached.epoch != epoch)
        {
            let alias = self.alias_facts(function).clone();
            self.memory_ssa.insert(
                key,
                CachedAnalysis {
                    epoch,
                    value: MemorySsaLite::new(function, &alias),
                },
            );
        }
        let Some(cached) = self.memory_ssa.get(&key) else {
            unreachable!("memory ssa cache entry was just inserted");
        };
        &cached.value
    }

    pub fn scev(&mut self, function: &MirFunction) -> &ScevAnalysis {
        let key = function_key(function.symbol);
        let epoch = self.epoch(MirAnalysisKind::Scev);
        if self
            .scev
            .get(&key)
            .is_none_or(|cached| cached.epoch != epoch)
        {
            let cfg = self.cfg(function).clone();
            let loops = self.loop_info(function).clone();
            self.scev.insert(
                key,
                CachedAnalysis {
                    epoch,
                    value: ScevAnalysis::new_with_loop_info(function, &cfg, &loops),
                },
            );
        }
        let Some(cached) = self.scev.get(&key) else {
            unreachable!("scev cache entry was just inserted");
        };
        &cached.value
    }

    pub fn scop(&mut self, function: &MirFunction) -> &ScopAnalysis {
        let key = function_key(function.symbol);
        let epoch = self.epoch(MirAnalysisKind::Scop);
        if self
            .scop
            .get(&key)
            .is_none_or(|cached| cached.epoch != epoch)
        {
            let cfg = self.cfg(function).clone();
            let loops = self.loop_info(function).clone();
            let scev = self.scev(function).clone();
            let alias = self.alias_facts(function).clone();
            self.scop.insert(
                key,
                CachedAnalysis {
                    epoch,
                    value: ScopAnalysis::new_with_analyses(function, &cfg, &loops, &scev, &alias),
                },
            );
        }
        let Some(cached) = self.scop.get(&key) else {
            unreachable!("scop cache entry was just inserted");
        };
        &cached.value
    }

    fn bump(&mut self, kind: MirAnalysisKind) {
        *self.invalidation_epochs.entry(kind).or_insert(0) += 1;
    }
}

fn function_key(symbol: SymbolId) -> u32 {
    symbol.raw()
}

const ALL_ANALYSES: [MirAnalysisKind; 11] = [
    MirAnalysisKind::Cfg,
    MirAnalysisKind::DominatorTree,
    MirAnalysisKind::DominanceFrontier,
    MirAnalysisKind::LoopInfo,
    MirAnalysisKind::UseDef,
    MirAnalysisKind::AliasFacts,
    MirAnalysisKind::ScalarFacts,
    MirAnalysisKind::RangeFacts,
    MirAnalysisKind::Scev,
    MirAnalysisKind::MemorySsa,
    MirAnalysisKind::Scop,
];

fn analysis_preserved_with_dependencies(kind: MirAnalysisKind, set: &AnalysisSet) -> bool {
    set.contains(kind)
        && analysis_dependencies(kind)
            .iter()
            .copied()
            .all(|dependency| analysis_preserved_with_dependencies(dependency, set))
}

fn analysis_dependencies(kind: MirAnalysisKind) -> &'static [MirAnalysisKind] {
    match kind {
        MirAnalysisKind::DominatorTree => &[MirAnalysisKind::Cfg],
        MirAnalysisKind::DominanceFrontier => &[MirAnalysisKind::DominatorTree],
        MirAnalysisKind::LoopInfo => &[MirAnalysisKind::Cfg, MirAnalysisKind::DominatorTree],
        MirAnalysisKind::RangeFacts => &[MirAnalysisKind::Cfg],
        MirAnalysisKind::Scev => &[
            MirAnalysisKind::Cfg,
            MirAnalysisKind::DominatorTree,
            MirAnalysisKind::LoopInfo,
        ],
        MirAnalysisKind::MemorySsa => &[MirAnalysisKind::Cfg, MirAnalysisKind::AliasFacts],
        MirAnalysisKind::Scop => &[
            MirAnalysisKind::Cfg,
            MirAnalysisKind::DominatorTree,
            MirAnalysisKind::LoopInfo,
            MirAnalysisKind::AliasFacts,
            MirAnalysisKind::Scev,
        ],
        MirAnalysisKind::Cfg
        | MirAnalysisKind::UseDef
        | MirAnalysisKind::AliasFacts
        | MirAnalysisKind::ScalarFacts => &[],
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
    pub fn should_dump_before(&self, pass_name: &str) -> bool {
        pass_matches(&self.dump_before, pass_name)
    }

    pub fn should_dump_after(&self, pass_name: &str) -> bool {
        pass_matches(&self.dump_after, pass_name)
    }
}

#[derive(Debug, Clone, Default)]
pub struct PassStats {
    runs: Vec<PassRunStat>,
    counters: BTreeMap<String, BTreeMap<String, usize>>,
}

impl PassStats {
    pub fn record_run(&mut self, name: &str, elapsed: Duration) {
        self.runs.push(PassRunStat {
            name: name.to_string(),
            elapsed,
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
        eprintln!("mir-pass-stats:");
        for run in &self.runs {
            if include_time {
                eprintln!("  {}\t{}us", run.name, run.elapsed.as_micros());
            } else {
                eprintln!("  {}", run.name);
            }
            if let Some(counters) = self.counters.get(&run.name) {
                for (counter, value) in counters {
                    eprintln!("    {counter}={value}");
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct PassRunStat {
    pub name: String,
    pub elapsed: Duration,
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
        let name = pass.name();
        if ctx.debug.should_dump_before(name) {
            eprintln!("-- MIR before {name} --");
            eprintln!("{}", dump_mir(program));
        }

        let start = Instant::now();
        let preserved = pass.run_with_context(program, ctx)?;
        let elapsed = start.elapsed();
        ctx.stats.record_run(name, elapsed);
        ctx.analyses.invalidate(&preserved);

        if ctx.debug.verify_each {
            verify_mir_program(program)
                .map_err(|err| CompileError::new(format!("{err} after pass {name}")))?;
        }

        if ctx.debug.should_dump_after(name) {
            eprintln!("-- MIR after {name} --");
            eprintln!("{}", dump_mir(program));
        }
    }

    if ctx.debug.print_pass_stats || ctx.debug.time_passes {
        ctx.stats.print_to_stderr(ctx.debug.time_passes);
    }

    Ok(())
}

fn pass_matches(patterns: &[String], pass_name: &str) -> bool {
    patterns
        .iter()
        .any(|pattern| pattern == "*" || pattern == pass_name)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalidates_preserved_analysis_when_dependency_is_not_preserved() {
        let mut manager = MirAnalysisManager::default();

        manager.invalidate(&PreservedAnalyses::Some(AnalysisSet::new([
            MirAnalysisKind::Scop,
        ])));

        assert_eq!(manager.epoch(MirAnalysisKind::Scop), 1);
    }

    #[test]
    fn keeps_preserved_analysis_when_dependencies_are_preserved() {
        let mut manager = MirAnalysisManager::default();

        manager.invalidate(&PreservedAnalyses::Some(AnalysisSet::new([
            MirAnalysisKind::Cfg,
            MirAnalysisKind::DominatorTree,
            MirAnalysisKind::LoopInfo,
            MirAnalysisKind::AliasFacts,
            MirAnalysisKind::Scev,
            MirAnalysisKind::Scop,
        ])));

        assert_eq!(manager.epoch(MirAnalysisKind::Scop), 0);
    }

    #[test]
    fn memory_ssa_depends_on_cfg_and_alias_facts() {
        let mut manager = MirAnalysisManager::default();

        manager.invalidate(&PreservedAnalyses::Some(AnalysisSet::new([
            MirAnalysisKind::AliasFacts,
            MirAnalysisKind::MemorySsa,
        ])));

        assert_eq!(manager.epoch(MirAnalysisKind::AliasFacts), 0);
        assert_eq!(manager.epoch(MirAnalysisKind::MemorySsa), 1);
    }
}
