use std::collections::{BTreeMap, BTreeSet};

use crate::error::CompileError;
use crate::hir::ScalarType;
use crate::mir::analysis::DominatorTree;
use crate::mir::analysis::memory_ssa::{MemoryLocation, MemorySsaLite, MemoryStamp};
use crate::mir::core::visit::{
    map_statement_copy_loads, map_terminator_copy_loads, visit_statement_copy_loads,
    visit_terminator_copy_loads,
};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::counters::PassCounters;
use crate::mir::passes::framework::{
    AnalysisSnapshot, AnalysisUsage, ChangeSet, FunctionPassDriver, PassInfo,
};
use crate::mir::{
    BasicBlock, BasicBlockId, LocalId, MirFunction, MirProgram, MirType, Operand, Place, Rvalue,
    Statement, Terminator,
};

/// Reuses a scalar-global load when an equal MemorySSA version already has a
/// materialized value on every path to the dominated use.
pub struct DominatedLoadCse;

#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
struct LoadKey {
    symbol: u32,
    stamp: MemoryStamp,
}

#[derive(Default)]
struct RewriteStats {
    eligible_versions: usize,
    loads_materialized: usize,
    load_reuses: usize,
}

struct LoadContext<'a> {
    location: MemoryLocation,
    global_scalars: &'a BTreeMap<u32, ScalarType>,
    memory: &'a MemorySsaLite,
}

struct RewriteContext<'a> {
    load: LoadContext<'a>,
    eligible: &'a BTreeSet<LoadKey>,
    cache: &'a mut BTreeMap<LoadKey, LocalId>,
    prefix: &'a mut Vec<Statement>,
    stats: &'a mut RewriteStats,
}

impl MirPass for DominatedLoadCse {
    fn info(&self) -> PassInfo {
        PassInfo::disabled_by("dominated-load-cse", "STARLIGHT_DISABLE_DOMINATED_LOAD_CSE")
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        let global_scalars = program
            .globals
            .iter()
            .filter_map(|global| {
                (global.object.is_none())
                    .then(|| global.ty.scalar())
                    .flatten()
                    .map(|scalar| (global.symbol.raw(), scalar))
            })
            .collect::<BTreeMap<_, _>>();
        FunctionPassDriver::new(
            self.info(),
            AnalysisUsage {
                dom: true,
                ..AnalysisUsage::memory()
            },
        )
        .run(program, ctx, |function, analyses, counters| {
            cse_function(function, analyses, &global_scalars, counters)
        })
    }
}

fn cse_function(
    function: &mut MirFunction,
    analyses: &AnalysisSnapshot,
    global_scalars: &BTreeMap<u32, ScalarType>,
    counters: &mut PassCounters,
) -> Result<ChangeSet, CompileError> {
    let memory = analyses.memory();
    if !memory.is_complete() || global_scalars.is_empty() {
        return Ok(ChangeSet::none());
    }

    let children = dominator_children(function, analyses.dom());
    let mut eligible = BTreeSet::new();
    discover_reuses(
        function,
        function.entry,
        &children,
        global_scalars,
        memory,
        &BTreeSet::new(),
        &mut eligible,
    );
    if eligible.is_empty() {
        return Ok(ChangeSet::none());
    }

    let mut stats = RewriteStats {
        eligible_versions: eligible.len(),
        ..RewriteStats::default()
    };
    rewrite_dominator_subtree(
        function,
        function.entry,
        &children,
        global_scalars,
        memory,
        &eligible,
        &BTreeMap::new(),
        &mut stats,
    )?;
    counters.add("eligible_versions", stats.eligible_versions);
    counters.add("loads_materialized", stats.loads_materialized);
    counters.add("load_reuses", stats.load_reuses);

    Ok(if stats.load_reuses != 0 {
        ChangeSet::memory().union(ChangeSet::locals())
    } else {
        ChangeSet::none()
    })
}

fn dominator_children(function: &MirFunction, dom: &DominatorTree) -> Vec<Vec<BasicBlockId>> {
    let mut children = vec![Vec::new(); function.blocks.len()];
    for block in function.blocks.ids() {
        let Some(parent) = dom.immediate_dominator(block) else {
            continue;
        };
        if let Some(parent_children) = children.get_mut(parent.raw() as usize) {
            parent_children.push(block);
        }
    }
    children
}

#[allow(clippy::too_many_arguments)]
fn discover_reuses(
    function: &MirFunction,
    block_id: BasicBlockId,
    children: &[Vec<BasicBlockId>],
    global_scalars: &BTreeMap<u32, ScalarType>,
    memory: &MemorySsaLite,
    inherited: &BTreeSet<LoadKey>,
    eligible: &mut BTreeSet<LoadKey>,
) {
    let Some(block) = function.blocks.get(block_id) else {
        return;
    };
    let mut available = inherited.clone();
    for (index, statement) in block.statements.iter().enumerate() {
        let context = LoadContext {
            location: MemoryLocation::Statement {
                block: block_id.raw(),
                index,
            },
            global_scalars,
            memory,
        };
        visit_statement_copy_loads(statement, &mut |place, _| {
            let Some((key, _)) = direct_global_load(place, &context) else {
                return false;
            };
            observe_key(key, &mut available, eligible);
            true
        });
    }
    let context = LoadContext {
        location: MemoryLocation::Terminator {
            block: block_id.raw(),
        },
        global_scalars,
        memory,
    };
    visit_terminator_copy_loads(&block.terminator, &mut |place, _| {
        let Some((key, _)) = direct_global_load(place, &context) else {
            return false;
        };
        observe_key(key, &mut available, eligible);
        true
    });

    for child in children.get(block_id.raw() as usize).into_iter().flatten() {
        discover_reuses(
            function,
            *child,
            children,
            global_scalars,
            memory,
            &available,
            eligible,
        );
    }
}

fn observe_key(key: LoadKey, available: &mut BTreeSet<LoadKey>, eligible: &mut BTreeSet<LoadKey>) {
    if !available.insert(key.clone()) {
        eligible.insert(key);
    }
}

#[allow(clippy::too_many_arguments)]
fn rewrite_dominator_subtree(
    function: &mut MirFunction,
    block_id: BasicBlockId,
    children: &[Vec<BasicBlockId>],
    global_scalars: &BTreeMap<u32, ScalarType>,
    memory: &MemorySsaLite,
    eligible: &BTreeSet<LoadKey>,
    inherited: &BTreeMap<LoadKey, LocalId>,
    stats: &mut RewriteStats,
) -> Result<(), CompileError> {
    let Some(block_slot) = function.blocks.get_mut(block_id) else {
        return Err(CompileError::new(
            "internal error: missing dominated-load CSE block",
        ));
    };
    let mut block = std::mem::replace(
        block_slot,
        BasicBlock {
            statements: Vec::new(),
            terminator: Terminator::Unreachable,
        },
    );
    let mut cache = inherited.clone();
    let mut rewritten = Vec::with_capacity(block.statements.len());
    for (index, mut statement) in block.statements.drain(..).enumerate() {
        let mut prefix = Vec::new();
        let mut context = RewriteContext {
            load: LoadContext {
                location: MemoryLocation::Statement {
                    block: block_id.raw(),
                    index,
                },
                global_scalars,
                memory,
            },
            eligible,
            cache: &mut cache,
            prefix: &mut prefix,
            stats,
        };
        map_statement_copy_loads(&mut statement, &mut |place, _| {
            let (key, scalar) = direct_global_load(place, &context.load)?;
            materialize_or_reuse(function, place, key, scalar, &mut context)
        });
        rewritten.extend(prefix);
        rewritten.push(statement);
    }
    {
        let mut context = RewriteContext {
            load: LoadContext {
                location: MemoryLocation::Terminator {
                    block: block_id.raw(),
                },
                global_scalars,
                memory,
            },
            eligible,
            cache: &mut cache,
            prefix: &mut rewritten,
            stats,
        };
        map_terminator_copy_loads(&mut block.terminator, &mut |place, _| {
            let (key, scalar) = direct_global_load(place, &context.load)?;
            materialize_or_reuse(function, place, key, scalar, &mut context)
        });
    }
    block.statements = rewritten;
    if let Some(block_slot) = function.blocks.get_mut(block_id) {
        *block_slot = block;
    }

    for child in children.get(block_id.raw() as usize).into_iter().flatten() {
        rewrite_dominator_subtree(
            function,
            *child,
            children,
            global_scalars,
            memory,
            eligible,
            &cache,
            stats,
        )?;
    }
    Ok(())
}

fn materialize_or_reuse(
    function: &mut MirFunction,
    place: &Place,
    key: LoadKey,
    scalar: ScalarType,
    context: &mut RewriteContext<'_>,
) -> Option<LocalId> {
    if !context.eligible.contains(&key) {
        return None;
    }
    if let Some(local) = context.cache.get(&key).copied() {
        context.stats.load_reuses += 1;
        return Some(local);
    }

    let local = function.push_named_temp("dom.load.cse", MirType::from_scalar(scalar));
    // PERF: The first load keeps its original MemorySSA version but receives
    // a named scalar value. Dominated equal-stamp uses become copies, removing
    // address materialization and LSU traffic without extending through a
    // clobbering memory version.
    context.prefix.push(Statement::Assign {
        place: Place::Local(local),
        rvalue: Rvalue::Use(Operand::Copy(Box::new(place.clone()))),
    });
    context.cache.insert(key, local);
    context.stats.loads_materialized += 1;
    Some(local)
}

fn direct_global_load(place: &Place, context: &LoadContext<'_>) -> Option<(LoadKey, ScalarType)> {
    let Place::Global(symbol) = place else {
        return None;
    };
    let scalar = context.global_scalars.get(&symbol.raw()).copied()?;
    let memory_key = crate::mir::analysis::alias::MemoryKey::Global(symbol.raw());
    let stamp = context
        .memory
        .use_stamp_at(context.location, &memory_key)?
        .clone();
    Some((
        LoadKey {
            symbol: symbol.raw(),
            stamp,
        },
        scalar,
    ))
}
