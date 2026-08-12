use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::error::CompileError;
use crate::hir::ScalarType;
use crate::mir::analysis::DominatorTree;
use crate::mir::analysis::alias::{AliasFacts, MemoryKey};
use crate::mir::analysis::memory_ssa::{MemoryLocation, MemorySsaLite, MemoryStamp};
use crate::mir::core::loop_facts::loop_local_def_counts;
use crate::mir::core::visit::{
    CopyLoadKind, map_statement_copy_loads, map_terminator_copy_loads, statement_def_place,
    visit_statement_copy_loads, visit_terminator_copy_loads,
};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::counters::PassCounters;
use crate::mir::passes::framework::{
    AnalysisSnapshot, AnalysisUsage, ChangeSet, FunctionPassDriver, PassInfo,
};
use crate::mir::passes::memory_common::local_uses_in_place;
use crate::mir::{
    BasicBlock, BasicBlockId, LocalId, MirFunction, MirProgram, MirType, Operand, Place, Rvalue,
    Statement, Terminator,
};

/// Reuses an exact scalar load when an equal MemorySSA version already has a
/// materialized value on every path to the dominated use.
pub struct DominatedLoadCse;

#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
struct LoadKey {
    memory: MemoryKey,
    stamp: MemoryStamp,
}

#[derive(Clone)]
struct LoadAvailability {
    local: Option<LocalId>,
    address_uses: Vec<LocalId>,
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
    deref_scalars: &'a [Option<ScalarType>],
    alias: &'a AliasFacts,
    memory: &'a MemorySsaLite,
}

struct RewriteContext<'a> {
    load: LoadContext<'a>,
    eligible: &'a BTreeSet<LoadKey>,
    cache: &'a mut BTreeMap<LoadKey, LoadAvailability>,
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
                loops: true,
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
    if !memory.is_complete() {
        return Ok(ChangeSet::none());
    }
    let deref_scalars = function
        .locals
        .iter()
        .map(|(_, declaration)| match declaration.ty {
            MirType::Pointer { pointee } => Some(pointee),
            MirType::Void | MirType::I32 | MirType::F32 => None,
        })
        .collect::<Vec<_>>();

    let children = dominator_children(function, analyses.dom());
    let loop_defs = loop_definition_counts(function, analyses)?;
    let mut eligible = BTreeSet::new();
    discover_reuses(
        function,
        function.entry,
        &children,
        global_scalars,
        &deref_scalars,
        analyses.alias(),
        memory,
        &loop_defs,
        &BTreeMap::new(),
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
        &deref_scalars,
        analyses.alias(),
        memory,
        &loop_defs,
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

fn loop_definition_counts(
    function: &MirFunction,
    analyses: &AnalysisSnapshot,
) -> Result<HashMap<BasicBlockId, HashMap<LocalId, usize>>, CompileError> {
    analyses
        .loops()
        .loops
        .iter()
        .map(|natural_loop| {
            let blocks = natural_loop.blocks.iter().copied().collect();
            loop_local_def_counts(function, &blocks).map(|defs| (natural_loop.header, defs))
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn discover_reuses(
    function: &MirFunction,
    block_id: BasicBlockId,
    children: &[Vec<BasicBlockId>],
    global_scalars: &BTreeMap<u32, ScalarType>,
    deref_scalars: &[Option<ScalarType>],
    alias: &AliasFacts,
    memory: &MemorySsaLite,
    loop_defs: &HashMap<BasicBlockId, HashMap<LocalId, usize>>,
    inherited: &BTreeMap<LoadKey, LoadAvailability>,
    eligible: &mut BTreeSet<LoadKey>,
) {
    let Some(block) = function.blocks.get(block_id) else {
        return;
    };
    let mut available = inherited.clone();
    retain_loop_invariant_addresses(&mut available, loop_defs.get(&block_id));
    for (index, statement) in block.statements.iter().enumerate() {
        let context = LoadContext {
            location: MemoryLocation::Statement {
                block: block_id.raw(),
                index,
            },
            global_scalars,
            deref_scalars,
            alias,
            memory,
        };
        visit_statement_copy_loads(statement, &mut |place, kind| {
            let Some((key, _, address_uses)) = exact_load(place, kind, &context) else {
                return false;
            };
            observe_key(key, address_uses, &mut available, eligible);
            true
        });
        if let Some(Place::Local(local)) = statement_def_place(statement) {
            kill_address_dependent(*local, &mut available);
        }
    }
    let context = LoadContext {
        location: MemoryLocation::Terminator {
            block: block_id.raw(),
        },
        global_scalars,
        deref_scalars,
        alias,
        memory,
    };
    visit_terminator_copy_loads(&block.terminator, &mut |place, kind| {
        let Some((key, _, address_uses)) = exact_load(place, kind, &context) else {
            return false;
        };
        observe_key(key, address_uses, &mut available, eligible);
        true
    });
    if let Terminator::Call {
        destination: Some(Place::Local(local)),
        ..
    } = &block.terminator
    {
        kill_address_dependent(*local, &mut available);
    }

    for child in children.get(block_id.raw() as usize).into_iter().flatten() {
        discover_reuses(
            function,
            *child,
            children,
            global_scalars,
            deref_scalars,
            alias,
            memory,
            loop_defs,
            &available,
            eligible,
        );
    }
}

fn observe_key(
    key: LoadKey,
    address_uses: Vec<LocalId>,
    available: &mut BTreeMap<LoadKey, LoadAvailability>,
    eligible: &mut BTreeSet<LoadKey>,
) {
    if available
        .insert(
            key.clone(),
            LoadAvailability {
                local: None,
                address_uses,
            },
        )
        .is_some()
    {
        eligible.insert(key);
    }
}

fn kill_address_dependent(local: LocalId, available: &mut BTreeMap<LoadKey, LoadAvailability>) {
    available.retain(|_, value| !value.address_uses.contains(&local));
}

fn retain_loop_invariant_addresses(
    available: &mut BTreeMap<LoadKey, LoadAvailability>,
    loop_defs: Option<&HashMap<LocalId, usize>>,
) {
    let Some(loop_defs) = loop_defs else {
        return;
    };
    available.retain(|_, value| {
        value
            .address_uses
            .iter()
            .all(|local| !loop_defs.contains_key(local))
    });
}

#[allow(clippy::too_many_arguments)]
fn rewrite_dominator_subtree(
    function: &mut MirFunction,
    block_id: BasicBlockId,
    children: &[Vec<BasicBlockId>],
    global_scalars: &BTreeMap<u32, ScalarType>,
    deref_scalars: &[Option<ScalarType>],
    alias: &AliasFacts,
    memory: &MemorySsaLite,
    loop_defs: &HashMap<BasicBlockId, HashMap<LocalId, usize>>,
    eligible: &BTreeSet<LoadKey>,
    inherited: &BTreeMap<LoadKey, LoadAvailability>,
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
    retain_loop_invariant_addresses(&mut cache, loop_defs.get(&block_id));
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
                deref_scalars,
                alias,
                memory,
            },
            eligible,
            cache: &mut cache,
            prefix: &mut prefix,
            stats,
        };
        map_statement_copy_loads(&mut statement, &mut |place, kind| {
            let (key, scalar, address_uses) = exact_load(place, kind, &context.load)?;
            materialize_or_reuse(function, place, key, scalar, address_uses, &mut context)
        });
        if let Some(Place::Local(local)) = statement_def_place(&statement) {
            kill_redefined_local(*local, &mut cache);
        }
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
                deref_scalars,
                alias,
                memory,
            },
            eligible,
            cache: &mut cache,
            prefix: &mut rewritten,
            stats,
        };
        map_terminator_copy_loads(&mut block.terminator, &mut |place, kind| {
            let (key, scalar, address_uses) = exact_load(place, kind, &context.load)?;
            materialize_or_reuse(function, place, key, scalar, address_uses, &mut context)
        });
    }
    if let Terminator::Call {
        destination: Some(Place::Local(local)),
        ..
    } = &block.terminator
    {
        kill_redefined_local(*local, &mut cache);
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
            deref_scalars,
            alias,
            memory,
            loop_defs,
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
    address_uses: Vec<LocalId>,
    context: &mut RewriteContext<'_>,
) -> Option<LocalId> {
    if !context.eligible.contains(&key) {
        return None;
    }
    if let Some(local) = context.cache.get(&key).and_then(|cached| cached.local) {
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
    context.cache.insert(
        key,
        LoadAvailability {
            local: Some(local),
            address_uses,
        },
    );
    context.stats.loads_materialized += 1;
    Some(local)
}

fn exact_load(
    place: &Place,
    kind: CopyLoadKind,
    context: &LoadContext<'_>,
) -> Option<(LoadKey, ScalarType, Vec<LocalId>)> {
    let scalar = match place {
        Place::Global(symbol) => context.global_scalars.get(&symbol.raw()).copied()?,
        Place::Deref(local) if kind == CopyLoadKind::OperandCopy => context
            .deref_scalars
            .get(local.raw() as usize)
            .copied()
            .flatten()?,
        Place::Index { element, .. } if kind == CopyLoadKind::OperandCopy => *element,
        Place::Local(_) | Place::Deref(_) | Place::Index { .. } => return None,
    };
    // PERF: Address-strength reduction turns hot affine accesses into direct
    // pointer dereferences. Admit those values only when the pointer local is
    // structurally stable; equal full MemorySSA stamps then remove a repeated
    // LSU operation without carrying the value through any write or call.
    // Invariant: an equal MemorySSA stamp proves the loaded object is
    // unchanged, but it does not version memory reads used to form that
    // object's address. Dynamic fallback keys therefore require an address
    // expression made only from constants and non-address-exposed copied
    // locals; a memory-valued or moved index is Unknown and rejects.
    let memory = if matches!(place, Place::Deref(_)) {
        context.alias.locally_stable_exact_place_key(place)?
    } else {
        context
            .alias
            .precise_place_key(place)
            .or_else(|| context.alias.locally_stable_exact_place_key(place))?
    };
    let stamp = context
        .memory
        .use_stamp_at(context.location, &memory)?
        .clone();
    Some((
        LoadKey { memory, stamp },
        scalar,
        local_uses_in_place(place),
    ))
}

fn kill_redefined_local(local: LocalId, cache: &mut BTreeMap<LoadKey, LoadAvailability>) {
    cache.retain(|_, cached| cached.local != Some(local) && !cached.address_uses.contains(&local));
}
