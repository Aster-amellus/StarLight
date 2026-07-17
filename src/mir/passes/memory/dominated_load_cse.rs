use std::collections::{BTreeMap, BTreeSet};

use crate::error::CompileError;
use crate::hir::ScalarType;
use crate::mir::analysis::DominatorTree;
use crate::mir::analysis::memory_ssa::{MemoryLocation, MemorySsaLite, MemoryStamp};
use crate::mir::core::expr::copy_local;
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::counters::PassCounters;
use crate::mir::passes::framework::{
    AnalysisSnapshot, AnalysisUsage, ChangeSet, FunctionPassDriver, PassInfo,
};
use crate::mir::{
    BasicBlock, BasicBlockId, LocalDecl, LocalId, LocalKind, MirFunction, MirProgram, MirType,
    Operand, Place, Rvalue, Statement, Terminator,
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
        observe_statement(statement, &context, &mut available, eligible);
    }
    let context = LoadContext {
        location: MemoryLocation::Terminator {
            block: block_id.raw(),
        },
        global_scalars,
        memory,
    };
    observe_terminator(&block.terminator, &context, &mut available, eligible);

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

fn observe_statement(
    statement: &Statement,
    context: &LoadContext<'_>,
    available: &mut BTreeSet<LoadKey>,
    eligible: &mut BTreeSet<LoadKey>,
) {
    match statement {
        Statement::Assign { place, rvalue } => {
            observe_place_address(place, context, available, eligible);
            observe_rvalue(rvalue, context, available, eligible);
        }
        Statement::Store { address, value, .. } => {
            observe_operand(address, context, available, eligible);
            observe_operand(value, context, available, eligible);
        }
        Statement::ZeroInit { place, .. } => {
            observe_place_address(place, context, available, eligible);
        }
    }
}

fn observe_rvalue(
    rvalue: &Rvalue,
    context: &LoadContext<'_>,
    available: &mut BTreeSet<LoadKey>,
    eligible: &mut BTreeSet<LoadKey>,
) {
    match rvalue {
        Rvalue::Use(operand) => observe_operand(operand, context, available, eligible),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => {
            observe_operand(arg, context, available, eligible)
        }
        Rvalue::Binary { lhs, rhs, .. } => {
            observe_operand(lhs, context, available, eligible);
            observe_operand(rhs, context, available, eligible);
        }
        Rvalue::Load(place) => {
            if let Some((key, _)) = direct_global_load(place, context) {
                observe_key(key, available, eligible);
            } else {
                observe_place_address(place, context, available, eligible);
            }
        }
        Rvalue::AddressOf(place) => observe_place_address(place, context, available, eligible),
    }
}

fn observe_operand(
    operand: &Operand,
    context: &LoadContext<'_>,
    available: &mut BTreeSet<LoadKey>,
    eligible: &mut BTreeSet<LoadKey>,
) {
    match operand {
        Operand::Copy(place) => {
            if let Some((key, _)) = direct_global_load(place, context) {
                observe_key(key, available, eligible);
            } else {
                observe_place_address(place, context, available, eligible);
            }
        }
        Operand::Move(place) => observe_place_address(place, context, available, eligible),
        Operand::Const(_) => {}
    }
}

fn observe_place_address(
    place: &Place,
    context: &LoadContext<'_>,
    available: &mut BTreeSet<LoadKey>,
    eligible: &mut BTreeSet<LoadKey>,
) {
    if let Place::Index { base, index, .. } = place {
        observe_place_address(base, context, available, eligible);
        observe_operand(index, context, available, eligible);
    }
}

fn observe_terminator(
    terminator: &Terminator,
    context: &LoadContext<'_>,
    available: &mut BTreeSet<LoadKey>,
    eligible: &mut BTreeSet<LoadKey>,
) {
    match terminator {
        Terminator::SwitchBool { discr, .. } | Terminator::SwitchInt { discr, .. } => {
            observe_operand(discr, context, available, eligible)
        }
        Terminator::Call {
            args, destination, ..
        } => {
            for arg in args {
                observe_operand(arg, context, available, eligible);
            }
            if let Some(destination) = destination {
                observe_place_address(destination, context, available, eligible);
            }
        }
        Terminator::Return(Some(value)) => observe_operand(value, context, available, eligible),
        Terminator::Goto(_) | Terminator::Return(None) | Terminator::Unreachable => {}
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
        rewrite_statement(function, &mut statement, &mut context);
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
        rewrite_terminator(function, &mut block.terminator, &mut context);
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

fn rewrite_statement(
    function: &mut MirFunction,
    statement: &mut Statement,
    context: &mut RewriteContext<'_>,
) {
    match statement {
        Statement::Assign { place, rvalue } => {
            rewrite_place_address(function, place, context);
            rewrite_rvalue(function, rvalue, context);
        }
        Statement::Store { address, value, .. } => {
            rewrite_operand(function, address, context);
            rewrite_operand(function, value, context);
        }
        Statement::ZeroInit { place, .. } => {
            rewrite_place_address(function, place, context);
        }
    }
}

fn rewrite_rvalue(
    function: &mut MirFunction,
    rvalue: &mut Rvalue,
    context: &mut RewriteContext<'_>,
) {
    match rvalue {
        Rvalue::Use(operand) => rewrite_operand(function, operand, context),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => {
            rewrite_operand(function, arg, context)
        }
        Rvalue::Binary { lhs, rhs, .. } => {
            rewrite_operand(function, lhs, context);
            rewrite_operand(function, rhs, context);
        }
        Rvalue::Load(place) => {
            if let Some((key, scalar)) = direct_global_load(place, &context.load) {
                if let Some(local) = materialize_or_reuse(function, place, key, scalar, context) {
                    *rvalue = Rvalue::Use(copy_local(local));
                }
            } else {
                rewrite_place_address(function, place, context);
            }
        }
        Rvalue::AddressOf(place) => rewrite_place_address(function, place, context),
    }
}

fn rewrite_operand(
    function: &mut MirFunction,
    operand: &mut Operand,
    context: &mut RewriteContext<'_>,
) {
    match operand {
        Operand::Copy(place) => {
            if let Some((key, scalar)) = direct_global_load(place, &context.load) {
                if let Some(local) = materialize_or_reuse(function, place, key, scalar, context) {
                    *operand = copy_local(local);
                }
            } else {
                rewrite_place_address(function, place, context);
            }
        }
        Operand::Move(place) => rewrite_place_address(function, place, context),
        Operand::Const(_) => {}
    }
}

fn rewrite_place_address(
    function: &mut MirFunction,
    place: &mut Place,
    context: &mut RewriteContext<'_>,
) {
    if let Place::Index { base, index, .. } = place {
        rewrite_place_address(function, base, context);
        rewrite_operand(function, index, context);
    }
}

fn rewrite_terminator(
    function: &mut MirFunction,
    terminator: &mut Terminator,
    context: &mut RewriteContext<'_>,
) {
    match terminator {
        Terminator::SwitchBool { discr, .. } | Terminator::SwitchInt { discr, .. } => {
            rewrite_operand(function, discr, context)
        }
        Terminator::Call {
            args, destination, ..
        } => {
            for arg in args {
                rewrite_operand(function, arg, context);
            }
            if let Some(destination) = destination {
                rewrite_place_address(function, destination, context);
            }
        }
        Terminator::Return(Some(value)) => rewrite_operand(function, value, context),
        Terminator::Goto(_) | Terminator::Return(None) | Terminator::Unreachable => {}
    }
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

    let local = function.locals.push(LocalDecl {
        name: Some("dom.load.cse".to_string()),
        ty: match scalar {
            ScalarType::I32 => MirType::I32,
            ScalarType::F32 => MirType::F32,
        },
        object: None,
        kind: LocalKind::Temp,
    });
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
