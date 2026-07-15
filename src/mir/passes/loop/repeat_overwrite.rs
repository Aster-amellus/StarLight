use std::collections::{BTreeMap, BTreeSet, HashSet};

use crate::error::CompileError;
use crate::hir::ScalarType;
use crate::mir::analysis::alias::{AliasFacts, MemoryBase};
use crate::mir::analysis::scev::ScevValue;
use crate::mir::analysis::{LoopId, NaturalLoop};
use crate::mir::core::expr::{binary_i32, const_i32, copy_local, operand_const_i32, operand_local};
use crate::mir::core::loop_shape::unique_goto_preheader;
use crate::mir::core::visit::{
    statement_def_place, statement_reads_local, terminator_reads_local, visit_statement_use_locals,
    visit_terminator_use_locals,
};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::counters::{PassCounters, RejectClass, RejectReason};
use crate::mir::passes::framework::{
    AnalysisSnapshot, AnalysisUsage, ChangeSet, FunctionPassDriver, PassInfo,
};
use crate::mir::{
    BasicBlockId, LocalDecl, LocalId, LocalKind, MirBinaryOp, MirFunction, MirObjectType,
    MirProgram, MirType, Operand, Place, Rvalue, Statement, Terminator,
};

type GlobalObjects = BTreeMap<u32, MirObjectType>;

/// Collapses a repeated region whose first action completely rebuilds every
/// memory location consumed by the rest of the iteration.
///
/// The initial implementation deliberately recognizes only an exact two-level
/// rectangular reset.  This is not a source-pattern shortcut: the legality
/// proof is expressed entirely in terms of canonical MIR loops, exact object
/// provenance, row-major index domains, dominance, and scalar freshness.
pub struct LoopRepeatOverwriteElim;

const MAX_RUNTIME_BOUNDS: usize = 2;
const MIN_REPEAT_TRIPS: i32 = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Reject {
    Trip,
    Control,
    OuterIv,
    Reset,
    Scalar,
    Effects,
    GuardBudget,
}

impl RejectReason for Reject {
    fn class(self) -> RejectClass {
        match self {
            Self::GuardBudget => RejectClass::Profitability,
            Self::Trip
            | Self::Control
            | Self::OuterIv
            | Self::Reset
            | Self::Scalar
            | Self::Effects => RejectClass::Capability,
        }
    }

    fn counter_name(self) -> &'static str {
        match self {
            Self::Trip => "rejected_trip",
            Self::Control => "rejected_control",
            Self::OuterIv => "rejected_outer_iv",
            Self::Reset => "rejected_reset",
            Self::Scalar => "rejected_scalar",
            Self::Effects => "rejected_effects",
            Self::GuardBudget => "rejected_guard_budget",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum StableBound {
    Const(i32),
    Local(LocalId),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LowerBound {
    Zero,
    ParentPlus { parent: LocalId, offset: i32 },
}

#[derive(Debug, Clone)]
struct LoopDomain {
    loop_id: LoopId,
    header: BasicBlockId,
    latch: BasicBlockId,
    preheader: BasicBlockId,
    body: BasicBlockId,
    exit: BasicBlockId,
    induction: LocalId,
    lower: LowerBound,
    upper: StableBound,
    depth: usize,
    blocks: HashSet<BasicBlockId>,
}

#[derive(Debug, Clone)]
struct CountedLoop {
    loop_id: LoopId,
    header: BasicBlockId,
    latch: BasicBlockId,
    preheader: BasicBlockId,
    exit: BasicBlockId,
    body: BasicBlockId,
    induction: LocalId,
    start: i32,
    end: i32,
    seed_statement: usize,
    comparison_statement: usize,
    update_statements: BTreeSet<usize>,
    blocks: HashSet<BasicBlockId>,
}

#[derive(Debug, Clone)]
struct RectRegion {
    // The reset nest writes this exact object over [0, bound0) x
    // [0, bound1). `complete` is the first block after that nest; every later
    // target access must be dominated by it and stay inside these domains.
    base: MemoryBase,
    element: ScalarType,
    bounds: [StableBound; 2],
    reset_block: BasicBlockId,
    reset_statement: usize,
    complete: BasicBlockId,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct RuntimeBound {
    local: LocalId,
    extent: i32,
}

#[derive(Debug, Clone)]
struct Rewrite {
    preheader: BasicBlockId,
    seed_statement: usize,
    induction: LocalId,
    start: i32,
    end: i32,
    runtime_bounds: Vec<RuntimeBound>,
}

#[derive(Debug, Clone)]
struct IndexedAccess {
    base: MemoryBase,
    element: ScalarType,
    indices: Vec<(Operand, usize)>,
}

impl MirPass for LoopRepeatOverwriteElim {
    fn info(&self) -> PassInfo {
        PassInfo::disabled_by(
            "loop-repeat-overwrite-elimination",
            "STARLIGHT_DISABLE_LOOP_REPEAT_OVERWRITE",
        )
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        // PERF: The proof needs only object shape. Avoid cloning GlobalInit,
        // which can contain the complete contents of a large initialized array.
        let global_objects = program
            .globals
            .iter()
            .filter_map(|global| {
                global
                    .object
                    .clone()
                    .map(|object| (global.symbol.raw(), object))
            })
            .collect::<GlobalObjects>();
        let usage = AnalysisUsage {
            cfg: true,
            dom: true,
            loops: true,
            loop_nest: true,
            alias: true,
            scev: true,
            ..AnalysisUsage::none()
        };
        FunctionPassDriver::new(self.info(), usage).run(
            program,
            ctx,
            |function, analyses, counters| {
                optimize_function(function, &global_objects, analyses, counters)
            },
        )
    }
}

fn optimize_function(
    function: &mut MirFunction,
    global_objects: &GlobalObjects,
    analyses: &AnalysisSnapshot,
    counters: &mut PassCounters,
) -> Result<ChangeSet, CompileError> {
    for (loop_id, natural_loop) in analyses.loops().loops.iter().enumerate() {
        counters.inc("loops_seen");
        let rewrite = match plan_rewrite(
            function,
            global_objects,
            analyses,
            counters,
            loop_id,
            natural_loop,
        ) {
            Ok(rewrite) => rewrite,
            Err(reason) => {
                counters.reject(reason);
                continue;
            }
        };
        apply_rewrite(function, &rewrite)?;
        counters.inc("loops_rewritten");

        // AnalysisSnapshot describes the function before mutation.  The seed
        // rewrite preserves CFG but adds locals and changes SCEV; stop after
        // one candidate rather than consulting stale scalar/alias snapshots.
        return Ok(ChangeSet::locals().union(ChangeSet::scalar_values()));
    }
    Ok(ChangeSet::none())
}

fn plan_rewrite(
    function: &MirFunction,
    global_objects: &GlobalObjects,
    analyses: &AnalysisSnapshot,
    counters: &mut PassCounters,
    loop_id: LoopId,
    natural_loop: &NaturalLoop,
) -> Result<Rewrite, Reject> {
    let counted = counted_loop(function, analyses, loop_id, natural_loop).ok_or(Reject::Trip)?;
    let trips = counted.end.checked_sub(counted.start).ok_or(Reject::Trip)?;
    if trips < MIN_REPEAT_TRIPS {
        return Err(Reject::Trip);
    }
    counters.inc("exact_repeat_candidates");

    if !outer_has_only_header_exit(function, analyses, &counted) {
        return Err(Reject::Control);
    }
    if outer_induction_is_observed(function, &counted)
        || local_address_is_taken(function, counted.induction)
    {
        return Err(Reject::OuterIv);
    }

    let domains = collect_nested_domains(function, analyses, &counted);
    let region = find_rect_reset(function, global_objects, analyses, &counted, &domains)
        .ok_or(Reject::Reset)?;
    counters.inc("rect_resets_found");
    if !iteration_scalars_are_fresh(function, analyses, &counted)
        || assigned_locals_are_dead_on_exit(function, analyses, &counted).is_none()
    {
        return Err(Reject::Scalar);
    }

    let mut runtime_bounds = BTreeMap::<LocalId, i32>::new();
    if !iteration_effects_are_closed(
        function,
        global_objects,
        analyses,
        &counted,
        &domains,
        &region,
        &mut runtime_bounds,
    ) {
        return Err(Reject::Effects);
    }
    if runtime_bounds.len() > MAX_RUNTIME_BOUNDS {
        return Err(Reject::GuardBudget);
    }
    counters.add("runtime_bounds_guarded", runtime_bounds.len());
    let runtime_bounds = runtime_bounds
        .into_iter()
        .map(|(local, extent)| RuntimeBound { local, extent })
        .collect::<Vec<_>>();

    Ok(Rewrite {
        preheader: counted.preheader,
        seed_statement: counted.seed_statement,
        induction: counted.induction,
        start: counted.start,
        end: counted.end,
        runtime_bounds,
    })
}

fn counted_loop(
    function: &MirFunction,
    analyses: &AnalysisSnapshot,
    loop_id: LoopId,
    natural_loop: &NaturalLoop,
) -> Option<CountedLoop> {
    if analyses.loop_nest().loops_for_header(natural_loop.header) != [loop_id] {
        return None;
    }
    let preheader = unique_goto_preheader(function, analyses.cfg(), natural_loop)?;
    let header = function.blocks.get(natural_loop.header)?;
    let (comparison_statement, induction, end, body, exit) =
        canonical_lt_header(header, &natural_loop.blocks)?;
    let add_rec = analyses.scev().add_rec(natural_loop.header, induction)?;
    let ScevValue::ConstI32(start) = add_rec.start else {
        return None;
    };
    if add_rec.latch != natural_loop.latch || add_rec.step != 1 || start >= end {
        return None;
    }
    let seed_statement = exact_constant_seed(function, preheader, induction, start)?;
    let update_statements = exact_increment(function, natural_loop.latch, induction)?;
    if !induction_has_only_latch_update(function, natural_loop, induction, &update_statements) {
        return None;
    }

    Some(CountedLoop {
        loop_id,
        header: natural_loop.header,
        latch: natural_loop.latch,
        preheader,
        exit,
        body,
        induction,
        start,
        end,
        seed_statement,
        comparison_statement,
        update_statements,
        blocks: natural_loop.blocks.iter().copied().collect(),
    })
}

fn canonical_lt_header(
    block: &crate::mir::BasicBlock,
    loop_blocks: &[BasicBlockId],
) -> Option<(usize, LocalId, i32, BasicBlockId, BasicBlockId)> {
    let Terminator::SwitchBool {
        discr,
        false_target,
        true_target,
    } = &block.terminator
    else {
        return None;
    };
    if loop_blocks.contains(false_target) || !loop_blocks.contains(true_target) {
        return None;
    }
    let discr = operand_local(discr)?;
    let (index, induction, end) =
        block
            .statements
            .iter()
            .enumerate()
            .rev()
            .find_map(|(index, statement)| {
                let Statement::Assign {
                    place: Place::Local(destination),
                    rvalue:
                        Rvalue::Binary {
                            op: MirBinaryOp::Lt,
                            lhs,
                            rhs,
                            ty: ScalarType::I32,
                        },
                } = statement
                else {
                    return None;
                };
                if *destination != discr {
                    return None;
                }
                Some((index, operand_local(lhs)?, operand_const_i32(rhs)?))
            })?;
    if block.statements[index + 1..]
        .iter()
        .any(|statement| matches!(statement_def_place(statement), Some(Place::Local(local)) if *local == discr))
    {
        return None;
    }
    Some((index, induction, end, *true_target, *false_target))
}

fn exact_constant_seed(
    function: &MirFunction,
    preheader: BasicBlockId,
    induction: LocalId,
    start: i32,
) -> Option<usize> {
    let block = function.blocks.get(preheader)?;
    let defs = block
        .statements
        .iter()
        .enumerate()
        .filter_map(|(index, statement)| {
            matches!(statement_def_place(statement), Some(Place::Local(local)) if *local == induction)
                .then_some(index)
        })
        .collect::<Vec<_>>();
    let [seed] = defs.as_slice() else {
        return None;
    };
    if !matches!(
        block.statements.get(*seed),
        Some(Statement::Assign {
            place: Place::Local(local),
            rvalue: Rvalue::Use(value),
        }) if *local == induction && operand_const_i32(value) == Some(start)
    ) {
        return None;
    }
    if block.statements[seed + 1..]
        .iter()
        .any(|statement| statement_reads_local(statement, induction))
    {
        return None;
    }
    Some(*seed)
}

fn induction_has_only_latch_update(
    function: &MirFunction,
    natural_loop: &NaturalLoop,
    induction: LocalId,
    update_statements: &BTreeSet<usize>,
) -> bool {
    natural_loop.blocks.iter().all(|block_id| {
        let Some(block) = function.blocks.get(*block_id) else {
            return false;
        };
        let statement_defs_are_expected =
            block
                .statements
                .iter()
                .enumerate()
                .all(|(index, statement)| {
                    !matches!(statement_def_place(statement), Some(Place::Local(local)) if *local == induction)
                        || (*block_id == natural_loop.latch
                            && update_statements.contains(&index))
                });
        let call_does_not_redefine_iv = !matches!(
            block.terminator,
            Terminator::Call {
                destination: Some(Place::Local(local)),
                ..
            } if local == induction
        );
        statement_defs_are_expected && call_does_not_redefine_iv
    })
}

fn exact_increment(
    function: &MirFunction,
    latch: BasicBlockId,
    induction: LocalId,
) -> Option<BTreeSet<usize>> {
    let block = function.blocks.get(latch)?;
    if !matches!(block.terminator, Terminator::Goto(_)) {
        return None;
    }
    for (index, statement) in block.statements.iter().enumerate() {
        let Statement::Assign {
            place: Place::Local(destination),
            rvalue,
        } = statement
        else {
            continue;
        };
        if *destination == induction && rvalue_is_add_one(rvalue, induction) {
            return Some(BTreeSet::from([index]));
        }
        let Some(next) = block.statements.get(index + 1) else {
            continue;
        };
        if !rvalue_is_add_one(rvalue, induction)
            || !matches!(
                next,
                Statement::Assign {
                    place: Place::Local(local),
                    rvalue: Rvalue::Use(value),
                } if *local == induction && operand_local(value) == Some(*destination)
            )
        {
            continue;
        }
        return Some(BTreeSet::from([index, index + 1]));
    }
    None
}

fn rvalue_is_add_one(rvalue: &Rvalue, induction: LocalId) -> bool {
    matches!(
        rvalue,
        Rvalue::Binary {
            op: MirBinaryOp::Add,
            lhs,
            rhs,
            ty: ScalarType::I32,
        } if (operand_local(lhs) == Some(induction) && operand_const_i32(rhs) == Some(1))
            || (operand_local(rhs) == Some(induction) && operand_const_i32(lhs) == Some(1))
    )
}

fn outer_has_only_header_exit(
    function: &MirFunction,
    analyses: &AnalysisSnapshot,
    counted: &CountedLoop,
) -> bool {
    counted.blocks.iter().all(|block_id| {
        let Some(block) = function.blocks.get(*block_id) else {
            return false;
        };
        if matches!(
            block.terminator,
            Terminator::Return(_) | Terminator::Unreachable
        ) {
            return false;
        }
        analyses
            .cfg()
            .successors(*block_id)
            .iter()
            .all(|successor| {
                counted.blocks.contains(successor)
                    || (*block_id == counted.header && *successor == counted.exit)
            })
    })
}

fn outer_induction_is_observed(function: &MirFunction, counted: &CountedLoop) -> bool {
    counted.blocks.iter().any(|block_id| {
        let Some(block) = function.blocks.get(*block_id) else {
            return true;
        };
        for (index, statement) in block.statements.iter().enumerate() {
            let allowed = (*block_id == counted.header && index == counted.comparison_statement)
                || (*block_id == counted.latch && counted.update_statements.contains(&index));
            if !allowed && statement_reads_local(statement, counted.induction) {
                return true;
            }
        }
        terminator_reads_local(&block.terminator, counted.induction)
    })
}

fn collect_nested_domains(
    function: &MirFunction,
    analyses: &AnalysisSnapshot,
    counted: &CountedLoop,
) -> Vec<LoopDomain> {
    analyses
        .loops()
        .loops
        .iter()
        .enumerate()
        .filter(|(loop_id, natural_loop)| {
            *loop_id != counted.loop_id
                && natural_loop
                    .blocks
                    .iter()
                    .all(|block| counted.blocks.contains(block))
        })
        .filter_map(|(loop_id, natural_loop)| {
            parse_loop_domain(function, analyses, counted, loop_id, natural_loop)
        })
        .collect()
}

fn parse_loop_domain(
    function: &MirFunction,
    analyses: &AnalysisSnapshot,
    counted: &CountedLoop,
    loop_id: LoopId,
    natural_loop: &NaturalLoop,
) -> Option<LoopDomain> {
    let preheader = unique_goto_preheader(function, analyses.cfg(), natural_loop)?;
    let header = function.blocks.get(natural_loop.header)?;
    let (_, induction, upper_operand, body, exit) =
        canonical_lt_header_operand(header, &natural_loop.blocks)?;
    let add_rec = analyses.scev().add_rec(natural_loop.header, induction)?;
    if add_rec.latch != natural_loop.latch || add_rec.step != 1 {
        return None;
    }
    let lower = loop_lower_bound(function, preheader, induction)?;
    let update_statements = exact_increment(function, natural_loop.latch, induction)?;
    if !induction_has_only_latch_update(function, natural_loop, induction, &update_statements) {
        return None;
    }
    let upper = stable_bound(function, counted, &upper_operand)?;
    Some(LoopDomain {
        loop_id,
        header: natural_loop.header,
        latch: natural_loop.latch,
        preheader,
        body,
        exit,
        induction,
        lower,
        upper,
        depth: analyses.loop_nest().depth(loop_id)?,
        blocks: natural_loop.blocks.iter().copied().collect(),
    })
}

fn canonical_lt_header_operand(
    block: &crate::mir::BasicBlock,
    loop_blocks: &[BasicBlockId],
) -> Option<(usize, LocalId, Operand, BasicBlockId, BasicBlockId)> {
    let Terminator::SwitchBool {
        discr,
        false_target,
        true_target,
    } = &block.terminator
    else {
        return None;
    };
    if loop_blocks.contains(false_target) || !loop_blocks.contains(true_target) {
        return None;
    }
    let discr = operand_local(discr)?;
    let (index, induction, upper) =
        block
            .statements
            .iter()
            .enumerate()
            .rev()
            .find_map(|(index, statement)| {
                let Statement::Assign {
                    place: Place::Local(destination),
                    rvalue:
                        Rvalue::Binary {
                            op: MirBinaryOp::Lt,
                            lhs,
                            rhs,
                            ty: ScalarType::I32,
                        },
                } = statement
                else {
                    return None;
                };
                if *destination != discr {
                    return None;
                }
                Some((index, operand_local(lhs)?, rhs.clone()))
            })?;
    if block.statements[index + 1..]
        .iter()
        .any(|statement| matches!(statement_def_place(statement), Some(Place::Local(local)) if *local == discr))
    {
        return None;
    }
    Some((index, induction, upper, *true_target, *false_target))
}

fn loop_lower_bound(
    function: &MirFunction,
    preheader: BasicBlockId,
    induction: LocalId,
) -> Option<LowerBound> {
    let block = function.blocks.get(preheader)?;
    let definitions = block
        .statements
        .iter()
        .enumerate()
        .filter_map(|(index, statement)| match statement {
            Statement::Assign {
                place: Place::Local(local),
                rvalue,
            } if *local == induction => Some((index, rvalue)),
            _ => None,
        })
        .collect::<Vec<_>>();
    let [(index, rvalue)] = definitions.as_slice() else {
        return None;
    };
    resolve_lower_bound(&block.statements[..*index], rvalue, 0)
}

fn resolve_lower_bound(
    previous: &[Statement],
    rvalue: &Rvalue,
    depth: usize,
) -> Option<LowerBound> {
    if depth > 4 {
        return None;
    }
    if matches!(rvalue, Rvalue::Use(value) if operand_const_i32(value) == Some(0)) {
        return Some(LowerBound::Zero);
    }
    if let Rvalue::Binary {
        op: MirBinaryOp::Add,
        lhs,
        rhs,
        ty: ScalarType::I32,
    } = rvalue
    {
        if let (Some(parent), Some(offset)) = (operand_local(lhs), operand_const_i32(rhs)) {
            return (offset >= 0).then_some(LowerBound::ParentPlus { parent, offset });
        }
        if let (Some(offset), Some(parent)) = (operand_const_i32(lhs), operand_local(rhs)) {
            return (offset >= 0).then_some(LowerBound::ParentPlus { parent, offset });
        }
    }
    let Rvalue::Use(value) = rvalue else {
        return None;
    };
    let local = operand_local(value)?;
    previous
        .iter()
        .enumerate()
        .rev()
        .find_map(|(definition_index, statement)| {
            let Statement::Assign {
                place: Place::Local(destination),
                rvalue,
            } = statement
            else {
                return None;
            };
            (*destination == local)
                .then(|| resolve_lower_bound(&previous[..definition_index], rvalue, depth + 1))
                .flatten()
        })
}

fn stable_bound(
    function: &MirFunction,
    counted: &CountedLoop,
    operand: &Operand,
) -> Option<StableBound> {
    if let Some(value) = operand_const_i32(operand) {
        return Some(StableBound::Const(value));
    }
    let mut local = operand_local(operand)?;
    for _ in 0..5 {
        let definitions = definitions_in_blocks(function, local, &counted.blocks);
        match definitions.as_slice() {
            [] => {
                return (!local_address_is_taken(function, local))
                    .then_some(StableBound::Local(local));
            }
            [(block, index)] => {
                let statement = function.blocks.get(*block)?.statements.get(*index)?;
                let Statement::Assign {
                    rvalue: Rvalue::Use(value),
                    ..
                } = statement
                else {
                    return None;
                };
                if let Some(value) = operand_const_i32(value) {
                    return Some(StableBound::Const(value));
                }
                local = operand_local(value)?;
            }
            _ => return None,
        }
    }
    None
}

fn definitions_in_blocks(
    function: &MirFunction,
    local: LocalId,
    blocks: &HashSet<BasicBlockId>,
) -> Vec<(BasicBlockId, usize)> {
    let mut definitions = Vec::new();
    for block_id in blocks {
        let Some(block) = function.blocks.get(*block_id) else {
            continue;
        };
        for (index, statement) in block.statements.iter().enumerate() {
            if matches!(statement_def_place(statement), Some(Place::Local(dst)) if *dst == local) {
                definitions.push((*block_id, index));
            }
        }
        if matches!(
            block.terminator,
            Terminator::Call {
                destination: Some(Place::Local(dst)),
                ..
            } if dst == local
        ) {
            definitions.push((*block_id, block.statements.len()));
        }
    }
    definitions.sort_by_key(|(block, index)| (block.raw(), *index));
    definitions
}

fn find_rect_reset(
    function: &MirFunction,
    global_objects: &GlobalObjects,
    analyses: &AnalysisSnapshot,
    counted: &CountedLoop,
    domains: &[LoopDomain],
) -> Option<RectRegion> {
    // A perfect two-level reset is a constructive coverage proof: the only
    // memory write in the nest is target[row][col], both IVs start at zero,
    // and the exact row-major strides cover every point of RectRegion once.
    // Later effect validation separately proves that all target observations
    // occur after `outer.exit` and use a subset of the same rectangle.
    for outer_id in analyses.loop_nest().children(counted.loop_id) {
        let [inner_id] = analyses.loop_nest().children(*outer_id) else {
            continue;
        };
        if !analyses.loop_nest().children(*inner_id).is_empty() {
            continue;
        }
        let Some(outer) = domains.iter().find(|domain| domain.loop_id == *outer_id) else {
            continue;
        };
        let Some(inner) = domains.iter().find(|domain| domain.loop_id == *inner_id) else {
            continue;
        };
        if outer.lower != LowerBound::Zero
            || inner.lower != LowerBound::Zero
            || outer.body != inner.preheader
            || inner.body != inner.latch
            || inner.exit != outer.latch
            || outer.preheader != counted.body
        {
            continue;
        }
        if !matches!(
            function.blocks.get(outer.latch)?.terminator,
            Terminator::Goto(target) if target == outer.header
        ) || !matches!(
            function.blocks.get(inner.latch)?.terminator,
            Terminator::Goto(target) if target == inner.header
        ) {
            continue;
        }
        let expected_outer = inner
            .blocks
            .iter()
            .copied()
            .chain([outer.header, outer.latch, inner.preheader])
            .collect::<HashSet<_>>();
        if outer.blocks != expected_outer {
            continue;
        }

        let mut memory_writes = Vec::new();
        let mut unsupported = false;
        for block_id in &outer.blocks {
            let Some(block) = function.blocks.get(*block_id) else {
                unsupported = true;
                break;
            };
            if matches!(block.terminator, Terminator::Call { .. }) {
                unsupported = true;
                break;
            }
            for (statement_index, statement) in block.statements.iter().enumerate() {
                match statement {
                    Statement::Assign { place, .. } if !matches!(place, Place::Local(_)) => {
                        memory_writes.push((*block_id, statement_index, place));
                    }
                    Statement::Store { .. } | Statement::ZeroInit { .. } => unsupported = true,
                    Statement::Assign { .. } => {}
                }
            }
        }
        let [(reset_block, reset_statement, place)] = memory_writes.as_slice() else {
            continue;
        };
        if unsupported || *reset_block != inner.latch {
            continue;
        }
        let access = indexed_access(place, analyses.alias())?;
        let object = object_for_base(function, global_objects, access.base)?;
        if object.dims.len() != 2
            || access.indices.len() != 2
            || access.element != object.element
            || operand_local(&access.indices[0].0) != Some(outer.induction)
            || operand_local(&access.indices[1].0) != Some(inner.induction)
            || !strides_match(&access, object)
        {
            continue;
        }
        return Some(RectRegion {
            base: access.base,
            element: access.element,
            bounds: [outer.upper, inner.upper],
            reset_block: *reset_block,
            reset_statement: *reset_statement,
            complete: outer.exit,
        });
    }
    None
}

fn iteration_effects_are_closed(
    function: &MirFunction,
    global_objects: &GlobalObjects,
    analyses: &AnalysisSnapshot,
    counted: &CountedLoop,
    domains: &[LoopDomain],
    region: &RectRegion,
    runtime_bounds: &mut BTreeMap<LocalId, i32>,
) -> bool {
    for block_id in &counted.blocks {
        let Some(block) = function.blocks.get(*block_id) else {
            return false;
        };
        match &block.terminator {
            Terminator::Call { .. } => return false,
            // Canonical lowering materializes branch conditions into locals,
            // but keep that MIR invariant explicit: a future direct memory
            // discriminator must not bypass the access/dominance proof below.
            Terminator::SwitchBool { discr, .. } | Terminator::SwitchInt { discr, .. }
                if operand_has_direct_memory(discr) =>
            {
                return false;
            }
            Terminator::Goto(_)
            | Terminator::SwitchBool { .. }
            | Terminator::SwitchInt { .. }
            | Terminator::Return(_)
            | Terminator::Unreachable => {}
        }
        for (statement_index, statement) in block.statements.iter().enumerate() {
            match statement {
                Statement::Assign { place, rvalue } => {
                    if !matches!(place, Place::Local(_)) {
                        let is_reset = *block_id == region.reset_block
                            && statement_index == region.reset_statement;
                        if !validate_memory_access(
                            function,
                            global_objects,
                            analyses,
                            domains,
                            region,
                            *block_id,
                            place,
                            true,
                            is_reset,
                            runtime_bounds,
                        ) {
                            return false;
                        }
                    }
                    let mut reads = Vec::new();
                    collect_rvalue_reads(rvalue, &mut reads);
                    for read in reads {
                        if !validate_memory_access(
                            function,
                            global_objects,
                            analyses,
                            domains,
                            region,
                            *block_id,
                            read,
                            false,
                            false,
                            runtime_bounds,
                        ) {
                            return false;
                        }
                    }
                }
                Statement::Store { .. } | Statement::ZeroInit { .. } => return false,
            }
        }
    }
    runtime_bounds
        .iter()
        .all(|(local, _)| bound_is_available_at_preheader(function, analyses, counted, *local))
}

fn operand_has_direct_memory(operand: &Operand) -> bool {
    matches!(
        operand,
        Operand::Copy(place) | Operand::Move(place) if !matches!(place.as_ref(), Place::Local(_))
    )
}

#[allow(clippy::too_many_arguments)]
fn validate_memory_access(
    function: &MirFunction,
    global_objects: &GlobalObjects,
    analyses: &AnalysisSnapshot,
    domains: &[LoopDomain],
    region: &RectRegion,
    block: BasicBlockId,
    place: &Place,
    write: bool,
    reset_write: bool,
    runtime_bounds: &mut BTreeMap<LocalId, i32>,
) -> bool {
    let Some(access) = indexed_access(place, analyses.alias()) else {
        return false;
    };
    let Some(object) = object_for_base(function, global_objects, access.base) else {
        return false;
    };
    if access.indices.len() != object.dims.len()
        || access.element != object.element
        || !strides_match(&access, object)
    {
        return false;
    }

    let target_access = access.base == region.base;
    if write && !target_access {
        return false;
    }
    if target_access && !reset_write && !analyses.dom().dominates(region.complete, block) {
        return false;
    }
    if !target_access && !bases_are_noalias(access.base, region.base) {
        return false;
    }
    if target_access && access.element != region.element {
        return false;
    }

    for (dimension, ((index, _), extent)) in access
        .indices
        .iter()
        .zip(object.dims.iter().copied())
        .enumerate()
    {
        let Some(induction) = operand_local(index) else {
            return false;
        };
        let Some(domain) = active_domain(domains, analyses.dom(), block, induction) else {
            return false;
        };
        if !domain_is_nonnegative(domains, domain, extent, &mut BTreeSet::new()) {
            return false;
        }
        if target_access
            && region
                .bounds
                .get(dimension)
                .is_none_or(|bound| *bound != domain.upper)
        {
            return false;
        }
        if !record_object_bound(domain.upper, extent, runtime_bounds) {
            return false;
        }
    }
    true
}

fn collect_rvalue_reads<'a>(rvalue: &'a Rvalue, out: &mut Vec<&'a Place>) {
    match rvalue {
        Rvalue::Use(operand)
        | Rvalue::Unary { arg: operand, .. }
        | Rvalue::Cast { arg: operand, .. } => collect_operand_read(operand, out),
        Rvalue::Binary { lhs, rhs, .. } => {
            collect_operand_read(lhs, out);
            collect_operand_read(rhs, out);
        }
        Rvalue::Load(place) => out.push(place),
        Rvalue::AddressOf(_) => {}
    }
}

fn collect_operand_read<'a>(operand: &'a Operand, out: &mut Vec<&'a Place>) {
    if let Operand::Copy(place) | Operand::Move(place) = operand {
        if !matches!(place.as_ref(), Place::Local(_)) {
            out.push(place);
        }
    }
}

fn indexed_access(place: &Place, alias: &AliasFacts) -> Option<IndexedAccess> {
    let mut indices = Vec::new();
    let element = flatten_indices(place, &mut indices)?;
    Some(IndexedAccess {
        base: alias.place_base(place),
        element,
        indices,
    })
}

fn flatten_indices(place: &Place, out: &mut Vec<(Operand, usize)>) -> Option<ScalarType> {
    let Place::Index {
        base,
        index,
        stride,
        element,
    } = place
    else {
        return None;
    };
    if matches!(base.as_ref(), Place::Index { .. }) {
        let inner_element = flatten_indices(base, out)?;
        if inner_element != *element {
            return None;
        }
    } else if !matches!(
        base.as_ref(),
        Place::Global(_) | Place::Local(_) | Place::Deref(_)
    ) {
        return None;
    }
    out.push((index.clone(), *stride));
    Some(*element)
}

fn object_for_base<'a>(
    function: &'a MirFunction,
    global_objects: &'a GlobalObjects,
    base: MemoryBase,
) -> Option<&'a MirObjectType> {
    match base {
        MemoryBase::Global(raw) => global_objects.get(&raw),
        MemoryBase::Local(raw) => function.locals.get(LocalId::from_raw(raw))?.object.as_ref(),
        MemoryBase::DerefLocal(_) | MemoryBase::Unknown => None,
    }
}

fn strides_match(access: &IndexedAccess, object: &MirObjectType) -> bool {
    if access.indices.len() != object.dims.len() {
        return false;
    }
    access
        .indices
        .iter()
        .enumerate()
        .all(|(dimension, (_, stride))| {
            object.dims[dimension + 1..]
                .iter()
                .try_fold(1usize, |product, dim| product.checked_mul(*dim))
                == Some(*stride)
        })
}

fn active_domain<'a>(
    domains: &'a [LoopDomain],
    dom: &crate::mir::analysis::DominatorTree,
    block: BasicBlockId,
    induction: LocalId,
) -> Option<&'a LoopDomain> {
    domains
        .iter()
        .filter(|domain| {
            domain.induction == induction
                && domain.blocks.contains(&block)
                // An access in the loop header executes before `iv < upper`
                // is known. Requiring domination by the true-edge body proves
                // that the canonical upper bound applies to this access.
                && dom.dominates(domain.body, block)
        })
        .max_by_key(|domain| domain.depth)
}

fn domain_is_nonnegative(
    domains: &[LoopDomain],
    domain: &LoopDomain,
    guarded_extent: usize,
    visiting: &mut BTreeSet<LoopId>,
) -> bool {
    if !visiting.insert(domain.loop_id) {
        return false;
    }
    let result = match domain.lower {
        LowerBound::Zero => true,
        LowerBound::ParentPlus { parent, offset } if offset >= 0 => domains
            .iter()
            .filter(|candidate| {
                candidate.induction == parent
                    && candidate.depth < domain.depth
                    && candidate.blocks.contains(&domain.preheader)
            })
            .max_by_key(|candidate| candidate.depth)
            .is_some_and(|parent| {
                // The child and parent share an upper bound. Combined with
                // upper<=guarded_extent, this proves parent+offset cannot wrap
                // before the child loop performs a memory access.
                parent.upper == domain.upper
                    && guarded_extent_allows_offset(guarded_extent, offset)
                    && domain_is_nonnegative(domains, parent, guarded_extent, visiting)
            }),
        LowerBound::ParentPlus { .. } => false,
    };
    visiting.remove(&domain.loop_id);
    result
}

fn guarded_extent_allows_offset(extent: usize, offset: i32) -> bool {
    let Ok(extent) = i32::try_from(extent) else {
        return false;
    };
    extent == 0
        || extent
            .checked_sub(1)
            .and_then(|maximum_index| maximum_index.checked_add(offset))
            .is_some()
}

fn record_object_bound(
    bound: StableBound,
    extent: usize,
    runtime_bounds: &mut BTreeMap<LocalId, i32>,
) -> bool {
    // A constant bound is discharged statically. A symbolic upper bound is
    // guarded in the repeat preheader; merging by minimum extent gives one
    // check for a bound shared by several objects or dimensions.
    let Ok(extent) = i32::try_from(extent) else {
        return false;
    };
    match bound {
        StableBound::Const(bound) => bound <= extent,
        StableBound::Local(local) => {
            runtime_bounds
                .entry(local)
                .and_modify(|current| *current = (*current).min(extent))
                .or_insert(extent);
            true
        }
    }
}

fn bases_are_noalias(lhs: MemoryBase, rhs: MemoryBase) -> bool {
    match (lhs, rhs) {
        (MemoryBase::Global(lhs), MemoryBase::Global(rhs)) => lhs != rhs,
        (MemoryBase::Local(lhs), MemoryBase::Local(rhs)) => lhs != rhs,
        (MemoryBase::Global(_), MemoryBase::Local(_))
        | (MemoryBase::Local(_), MemoryBase::Global(_)) => true,
        (MemoryBase::DerefLocal(_), _)
        | (_, MemoryBase::DerefLocal(_))
        | (MemoryBase::Unknown, _)
        | (_, MemoryBase::Unknown) => false,
    }
}

fn bound_is_available_at_preheader(
    function: &MirFunction,
    analyses: &AnalysisSnapshot,
    counted: &CountedLoop,
    local: LocalId,
) -> bool {
    if local_address_is_taken(function, local)
        || !definitions_in_blocks(function, local, &counted.blocks).is_empty()
    {
        return false;
    }
    let Some(decl) = function.locals.get(local) else {
        return false;
    };
    if decl.kind == LocalKind::Param {
        return true;
    }
    let mut definitions = Vec::new();
    for (block_id, block) in function.blocks.iter() {
        for (statement_index, statement) in block.statements.iter().enumerate() {
            if matches!(statement_def_place(statement), Some(Place::Local(dst)) if *dst == local) {
                definitions.push((block_id, statement_index));
            }
        }
        if matches!(
            block.terminator,
            Terminator::Call {
                destination: Some(Place::Local(dst)),
                ..
            } if dst == local
        ) {
            definitions.push((block_id, block.statements.len()));
        }
    }
    let [(definition_block, definition_statement)] = definitions.as_slice() else {
        return false;
    };
    if *definition_block == counted.preheader {
        *definition_statement < counted.seed_statement
    } else {
        analyses
            .dom()
            .dominates(*definition_block, counted.preheader)
    }
}

fn iteration_scalars_are_fresh(
    function: &MirFunction,
    analyses: &AnalysisSnapshot,
    counted: &CountedLoop,
) -> bool {
    // Treat the outer header as a data-flow cut and require every local written
    // in the repeated region to be must-defined again before its first use on
    // every body path. This rules out loop-carried scalar state without
    // needing scalar SSA, including values carried by nested-loop backedges.
    let mut assigned = BTreeSet::new();
    for block_id in &counted.blocks {
        let Some(block) = function.blocks.get(*block_id) else {
            return false;
        };
        for statement in &block.statements {
            if let Some(Place::Local(local)) = statement_def_place(statement) {
                if *local != counted.induction {
                    assigned.insert(*local);
                }
            }
        }
        if let Terminator::Call {
            destination: Some(Place::Local(local)),
            ..
        } = block.terminator
        {
            assigned.insert(local);
        }
    }
    if assigned
        .iter()
        .any(|local| local_address_is_taken(function, *local))
    {
        return false;
    }

    let body_blocks = counted
        .blocks
        .iter()
        .copied()
        .filter(|block| *block != counted.header)
        .collect::<Vec<_>>();
    let universe = assigned.clone();
    let mut in_sets = body_blocks
        .iter()
        .copied()
        .map(|block| (block, universe.clone()))
        .collect::<BTreeMap<_, _>>();
    in_sets.insert(counted.body, BTreeSet::new());

    let mut changed = true;
    while changed {
        changed = false;
        for block_id in &body_blocks {
            let next = if *block_id == counted.body {
                BTreeSet::new()
            } else {
                let predecessors = analyses
                    .cfg()
                    .predecessors(*block_id)
                    .iter()
                    .copied()
                    .filter(|pred| counted.blocks.contains(pred) && *pred != counted.header)
                    .collect::<Vec<_>>();
                let Some((first, rest)) = predecessors.split_first() else {
                    return false;
                };
                let mut intersection = transfer_defs(
                    function,
                    *first,
                    in_sets.get(first).cloned().unwrap_or_default(),
                    &assigned,
                );
                for predecessor in rest {
                    let outgoing = transfer_defs(
                        function,
                        *predecessor,
                        in_sets.get(predecessor).cloned().unwrap_or_default(),
                        &assigned,
                    );
                    intersection.retain(|local| outgoing.contains(local));
                }
                intersection
            };
            if in_sets.get(block_id) != Some(&next) {
                in_sets.insert(*block_id, next);
                changed = true;
            }
        }
    }

    body_blocks.into_iter().all(|block_id| {
        let Some(block) = function.blocks.get(block_id) else {
            return false;
        };
        let mut available = in_sets.get(&block_id).cloned().unwrap_or_default();
        for statement in &block.statements {
            let mut valid = true;
            visit_statement_use_locals(statement, &mut |local| {
                if assigned.contains(&local) && !available.contains(&local) {
                    valid = false;
                }
            });
            if !valid {
                return false;
            }
            if let Some(Place::Local(local)) = statement_def_place(statement) {
                if assigned.contains(local) {
                    available.insert(*local);
                }
            }
        }
        let mut valid = true;
        visit_terminator_use_locals(&block.terminator, &mut |local| {
            if assigned.contains(&local) && !available.contains(&local) {
                valid = false;
            }
        });
        valid
    })
}

fn transfer_defs(
    function: &MirFunction,
    block_id: BasicBlockId,
    mut available: BTreeSet<LocalId>,
    assigned: &BTreeSet<LocalId>,
) -> BTreeSet<LocalId> {
    let Some(block) = function.blocks.get(block_id) else {
        return BTreeSet::new();
    };
    for statement in &block.statements {
        if let Some(Place::Local(local)) = statement_def_place(statement) {
            if assigned.contains(local) {
                available.insert(*local);
            }
        }
    }
    if let Terminator::Call {
        destination: Some(Place::Local(local)),
        ..
    } = block.terminator
    {
        if assigned.contains(&local) {
            available.insert(local);
        }
    }
    available
}

fn assigned_locals_are_dead_on_exit(
    function: &MirFunction,
    analyses: &AnalysisSnapshot,
    counted: &CountedLoop,
) -> Option<()> {
    let mut assigned = BTreeSet::new();
    for block_id in &counted.blocks {
        let block = function.blocks.get(*block_id)?;
        for statement in &block.statements {
            if let Some(Place::Local(local)) = statement_def_place(statement) {
                if *local != counted.induction {
                    assigned.insert(*local);
                }
            }
        }
    }
    assigned
        .iter()
        .all(|local| !local_read_before_definition(function, analyses, counted.exit, *local))
        .then_some(())
}

fn local_read_before_definition(
    function: &MirFunction,
    analyses: &AnalysisSnapshot,
    start: BasicBlockId,
    local: LocalId,
) -> bool {
    let mut pending = vec![start];
    let mut visited = BTreeSet::new();
    while let Some(block_id) = pending.pop() {
        if !visited.insert(block_id) {
            continue;
        }
        let Some(block) = function.blocks.get(block_id) else {
            return true;
        };
        let mut redefined = false;
        for statement in &block.statements {
            if statement_reads_local(statement, local) {
                return true;
            }
            if matches!(statement_def_place(statement), Some(Place::Local(dst)) if *dst == local) {
                redefined = true;
                break;
            }
        }
        if redefined {
            continue;
        }
        if terminator_reads_local(&block.terminator, local) {
            return true;
        }
        pending.extend(analyses.cfg().successors(block_id));
    }
    false
}

fn local_address_is_taken(function: &MirFunction, local: LocalId) -> bool {
    function.blocks.iter().any(|(_, block)| {
        block.statements.iter().any(|statement| match statement {
            Statement::Assign {
                rvalue: Rvalue::AddressOf(place),
                ..
            } => place_contains_local_root(place, local),
            Statement::Assign { .. } | Statement::Store { .. } | Statement::ZeroInit { .. } => {
                false
            }
        })
    })
}

fn place_contains_local_root(place: &Place, local: LocalId) -> bool {
    match place {
        Place::Local(current) | Place::Deref(current) => *current == local,
        Place::Index { base, .. } => place_contains_local_root(base, local),
        Place::Global(_) => false,
    }
}

fn apply_rewrite(function: &mut MirFunction, rewrite: &Rewrite) -> Result<(), CompileError> {
    let delta = rewrite
        .end
        .checked_sub(1)
        .and_then(|last| last.checked_sub(rewrite.start))
        .ok_or_else(|| CompileError::new("invalid repeat-overwrite trip range"))?;

    let mut bound_checks = Vec::new();
    for runtime_bound in &rewrite.runtime_bounds {
        let local = function.locals.push(LocalDecl {
            name: Some(".repeat.overwrite.bound".to_string()),
            ty: MirType::I32,
            object: None,
            kind: LocalKind::Temp,
        });
        bound_checks.push((local, *runtime_bound));
    }
    let guard = function.locals.push(LocalDecl {
        name: Some(".repeat.overwrite.guard".to_string()),
        ty: MirType::I32,
        object: None,
        kind: LocalKind::Temp,
    });
    let seed = function.locals.push(LocalDecl {
        name: Some(".repeat.overwrite.seed".to_string()),
        ty: MirType::I32,
        object: None,
        kind: LocalKind::Temp,
    });

    let mut statements = Vec::new();
    // The conjunction is true only when every proven rectangular access fits
    // its declared object. If any upper bound exceeds an extent, guard=0
    // preserves the original seed and therefore the entire original loop.
    for (bound_local, runtime_bound) in &bound_checks {
        statements.push(Statement::Assign {
            place: Place::Local(*bound_local),
            rvalue: binary_i32(
                MirBinaryOp::Le,
                copy_local(runtime_bound.local),
                const_i32(runtime_bound.extent),
            ),
        });
    }
    if let Some((first, rest)) = bound_checks.split_first() {
        statements.push(Statement::Assign {
            place: Place::Local(guard),
            rvalue: Rvalue::Use(copy_local(first.0)),
        });
        for (bound, _) in rest {
            statements.push(Statement::Assign {
                place: Place::Local(guard),
                rvalue: binary_i32(MirBinaryOp::BitAnd, copy_local(guard), copy_local(*bound)),
            });
        }
    } else {
        statements.push(Statement::Assign {
            place: Place::Local(guard),
            rvalue: Rvalue::Use(const_i32(1)),
        });
    }
    statements.push(Statement::Assign {
        place: Place::Local(seed),
        rvalue: binary_i32(MirBinaryOp::Mul, copy_local(guard), const_i32(delta)),
    });
    let induction_seed = if rewrite.start == 0 {
        Rvalue::Use(copy_local(seed))
    } else {
        binary_i32(MirBinaryOp::Add, const_i32(rewrite.start), copy_local(seed))
    };
    statements.push(Statement::Assign {
        place: Place::Local(rewrite.induction),
        rvalue: induction_seed,
    });

    let preheader = function
        .blocks
        .get_mut(rewrite.preheader)
        .ok_or_else(|| CompileError::new("invalid repeat-overwrite preheader during rewrite"))?;
    if rewrite.seed_statement >= preheader.statements.len() {
        return Err(CompileError::new(
            "changed repeat-overwrite seed before rewrite",
        ));
    }
    // PERF: At most two preheader extent checks and one arithmetic select
    // replace at least two complete executions of a must-overwrite region.
    // The selected final seed preserves the original slow path and final IV,
    // while the RectRegion proof keeps every added temporary out of the loop.
    preheader
        .statements
        .splice(rewrite.seed_statement..=rewrite.seed_statement, statements);
    Ok(())
}
