use std::collections::{HashMap, HashSet};

use crate::error::CompileError;
use crate::hir::{ConstValue, ScalarType};
use crate::mir::analysis::scev::ScevAnalysis;
use crate::mir::analysis::{Cfg, DominatorTree, LoopInfo, NaturalLoop};
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::{
    BasicBlockId, LocalDecl, LocalId, LocalKind, MirBinaryOp, MirFunction, MirProgram, MirType,
    Operand, Place, Rvalue, Statement, Terminator,
};

pub struct LoopAddressStrengthReduce;

const MAX_LOOP_ADDRESS_BLOCKS: usize = 8;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct LoopAddressStats {
    loops_seen: usize,
    rejected_non_innermost: usize,
    rejected_no_preheader: usize,
    rejected_large_loop: usize,
    rejected_reentering_exit: usize,
    rejected_latch: usize,
    rejected_call: usize,
    rejected_no_induction: usize,
    rejected_no_candidates: usize,
    rejected_preupdated_induction: usize,
    candidates_applied: usize,
}

impl LoopAddressStats {
    fn record_to_context(self, pass_name: &str, ctx: &mut MirPassContext) {
        record_counter(ctx, pass_name, "loops_seen", self.loops_seen);
        record_counter(
            ctx,
            pass_name,
            "rejected_non_innermost",
            self.rejected_non_innermost,
        );
        record_counter(
            ctx,
            pass_name,
            "rejected_no_preheader",
            self.rejected_no_preheader,
        );
        record_counter(
            ctx,
            pass_name,
            "rejected_large_loop",
            self.rejected_large_loop,
        );
        record_counter(
            ctx,
            pass_name,
            "rejected_reentering_exit",
            self.rejected_reentering_exit,
        );
        record_counter(ctx, pass_name, "rejected_latch", self.rejected_latch);
        record_counter(ctx, pass_name, "rejected_call", self.rejected_call);
        record_counter(
            ctx,
            pass_name,
            "rejected_no_induction",
            self.rejected_no_induction,
        );
        record_counter(
            ctx,
            pass_name,
            "rejected_no_candidates",
            self.rejected_no_candidates,
        );
        record_counter(
            ctx,
            pass_name,
            "rejected_preupdated_induction",
            self.rejected_preupdated_induction,
        );
        record_counter(
            ctx,
            pass_name,
            "candidates_applied",
            self.candidates_applied,
        );
    }
}

fn record_counter(ctx: &mut MirPassContext, pass_name: &str, counter: &str, value: usize) {
    if value > 0 {
        ctx.stats.inc(pass_name, counter, value);
    }
}

impl MirPass for LoopAddressStrengthReduce {
    fn name(&self) -> &'static str {
        "loop-address-strength-reduce"
    }

    fn run(&mut self, program: &mut MirProgram) -> Result<(), CompileError> {
        for function in &mut program.functions {
            optimize_function(function)?;
        }
        Ok(())
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        let analyses = program
            .functions
            .iter()
            .map(|function| {
                let cfg = ctx.analyses.cfg(function).clone();
                let loops = ctx.analyses.loop_info(function).clone();
                let scev = ctx.analyses.scev(function).clone();
                (function.symbol, cfg, loops, scev)
            })
            .collect::<Vec<_>>();

        for function in &mut program.functions {
            let Some((_, cfg, loops, scev)) = analyses
                .iter()
                .find(|(symbol, _, _, _)| *symbol == function.symbol)
            else {
                unreachable!("loop-address analyses were built for every function");
            };
            let stats = optimize_function_with_analyses(function, cfg, loops, scev)?;
            stats.record_to_context(self.name(), ctx);
        }
        Ok(PreservedAnalyses::None)
    }
}

fn optimize_function(function: &mut MirFunction) -> Result<(), CompileError> {
    let cfg = Cfg::new(function);
    let doms = DominatorTree::new(function, &cfg);
    let loops = LoopInfo::new(function, &cfg, &doms);
    let scev = ScevAnalysis::new(function);

    optimize_function_with_analyses(function, &cfg, &loops, &scev)?;
    Ok(())
}

fn optimize_function_with_analyses(
    function: &mut MirFunction,
    cfg: &Cfg,
    loops: &LoopInfo,
    scev: &ScevAnalysis,
) -> Result<LoopAddressStats, CompileError> {
    let mut stats = LoopAddressStats::default();
    for natural_loop in &loops.loops {
        stats.loops_seen += 1;
        if !is_innermost_loop(loops, natural_loop) {
            stats.rejected_non_innermost += 1;
            continue;
        }
        optimize_loop(function, cfg, scev, natural_loop, &mut stats)?;
    }
    Ok(stats)
}

fn is_innermost_loop(loops: &LoopInfo, natural_loop: &NaturalLoop) -> bool {
    !loops.loops.iter().any(|other| {
        other.header != natural_loop.header && natural_loop.blocks.contains(&other.header)
    })
}

fn optimize_loop(
    function: &mut MirFunction,
    cfg: &Cfg,
    scev: &ScevAnalysis,
    natural_loop: &NaturalLoop,
    stats: &mut LoopAddressStats,
) -> Result<(), CompileError> {
    let Some(preheader) = unique_goto_preheader(function, cfg, natural_loop)? else {
        stats.rejected_no_preheader += 1;
        return Ok(());
    };
    let loop_blocks = natural_loop.blocks.iter().copied().collect::<HashSet<_>>();
    if natural_loop.blocks.len() > MAX_LOOP_ADDRESS_BLOCKS {
        stats.rejected_large_loop += 1;
        return Ok(());
    }
    let reentry = loop_exit_reentry(cfg, &loop_blocks, preheader);
    if reentry.reaches_loop_without_preheader {
        stats.rejected_reentering_exit += 1;
        return Ok(());
    }
    if !is_supported_latch(function, natural_loop) {
        stats.rejected_latch += 1;
        return Ok(());
    }
    if loop_contains_call(function, &loop_blocks) {
        stats.rejected_call += 1;
        return Ok(());
    }
    let def_counts = loop_local_def_counts(function, &loop_blocks)?;
    let inductions = loop_inductions(scev, natural_loop);
    if inductions.is_empty() {
        stats.rejected_no_induction += 1;
        return Ok(());
    }

    let mut applied_any = false;
    for induction in inductions {
        let affine_defs =
            affine_defs_for_induction(function, &loop_blocks, &def_counts, induction.local)?;
        let invalid_keys = invalid_candidate_keys_after_induction_update(
            function,
            natural_loop,
            induction.local,
            &def_counts,
            &affine_defs,
        );
        stats.rejected_preupdated_induction += invalid_keys.len();
        let candidates = collect_candidates(
            function,
            natural_loop,
            induction.local,
            &def_counts,
            &affine_defs,
            &invalid_keys,
            if reentry.reaches_preheader { 2 } else { 1 },
        );
        if candidates.is_empty() {
            stats.rejected_no_candidates += 1;
            continue;
        }
        stats.candidates_applied += candidates.len();
        applied_any = true;
        apply_candidates(
            function,
            natural_loop,
            preheader,
            induction,
            &affine_defs,
            candidates,
        )?;
    }
    if !applied_any {
        return Ok(());
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct LoopExitReentry {
    reaches_loop_without_preheader: bool,
    reaches_preheader: bool,
}

fn loop_exit_reentry(
    cfg: &Cfg,
    loop_blocks: &HashSet<BasicBlockId>,
    preheader: BasicBlockId,
) -> LoopExitReentry {
    let mut reentry = LoopExitReentry::default();
    for block in loop_blocks {
        for successor in cfg.successors(*block) {
            if loop_blocks.contains(successor) {
                continue;
            }
            let reachability = outside_loop_reachability(cfg, *successor, loop_blocks, preheader);
            reentry.reaches_preheader |= reachability.reaches_preheader;
            if reachability.reaches_loop_without_preheader {
                reentry.reaches_loop_without_preheader = true;
                return reentry;
            }
        }
    }
    reentry
}

fn outside_loop_reachability(
    cfg: &Cfg,
    start: BasicBlockId,
    loop_blocks: &HashSet<BasicBlockId>,
    preheader: BasicBlockId,
) -> LoopExitReentry {
    let mut reentry = LoopExitReentry::default();
    let mut stack = vec![start];
    let mut visited = HashSet::new();
    while let Some(block) = stack.pop() {
        if !visited.insert(block) {
            continue;
        }
        if block == preheader {
            reentry.reaches_preheader = true;
            continue;
        }
        if loop_blocks.contains(&block) {
            reentry.reaches_loop_without_preheader = true;
            return reentry;
        }
        stack.extend(cfg.successors(block).iter().copied());
    }
    reentry
}

fn loop_contains_call(function: &MirFunction, loop_blocks: &HashSet<BasicBlockId>) -> bool {
    loop_blocks.iter().any(|block_id| {
        function
            .blocks
            .get(*block_id)
            .map(|block| matches!(block.terminator, Terminator::Call { .. }))
            .unwrap_or(false)
    })
}

#[derive(Debug, Clone, Copy)]
struct Induction {
    local: LocalId,
    step: i32,
}

#[derive(Debug, Clone)]
struct Candidate {
    key: String,
    target: Place,
    ptr: LocalId,
    stride: usize,
    element: ScalarType,
    use_count: usize,
}

#[derive(Debug, Clone)]
struct AffineIndex {
    base: LocalId,
    scale: usize,
    offset: i32,
    prefix: Option<Operand>,
}

fn unique_goto_preheader(
    function: &MirFunction,
    cfg: &Cfg,
    natural_loop: &NaturalLoop,
) -> Result<Option<BasicBlockId>, CompileError> {
    let loop_blocks = natural_loop.blocks.iter().copied().collect::<HashSet<_>>();
    let outside_preds = cfg
        .predecessors(natural_loop.header)
        .iter()
        .copied()
        .filter(|pred| !loop_blocks.contains(pred))
        .collect::<Vec<_>>();
    let [preheader] = outside_preds.as_slice() else {
        return Ok(None);
    };
    let Some(block) = function.blocks.get(*preheader) else {
        return Ok(None);
    };
    Ok(
        matches!(block.terminator, Terminator::Goto(target) if target == natural_loop.header)
            .then_some(*preheader),
    )
}

fn is_supported_latch(function: &MirFunction, natural_loop: &NaturalLoop) -> bool {
    function
        .blocks
        .get(natural_loop.latch)
        .map(|block| match block.terminator {
            Terminator::Goto(target) => target == natural_loop.header,
            Terminator::SwitchBool {
                false_target,
                true_target,
                ..
            } => false_target == natural_loop.header || true_target == natural_loop.header,
            Terminator::Call { .. } | Terminator::Return(_) | Terminator::Unreachable => false,
        })
        .unwrap_or(false)
}

fn loop_local_def_counts(
    function: &MirFunction,
    loop_blocks: &HashSet<BasicBlockId>,
) -> Result<HashMap<LocalId, usize>, CompileError> {
    let mut counts = HashMap::new();
    for block_id in loop_blocks {
        let block = function
            .blocks
            .get(*block_id)
            .ok_or_else(|| CompileError::new("internal error: invalid loop block"))?;
        for statement in &block.statements {
            if let Statement::Assign { place, .. } | Statement::ZeroInit { place, .. } = statement {
                count_place_definition(place, &mut counts);
            }
        }
        if let Terminator::Call {
            destination: Some(destination),
            ..
        } = &block.terminator
        {
            count_place_definition(destination, &mut counts);
        }
    }
    Ok(counts)
}

fn count_place_definition(place: &Place, counts: &mut HashMap<LocalId, usize>) {
    match place {
        Place::Local(local) => {
            *counts.entry(*local).or_insert(0) += 1;
        }
        Place::Index { base, .. } => count_place_definition(base, counts),
        Place::Global(_) | Place::Deref(_) => {}
    }
}

fn loop_inductions(scev: &ScevAnalysis, natural_loop: &NaturalLoop) -> Vec<Induction> {
    scev.loop_add_recs(natural_loop.header, natural_loop.latch)
        .map(|add_rec| Induction {
            local: add_rec.local,
            step: add_rec.step,
        })
        .collect()
}

fn affine_defs_for_induction(
    function: &MirFunction,
    loop_blocks: &HashSet<BasicBlockId>,
    def_counts: &HashMap<LocalId, usize>,
    induction: LocalId,
) -> Result<HashMap<LocalId, AffineIndex>, CompileError> {
    let mut defs = HashMap::new();
    let mut block_ids = loop_blocks.iter().copied().collect::<Vec<_>>();
    block_ids.sort_by_key(|block| block.raw());
    let mut changed = true;
    while changed {
        changed = false;
        for block_id in &block_ids {
            let block = function
                .blocks
                .get(*block_id)
                .ok_or_else(|| CompileError::new("internal error: invalid loop block"))?;
            for statement in &block.statements {
                let Statement::Assign {
                    place: Place::Local(local),
                    rvalue,
                } = statement
                else {
                    continue;
                };
                if defs.contains_key(local) {
                    continue;
                }
                let Some(local_decl) = function.locals.get(*local) else {
                    continue;
                };
                if local_decl.kind != LocalKind::Temp
                    || def_counts.get(local).copied().unwrap_or(0) != 1
                {
                    continue;
                }
                if let Some(affine) = affine_rvalue(rvalue, induction, &defs, def_counts) {
                    defs.insert(*local, affine);
                    changed = true;
                }
            }
        }
    }
    Ok(defs)
}

fn invalid_candidate_keys_after_induction_update(
    function: &MirFunction,
    natural_loop: &NaturalLoop,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
    affine_defs: &HashMap<LocalId, AffineIndex>,
) -> HashSet<String> {
    let mut invalid = HashSet::new();
    for block_id in &natural_loop.blocks {
        let Some(block) = function.blocks.get(*block_id) else {
            continue;
        };
        let mut induction_updated = false;
        for statement in &block.statements {
            let mut statement_candidates = HashMap::new();
            collect_statement_candidates(
                function,
                statement,
                induction,
                def_counts,
                affine_defs,
                &mut statement_candidates,
            );
            if induction_updated {
                invalid.extend(statement_candidates.into_keys());
            }
            if statement_defines_exact_local(statement, induction) {
                induction_updated = true;
            }
        }
    }
    invalid
}

fn statement_defines_exact_local(statement: &Statement, local: LocalId) -> bool {
    match statement {
        Statement::Assign {
            place: Place::Local(assigned),
            ..
        }
        | Statement::ZeroInit {
            place: Place::Local(assigned),
            ..
        } => *assigned == local,
        Statement::Assign { .. } | Statement::Store { .. } | Statement::ZeroInit { .. } => false,
    }
}

fn affine_rvalue(
    rvalue: &Rvalue,
    induction: LocalId,
    defs: &HashMap<LocalId, AffineIndex>,
    def_counts: &HashMap<LocalId, usize>,
) -> Option<AffineIndex> {
    match rvalue {
        Rvalue::Use(operand) => affine_operand(operand, induction, defs),
        Rvalue::Binary {
            op,
            lhs,
            rhs,
            ty: ScalarType::I32,
        } => match op {
            MirBinaryOp::Add => {
                let lhs_affine = affine_operand(lhs, induction, defs);
                let rhs_affine = affine_operand(rhs, induction, defs);
                if lhs_affine.is_some() && rhs_affine.is_some() {
                    None
                } else if let Some(lhs) = lhs_affine {
                    if let Some(offset) = const_i32(rhs) {
                        Some(lhs.with_offset(offset))
                    } else {
                        lhs.with_prefix(rhs, induction, def_counts)
                    }
                } else if let Some(rhs) = rhs_affine {
                    if let Some(offset) = const_i32(lhs) {
                        Some(rhs.with_offset(offset))
                    } else {
                        rhs.with_prefix(lhs, induction, def_counts)
                    }
                } else {
                    None
                }
            }
            MirBinaryOp::Sub => affine_operand(lhs, induction, defs).and_then(|lhs| {
                const_i32(rhs).map(|offset| lhs.with_offset(offset.wrapping_neg()))
            }),
            MirBinaryOp::Mul => {
                let lhs_affine = affine_operand(lhs, induction, defs);
                let rhs_affine = affine_operand(rhs, induction, defs);
                if lhs_affine.is_some() && rhs_affine.is_some() {
                    None
                } else if let Some(lhs) = lhs_affine {
                    positive_i32_const(rhs).and_then(|scale| lhs.with_scale(scale))
                } else if let Some(rhs) = rhs_affine {
                    positive_i32_const(lhs).and_then(|scale| rhs.with_scale(scale))
                } else {
                    None
                }
            }
            _ => None,
        },
        Rvalue::Binary { .. }
        | Rvalue::Unary { .. }
        | Rvalue::Cast { .. }
        | Rvalue::AddressOf(_)
        | Rvalue::Load(_) => None,
    }
}

fn collect_candidates(
    function: &mut MirFunction,
    natural_loop: &NaturalLoop,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
    affine_defs: &HashMap<LocalId, AffineIndex>,
    invalid_keys: &HashSet<String>,
    min_use_count: usize,
) -> Vec<Candidate> {
    let mut by_key = HashMap::<String, Candidate>::new();
    for block_id in &natural_loop.blocks {
        let Some(block) = function.blocks.get(*block_id) else {
            continue;
        };
        for statement in block.statements.clone() {
            collect_statement_candidates(
                function,
                &statement,
                induction,
                def_counts,
                affine_defs,
                &mut by_key,
            );
        }
    }
    let allow_single_use_candidates = min_use_count <= 1 && by_key.len() <= 4;
    let mut candidates = by_key
        .into_values()
        .filter(|candidate| {
            let profitable_single_use =
                min_use_count > 1 && profitable_single_use_nested_candidate(candidate);
            !invalid_keys.contains(&candidate.key)
                && (candidate.use_count >= min_use_count || profitable_single_use)
                && (allow_single_use_candidates
                    || candidate.use_count >= 2
                    || profitable_single_use)
        })
        .collect::<Vec<_>>();
    candidates.sort_by(|lhs, rhs| lhs.key.cmp(&rhs.key));
    for candidate in &mut candidates {
        candidate.ptr = function.locals.push(LocalDecl {
            name: Some("idx.ptr".to_string()),
            ty: MirType::Pointer {
                pointee: candidate.element,
            },
            object: None,
            kind: LocalKind::Temp,
        });
    }
    candidates
}

fn profitable_single_use_nested_candidate(candidate: &Candidate) -> bool {
    candidate.use_count == 1 && candidate.stride > 1 && !place_contains_deref(&candidate.target)
}

fn place_contains_deref(place: &Place) -> bool {
    match place {
        Place::Index { base, .. } => place_contains_deref(base),
        Place::Deref(_) => true,
        Place::Local(_) | Place::Global(_) => false,
    }
}

fn collect_statement_candidates(
    function: &MirFunction,
    statement: &Statement,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
    affine_defs: &HashMap<LocalId, AffineIndex>,
    out: &mut HashMap<String, Candidate>,
) {
    match statement {
        Statement::Assign { place, rvalue } => {
            collect_place_candidates(function, place, induction, def_counts, affine_defs, out);
            collect_rvalue_candidates(function, rvalue, induction, def_counts, affine_defs, out);
        }
        Statement::Store { address, value, .. } => {
            collect_operand_candidates(function, address, induction, def_counts, affine_defs, out);
            collect_operand_candidates(function, value, induction, def_counts, affine_defs, out);
        }
        Statement::ZeroInit { place, .. } => {
            collect_place_candidates(function, place, induction, def_counts, affine_defs, out);
        }
    }
}

fn collect_rvalue_candidates(
    function: &MirFunction,
    rvalue: &Rvalue,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
    affine_defs: &HashMap<LocalId, AffineIndex>,
    out: &mut HashMap<String, Candidate>,
) {
    match rvalue {
        Rvalue::Use(operand) => {
            collect_operand_candidates(function, operand, induction, def_counts, affine_defs, out);
        }
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => {
            collect_operand_candidates(function, arg, induction, def_counts, affine_defs, out);
        }
        Rvalue::Binary { lhs, rhs, .. } => {
            collect_operand_candidates(function, lhs, induction, def_counts, affine_defs, out);
            collect_operand_candidates(function, rhs, induction, def_counts, affine_defs, out);
        }
        Rvalue::AddressOf(place) | Rvalue::Load(place) => {
            collect_place_candidates(function, place, induction, def_counts, affine_defs, out);
        }
    }
}

fn collect_operand_candidates(
    function: &MirFunction,
    operand: &Operand,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
    affine_defs: &HashMap<LocalId, AffineIndex>,
    out: &mut HashMap<String, Candidate>,
) {
    if let Operand::Copy(place) | Operand::Move(place) = operand {
        collect_place_candidates(function, place, induction, def_counts, affine_defs, out);
    }
}

fn collect_place_candidates(
    function: &MirFunction,
    place: &Place,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
    affine_defs: &HashMap<LocalId, AffineIndex>,
    out: &mut HashMap<String, Candidate>,
) {
    if let Some((target, stride, element, _)) =
        candidate_target(function, place, induction, def_counts, affine_defs)
    {
        let key = format!("{target:?}");
        let candidate = out.entry(key.clone()).or_insert(Candidate {
            key,
            target,
            ptr: LocalId::from_raw(0),
            stride,
            element,
            use_count: 0,
        });
        candidate.use_count += 1;
    }
    if let Place::Index { base, index, .. } = place {
        collect_place_candidates(function, base, induction, def_counts, affine_defs, out);
        collect_operand_candidates(function, index, induction, def_counts, affine_defs, out);
    }
}

fn candidate_target(
    function: &MirFunction,
    place: &Place,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
    affine_defs: &HashMap<LocalId, AffineIndex>,
) -> Option<(Place, usize, ScalarType, i32)> {
    let Place::Index {
        base,
        index,
        stride,
        element,
    } = place
    else {
        return None;
    };
    let affine = affine_operand(index, induction, affine_defs)?;
    if !base_is_loop_invariant(function, base, induction, def_counts) {
        return None;
    }
    let scaled_stride = stride.checked_mul(affine.scale)?;
    let target_base = prefixed_base_place(base, affine.prefix.clone(), *stride, *element);
    let target = Place::Index {
        base: Box::new(target_base),
        index: copy_local(affine.base),
        stride: scaled_stride,
        element: *element,
    };
    Some((target, scaled_stride, *element, affine.offset))
}

impl AffineIndex {
    fn with_offset(self, offset: i32) -> Self {
        Self {
            base: self.base,
            scale: self.scale,
            offset: self.offset.wrapping_add(offset),
            prefix: self.prefix,
        }
    }

    fn with_scale(self, scale: usize) -> Option<Self> {
        if scale == 0 || self.prefix.is_some() {
            return None;
        }
        let scale_i32 = i32::try_from(scale).ok()?;
        Some(Self {
            base: self.base,
            scale: self.scale.checked_mul(scale)?,
            offset: self.offset.checked_mul(scale_i32)?,
            prefix: None,
        })
    }

    fn with_prefix(
        self,
        operand: &Operand,
        induction: LocalId,
        def_counts: &HashMap<LocalId, usize>,
    ) -> Option<Self> {
        if self.prefix.is_some() || !operand_is_affine_prefix(operand, induction, def_counts) {
            return None;
        }
        Some(Self {
            base: self.base,
            scale: self.scale,
            offset: self.offset,
            prefix: Some(operand.clone()),
        })
    }
}

fn prefixed_base_place(
    base: &Place,
    prefix: Option<Operand>,
    stride: usize,
    element: ScalarType,
) -> Place {
    match prefix {
        Some(index) => Place::Index {
            base: Box::new(base.clone()),
            index,
            stride,
            element,
        },
        None => base.clone(),
    }
}

fn apply_candidates(
    function: &mut MirFunction,
    natural_loop: &NaturalLoop,
    preheader: BasicBlockId,
    induction: Induction,
    affine_defs: &HashMap<LocalId, AffineIndex>,
    candidates: Vec<Candidate>,
) -> Result<(), CompileError> {
    let by_key = candidates
        .iter()
        .map(|candidate| (candidate.key.clone(), candidate.clone()))
        .collect::<HashMap<_, _>>();
    let preheader_block = function
        .blocks
        .get_mut(preheader)
        .ok_or_else(|| CompileError::new("internal error: invalid loop preheader"))?;
    for candidate in &candidates {
        preheader_block.statements.push(Statement::Assign {
            place: Place::Local(candidate.ptr),
            rvalue: Rvalue::AddressOf(candidate.target.clone()),
        });
    }

    for block_id in &natural_loop.blocks {
        let Some(block) = function.blocks.get_mut(*block_id) else {
            continue;
        };
        for statement in &mut block.statements {
            rewrite_statement_places(statement, &by_key, induction.local, affine_defs);
        }
    }

    let latch = function
        .blocks
        .get_mut(natural_loop.latch)
        .ok_or_else(|| CompileError::new("internal error: invalid loop latch"))?;
    for candidate in &candidates {
        latch.statements.push(Statement::Assign {
            place: Place::Local(candidate.ptr),
            rvalue: Rvalue::AddressOf(Place::Index {
                base: Box::new(Place::Deref(candidate.ptr)),
                index: Operand::Const(ConstValue::I32(induction.step)),
                stride: candidate.stride,
                element: candidate.element,
            }),
        });
    }
    Ok(())
}

fn rewrite_statement_places(
    statement: &mut Statement,
    candidates: &HashMap<String, Candidate>,
    induction: LocalId,
    affine_defs: &HashMap<LocalId, AffineIndex>,
) {
    match statement {
        Statement::Assign { place, rvalue } => {
            rewrite_place(place, candidates, induction, affine_defs);
            rewrite_rvalue(rvalue, candidates, induction, affine_defs);
        }
        Statement::Store { address, value, .. } => {
            rewrite_operand(address, candidates, induction, affine_defs);
            rewrite_operand(value, candidates, induction, affine_defs);
        }
        Statement::ZeroInit { place, .. } => {
            rewrite_place(place, candidates, induction, affine_defs)
        }
    }
}

fn rewrite_rvalue(
    rvalue: &mut Rvalue,
    candidates: &HashMap<String, Candidate>,
    induction: LocalId,
    affine_defs: &HashMap<LocalId, AffineIndex>,
) {
    match rvalue {
        Rvalue::Use(operand) => rewrite_operand(operand, candidates, induction, affine_defs),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => {
            rewrite_operand(arg, candidates, induction, affine_defs);
        }
        Rvalue::Binary { lhs, rhs, .. } => {
            rewrite_operand(lhs, candidates, induction, affine_defs);
            rewrite_operand(rhs, candidates, induction, affine_defs);
        }
        Rvalue::AddressOf(place) | Rvalue::Load(place) => {
            rewrite_place(place, candidates, induction, affine_defs);
        }
    }
}

fn rewrite_operand(
    operand: &mut Operand,
    candidates: &HashMap<String, Candidate>,
    induction: LocalId,
    affine_defs: &HashMap<LocalId, AffineIndex>,
) {
    if let Operand::Copy(place) | Operand::Move(place) = operand {
        rewrite_place(place, candidates, induction, affine_defs);
    }
}

fn rewrite_place(
    place: &mut Place,
    candidates: &HashMap<String, Candidate>,
    induction: LocalId,
    affine_defs: &HashMap<LocalId, AffineIndex>,
) {
    match place {
        Place::Index {
            base,
            index,
            stride,
            element,
        } => {
            rewrite_place(base, candidates, induction, affine_defs);
            rewrite_operand(index, candidates, induction, affine_defs);
            let Some(affine) = affine_operand(index, induction, affine_defs) else {
                return;
            };
            let Some(scaled_stride) = stride.checked_mul(affine.scale) else {
                return;
            };
            let normalized = Place::Index {
                base: Box::new(prefixed_base_place(
                    base,
                    affine.prefix.clone(),
                    *stride,
                    *element,
                )),
                index: copy_local(affine.base),
                stride: scaled_stride,
                element: *element,
            };
            let key = format!("{normalized:?}");
            if let Some(candidate) = candidates.get(&key) {
                if affine.offset == 0 {
                    *place = Place::Deref(candidate.ptr);
                } else {
                    *place = Place::Index {
                        base: Box::new(Place::Deref(candidate.ptr)),
                        index: Operand::Const(ConstValue::I32(affine.offset)),
                        stride: *stride,
                        element: *element,
                    };
                }
            }
        }
        Place::Local(_) | Place::Global(_) | Place::Deref(_) => {}
    }
}

/// Returns true if `place` (used as an array base) is loop-invariant w.r.t. the inner loop.
/// A place is loop-invariant if it doesn't depend on the current induction variable and
/// any loop-defined temps it uses are themselves loop-invariant (defined once, pure rvalue).
fn base_is_loop_invariant(
    function: &MirFunction,
    place: &Place,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
) -> bool {
    match place {
        Place::Global(_) => true,
        Place::Local(local) => {
            if *local == induction {
                return false;
            }
            // If defined in the loop, check it's defined once with a loop-invariant rvalue
            if def_counts.contains_key(local) {
                return local_rvalue_is_loop_invariant(function, *local, induction, def_counts);
            }
            true
        }
        Place::Index { base, index, .. } => {
            base_is_loop_invariant(function, base, induction, def_counts)
                && operand_is_loop_invariant_for_base(index, induction, def_counts)
        }
        Place::Deref(local) => {
            if *local == induction {
                return false;
            }
            !def_counts.contains_key(local)
        }
    }
}

fn local_rvalue_is_loop_invariant(
    function: &MirFunction,
    local: LocalId,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
) -> bool {
    // Only allow a single definition; find it within the loop blocks only
    if def_counts.get(&local).copied().unwrap_or(0) != 1 {
        return false;
    }
    for (_, block) in function.blocks.iter() {
        for statement in &block.statements {
            if let Statement::Assign {
                place: Place::Local(dst),
                rvalue,
            } = statement
            {
                if *dst == local {
                    return rvalue_is_loop_invariant_for_base(rvalue, induction, def_counts);
                }
            }
        }
    }
    false
}

fn rvalue_is_loop_invariant_for_base(
    rvalue: &Rvalue,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
) -> bool {
    match rvalue {
        Rvalue::Use(op) => operand_is_loop_invariant_for_base(op, induction, def_counts),
        Rvalue::Binary { lhs, rhs, .. } => {
            operand_is_loop_invariant_for_base(lhs, induction, def_counts)
                && operand_is_loop_invariant_for_base(rhs, induction, def_counts)
        }
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => {
            operand_is_loop_invariant_for_base(arg, induction, def_counts)
        }
        Rvalue::AddressOf(_) | Rvalue::Load(_) => false,
    }
}

fn operand_is_loop_invariant_for_base(
    operand: &Operand,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
) -> bool {
    match operand {
        Operand::Const(_) => true,
        Operand::Copy(place) | Operand::Move(place) => match place.as_ref() {
            Place::Local(local) => *local != induction && !def_counts.contains_key(local),
            Place::Global(_) => true,
            _ => false,
        },
    }
}

fn operand_is_affine_prefix(
    operand: &Operand,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
) -> bool {
    let Operand::Copy(place) = operand else {
        return false;
    };
    match place.as_ref() {
        Place::Local(local) => *local != induction && !def_counts.contains_key(local),
        Place::Global(_) => true,
        Place::Deref(_) | Place::Index { .. } => {
            base_is_prefix_loop_invariant(place, induction, def_counts)
        }
    }
}

fn base_is_prefix_loop_invariant(
    place: &Place,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
) -> bool {
    match place {
        Place::Global(_) => true,
        Place::Local(local) => *local != induction && !def_counts.contains_key(local),
        Place::Deref(local) => *local != induction && !def_counts.contains_key(local),
        Place::Index { base, index, .. } => {
            base_is_prefix_loop_invariant(base, induction, def_counts)
                && operand_is_loop_invariant_for_base(index, induction, def_counts)
        }
    }
}

fn affine_operand(
    operand: &Operand,
    induction: LocalId,
    defs: &HashMap<LocalId, AffineIndex>,
) -> Option<AffineIndex> {
    match operand {
        Operand::Copy(place) | Operand::Move(place) => match place.as_ref() {
            Place::Local(local) if *local == induction => Some(AffineIndex {
                base: induction,
                scale: 1,
                offset: 0,
                prefix: None,
            }),
            Place::Local(local) => defs.get(local).cloned(),
            Place::Global(_) | Place::Deref(_) | Place::Index { .. } => None,
        },
        Operand::Const(_) => None,
    }
}

fn const_i32(operand: &Operand) -> Option<i32> {
    let Operand::Const(value) = operand else {
        return None;
    };
    Some(value.to_i32())
}

fn positive_i32_const(operand: &Operand) -> Option<usize> {
    let value = const_i32(operand)?;
    if value > 0 {
        usize::try_from(value).ok()
    } else {
        None
    }
}

fn copy_local(local: LocalId) -> Operand {
    Operand::Copy(Box::new(Place::Local(local)))
}
