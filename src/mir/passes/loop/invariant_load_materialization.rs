use std::collections::{BTreeMap, HashMap, HashSet};

use crate::error::CompileError;
use crate::hir::types::ScalarType;
use crate::mir::analysis::alias::{AliasFacts, MemoryBase, MemoryKey};
use crate::mir::analysis::{Cfg, DominatorTree, NaturalLoop};
use crate::mir::core::loop_facts::{loop_contains_call, loop_local_def_counts};
use crate::mir::core::loop_shape::unique_goto_preheader;
use crate::mir::pass_manager::{MirPassContext, PreservedAnalyses};
use crate::mir::passes::MirPass;
use crate::mir::passes::counters::PassCounters;
use crate::mir::passes::framework::{
    AnalysisSnapshot, AnalysisUsage, ChangeSet, FunctionPassDriver, PassInfo,
};
use crate::mir::{
    BasicBlock, BasicBlockId, LocalDecl, LocalId, LocalKind, MirBinaryOp, MirFunction, MirProgram,
    MirType, Operand, Place, Rvalue, Statement, Terminator,
};

pub struct LoopInvariantLoadMaterialize;

struct LoopContext<'a> {
    def_counts: &'a HashMap<LocalId, usize>,
    loop_blocks: &'a HashSet<BasicBlockId>,
    doms: &'a DominatorTree,
    latch: BasicBlockId,
    alias: &'a AliasFacts,
    written_memory: &'a HashSet<MemoryKey>,
    has_unknown_write: bool,
}

impl MirPass for LoopInvariantLoadMaterialize {
    fn info(&self) -> PassInfo {
        PassInfo::disabled_by(
            "loop-invariant-load-materialization",
            "STARLIGHT_DISABLE_LOOP_INVARIANT_LOAD_MATERIALIZE",
        )
    }

    fn run_with_context(
        &mut self,
        program: &mut MirProgram,
        ctx: &mut MirPassContext,
    ) -> Result<PreservedAnalyses, CompileError> {
        FunctionPassDriver::new(
            self.info(),
            AnalysisUsage {
                alias: true,
                ..AnalysisUsage::loops()
            },
        )
        .run(program, ctx, |function, analyses, counters| {
            optimize_function(function, analyses, counters)
        })
    }
}

fn optimize_function(
    function: &mut MirFunction,
    analyses: &AnalysisSnapshot,
    counters: &mut PassCounters,
) -> Result<ChangeSet, CompileError> {
    for natural_loop in &analyses.loops().loops {
        let materialized = materialize_loop_loads(
            function,
            analyses.cfg(),
            analyses.dom(),
            natural_loop,
            analyses.alias(),
            counters,
        )?;
        if materialized > 0 {
            counters.add("loads_materialized", materialized);
            return Ok(ChangeSet::cfg()
                .union(ChangeSet::locals())
                .union(ChangeSet::memory()));
        }
    }
    Ok(ChangeSet::none())
}

fn materialize_loop_loads(
    function: &mut MirFunction,
    cfg: &Cfg,
    doms: &DominatorTree,
    natural_loop: &NaturalLoop,
    alias: &AliasFacts,
    counters: &mut PassCounters,
) -> Result<usize, CompileError> {
    counters.inc("loops_seen");
    let Some(preheader) = unique_goto_preheader(function, cfg, natural_loop) else {
        counters.inc("rejected_no_preheader");
        return Ok(0);
    };

    let loop_blocks = natural_loop.blocks.iter().copied().collect::<HashSet<_>>();
    if loop_contains_call(function, &loop_blocks) {
        counters.inc("rejected_call");
        return Ok(0);
    }
    let def_counts = loop_local_def_counts(function, &loop_blocks)?;
    let (written_memory, has_unknown_write) = loop_written_memory(function, &loop_blocks, alias)?;
    if has_unknown_write {
        counters.inc("rejected_unknown_write");
        return Ok(0);
    }

    let context = LoopContext {
        def_counts: &def_counts,
        loop_blocks: &loop_blocks,
        doms,
        latch: natural_loop.latch,
        alias,
        written_memory: &written_memory,
        has_unknown_write,
    };
    let candidates = collect_loop_candidates(function, natural_loop, &context);
    if candidates.is_empty() {
        counters.inc("rejected_no_candidates");
        return Ok(0);
    }
    if !can_insert_guarded_materialization(function, natural_loop, &loop_blocks) {
        counters.inc("rejected_no_guard");
        return Ok(0);
    }

    let mut replacements = BTreeMap::new();
    let mut materialized_loads = Vec::new();
    for (place, ty) in &candidates {
        let local = function.locals.push(LocalDecl {
            name: Some("loop.inv.load".to_string()),
            ty: *ty,
            object: None,
            kind: LocalKind::Temp,
        });
        replacements.insert(place.clone(), local);
        materialized_loads.push(Statement::Assign {
            place: Place::Local(local),
            rvalue: Rvalue::Use(Operand::Copy(Box::new(place.clone()))),
        });
    }

    insert_guarded_materialization(
        function,
        preheader,
        natural_loop,
        &loop_blocks,
        materialized_loads,
    )?;

    rewrite_loop_operands(function, natural_loop, &replacements);
    Ok(replacements.len())
}

fn collect_loop_candidates(
    function: &MirFunction,
    natural_loop: &NaturalLoop,
    context: &LoopContext<'_>,
) -> BTreeMap<Place, MirType> {
    let mut candidates = BTreeMap::new();
    for block_id in &natural_loop.blocks {
        if !block_can_materialize_loads(*block_id, context) {
            continue;
        }
        let Some(block) = function.blocks.get(*block_id) else {
            continue;
        };
        for statement in &block.statements {
            collect_statement_candidates(function, statement, context, &mut candidates);
        }
        collect_terminator_candidates(function, &block.terminator, context, &mut candidates);
    }
    candidates
}

fn block_can_materialize_loads(block_id: BasicBlockId, context: &LoopContext<'_>) -> bool {
    context.loop_blocks.contains(&block_id) && context.doms.dominates(block_id, context.latch)
}

fn can_insert_guarded_materialization(
    function: &MirFunction,
    natural_loop: &NaturalLoop,
    loop_blocks: &HashSet<BasicBlockId>,
) -> bool {
    guarded_header_terminator(function, natural_loop, loop_blocks, natural_loop.header).is_some()
}

fn insert_guarded_materialization(
    function: &mut MirFunction,
    preheader: BasicBlockId,
    natural_loop: &NaturalLoop,
    loop_blocks: &HashSet<BasicBlockId>,
    materialized_loads: Vec<Statement>,
) -> Result<(), CompileError> {
    let materialized = function.blocks.push(BasicBlock {
        statements: materialized_loads,
        terminator: Terminator::Goto(natural_loop.header),
    });
    let guard_terminator =
        guarded_header_terminator(function, natural_loop, loop_blocks, materialized).ok_or_else(
            || CompileError::new("internal error: invalid load materialization loop guard"),
        )?;
    let header = function.blocks.get(natural_loop.header).ok_or_else(|| {
        CompileError::new("internal error: invalid load materialization loop header")
    })?;
    let guard = function.blocks.push(BasicBlock {
        statements: header.statements.clone(),
        terminator: guard_terminator,
    });
    let preheader_block = function.blocks.get_mut(preheader).ok_or_else(|| {
        CompileError::new("internal error: invalid load materialization preheader")
    })?;
    preheader_block.terminator = Terminator::Goto(guard);
    Ok(())
}

fn guarded_header_terminator(
    function: &MirFunction,
    natural_loop: &NaturalLoop,
    loop_blocks: &HashSet<BasicBlockId>,
    materialized: BasicBlockId,
) -> Option<Terminator> {
    let header = function.blocks.get(natural_loop.header)?;
    if !header
        .statements
        .iter()
        .all(|statement| statement_is_cloneable_loop_guard(function, statement))
    {
        return None;
    }
    let Terminator::SwitchBool {
        discr,
        false_target,
        true_target,
    } = &header.terminator
    else {
        return None;
    };
    let false_in_loop = loop_blocks.contains(false_target);
    let true_in_loop = loop_blocks.contains(true_target);
    match (false_in_loop, true_in_loop) {
        (true, false) => Some(Terminator::SwitchBool {
            discr: discr.clone(),
            false_target: materialized,
            true_target: *true_target,
        }),
        (false, true) => Some(Terminator::SwitchBool {
            discr: discr.clone(),
            false_target: *false_target,
            true_target: materialized,
        }),
        (true, true) | (false, false) => None,
    }
}

fn statement_is_cloneable_loop_guard(function: &MirFunction, statement: &Statement) -> bool {
    let Statement::Assign {
        place: Place::Local(local),
        rvalue,
    } = statement
    else {
        return false;
    };
    function.locals.get(*local).is_some_and(|decl| {
        decl.kind == LocalKind::Temp && decl.object.is_none() && rvalue_is_cloneable_guard(rvalue)
    })
}

fn rvalue_is_cloneable_guard(rvalue: &Rvalue) -> bool {
    match rvalue {
        Rvalue::Use(operand) => operand_is_scalar_guard_value(operand),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => operand_is_scalar_guard_value(arg),
        Rvalue::Binary { op, lhs, rhs, .. } => {
            !matches!(op, MirBinaryOp::Div | MirBinaryOp::Rem)
                && operand_is_scalar_guard_value(lhs)
                && operand_is_scalar_guard_value(rhs)
        }
        Rvalue::AddressOf(_) | Rvalue::Load(_) => false,
    }
}

fn operand_is_scalar_guard_value(operand: &Operand) -> bool {
    match operand {
        Operand::Const(_) => true,
        Operand::Copy(place) | Operand::Move(place) => matches!(place.as_ref(), Place::Local(_)),
    }
}

fn collect_statement_candidates(
    function: &MirFunction,
    statement: &Statement,
    context: &LoopContext<'_>,
    candidates: &mut BTreeMap<Place, MirType>,
) {
    match statement {
        Statement::Assign { rvalue, .. } => {
            collect_rvalue_candidates(function, rvalue, context, candidates);
        }
        Statement::Store { value, .. } => {
            collect_operand_candidate(function, value, context, candidates);
        }
        Statement::ZeroInit { .. } => {}
    }
}

fn collect_terminator_candidates(
    function: &MirFunction,
    terminator: &Terminator,
    context: &LoopContext<'_>,
    candidates: &mut BTreeMap<Place, MirType>,
) {
    match terminator {
        Terminator::SwitchBool { discr, .. } | Terminator::SwitchInt { discr, .. } => {
            collect_operand_candidate(function, discr, context, candidates);
        }
        Terminator::Call { args, .. } => {
            for arg in args {
                collect_operand_candidate(function, arg, context, candidates);
            }
        }
        Terminator::Return(Some(value)) => {
            collect_operand_candidate(function, value, context, candidates);
        }
        Terminator::Goto(_) | Terminator::Return(None) | Terminator::Unreachable => {}
    }
}

fn collect_rvalue_candidates(
    function: &MirFunction,
    rvalue: &Rvalue,
    context: &LoopContext<'_>,
    candidates: &mut BTreeMap<Place, MirType>,
) {
    match rvalue {
        Rvalue::Use(operand) => collect_operand_candidate(function, operand, context, candidates),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => {
            collect_operand_candidate(function, arg, context, candidates);
        }
        Rvalue::Binary { lhs, rhs, .. } => {
            collect_operand_candidate(function, lhs, context, candidates);
            collect_operand_candidate(function, rhs, context, candidates);
        }
        Rvalue::AddressOf(_) | Rvalue::Load(_) => {}
    }
}

fn collect_operand_candidate(
    function: &MirFunction,
    operand: &Operand,
    context: &LoopContext<'_>,
    candidates: &mut BTreeMap<Place, MirType>,
) {
    let Operand::Copy(place) = operand else {
        return;
    };
    let place = place.as_ref();
    let Some(ty) = materializable_load_type(function, place) else {
        return;
    };
    if !place_address_is_loop_invariant(function, place, context.def_counts) {
        return;
    }
    if !load_place_not_aliased(place, context) {
        return;
    }
    candidates.entry(place.clone()).or_insert(ty);
}

fn materializable_load_type(function: &MirFunction, place: &Place) -> Option<MirType> {
    match place {
        Place::Index { element, .. } => Some(scalar_type(*element)),
        Place::Deref(local) => match function.locals.get(*local)?.ty {
            MirType::Pointer { pointee } => Some(scalar_type(pointee)),
            MirType::Void | MirType::I32 | MirType::F32 => None,
        },
        Place::Local(_) | Place::Global(_) => None,
    }
}

fn scalar_type(ty: ScalarType) -> MirType {
    match ty {
        ScalarType::I32 => MirType::I32,
        ScalarType::F32 => MirType::F32,
    }
}

fn place_address_is_loop_invariant(
    function: &MirFunction,
    place: &Place,
    def_counts: &HashMap<LocalId, usize>,
) -> bool {
    match place {
        Place::Local(local) => local_address_is_loop_invariant(function, *local, def_counts),
        Place::Global(_) => true,
        Place::Deref(local) => !def_counts.contains_key(local),
        Place::Index { base, index, .. } => {
            place_address_is_loop_invariant(function, base, def_counts)
                && operand_value_is_loop_invariant(function, index, def_counts)
        }
    }
}

fn local_address_is_loop_invariant(
    function: &MirFunction,
    local: LocalId,
    def_counts: &HashMap<LocalId, usize>,
) -> bool {
    function
        .locals
        .get(local)
        .is_some_and(|decl| decl.object.is_some() || !def_counts.contains_key(&local))
}

fn operand_value_is_loop_invariant(
    function: &MirFunction,
    operand: &Operand,
    def_counts: &HashMap<LocalId, usize>,
) -> bool {
    match operand {
        Operand::Const(_) => true,
        Operand::Copy(place) => place_value_is_loop_invariant(function, place, def_counts),
        Operand::Move(_) => false,
    }
}

fn place_value_is_loop_invariant(
    function: &MirFunction,
    place: &Place,
    def_counts: &HashMap<LocalId, usize>,
) -> bool {
    match place {
        Place::Local(local) => function
            .locals
            .get(*local)
            .is_some_and(|decl| decl.object.is_none() && !def_counts.contains_key(local)),
        Place::Global(_) | Place::Deref(_) | Place::Index { .. } => false,
    }
}

fn load_place_not_aliased(place: &Place, context: &LoopContext<'_>) -> bool {
    !context.has_unknown_write
        && !context
            .written_memory
            .iter()
            .any(|key| context.alias.key_may_alias_place(key, place))
}

fn loop_written_memory(
    function: &MirFunction,
    loop_blocks: &HashSet<BasicBlockId>,
    alias: &AliasFacts,
) -> Result<(HashSet<MemoryKey>, bool), CompileError> {
    let mut written = HashSet::new();
    let mut has_unknown = false;
    for block_id in loop_blocks {
        let block = function.blocks.get(*block_id).ok_or_else(|| {
            CompileError::new("internal error: invalid loop invariant load materialization block")
        })?;
        for statement in &block.statements {
            match statement {
                Statement::Assign { place, .. } | Statement::ZeroInit { place, .. } => {
                    if let Some(key) = alias.precise_place_key(place) {
                        written.insert(key);
                    } else if let Some(key) = alias.exact_place_key(place) {
                        written.insert(key);
                    } else if place_may_write_memory(function, place) {
                        if let Some(key) = memory_base_key(alias.place_base(place)) {
                            written.insert(key);
                        } else {
                            has_unknown = true;
                        }
                    }
                }
                Statement::Store { address, .. } => {
                    if let Some(key) = memory_base_key(alias.address_base(address)) {
                        written.insert(key);
                    } else if let Some(key) = alias.precise_address_key(address) {
                        written.insert(key);
                    } else {
                        has_unknown = true;
                    }
                }
            }
        }
    }
    Ok((written, has_unknown))
}

fn place_may_write_memory(function: &MirFunction, place: &Place) -> bool {
    match place {
        Place::Local(local) => function
            .locals
            .get(*local)
            .is_none_or(|decl| decl.object.is_some()),
        Place::Global(_) | Place::Deref(_) | Place::Index { .. } => true,
    }
}

fn memory_base_key(base: MemoryBase) -> Option<MemoryKey> {
    match base {
        MemoryBase::Local(local) => Some(MemoryKey::Local(local)),
        MemoryBase::Global(symbol) => Some(MemoryKey::Global(symbol)),
        MemoryBase::DerefLocal(local) => Some(MemoryKey::DerefLocal(local)),
        MemoryBase::Unknown => None,
    }
}

fn rewrite_loop_operands(
    function: &mut MirFunction,
    natural_loop: &NaturalLoop,
    replacements: &BTreeMap<Place, LocalId>,
) {
    for block_id in &natural_loop.blocks {
        let Some(block) = function.blocks.get_mut(*block_id) else {
            continue;
        };
        for statement in &mut block.statements {
            rewrite_statement_operands(statement, replacements);
        }
        rewrite_terminator_operands(&mut block.terminator, replacements);
    }
}

fn rewrite_statement_operands(statement: &mut Statement, replacements: &BTreeMap<Place, LocalId>) {
    match statement {
        Statement::Assign { rvalue, .. } => rewrite_rvalue_operands(rvalue, replacements),
        Statement::Store { value, .. } => rewrite_operand(value, replacements),
        Statement::ZeroInit { .. } => {}
    }
}

fn rewrite_terminator_operands(
    terminator: &mut Terminator,
    replacements: &BTreeMap<Place, LocalId>,
) {
    match terminator {
        Terminator::SwitchBool { discr, .. } | Terminator::SwitchInt { discr, .. } => {
            rewrite_operand(discr, replacements);
        }
        Terminator::Call { args, .. } => {
            for arg in args {
                rewrite_operand(arg, replacements);
            }
        }
        Terminator::Return(Some(value)) => rewrite_operand(value, replacements),
        Terminator::Goto(_) | Terminator::Return(None) | Terminator::Unreachable => {}
    }
}

fn rewrite_rvalue_operands(rvalue: &mut Rvalue, replacements: &BTreeMap<Place, LocalId>) {
    match rvalue {
        Rvalue::Use(operand) => rewrite_operand(operand, replacements),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => {
            rewrite_operand(arg, replacements);
        }
        Rvalue::Binary { lhs, rhs, .. } => {
            rewrite_operand(lhs, replacements);
            rewrite_operand(rhs, replacements);
        }
        Rvalue::AddressOf(_) | Rvalue::Load(_) => {}
    }
}

fn rewrite_operand(operand: &mut Operand, replacements: &BTreeMap<Place, LocalId>) {
    let Operand::Copy(place) = operand else {
        return;
    };
    if let Some(local) = replacements.get(place.as_ref()) {
        *operand = Operand::Copy(Box::new(Place::Local(*local)));
    }
}
