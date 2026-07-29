use std::collections::{BTreeMap, HashMap, HashSet};

use crate::error::CompileError;
use crate::hir::{ConstValue, ScalarType};
use crate::mir::analysis::NaturalLoop;
use crate::mir::core::expr::copy_local;
use crate::mir::{
    BasicBlockId, LocalDecl, LocalId, LocalKind, MirBinaryOp, MirFunction, MirType, Operand, Place,
    Rvalue, Statement,
};

use super::affine_index::base_is_loop_invariant;

#[derive(Debug, Clone)]
struct RuntimeStrideCandidate {
    target: Place,
    base: Place,
    stride: usize,
    element: ScalarType,
    scale: Operand,
    prefix: Option<Operand>,
    ptr: LocalId,
    use_count: usize,
}

#[derive(Debug, Clone)]
struct RuntimeIndex {
    scale: Operand,
    prefix: Option<Operand>,
}

pub(super) fn apply(
    function: &mut MirFunction,
    natural_loop: &NaturalLoop,
    preheader: BasicBlockId,
    induction: LocalId,
    induction_step: i32,
    def_counts: &HashMap<LocalId, usize>,
) -> Result<usize, CompileError> {
    if induction_step != 1 {
        return Ok(0);
    }
    let Some(latch) = natural_loop.unique_latch() else {
        return Ok(0);
    };
    let loop_blocks = natural_loop.blocks.iter().copied().collect::<HashSet<_>>();
    let defs = local_defs(function, &loop_blocks, def_counts)?;
    let mut candidates = collect_candidates(function, natural_loop, induction, def_counts, &defs)?;
    if candidates.is_empty() {
        return Ok(0);
    }
    if candidates.len() > 2 {
        candidates.truncate(2);
    }
    for candidate in &mut candidates {
        candidate.ptr = push_temp(
            function,
            "idx.runtime.ptr",
            MirType::Pointer {
                pointee: candidate.element,
            },
        );
    }
    insert_initializers(function, preheader, induction, &candidates)?;
    rewrite_loop_places(function, natural_loop, &candidates);
    append_latch_updates(function, latch, &candidates)?;
    Ok(candidates.len())
}

fn local_defs(
    function: &MirFunction,
    loop_blocks: &HashSet<BasicBlockId>,
    def_counts: &HashMap<LocalId, usize>,
) -> Result<HashMap<LocalId, Rvalue>, CompileError> {
    let mut defs = HashMap::new();
    for block_id in loop_blocks {
        let block = function.blocks.get(*block_id).ok_or_else(|| {
            CompileError::new("internal error: invalid runtime-stride loop block")
        })?;
        for statement in &block.statements {
            let Statement::Assign {
                place: Place::Local(local),
                rvalue,
            } = statement
            else {
                continue;
            };
            if def_counts.get(local).copied().unwrap_or(0) == 1 {
                defs.insert(*local, rvalue.clone());
            }
        }
    }
    Ok(defs)
}

fn collect_candidates(
    function: &MirFunction,
    natural_loop: &NaturalLoop,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
    defs: &HashMap<LocalId, Rvalue>,
) -> Result<Vec<RuntimeStrideCandidate>, CompileError> {
    let mut by_target = BTreeMap::<Place, RuntimeStrideCandidate>::new();
    for block_id in &natural_loop.blocks {
        let block = function.blocks.get(*block_id).ok_or_else(|| {
            CompileError::new("internal error: invalid runtime-stride loop block")
        })?;
        for statement in &block.statements {
            collect_statement_candidates(
                function,
                statement,
                induction,
                def_counts,
                defs,
                &mut by_target,
            );
        }
    }
    Ok(by_target
        .into_values()
        .filter(|candidate| candidate.use_count >= 1)
        .collect())
}

fn collect_statement_candidates(
    function: &MirFunction,
    statement: &Statement,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
    defs: &HashMap<LocalId, Rvalue>,
    out: &mut BTreeMap<Place, RuntimeStrideCandidate>,
) {
    match statement {
        Statement::Assign { place, rvalue } => {
            collect_place_candidates(function, place, induction, def_counts, defs, out);
            collect_rvalue_candidates(function, rvalue, induction, def_counts, defs, out);
        }
        Statement::Store { address, value, .. } => {
            collect_operand_candidates(function, address, induction, def_counts, defs, out);
            collect_operand_candidates(function, value, induction, def_counts, defs, out);
        }
        Statement::ZeroInit { place, .. } => {
            collect_place_candidates(function, place, induction, def_counts, defs, out);
        }
    }
}

fn collect_rvalue_candidates(
    function: &MirFunction,
    rvalue: &Rvalue,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
    defs: &HashMap<LocalId, Rvalue>,
    out: &mut BTreeMap<Place, RuntimeStrideCandidate>,
) {
    match rvalue {
        Rvalue::Use(operand) => {
            collect_operand_candidates(function, operand, induction, def_counts, defs, out);
        }
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => {
            collect_operand_candidates(function, arg, induction, def_counts, defs, out);
        }
        Rvalue::Binary { lhs, rhs, .. } => {
            collect_operand_candidates(function, lhs, induction, def_counts, defs, out);
            collect_operand_candidates(function, rhs, induction, def_counts, defs, out);
        }
        Rvalue::AddressOf(place) | Rvalue::Load(place) => {
            collect_place_candidates(function, place, induction, def_counts, defs, out);
        }
    }
}

fn collect_operand_candidates(
    function: &MirFunction,
    operand: &Operand,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
    defs: &HashMap<LocalId, Rvalue>,
    out: &mut BTreeMap<Place, RuntimeStrideCandidate>,
) {
    if let Operand::Copy(place) | Operand::Move(place) = operand {
        collect_place_candidates(function, place, induction, def_counts, defs, out);
    }
}

fn collect_place_candidates(
    function: &MirFunction,
    place: &Place,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
    defs: &HashMap<LocalId, Rvalue>,
    out: &mut BTreeMap<Place, RuntimeStrideCandidate>,
) {
    if let Some(candidate) = candidate_for_place(function, place, induction, def_counts, defs) {
        out.entry(candidate.target.clone())
            .and_modify(|existing| existing.use_count += 1)
            .or_insert(candidate);
    }
    if let Place::Index { base, index, .. } = place {
        collect_place_candidates(function, base, induction, def_counts, defs, out);
        collect_operand_candidates(function, index, induction, def_counts, defs, out);
    }
}

fn candidate_for_place(
    function: &MirFunction,
    place: &Place,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
    defs: &HashMap<LocalId, Rvalue>,
) -> Option<RuntimeStrideCandidate> {
    let Place::Index {
        base,
        index,
        stride,
        element,
    } = place
    else {
        return None;
    };
    let runtime_index = runtime_index(index, induction, def_counts, defs, 0)?;
    if !base_is_loop_invariant(function, base, induction, def_counts) {
        return None;
    }
    Some(RuntimeStrideCandidate {
        target: place.clone(),
        base: *base.clone(),
        stride: *stride,
        element: *element,
        scale: runtime_index.scale,
        prefix: runtime_index.prefix,
        ptr: LocalId::from_raw(0),
        use_count: 1,
    })
}

fn runtime_index(
    operand: &Operand,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
    defs: &HashMap<LocalId, Rvalue>,
    depth: usize,
) -> Option<RuntimeIndex> {
    if depth > 4 {
        return None;
    }
    let Operand::Copy(place) = operand else {
        return None;
    };
    let Place::Local(local) = place.as_ref() else {
        return None;
    };
    let rvalue = defs.get(local)?;
    runtime_index_from_rvalue(rvalue, induction, def_counts, defs, depth + 1)
}

fn runtime_index_from_rvalue(
    rvalue: &Rvalue,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
    defs: &HashMap<LocalId, Rvalue>,
    depth: usize,
) -> Option<RuntimeIndex> {
    match rvalue {
        Rvalue::Use(operand) => runtime_index(operand, induction, def_counts, defs, depth),
        Rvalue::Binary {
            op: MirBinaryOp::Mul,
            lhs,
            rhs,
            ty: ScalarType::I32,
        } => runtime_index_mul(lhs, rhs, induction, def_counts),
        Rvalue::Binary {
            op: MirBinaryOp::Add,
            lhs,
            rhs,
            ty: ScalarType::I32,
        } => runtime_index_add(lhs, rhs, induction, def_counts, defs, depth),
        Rvalue::Binary { .. }
        | Rvalue::Unary { .. }
        | Rvalue::Cast { .. }
        | Rvalue::AddressOf(_)
        | Rvalue::Load(_) => None,
    }
}

fn runtime_index_mul(
    lhs: &Operand,
    rhs: &Operand,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
) -> Option<RuntimeIndex> {
    if operand_is_local(lhs, induction) && operand_is_runtime_invariant(rhs, induction, def_counts)
    {
        Some(RuntimeIndex {
            scale: rhs.clone(),
            prefix: None,
        })
    } else if operand_is_local(rhs, induction)
        && operand_is_runtime_invariant(lhs, induction, def_counts)
    {
        Some(RuntimeIndex {
            scale: lhs.clone(),
            prefix: None,
        })
    } else {
        None
    }
}

fn runtime_index_add(
    lhs: &Operand,
    rhs: &Operand,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
    defs: &HashMap<LocalId, Rvalue>,
    depth: usize,
) -> Option<RuntimeIndex> {
    let lhs_index = runtime_index(lhs, induction, def_counts, defs, depth);
    let rhs_index = runtime_index(rhs, induction, def_counts, defs, depth);
    if lhs_index.is_some() && rhs_index.is_some() {
        return None;
    }
    if let Some(index) = lhs_index {
        return index.with_prefix(rhs, induction, def_counts);
    }
    rhs_index?.with_prefix(lhs, induction, def_counts)
}

impl RuntimeIndex {
    fn with_prefix(
        mut self,
        prefix: &Operand,
        induction: LocalId,
        def_counts: &HashMap<LocalId, usize>,
    ) -> Option<Self> {
        if self.prefix.is_some() || !operand_is_runtime_invariant(prefix, induction, def_counts) {
            return None;
        }
        self.prefix = Some(prefix.clone());
        Some(self)
    }
}

fn insert_initializers(
    function: &mut MirFunction,
    preheader: BasicBlockId,
    induction: LocalId,
    candidates: &[RuntimeStrideCandidate],
) -> Result<(), CompileError> {
    let mut initializers = Vec::new();
    for candidate in candidates {
        let scaled = push_temp(function, "idx.runtime.scale", MirType::I32);
        initializers.push(Statement::Assign {
            place: Place::Local(scaled),
            rvalue: binary_i32(
                MirBinaryOp::Mul,
                copy_local(induction),
                candidate.scale.clone(),
            ),
        });
        let index = if let Some(prefix) = &candidate.prefix {
            let index = push_temp(function, "idx.runtime.index", MirType::I32);
            initializers.push(Statement::Assign {
                place: Place::Local(index),
                rvalue: binary_i32(MirBinaryOp::Add, copy_local(scaled), prefix.clone()),
            });
            copy_local(index)
        } else {
            copy_local(scaled)
        };
        initializers.push(Statement::Assign {
            place: Place::Local(candidate.ptr),
            rvalue: Rvalue::AddressOf(Place::Index {
                base: Box::new(candidate.base.clone()),
                index,
                stride: candidate.stride,
                element: candidate.element,
            }),
        });
    }
    let block = function
        .blocks
        .get_mut(preheader)
        .ok_or_else(|| CompileError::new("internal error: invalid runtime-stride preheader"))?;
    block.statements.extend(initializers);
    Ok(())
}

fn rewrite_loop_places(
    function: &mut MirFunction,
    natural_loop: &NaturalLoop,
    candidates: &[RuntimeStrideCandidate],
) {
    let by_target = candidates
        .iter()
        .map(|candidate| (candidate.target.clone(), candidate.ptr))
        .collect::<BTreeMap<_, _>>();
    for block_id in &natural_loop.blocks {
        let Some(block) = function.blocks.get_mut(*block_id) else {
            continue;
        };
        for statement in &mut block.statements {
            rewrite_statement_places(statement, &by_target);
        }
    }
}

fn rewrite_statement_places(statement: &mut Statement, candidates: &BTreeMap<Place, LocalId>) {
    match statement {
        Statement::Assign { place, rvalue } => {
            rewrite_place(place, candidates);
            rewrite_rvalue(rvalue, candidates);
        }
        Statement::Store { address, value, .. } => {
            rewrite_operand(address, candidates);
            rewrite_operand(value, candidates);
        }
        Statement::ZeroInit { place, .. } => rewrite_place(place, candidates),
    }
}

fn rewrite_rvalue(rvalue: &mut Rvalue, candidates: &BTreeMap<Place, LocalId>) {
    match rvalue {
        Rvalue::Use(operand) => rewrite_operand(operand, candidates),
        Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => {
            rewrite_operand(arg, candidates);
        }
        Rvalue::Binary { lhs, rhs, .. } => {
            rewrite_operand(lhs, candidates);
            rewrite_operand(rhs, candidates);
        }
        Rvalue::AddressOf(place) | Rvalue::Load(place) => rewrite_place(place, candidates),
    }
}

fn rewrite_operand(operand: &mut Operand, candidates: &BTreeMap<Place, LocalId>) {
    if let Operand::Copy(place) | Operand::Move(place) = operand {
        rewrite_place(place, candidates);
    }
}

fn rewrite_place(place: &mut Place, candidates: &BTreeMap<Place, LocalId>) {
    if let Some(ptr) = candidates.get(place).copied() {
        *place = Place::Deref(ptr);
        return;
    }
    if let Place::Index { base, index, .. } = place {
        rewrite_place(base, candidates);
        rewrite_operand(index, candidates);
    }
}

fn append_latch_updates(
    function: &mut MirFunction,
    latch: BasicBlockId,
    candidates: &[RuntimeStrideCandidate],
) -> Result<(), CompileError> {
    let block = function
        .blocks
        .get_mut(latch)
        .ok_or_else(|| CompileError::new("internal error: invalid runtime-stride latch"))?;
    for candidate in candidates {
        // The pointer is reinitialized in the preheader and advanced only on
        // this latch, so skipped triangular-loop paths cannot desynchronize it.
        block.statements.push(Statement::Assign {
            place: Place::Local(candidate.ptr),
            rvalue: Rvalue::AddressOf(Place::Index {
                base: Box::new(Place::Deref(candidate.ptr)),
                index: candidate.scale.clone(),
                stride: candidate.stride,
                element: candidate.element,
            }),
        });
    }
    Ok(())
}

fn push_temp(function: &mut MirFunction, name: &str, ty: MirType) -> LocalId {
    function.locals.push(LocalDecl {
        name: Some(name.to_string()),
        ty,
        object: None,
        kind: LocalKind::Temp,
    })
}

fn binary_i32(op: MirBinaryOp, lhs: Operand, rhs: Operand) -> Rvalue {
    Rvalue::Binary {
        op,
        lhs,
        rhs,
        ty: ScalarType::I32,
    }
}

fn operand_is_local(operand: &Operand, local: LocalId) -> bool {
    matches!(operand, Operand::Copy(place) if place.as_ref() == &Place::Local(local))
}

fn operand_is_runtime_invariant(
    operand: &Operand,
    induction: LocalId,
    def_counts: &HashMap<LocalId, usize>,
) -> bool {
    match operand {
        Operand::Const(ConstValue::I32(_)) => true,
        Operand::Copy(place) => match place.as_ref() {
            Place::Local(local) => *local != induction && !def_counts.contains_key(local),
            Place::Global(_) => true,
            Place::Deref(_) | Place::Index { .. } => false,
        },
        Operand::Const(ConstValue::F32(_)) | Operand::Move(_) => false,
    }
}
