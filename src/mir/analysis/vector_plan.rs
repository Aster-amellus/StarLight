//! Target-neutral MIR vectorization plans.
//!
//! A plan is a sidecar over one immutable [`MirFunction`] snapshot. It never
//! rewrites MIR and contains no target opcode. A lowering must discard and
//! recompute the plan after any MIR mutation, choose a non-zero vector length,
//! and preserve the referenced scalar statement order for every active lane.

use std::collections::{BTreeSet, HashSet};

use crate::hir::{ConstValue, ScalarType};
use crate::mir::analysis::affine::{AffineAccessKind, AffineMemoryAccess, AffineRegionFootprint};
use crate::mir::analysis::alias::{AliasFacts, AliasResult, MemoryBase, MemoryClobber, MemoryKey};
use crate::mir::analysis::memory_ssa::{
    MemoryAccessId, MemoryAccessKind, MemoryLocation, MemorySsaLite, MemoryStamp,
};
use crate::mir::analysis::scev::{ScevAnalysis, ScevValue};
use crate::mir::analysis::{Cfg, LoopId, LoopInfo, LoopNestAnalysis};
use crate::mir::core::expr::local_address_is_taken;
use crate::mir::core::loop_facts::{
    LoopRegion, LoopValueContract, assigned_locals_in_blocks, i32_operand_is_loop_stable,
    loop_contains_call,
};
use crate::mir::core::loop_shape::{LoopConditionForm, LoopSimplifyForm, analyze_counted_loop};
use crate::mir::{BasicBlockId, LocalId, MirFunction, MirType, Operand, Place, Rvalue, Statement};

/// Maximum memory sites admitted by the first straight-line map shape.
//
// PERF: Dependence admission compares every pair containing a write, which is
// O(A^2). Capping one two-block scalar region at 256 sites bounds that work to
// 32,640 pairs while leaving ordinary map kernels far below the limit.
const MAX_VECTOR_MEMORY_ACCESSES: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct ScalarStatementRef {
    pub block: BasicBlockId,
    pub statement: usize,
}

/// Stable references to the scalar loop that defines lane semantics.
///
/// The references are valid only for the function snapshot analyzed. The work
/// list excludes the SCEV-proven induction update, which is retained
/// separately so lowering cannot accidentally vectorize loop control as data.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScalarReferenceRegion {
    blocks: Vec<BasicBlockId>,
    preheader: BasicBlockId,
    header: BasicBlockId,
    body: BasicBlockId,
    latch: BasicBlockId,
    exit: BasicBlockId,
    comparison: ScalarStatementRef,
    work: Vec<ScalarStatementRef>,
    induction_update: Vec<ScalarStatementRef>,
}

impl ScalarReferenceRegion {
    pub fn blocks(&self) -> &[BasicBlockId] {
        &self.blocks
    }

    pub fn preheader(&self) -> BasicBlockId {
        self.preheader
    }

    pub fn header(&self) -> BasicBlockId {
        self.header
    }

    pub fn body(&self) -> BasicBlockId {
        self.body
    }

    pub fn latch(&self) -> BasicBlockId {
        self.latch
    }

    pub fn exit(&self) -> BasicBlockId {
        self.exit
    }

    pub fn comparison(&self) -> ScalarStatementRef {
        self.comparison
    }

    pub fn work(&self) -> &[ScalarStatementRef] {
        &self.work
    }

    pub fn induction_update(&self) -> &[ScalarStatementRef] {
        &self.induction_update
    }
}

/// Semantic iteration count for the admitted zero-based signed loop.
///
/// The number of scalar iterations is `max(exclusive_bound, 0)`. Keeping the
/// original operand lets lowering use the same run-time value without
/// inventing a second bound expression.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VectorTripCount {
    start: i32,
    exclusive_bound: Operand,
    zero_clamped: bool,
}

impl VectorTripCount {
    pub fn start(&self) -> i32 {
        self.start
    }

    pub fn exclusive_bound(&self) -> &Operand {
        &self.exclusive_bound
    }

    pub fn is_zero_clamped(&self) -> bool {
        self.zero_clamped
    }
}

/// Vector length is selected by lowering, not by MIR legality analysis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VectorLengthContract {
    /// Both fixed-VL and scalable lowering must choose at least one i32 lane.
    LoweringSelectedNonZeroI32,
}

/// Number of scalar iterations represented by the next vector chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActiveLaneCount {
    MinimumOfRemainingAndVectorLength,
}

/// Tail semantics shared by fixed-width and scalable vector lowering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VectorTailContract {
    ActiveLanes(ActiveLaneCount),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VectorIterationSpace {
    trip: VectorTripCount,
    vector_length: VectorLengthContract,
    tail: VectorTailContract,
}

impl VectorIterationSpace {
    pub fn trip(&self) -> &VectorTripCount {
        &self.trip
    }

    pub fn vector_length(&self) -> VectorLengthContract {
        self.vector_length
    }

    pub fn tail(&self) -> VectorTailContract {
        self.tail
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VectorScevProof {
    induction: LocalId,
    start: ScevValue,
    start_definition: BasicBlockId,
    step: i32,
    update_statements: Vec<usize>,
}

impl VectorScevProof {
    pub fn induction(&self) -> LocalId {
        self.induction
    }

    pub fn start(&self) -> &ScevValue {
        &self.start
    }

    pub fn start_definition(&self) -> BasicBlockId {
        self.start_definition
    }

    pub fn step(&self) -> i32 {
        self.step
    }

    pub fn update_statements(&self) -> &[usize] {
        &self.update_statements
    }
}

/// The constructive no-wrap theorem used by this first plan shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VectorNoWrapProof {
    /// `i` starts at zero, the body is guarded by signed `i < bound`, and the
    /// only lane-varying address term is exactly `i`. Therefore every active
    /// lane index and the scalar `i + 1` update remain in signed i32 range.
    ZeroBasedUnitStepSignedLt,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VectorAccessKind {
    Read,
    Write,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VectorMemoryEvidence {
    Read {
        access: MemoryAccessId,
        stamp: MemoryStamp,
    },
    Write {
        access: MemoryAccessId,
        clobber: MemoryClobber,
    },
}

impl VectorMemoryEvidence {
    pub fn access(&self) -> MemoryAccessId {
        match self {
            Self::Read { access, .. } | Self::Write { access, .. } => *access,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VectorMemoryAccess {
    site: ScalarStatementRef,
    kind: VectorAccessKind,
    place: Place,
    affine: AffineMemoryAccess,
    base: MemoryBase,
    key: MemoryKey,
    lane_stride: i64,
    memory: VectorMemoryEvidence,
}

impl VectorMemoryAccess {
    pub fn site(&self) -> ScalarStatementRef {
        self.site
    }

    pub fn kind(&self) -> VectorAccessKind {
        self.kind
    }

    pub fn place(&self) -> &Place {
        &self.place
    }

    pub fn affine(&self) -> &AffineMemoryAccess {
        &self.affine
    }

    pub fn base(&self) -> MemoryBase {
        self.base
    }

    pub fn key(&self) -> &MemoryKey {
        &self.key
    }

    pub fn lane_stride(&self) -> i64 {
        self.lane_stride
    }

    pub fn memory_evidence(&self) -> &VectorMemoryEvidence {
        &self.memory
    }
}

/// One pairwise proof that two accesses involving a write cannot alias.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VectorAliasProof {
    first_access: usize,
    second_access: usize,
    first_base: MemoryBase,
    second_base: MemoryBase,
}

impl VectorAliasProof {
    pub fn first_access(&self) -> usize {
        self.first_access
    }

    pub fn second_access(&self) -> usize {
        self.second_access
    }

    pub fn first_base(&self) -> MemoryBase {
        self.first_base
    }

    pub fn second_base(&self) -> MemoryBase {
        self.second_base
    }
}

/// Loop-closed scalar facts required before scalar iterations can become lanes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VectorScalarBoundaryProof {
    carried: Vec<LocalId>,
    outputs: Vec<LocalId>,
}

impl VectorScalarBoundaryProof {
    pub fn carried(&self) -> &[LocalId] {
        &self.carried
    }

    pub fn outputs(&self) -> &[LocalId] {
        &self.outputs
    }
}

/// Complete target-neutral legality sidecar for one MIR loop.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VectorPlan {
    loop_id: LoopId,
    scalar: ScalarReferenceRegion,
    iteration: VectorIterationSpace,
    scev: VectorScevProof,
    no_wrap: VectorNoWrapProof,
    boundary: VectorScalarBoundaryProof,
    accesses: Vec<VectorMemoryAccess>,
    alias_proofs: Vec<VectorAliasProof>,
}

impl VectorPlan {
    pub fn loop_id(&self) -> LoopId {
        self.loop_id
    }

    pub fn scalar_region(&self) -> &ScalarReferenceRegion {
        &self.scalar
    }

    pub fn iteration_space(&self) -> &VectorIterationSpace {
        &self.iteration
    }

    pub fn scev_proof(&self) -> &VectorScevProof {
        &self.scev
    }

    pub fn no_wrap_proof(&self) -> VectorNoWrapProof {
        self.no_wrap
    }

    pub fn scalar_boundary_proof(&self) -> &VectorScalarBoundaryProof {
        &self.boundary
    }

    pub fn accesses(&self) -> &[VectorMemoryAccess] {
        &self.accesses
    }

    pub fn alias_proofs(&self) -> &[VectorAliasProof] {
        &self.alias_proofs
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VectorNoWrapObligation {
    ZeroStart,
    StableI32ExclusiveBound,
}

/// Deterministic, fail-closed reason that one loop has no plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VectorPlanRejectReason {
    IncompleteAnalysisEvidence,
    NotInnermost,
    NotCanonicalCountedLoop,
    UnsupportedInductionStep {
        step: i32,
    },
    HasEarlyExit,
    ContainsCall,
    MissingNoWrapProof(VectorNoWrapObligation),
    LoopCarriedScalar {
        local: LocalId,
    },
    UnstableScalarInput {
        local: LocalId,
    },
    /// The scalar region contains an effect that the affine memory model
    /// cannot represent, including raw, volatile, or bulk memory operations.
    UnsupportedMemoryEffect,
    MissingLoadStoreMap,
    UnsupportedElementType {
        element: ScalarType,
    },
    NonUnitStride {
        site: ScalarStatementRef,
    },
    MemorySsaIncomplete,
    MemorySsaMismatch {
        site: ScalarStatementRef,
    },
    MayAlias {
        first: ScalarStatementRef,
        second: ScalarStatementRef,
    },
    AnalysisBudgetExceeded {
        accesses: usize,
        limit: usize,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VectorPlanRejection {
    loop_id: LoopId,
    header: BasicBlockId,
    reason: VectorPlanRejectReason,
}

impl VectorPlanRejection {
    pub fn loop_id(&self) -> LoopId {
        self.loop_id
    }

    pub fn header(&self) -> BasicBlockId {
        self.header
    }

    pub fn reason(&self) -> &VectorPlanRejectReason {
        &self.reason
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VectorPlanDecision {
    /// PERF: Accepted plans own several proof vectors. Boxing only accepted
    /// loops keeps the common rejected decision compact without allocating for
    /// rejection diagnostics.
    Planned(Box<VectorPlan>),
    Rejected(VectorPlanRejection),
}

impl VectorPlanDecision {
    pub fn loop_id(&self) -> LoopId {
        match self {
            Self::Planned(plan) => plan.loop_id(),
            Self::Rejected(rejection) => rejection.loop_id(),
        }
    }
}

/// Per-loop vector-plan decisions in [`LoopInfo`] order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VectorPlanAnalysis {
    decisions: Vec<VectorPlanDecision>,
}

impl VectorPlanAnalysis {
    /// Builds target-neutral plans from an already-consistent MIR fact set.
    ///
    /// The caller must supply facts from this exact function snapshot. Any
    /// incompleteness or missing MemorySSA correlation rejects the candidate.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        function: &MirFunction,
        cfg: &Cfg,
        loops: &LoopInfo,
        nest: &LoopNestAnalysis,
        scev: &ScevAnalysis,
        alias: &AliasFacts,
        memory: &MemorySsaLite,
    ) -> Self {
        let decisions = loops
            .loops
            .iter()
            .enumerate()
            .map(|(loop_id, natural_loop)| {
                match build_plan(function, cfg, loops, nest, scev, alias, memory, loop_id) {
                    Ok(plan) => VectorPlanDecision::Planned(Box::new(plan)),
                    Err(reason) => VectorPlanDecision::Rejected(VectorPlanRejection {
                        loop_id,
                        header: natural_loop.header,
                        reason,
                    }),
                }
            })
            .collect();
        Self { decisions }
    }

    pub fn decisions(&self) -> &[VectorPlanDecision] {
        &self.decisions
    }

    pub fn decision(&self, loop_id: LoopId) -> Option<&VectorPlanDecision> {
        self.decisions.get(loop_id)
    }

    pub fn plans(&self) -> impl Iterator<Item = &VectorPlan> {
        self.decisions.iter().filter_map(|decision| match decision {
            VectorPlanDecision::Planned(plan) => Some(plan.as_ref()),
            VectorPlanDecision::Rejected(_) => None,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn build_plan(
    function: &MirFunction,
    cfg: &Cfg,
    loops: &LoopInfo,
    nest: &LoopNestAnalysis,
    scev: &ScevAnalysis,
    alias: &AliasFacts,
    memory: &MemorySsaLite,
    loop_id: LoopId,
) -> Result<VectorPlan, VectorPlanRejectReason> {
    let natural_loop = loops
        .loops
        .get(loop_id)
        .ok_or(VectorPlanRejectReason::IncompleteAnalysisEvidence)?;
    if nest.node(loop_id).is_none() {
        return Err(VectorPlanRejectReason::IncompleteAnalysisEvidence);
    }
    if !nest.is_innermost(loop_id) {
        return Err(VectorPlanRejectReason::NotInnermost);
    }

    let counted = analyze_counted_loop(function, cfg, natural_loop, scev)
        .ok_or(VectorPlanRejectReason::NotCanonicalCountedLoop)?;
    if counted.step != 1 {
        return Err(VectorPlanRejectReason::UnsupportedInductionStep { step: counted.step });
    }

    let loop_blocks = natural_loop.blocks.iter().copied().collect::<HashSet<_>>();
    if loop_contains_call(function, &loop_blocks) {
        return Err(VectorPlanRejectReason::ContainsCall);
    }
    let region = LoopRegion::from_natural_loop(function, cfg, natural_loop)
        .ok_or(VectorPlanRejectReason::IncompleteAnalysisEvidence)?;
    if !region.has_only_header_exit(counted.header, Some(counted.exit)) {
        return Err(VectorPlanRejectReason::HasEarlyExit);
    }

    let form = LoopSimplifyForm::analyze(function, cfg, natural_loop)
        .ok_or(VectorPlanRejectReason::NotCanonicalCountedLoop)?;
    if !matches!(
        counted.condition_form,
        LoopConditionForm::Direct | LoopConditionForm::NeZero
    ) || !counted.has_exact_forward_lt_guard()
        || !counted.has_single_latch_body(function, natural_loop, &form)
    {
        return Err(VectorPlanRejectReason::NotCanonicalCountedLoop);
    }

    let add_rec = scev
        .add_rec(counted.header, counted.induction)
        .ok_or(VectorPlanRejectReason::IncompleteAnalysisEvidence)?;
    if !zero_start_proven(counted.preheader, add_rec) {
        return Err(VectorPlanRejectReason::MissingNoWrapProof(
            VectorNoWrapObligation::ZeroStart,
        ));
    }
    let assigned = assigned_locals_in_blocks(function, &loop_blocks)
        .ok_or(VectorPlanRejectReason::IncompleteAnalysisEvidence)?;
    if !operand_is_i32(function, &counted.bound)
        || !i32_operand_is_loop_stable(function, &counted.bound, &assigned)
    {
        return Err(VectorPlanRejectReason::MissingNoWrapProof(
            VectorNoWrapObligation::StableI32ExclusiveBound,
        ));
    }

    let values = LoopValueContract::analyze(function, cfg, &form)
        .map_err(|_| VectorPlanRejectReason::IncompleteAnalysisEvidence)?;
    let escaping = values
        .carried()
        .iter()
        .copied()
        .find(|local| *local != counted.induction)
        .or_else(|| {
            values
                .outputs()
                .iter()
                .map(|output| output.local())
                .find(|local| *local != counted.induction)
        })
        .or_else(|| {
            values
                .defined()
                .iter()
                .copied()
                .find(|local| values.is_address_exposed(*local))
        });
    if let Some(local) = escaping {
        return Err(VectorPlanRejectReason::LoopCarriedScalar { local });
    }
    if let Some(local) = values
        .inputs()
        .iter()
        .copied()
        .find(|local| local_address_is_taken(function, *local))
    {
        return Err(VectorPlanRejectReason::UnstableScalarInput { local });
    }

    let work = validate_scalar_work(function, &counted)?;
    let footprint = AffineRegionFootprint::analyze(function, [counted.latch])
        .ok_or(VectorPlanRejectReason::UnsupportedMemoryEffect)?;
    let read_count = footprint
        .accesses
        .iter()
        .filter(|access| access.kind == AffineAccessKind::Read)
        .count();
    let write_count = footprint
        .accesses
        .iter()
        .filter(|access| access.kind == AffineAccessKind::Write)
        .count();
    if read_count == 0 || write_count == 0 {
        return Err(VectorPlanRejectReason::MissingLoadStoreMap);
    }
    if footprint.accesses.len() > MAX_VECTOR_MEMORY_ACCESSES {
        return Err(VectorPlanRejectReason::AnalysisBudgetExceeded {
            accesses: footprint.accesses.len(),
            limit: MAX_VECTOR_MEMORY_ACCESSES,
        });
    }
    for access in &footprint.accesses {
        let site = ScalarStatementRef {
            block: access.block,
            statement: access.statement,
        };
        if access.access.element() != ScalarType::I32 {
            return Err(VectorPlanRejectReason::UnsupportedElementType {
                element: access.access.element(),
            });
        }
        if access.access.offset().unit_local() != Some(counted.induction) {
            return Err(VectorPlanRejectReason::NonUnitStride { site });
        }
    }
    if !memory.is_complete() {
        return Err(VectorPlanRejectReason::MemorySsaIncomplete);
    }

    let alias_proofs = prove_no_alias(alias, &footprint.accesses)?;
    let accesses = correlate_memory_evidence(alias, memory, footprint.accesses)?;
    let mut blocks = natural_loop.blocks.clone();
    blocks.sort_by_key(|block| block.raw());
    let comparison = ScalarStatementRef {
        block: counted.header,
        statement: counted.comparison_statement,
    };
    let induction_update = counted
        .induction_update_statements
        .iter()
        .copied()
        .map(|statement| ScalarStatementRef {
            block: counted.latch,
            statement,
        })
        .collect();
    let outputs = values
        .outputs()
        .iter()
        .map(|output| output.local())
        .collect();

    Ok(VectorPlan {
        loop_id,
        scalar: ScalarReferenceRegion {
            blocks,
            preheader: counted.preheader,
            header: counted.header,
            body: counted.body,
            latch: counted.latch,
            exit: counted.exit,
            comparison,
            work,
            induction_update,
        },
        iteration: VectorIterationSpace {
            trip: VectorTripCount {
                start: 0,
                exclusive_bound: counted.bound.clone(),
                zero_clamped: true,
            },
            vector_length: VectorLengthContract::LoweringSelectedNonZeroI32,
            tail: VectorTailContract::ActiveLanes(
                ActiveLaneCount::MinimumOfRemainingAndVectorLength,
            ),
        },
        scev: VectorScevProof {
            induction: counted.induction,
            start: add_rec.start.clone(),
            start_definition: counted.preheader,
            step: add_rec.step,
            update_statements: add_rec.update_statements.clone(),
        },
        no_wrap: VectorNoWrapProof::ZeroBasedUnitStepSignedLt,
        boundary: VectorScalarBoundaryProof {
            carried: values.carried().to_vec(),
            outputs,
        },
        accesses,
        alias_proofs,
    })
}

fn zero_start_proven(
    preheader: BasicBlockId,
    add_rec: &crate::mir::analysis::scev::ScevAddRec,
) -> bool {
    if add_rec.start_definition != Some(preheader) {
        return false;
    }
    matches!(add_rec.start, ScevValue::ConstI32(0))
}

fn validate_scalar_work(
    function: &MirFunction,
    counted: &crate::mir::core::loop_shape::CountedLoop,
) -> Result<Vec<ScalarStatementRef>, VectorPlanRejectReason> {
    let block = function
        .blocks
        .get(counted.latch)
        .ok_or(VectorPlanRejectReason::IncompleteAnalysisEvidence)?;
    let mut work = Vec::new();
    for (statement_index, statement) in block.statements.iter().enumerate() {
        if counted
            .induction_update_statements
            .contains(&statement_index)
        {
            continue;
        }
        validate_i32_statement(function, statement)?;
        work.push(ScalarStatementRef {
            block: counted.latch,
            statement: statement_index,
        });
    }
    Ok(work)
}

fn validate_i32_statement(
    function: &MirFunction,
    statement: &Statement,
) -> Result<(), VectorPlanRejectReason> {
    let Statement::Assign { place, rvalue } = statement else {
        return Err(VectorPlanRejectReason::UnsupportedMemoryEffect);
    };
    require_i32_place(function, place)?;
    match rvalue {
        Rvalue::Use(operand) => require_i32_operand(function, operand),
        Rvalue::Unary { arg, ty, .. } => {
            require_i32_type(*ty)?;
            require_i32_operand(function, arg)
        }
        Rvalue::Binary { lhs, rhs, ty, .. } => {
            require_i32_type(*ty)?;
            require_i32_operand(function, lhs)?;
            require_i32_operand(function, rhs)
        }
        Rvalue::Cast { arg, from, to } => {
            require_i32_type(*from)?;
            require_i32_type(*to)?;
            require_i32_operand(function, arg)
        }
        Rvalue::Load(place) => require_i32_place(function, place),
        Rvalue::AddressOf(_) | Rvalue::LoadPointer { .. } => {
            Err(VectorPlanRejectReason::UnsupportedMemoryEffect)
        }
    }
}

fn require_i32_type(ty: ScalarType) -> Result<(), VectorPlanRejectReason> {
    if ty == ScalarType::I32 {
        Ok(())
    } else {
        Err(VectorPlanRejectReason::UnsupportedElementType { element: ty })
    }
}

fn require_i32_operand(
    function: &MirFunction,
    operand: &Operand,
) -> Result<(), VectorPlanRejectReason> {
    match operand {
        Operand::Const(ConstValue::I32(_)) => Ok(()),
        Operand::Const(ConstValue::F32(_)) => Err(VectorPlanRejectReason::UnsupportedElementType {
            element: ScalarType::F32,
        }),
        Operand::Const(ConstValue::F64(_)) => Err(VectorPlanRejectReason::UnsupportedElementType {
            element: ScalarType::F64,
        }),
        Operand::Const(ConstValue::Integer { ty, .. }) => {
            Err(VectorPlanRejectReason::UnsupportedElementType { element: *ty })
        }
        Operand::Copy(place) => require_i32_place(function, place),
        Operand::Move(_) => Err(VectorPlanRejectReason::UnsupportedMemoryEffect),
    }
}

fn require_i32_place(function: &MirFunction, place: &Place) -> Result<(), VectorPlanRejectReason> {
    match scalar_type_of_place(function, place) {
        Some(ScalarType::I32) => Ok(()),
        Some(element) => Err(VectorPlanRejectReason::UnsupportedElementType { element }),
        None => Err(VectorPlanRejectReason::UnsupportedMemoryEffect),
    }
}

fn scalar_type_of_place(function: &MirFunction, place: &Place) -> Option<ScalarType> {
    match place {
        Place::Local(local) => {
            let declaration = function.locals.get(*local)?;
            if declaration.object.is_some() {
                return None;
            }
            declaration.ty.scalar()
        }
        Place::Deref(local) => match function.locals.get(*local)?.ty {
            MirType::Pointer { pointee } => Some(pointee),
            MirType::Void | MirType::I32 | MirType::F32 | MirType::F64 | MirType::CInteger(_) => {
                None
            }
            MirType::Vector(_) | MirType::Mask(_) => None,
        },
        Place::Index { element, .. } => Some(*element),
        Place::PointerIndex { .. } => None,
        Place::Global(_) => None,
    }
}

fn operand_is_i32(function: &MirFunction, operand: &Operand) -> bool {
    match operand {
        Operand::Const(ConstValue::I32(_)) => true,
        Operand::Copy(place) => scalar_type_of_place(function, place) == Some(ScalarType::I32),
        Operand::Const(ConstValue::F32(_) | ConstValue::F64(_) | ConstValue::Integer { .. })
        | Operand::Move(_) => false,
    }
}

fn correlate_memory_evidence(
    alias: &AliasFacts,
    memory: &MemorySsaLite,
    sites: Vec<crate::mir::analysis::affine::AffineAccessSite>,
) -> Result<Vec<VectorMemoryAccess>, VectorPlanRejectReason> {
    let mut used = BTreeSet::new();
    let mut accesses = Vec::with_capacity(sites.len());
    for site in sites {
        let scalar_site = ScalarStatementRef {
            block: site.block,
            statement: site.statement,
        };
        let key = alias
            .precise_place_key(&site.place)
            .or_else(|| alias.exact_place_key(&site.place))
            .ok_or(VectorPlanRejectReason::MemorySsaMismatch { site: scalar_site })?;
        let location = MemoryLocation::Statement {
            block: site.block.raw(),
            index: site.statement,
        };
        let matched = memory.accesses_at(location).find(|access| {
            !used.contains(&access.id)
                && match (&site.kind, &access.kind) {
                    (
                        AffineAccessKind::Read,
                        MemoryAccessKind::Use {
                            key: Some(actual), ..
                        },
                    ) => actual == &key,
                    (AffineAccessKind::Write, MemoryAccessKind::Def { clobber }) => {
                        clobber.exact_key() == Some(&key)
                    }
                    (AffineAccessKind::Read, MemoryAccessKind::Use { key: None, .. })
                    | (AffineAccessKind::Read, MemoryAccessKind::Def { .. })
                    | (AffineAccessKind::Write, MemoryAccessKind::Use { .. }) => false,
                }
        });
        let Some(matched) = matched else {
            return Err(VectorPlanRejectReason::MemorySsaMismatch { site: scalar_site });
        };
        match site.kind {
            AffineAccessKind::Read
                if memory.exact_use_at(alias, &site.place, location).is_none() =>
            {
                return Err(VectorPlanRejectReason::MemorySsaMismatch { site: scalar_site });
            }
            AffineAccessKind::Write
                if memory.exact_def_at(alias, &site.place, location).is_none() =>
            {
                return Err(VectorPlanRejectReason::MemorySsaMismatch { site: scalar_site });
            }
            AffineAccessKind::Read | AffineAccessKind::Write => {}
        }
        used.insert(matched.id);
        let (kind, evidence) = match &matched.kind {
            MemoryAccessKind::Use { stamp, .. } => (
                VectorAccessKind::Read,
                VectorMemoryEvidence::Read {
                    access: matched.id,
                    stamp: stamp.clone(),
                },
            ),
            MemoryAccessKind::Def { clobber } => (
                VectorAccessKind::Write,
                VectorMemoryEvidence::Write {
                    access: matched.id,
                    clobber: clobber.clone(),
                },
            ),
        };
        accesses.push(VectorMemoryAccess {
            site: scalar_site,
            kind,
            place: site.place,
            base: alias.place_base(site.access.root()),
            key,
            lane_stride: 1,
            affine: site.access,
            memory: evidence,
        });
    }
    Ok(accesses)
}

fn prove_no_alias(
    alias: &AliasFacts,
    accesses: &[crate::mir::analysis::affine::AffineAccessSite],
) -> Result<Vec<VectorAliasProof>, VectorPlanRejectReason> {
    let mut proofs = Vec::new();
    for first in 0..accesses.len() {
        for second in (first + 1)..accesses.len() {
            if accesses[first].kind == AffineAccessKind::Read
                && accesses[second].kind == AffineAccessKind::Read
            {
                continue;
            }
            let first_base = alias.place_base(accesses[first].access.root());
            let second_base = alias.place_base(accesses[second].access.root());
            if alias.bases_alias(first_base, second_base) != AliasResult::NoAlias {
                return Err(VectorPlanRejectReason::MayAlias {
                    first: ScalarStatementRef {
                        block: accesses[first].block,
                        statement: accesses[first].statement,
                    },
                    second: ScalarStatementRef {
                        block: accesses[second].block,
                        statement: accesses[second].statement,
                    },
                });
            }
            proofs.push(VectorAliasProof {
                first_access: first,
                second_access: second,
                first_base,
                second_base,
            });
        }
    }
    Ok(proofs)
}
