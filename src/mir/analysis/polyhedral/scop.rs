use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use crate::hir::ConstValue;
use crate::hir::symbol::SymbolId;
use crate::hir::types::ScalarType;
use crate::mir::analysis::alias::{AliasFacts, MemoryBase};
use crate::mir::analysis::range::RangeFacts;
use crate::mir::analysis::scev::{ScevAddRec, ScevAnalysis, ScevValue};
use crate::mir::analysis::{Cfg, DominatorTree, LoopId, LoopInfo, LoopNestAnalysis, NaturalLoop};
use crate::mir::core::cfg::{EdgeSlot, terminator_edges};
use crate::mir::core::liveness::IntegerPressureAnalysis;
use crate::mir::core::loop_shape::unique_goto_preheader;
use crate::mir::core::visit::{
    visit_operand_locals, visit_statement_use_locals, visit_terminator_use_locals,
};
use crate::mir::{
    BasicBlockId, LocalId, LocalKind, MirBinaryOp, MirFunction, MirType, Operand, Place, Rvalue,
    Statement, Terminator,
};

use super::affine_value::{AffineReject, AffineValueResolver, ProgramPoint};
use super::exact_int::{ExactBudget, ExactInt};
use super::nowrap::{NoWrapProofLimits, NoWrapReject, ReachDomainMap, prove_candidate_no_wrap};
use super::presburger::{
    Conjunct, Constraint, IntegerSet, LinearExpr, PresburgerError, PresburgerSpace, SpaceId,
    Variable,
};

/// Stable identifier of one straight-line statement slice inside a SCoP.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct ScopStatementId(u32);

impl ScopStatementId {
    pub(crate) const fn raw(self) -> u32 {
        self.0
    }
}

/// Stable preorder identity of one loop node in a SCoP control tree.
///
/// This is deliberately distinct from `LoopId`: the latter belongs to one
/// `LoopInfo` snapshot, while this identity remains local to the extracted
/// region and can later name a permutable sub-band without exposing a raw
/// vector index across analysis/code-generation boundaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct ScopLoopNodeId(u32);

impl ScopLoopNodeId {
    pub(crate) const fn raw(self) -> u32 {
        self.0
    }
}

/// Exact structural execution order of statements and counted loops.
///
/// The first representation slice intentionally contains only nodes already
/// accepted by strict perfect-nest discovery. Future affine filters and opaque
/// guards must extend this tree together with statement domains and dependence
/// materialization; they must not be flattened into a fake sequence.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum ScopControlTree {
    Sequence {
        children: Vec<ScopControlTree>,
    },
    Loop {
        node: ScopLoopNodeId,
        body: Box<ScopControlTree>,
    },
    Statement(ScopStatementId),
}

/// A maximal strict nested-loop region accepted by SCoP discovery.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct ScopRegion {
    space: PresburgerSpace,
    root_loop: LoopId,
    loops: Vec<ScopLoop>,
    blocks: Vec<BasicBlockId>,
    symbols: Vec<ScopSymbol>,
    statements: Vec<ScopStatement>,
    control_tree: ScopControlTree,
    exits: Vec<ScopExit>,
    live_outs: Vec<LocalId>,
}

/// Observable scalar locals on one concrete CFG edge leaving a SCoP.
///
/// This is only an observability contract: `live_outs` is the intersection of
/// region-defined locals with the target block's `live_in` set. It does not
/// name the reaching dynamic definition, invent a synthetic `ScopValueId`, or
/// repair the zero-trip path. Rewrites requiring real live-out value repair
/// remain rejected by code generation.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct ScopExit {
    source: BasicBlockId,
    target: BasicBlockId,
    slot: EdgeSlot,
    live_outs: Vec<LocalId>,
}

impl ScopExit {
    pub(crate) const fn source(&self) -> BasicBlockId {
        self.source
    }

    pub(crate) const fn target(&self) -> BasicBlockId {
        self.target
    }

    /// Exact terminator arm for this exit. Source/target alone cannot
    /// distinguish two switch arms that intentionally share one destination.
    pub(crate) const fn slot(&self) -> EdgeSlot {
        self.slot
    }

    pub(crate) fn live_outs(&self) -> &[LocalId] {
        &self.live_outs
    }
}

impl ScopRegion {
    pub(crate) const fn space(&self) -> PresburgerSpace {
        self.space
    }

    pub(crate) const fn root_loop(&self) -> LoopId {
        self.root_loop
    }

    pub(crate) fn loops(&self) -> &[ScopLoop] {
        &self.loops
    }

    pub(crate) fn blocks(&self) -> &[BasicBlockId] {
        &self.blocks
    }

    pub(crate) fn symbols(&self) -> &[ScopSymbol] {
        &self.symbols
    }

    pub(crate) fn statements(&self) -> &[ScopStatement] {
        &self.statements
    }

    pub(crate) const fn control_tree(&self) -> &ScopControlTree {
        &self.control_tree
    }

    /// Returns the legacy flat loop slice only when the control tree is one
    /// complete perfect band followed by the region's statements in order.
    ///
    /// Existing bundle-swap and fusion code generators use this explicit gate
    /// so future hierarchical regions cannot accidentally enter a rewrite that
    /// assumes there are no Sequence/Filter/Guard nodes between loop levels.
    pub(crate) fn whole_perfect_band(&self) -> Option<&[ScopLoop]> {
        let mut tree = &self.control_tree;
        for expected in 0..self.loops.len() {
            let ScopControlTree::Loop { node, body } = tree else {
                return None;
            };
            if usize::try_from(node.raw()).ok() != Some(expected) {
                return None;
            }
            tree = body;
        }
        let ScopControlTree::Sequence { children } = tree else {
            return None;
        };
        if children.len() != self.statements.len()
            || children
                .iter()
                .zip(&self.statements)
                .any(|(child, statement)| {
                    !matches!(child, ScopControlTree::Statement(id) if *id == statement.id())
                })
        {
            return None;
        }
        Some(&self.loops)
    }

    pub(crate) fn exits(&self) -> &[ScopExit] {
        &self.exits
    }

    /// Sorted, deduplicated union of every edge-specific live-out set.
    ///
    /// Existing consumers can use this conservative view. Consumers that
    /// need path-sensitive legality must inspect [`ScopRegion::exits`].
    pub(crate) fn live_outs(&self) -> &[LocalId] {
        &self.live_outs
    }
}

/// One counted loop and its exact affine control contract.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct ScopLoop {
    loop_id: LoopId,
    preheader: BasicBlockId,
    header: BasicBlockId,
    latch: BasicBlockId,
    exit: BasicBlockId,
    iterator: LocalId,
    dimension: Variable,
    start: LinearExpr,
    bound: LinearExpr,
    step: i32,
    comparison: ScopComparison,
    start_statement_index: usize,
    guard_statement_index: usize,
    guard_statement_range: Range<usize>,
    update_statement_range: Range<usize>,
    continue_when_true: bool,
    permutation_control_safety: PermutationControlSafety,
}

/// Whether the loop's update arithmetic remains defined when the control
/// bundle is evaluated without its original outer-loop reach predicates.
///
/// A loop permutation can execute a moved control loop when an original outer
/// loop was zero-trip. The original no-wrap proof is insufficient in that case
/// because it may have been vacuous over the unreachable nested domain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PermutationControlSafety {
    Proven,
    PossibleWrap,
    Incomplete,
}

impl ScopLoop {
    pub(crate) const fn loop_id(&self) -> LoopId {
        self.loop_id
    }

    /// Unique block that initializes this counted loop before its header.
    pub(crate) const fn preheader(&self) -> BasicBlockId {
        self.preheader
    }

    pub(crate) const fn header(&self) -> BasicBlockId {
        self.header
    }

    pub(crate) const fn latch(&self) -> BasicBlockId {
        self.latch
    }

    pub(crate) const fn exit(&self) -> BasicBlockId {
        self.exit
    }

    pub(crate) const fn iterator(&self) -> LocalId {
        self.iterator
    }

    pub(crate) const fn dimension(&self) -> Variable {
        self.dimension
    }

    pub(crate) const fn start(&self) -> &LinearExpr {
        &self.start
    }

    pub(crate) const fn bound(&self) -> &LinearExpr {
        &self.bound
    }

    pub(crate) const fn step(&self) -> i32 {
        self.step
    }

    pub(crate) const fn comparison(&self) -> ScopComparison {
        self.comparison
    }

    /// Statement assigning the iterator's initial value in `preheader`.
    pub(crate) const fn start_statement_index(&self) -> usize {
        self.start_statement_index
    }

    /// Statement assigning the boolean consumed by the header terminator.
    pub(crate) const fn guard_statement_index(&self) -> usize {
        self.guard_statement_index
    }

    /// Contiguous comparison-and-copy suffix feeding the header terminator.
    pub(crate) fn guard_statement_range(&self) -> Range<usize> {
        self.guard_statement_range.clone()
    }

    /// Contiguous, side-effect-free def-use chain implementing the IV step.
    pub(crate) fn update_statement_range(&self) -> Range<usize> {
        self.update_statement_range.clone()
    }

    /// Whether the header's true successor is the loop continuation edge.
    pub(crate) const fn continue_when_true(&self) -> bool {
        self.continue_when_true
    }

    pub(crate) const fn permutation_control_safety(&self) -> PermutationControlSafety {
        self.permutation_control_safety
    }

    /// Checks whether two counted loops describe the same affine control in
    /// their respective, positionally equivalent SCoP spaces.
    ///
    /// Space IDs intentionally differ for sibling regions. The caller must
    /// first establish an identical loop/symbol schema; this comparison then
    /// checks the exact normalized coefficients without conflating unrelated
    /// dimensions.
    pub(crate) fn has_same_control_as(&self, other: &Self) -> bool {
        self.step == other.step
            && self.comparison == other.comparison
            && self.continue_when_true == other.continue_when_true
            && visible_affine_expressions_match(&self.start, &other.start)
            && visible_affine_expressions_match(&self.bound, &other.bound)
    }

    /// Returns whether either loop-control expression depends on `other`.
    /// A bundle-swap code generator requires this to be false for the inner
    /// loop; otherwise the original iteration domain is triangular or skewed.
    pub(crate) fn control_depends_on(&self, other: &ScopLoop) -> bool {
        self.start.coefficient(other.dimension).is_some()
            || self.bound.coefficient(other.dimension).is_some()
    }

    /// Maximum difference between two constant-domain execution indices.
    ///
    /// `None` means the constant span is unsupported or not representable.
    /// `Some(0)` covers an empty or single-iteration dimension, both of which
    /// cannot create two distinct values for an injectivity proof.
    pub(crate) fn constant_execution_index_span(&self) -> Option<u128> {
        if self.start.term_count() != 0 || self.bound.term_count() != 0 {
            return None;
        }
        let start = self.start.constant_term().to_i128()?;
        let bound = self.bound.constant_term().to_i128()?;
        let step = i128::from(self.step);
        match self.comparison {
            ScopComparison::LessThan if step > 0 => {
                if start >= bound {
                    Some(0)
                } else {
                    bound
                        .checked_sub(start)?
                        .checked_sub(1)?
                        .checked_div(step)
                        .and_then(|span| u128::try_from(span).ok())
                }
            }
            ScopComparison::LessEqual if step > 0 => {
                if start > bound {
                    Some(0)
                } else {
                    bound
                        .checked_sub(start)?
                        .checked_div(step)
                        .and_then(|span| u128::try_from(span).ok())
                }
            }
            ScopComparison::GreaterThan if step < 0 => {
                if start <= bound {
                    Some(0)
                } else {
                    start
                        .checked_sub(bound)?
                        .checked_sub(1)?
                        .checked_div(step.checked_neg()?)
                        .and_then(|span| u128::try_from(span).ok())
                }
            }
            ScopComparison::GreaterEqual if step < 0 => {
                if start < bound {
                    Some(0)
                } else {
                    start
                        .checked_sub(bound)?
                        .checked_div(step.checked_neg()?)
                        .and_then(|span| u128::try_from(span).ok())
                }
            }
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ScopComparison {
    LessThan,
    LessEqual,
    GreaterThan,
    GreaterEqual,
}

/// Stable mapping from a proven invariant MIR local to a symbol dimension.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ScopSymbol {
    local: LocalId,
    dimension: Variable,
}

impl ScopSymbol {
    pub(crate) const fn local(self) -> LocalId {
        self.local
    }

    pub(crate) const fn dimension(self) -> Variable {
        self.dimension
    }
}

/// A contiguous non-structural MIR statement range with one exact domain.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct ScopStatement {
    id: ScopStatementId,
    block: BasicBlockId,
    statement_range: Range<usize>,
    active_loop_depth: usize,
    iteration_domain: IntegerSet,
    original_schedule: OriginalSchedule,
    accesses: Vec<ScopAccess>,
}

impl ScopStatement {
    pub(crate) const fn id(&self) -> ScopStatementId {
        self.id
    }

    pub(crate) const fn block(&self) -> BasicBlockId {
        self.block
    }

    pub(crate) fn statement_range(&self) -> Range<usize> {
        self.statement_range.clone()
    }

    pub(crate) const fn active_loop_depth(&self) -> usize {
        self.active_loop_depth
    }

    pub(crate) const fn iteration_domain(&self) -> &IntegerSet {
        &self.iteration_domain
    }

    pub(crate) const fn original_schedule(&self) -> &OriginalSchedule {
        &self.original_schedule
    }

    pub(crate) fn accesses(&self) -> &[ScopAccess] {
        &self.accesses
    }
}

/// Lexicographic execution coordinates in the original MIR order.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct OriginalSchedule {
    coordinates: Vec<ScheduleCoordinate>,
}

impl OriginalSchedule {
    pub(crate) fn coordinates(&self) -> &[ScheduleCoordinate] {
        &self.coordinates
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ScheduleCoordinate {
    /// `orientation * IV` increases in execution order; negative-step loops
    /// therefore use `orientation == -1`.
    Iteration {
        dimension: Variable,
        orientation: i8,
    },
    Sequence(u32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum ScopAccessObject {
    LocalObject(LocalId),
    Global(SymbolId),
    Scalar(LocalId),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ScopAccessKind {
    Read,
    Write,
}

/// One memory or cross-statement scalar effect in stable evaluation order.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct ScopAccess {
    order: usize,
    kind: ScopAccessKind,
    object: ScopAccessObject,
    /// Exact byte offset for array/global memory; scalar effects have no
    /// address expression.
    offset: Option<LinearExpr>,
    element_size_bytes: usize,
}

impl ScopAccess {
    pub(crate) const fn order(&self) -> usize {
        self.order
    }

    pub(crate) const fn kind(&self) -> ScopAccessKind {
        self.kind
    }

    pub(crate) const fn object(&self) -> ScopAccessObject {
        self.object
    }

    pub(crate) const fn offset(&self) -> Option<&LinearExpr> {
        self.offset.as_ref()
    }

    pub(crate) const fn element_size_bytes(&self) -> usize {
        self.element_size_bytes
    }

    /// Returns true when two accesses select the same object and exact affine
    /// byte address under positionally equivalent sibling SCoP schemas.
    pub(crate) fn has_same_address_as(&self, other: &Self) -> bool {
        self.object == other.object
            && self.element_size_bytes == other.element_size_bytes
            && match (&self.offset, &other.offset) {
                (Some(left), Some(right)) => visible_affine_expressions_match(left, right),
                (None, None) => true,
                (Some(_), None) | (None, Some(_)) => false,
            }
    }
}

fn visible_affine_expressions_match(left: &LinearExpr, right: &LinearExpr) -> bool {
    left.constant_term() == right.constant_term()
        && left.term_count() == right.term_count()
        && left
            .terms()
            .all(|(variable, coefficient)| right.coefficient(variable) == Some(coefficient))
}

/// Stable, payload-free rejection categories suitable for pass statistics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum ScopReject {
    DuplicateLoopHeader,
    NonPerfectNest,
    OverlappingLoop,
    ResidualCycle,
    MissingGotoPreheader,
    NonGotoLatch,
    MultipleLoopExits,
    NonDedicatedExit,
    UnsupportedInternalControl,
    Call,
    UnreachableHeader,
    MissingCountedInduction,
    AmbiguousCountedInduction,
    UnsupportedInductionUpdate,
    NonMonotoneGuard,
    NonAffineControl,
    StructuralValueEscape,
    UnstableSymbol,
    RawStore,
    ZeroInitialization,
    AddressTaken,
    MoveOperand,
    PointerValue,
    UnknownMemoryBase,
    NonAffineAccess,
    EmptyRegion,
    MissingExactReachDomain,
    PossibleI32Wrap,
    SolverUnknown,
    RepresentationLimit,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RejectedScop {
    loop_id: LoopId,
    reason: ScopReject,
}

impl RejectedScop {
    pub(crate) const fn loop_id(self) -> LoopId {
        self.loop_id
    }

    pub(crate) const fn reason(self) -> ScopReject {
        self.reason
    }
}

#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct ScopStatistics {
    considered: usize,
    accepted: usize,
    rejected: BTreeMap<ScopReject, usize>,
}

impl ScopStatistics {
    pub(crate) const fn considered(&self) -> usize {
        self.considered
    }

    pub(crate) const fn accepted(&self) -> usize {
        self.accepted
    }

    pub(crate) fn rejected(&self, reason: ScopReject) -> usize {
        self.rejected.get(&reason).copied().unwrap_or(0)
    }

    pub(crate) fn rejection_counts(&self) -> &BTreeMap<ScopReject, usize> {
        &self.rejected
    }

    fn record_rejection(&mut self, reason: ScopReject) {
        *self.rejected.entry(reason).or_insert(0) += 1;
    }
}

/// Analysis-only strict SCoP discovery result for one MIR function.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct ScopAnalysis {
    regions: Vec<ScopRegion>,
    rejections: Vec<RejectedScop>,
    statistics: ScopStatistics,
}

impl ScopAnalysis {
    pub(crate) fn new(function: &MirFunction) -> Self {
        if let Err(reason) = Self::preflight(function) {
            return Self::rejected_function(reason);
        }
        let cfg = Cfg::new(function);
        let dominators = DominatorTree::new(function, &cfg);
        let loop_info = LoopInfo::new(function, &cfg, &dominators);
        if let Err(reason) = Self::preflight_loop_info(&loop_info) {
            return Self::rejected_function(reason);
        }
        let loop_nest = LoopNestAnalysis::new(&loop_info);
        let scev = ScevAnalysis::new_with_loop_info(function, &cfg, &loop_info);
        let alias = AliasFacts::new(function);
        let ranges = RangeFacts::new(function);
        Self::from_analyses(
            function,
            &cfg,
            &dominators,
            &loop_info,
            &loop_nest,
            &scev,
            &alias,
            &ranges,
        )
    }

    /// Rejects functions whose prerequisite analyses would exceed the
    /// polyhedral compile-time resource contract.
    pub(crate) fn preflight(function: &MirFunction) -> Result<(), ScopReject> {
        let statement_count = function
            .blocks
            .iter()
            .try_fold(0_usize, |count, (_, block)| {
                count.checked_add(block.statements.len())
            })
            .ok_or(ScopReject::RepresentationLimit)?;
        let edge_count = function
            .blocks
            .iter()
            .try_fold(0_usize, |count, (_, block)| {
                let successors = match &block.terminator {
                    Terminator::Goto(_) | Terminator::Call { .. } => 1,
                    Terminator::SwitchBool { .. } => 2,
                    Terminator::SwitchInt { cases, .. } => cases.len().checked_add(1)?,
                    Terminator::Return(_) | Terminator::Unreachable => 0,
                };
                count.checked_add(successors)
            })
            .ok_or(ScopReject::RepresentationLimit)?;
        if function.blocks.len() > MAX_SCOP_FUNCTION_BLOCKS
            || function.locals.len() > MAX_SCOP_FUNCTION_LOCALS
            || statement_count > MAX_SCOP_FUNCTION_STATEMENTS
            || edge_count > MAX_SCOP_FUNCTION_CFG_EDGES
        {
            return Err(ScopReject::RepresentationLimit);
        }
        validate_function_place_shape(function)
    }

    /// Gates the quadratic loop-nest parent search after cheap LoopInfo is
    /// available but before constructing `LoopNestAnalysis`.
    pub(crate) fn preflight_loop_info(loop_info: &LoopInfo) -> Result<(), ScopReject> {
        if loop_info.loops.len() > MAX_SCOP_FUNCTION_LOOPS {
            return Err(ScopReject::RepresentationLimit);
        }
        Ok(())
    }

    /// Discovers SCoPs using analyses already owned by the MIR pass manager.
    ///
    /// PERF: the loop fixed point may invoke detection more than once. Reusing
    /// cached CFG/dominator/loop/SCEV/alias/range facts avoids rebuilding the
    /// dominator matrix and whole-function dataflow for an analysis-only pass.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_analyses(
        function: &MirFunction,
        cfg: &Cfg,
        dominators: &DominatorTree,
        loop_info: &LoopInfo,
        loop_nest: &LoopNestAnalysis,
        scev: &ScevAnalysis,
        alias: &AliasFacts,
        ranges: &RangeFacts,
    ) -> Self {
        if let Err(reason) = Self::preflight(function) {
            return Self::rejected_function(reason);
        }
        if Self::preflight_loop_info(loop_info).is_err()
            || loop_nest.len() > MAX_SCOP_FUNCTION_LOOPS
        {
            return Self::rejected_function(ScopReject::RepresentationLimit);
        }
        let local_definitions = build_local_definition_index(function);
        // PERF: discovery can inspect several maximal loop regions. Solve
        // whole-function liveness once, then query only the region exit edges
        // instead of rescanning all outside blocks for every candidate.
        let liveness = IntegerPressureAnalysis::new(function, cfg);
        let context = ExtractionContext {
            function,
            cfg,
            dominators,
            loop_info,
            loop_nest,
            scev,
            alias,
            ranges,
            local_definitions: &local_definitions,
            liveness: &liveness,
        };
        let mut analysis = Self {
            regions: Vec::new(),
            rejections: Vec::new(),
            statistics: ScopStatistics::default(),
        };
        let mut discovery_budget = ScopDiscoveryBudget::bounded_default();

        for loop_id in 0..loop_nest.len() {
            if loop_nest.parent(loop_id).is_none() {
                analysis.discover_maximal(&context, loop_id, &mut discovery_budget);
            }
        }
        analysis
    }

    pub(crate) fn regions(&self) -> &[ScopRegion] {
        &self.regions
    }

    pub(crate) fn rejections(&self) -> &[RejectedScop] {
        &self.rejections
    }

    pub(crate) const fn statistics(&self) -> &ScopStatistics {
        &self.statistics
    }

    fn discover_maximal(
        &mut self,
        context: &ExtractionContext<'_>,
        loop_id: LoopId,
        discovery_budget: &mut ScopDiscoveryBudget,
    ) {
        self.statistics.considered += 1;
        match extract_region(context, loop_id, discovery_budget) {
            Ok(region) => {
                self.statistics.accepted += 1;
                self.regions.push(region);
            }
            Err(reason) => {
                self.statistics.record_rejection(reason);
                self.rejections.push(RejectedScop { loop_id, reason });
                for child in context.loop_nest.children(loop_id) {
                    self.discover_maximal(context, *child, discovery_budget);
                }
            }
        }
    }

    fn rejected_function(reason: ScopReject) -> Self {
        let mut statistics = ScopStatistics {
            considered: 1,
            ..ScopStatistics::default()
        };
        statistics.record_rejection(reason);
        Self {
            regions: Vec::new(),
            rejections: Vec::new(),
            statistics,
        }
    }
}

struct ExtractionContext<'a> {
    function: &'a MirFunction,
    cfg: &'a Cfg,
    dominators: &'a DominatorTree,
    loop_info: &'a LoopInfo,
    loop_nest: &'a LoopNestAnalysis,
    scev: &'a ScevAnalysis,
    alias: &'a AliasFacts,
    ranges: &'a RangeFacts,
    local_definitions: &'a [Vec<(BasicBlockId, usize)>],
    liveness: &'a IntegerPressureAnalysis,
}

struct LoopSeed<'a> {
    loop_id: LoopId,
    natural_loop: &'a NaturalLoop,
    preheader: BasicBlockId,
    exit: BasicBlockId,
    iterator: LocalId,
    step: i32,
    comparison: ScopComparison,
    start_point: ProgramPoint,
    start_rvalue: &'a Rvalue,
    guard_point: ProgramPoint,
    guard_statement_range: Range<usize>,
    bound_operand: &'a Operand,
    update_point: ProgramPoint,
    update_rvalue: &'a Rvalue,
    continue_when_true: bool,
}

struct LoopBuild<'a> {
    seed: LoopSeed<'a>,
    start: super::affine_value::AffineCandidate,
    bound: super::affine_value::AffineCandidate,
    update: super::affine_value::AffineCandidate,
}

const SCOP_EXACT_WORK_LIMIT: u64 = 20_000_000;
const MAX_SCOP_FUNCTION_BLOCKS: usize = 512;
const MAX_SCOP_FUNCTION_STATEMENTS: usize = 16_384;
const MAX_SCOP_FUNCTION_LOCALS: usize = 4_096;
const MAX_SCOP_FUNCTION_LOOPS: usize = 128;
const MAX_SCOP_FUNCTION_CFG_EDGES: usize = 4_096;
const MAX_SCOP_FUNCTION_PLACE_NODES: usize = 65_536;
const MAX_SCOP_PLACE_DEPTH: usize = 64;
const MAX_SCOP_REGION_LOOPS: usize = 16;
const MAX_SCOP_REGION_BLOCKS: usize = 128;
const MAX_SCOP_REGION_MIR_STATEMENTS: usize = 2_048;
const MAX_SCOP_SYMBOLS: usize = 32;
const MAX_SCOP_STATEMENTS: usize = 64;
const MAX_SCOP_RAW_ACCESSES: usize = 256;
const MAX_SCOP_DEPENDENCE_ACCESSES: usize = 64;
const MAX_SCOP_BYTE_STRIDE: usize = 1 << 24;
const MAX_SCOP_NOWRAP_CANDIDATES_PER_FUNCTION: usize = 128;

struct ScopDiscoveryBudget {
    remaining_required_no_wrap_candidates: usize,
    remaining_permutation_safety_candidates: usize,
}

impl ScopDiscoveryBudget {
    const fn bounded_default() -> Self {
        Self {
            remaining_required_no_wrap_candidates: MAX_SCOP_NOWRAP_CANDIDATES_PER_FUNCTION,
            remaining_permutation_safety_candidates: MAX_SCOP_NOWRAP_CANDIDATES_PER_FUNCTION,
        }
    }

    fn charge_required_no_wrap_candidate(&mut self) -> Result<(), ScopReject> {
        let Some(remaining) = self.remaining_required_no_wrap_candidates.checked_sub(1) else {
            return Err(ScopReject::RepresentationLimit);
        };
        self.remaining_required_no_wrap_candidates = remaining;
        Ok(())
    }

    fn charge_permutation_safety_candidate(&mut self) -> bool {
        let Some(remaining) = self.remaining_permutation_safety_candidates.checked_sub(1) else {
            return false;
        };
        self.remaining_permutation_safety_candidates = remaining;
        true
    }
}

struct PlaceShapeBudget<'a> {
    nodes: usize,
    stack: Vec<(&'a Place, usize)>,
}

impl<'a> PlaceShapeBudget<'a> {
    fn new() -> Self {
        Self {
            nodes: 0,
            stack: Vec::new(),
        }
    }

    fn charge_nodes(&mut self, count: usize) -> Result<(), ScopReject> {
        let Some(requested) = self.nodes.checked_add(count) else {
            return Err(ScopReject::RepresentationLimit);
        };
        if requested > MAX_SCOP_FUNCTION_PLACE_NODES {
            return Err(ScopReject::RepresentationLimit);
        }
        self.nodes = requested;
        Ok(())
    }

    fn push_place(&mut self, place: &'a Place, depth: usize) -> Result<(), ScopReject> {
        if depth > MAX_SCOP_PLACE_DEPTH {
            return Err(ScopReject::RepresentationLimit);
        }
        self.charge_nodes(1)?;
        self.stack.push((place, depth));
        Ok(())
    }

    fn push_operand(&mut self, operand: &'a Operand, depth: usize) -> Result<(), ScopReject> {
        self.charge_nodes(1)?;
        match operand {
            Operand::Copy(place) | Operand::Move(place) => self.push_place(place, depth),
            Operand::Const(_) => Ok(()),
        }
    }

    fn push_rvalue(&mut self, rvalue: &'a Rvalue) -> Result<(), ScopReject> {
        self.charge_nodes(1)?;
        match rvalue {
            Rvalue::Use(operand) => self.push_operand(operand, 1),
            Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => self.push_operand(arg, 1),
            Rvalue::Binary { lhs, rhs, .. } => {
                self.push_operand(lhs, 1)?;
                self.push_operand(rhs, 1)
            }
            Rvalue::AddressOf(place) | Rvalue::Load(place) => self.push_place(place, 1),
        }
    }

    fn push_statement(&mut self, statement: &'a Statement) -> Result<(), ScopReject> {
        match statement {
            Statement::Assign { place, rvalue } => {
                self.push_place(place, 1)?;
                self.push_rvalue(rvalue)
            }
            Statement::Store { address, value, .. } => {
                self.push_operand(address, 1)?;
                self.push_operand(value, 1)
            }
            Statement::ZeroInit { place, .. } => self.push_place(place, 1),
        }
    }

    fn push_terminator(&mut self, terminator: &'a Terminator) -> Result<(), ScopReject> {
        match terminator {
            Terminator::SwitchBool { discr, .. } => self.push_operand(discr, 1),
            Terminator::SwitchInt { discr, cases, .. } => {
                self.charge_nodes(cases.len())?;
                self.push_operand(discr, 1)
            }
            Terminator::Call {
                args, destination, ..
            } => {
                for argument in args {
                    self.push_operand(argument, 1)?;
                }
                if let Some(destination) = destination {
                    self.push_place(destination, 1)?;
                }
                Ok(())
            }
            Terminator::Return(Some(value)) => self.push_operand(value, 1),
            Terminator::Goto(_) | Terminator::Return(None) | Terminator::Unreachable => Ok(()),
        }
    }

    fn drain(&mut self) -> Result<(), ScopReject> {
        while let Some((place, depth)) = self.stack.pop() {
            if let Place::Index { base, index, .. } = place {
                let child_depth = depth
                    .checked_add(1)
                    .ok_or(ScopReject::RepresentationLimit)?;
                self.push_place(base, child_depth)?;
                self.push_operand(index, child_depth)?;
            }
        }
        Ok(())
    }
}

fn validate_function_place_shape(function: &MirFunction) -> Result<(), ScopReject> {
    let mut budget = PlaceShapeBudget::new();
    for (_, block) in function.blocks.iter() {
        for statement in &block.statements {
            budget.push_statement(statement)?;
        }
        budget.push_terminator(&block.terminator)?;
        // Drain per block so the worklist itself cannot grow with the whole
        // function before the aggregate node cap is enforced.
        budget.drain()?;
    }
    Ok(())
}

fn extract_region(
    context: &ExtractionContext<'_>,
    root_loop: LoopId,
    discovery_budget: &mut ScopDiscoveryBudget,
) -> Result<ScopRegion, ScopReject> {
    let loop_ids = perfect_loop_chain(context.loop_nest, root_loop)?;
    if loop_ids.len() > MAX_SCOP_REGION_LOOPS {
        return Err(ScopReject::RepresentationLimit);
    }
    validate_region_resource_shape(context, root_loop)?;
    validate_loop_topology(context, &loop_ids)?;
    let seeds = discover_loop_seeds(context, &loop_ids)?;
    let root = seeds.first().ok_or(ScopReject::MissingCountedInduction)?;
    if context.ranges.in_state(root.natural_loop.header).is_none() {
        return Err(ScopReject::UnreachableHeader);
    }

    let iterator_locals = seeds
        .iter()
        .map(|seed| seed.iterator)
        .collect::<BTreeSet<_>>();
    let root_blocks = root
        .natural_loop
        .blocks
        .iter()
        .copied()
        .collect::<BTreeSet<_>>();
    validate_scalar_alias_contract(context, &root_blocks)?;
    let symbol_locals = discover_symbols(context, &root_blocks, root.preheader, &iterator_locals)?;
    if symbol_locals.len() > MAX_SCOP_SYMBOLS {
        return Err(ScopReject::RepresentationLimit);
    }
    let space = PresburgerSpace::set(
        region_space_id(context.function, root.natural_loop.header),
        seeds.len(),
        symbol_locals.len(),
        0,
    )
    .map_err(map_presburger_reject)?;
    let symbols = symbol_locals
        .iter()
        .copied()
        .enumerate()
        .map(|(index, local)| ScopSymbol {
            local,
            dimension: Variable::Symbol(index),
        })
        .collect::<Vec<_>>();
    let mut bindings = BTreeMap::new();
    for (depth, seed) in seeds.iter().enumerate() {
        bindings.insert(seed.iterator, Variable::Domain(depth));
    }
    for symbol in &symbols {
        bindings.insert(symbol.local, symbol.dimension);
    }
    let resolver = AffineValueResolver::new(context.function, context.dominators, space, bindings)
        .map_err(map_affine_control_reject)?;
    let mut exact_budget = ExactBudget::new(SCOP_EXACT_WORK_LIMIT);
    let mut builds = Vec::with_capacity(seeds.len());
    for (depth, seed) in seeds.into_iter().enumerate() {
        let start = resolver
            .resolve_rvalue_at(
                seed.start_rvalue,
                seed.start_point.block(),
                seed.start_point.statement_index(),
                &mut exact_budget,
            )
            .map_err(map_affine_control_reject)?;
        let bound = resolver
            .resolve_operand_at(
                seed.bound_operand,
                seed.guard_point.block(),
                seed.guard_point.statement_index(),
                &mut exact_budget,
            )
            .map_err(map_affine_control_reject)?;
        let update = resolver
            .resolve_rvalue_at(
                seed.update_rvalue,
                seed.update_point.block(),
                seed.update_point.statement_index(),
                &mut exact_budget,
            )
            .map_err(map_affine_control_reject)?;
        validate_loop_expression_dimensions(depth, start.expression())?;
        validate_loop_expression_dimensions(depth, bound.expression())?;
        validate_update_expression(depth, seed.step, update.expression())?;
        builds.push(LoopBuild {
            seed,
            start,
            bound,
            update,
        });
    }

    for build in &builds {
        prove_candidate_in_region(
            &builds,
            space,
            &build.start,
            discovery_budget,
            &mut exact_budget,
        )?;
        prove_candidate_in_region(
            &builds,
            space,
            &build.bound,
            discovery_budget,
            &mut exact_budget,
        )?;
        prove_candidate_in_region(
            &builds,
            space,
            &build.update,
            discovery_budget,
            &mut exact_budget,
        )?;
    }

    let (structural, update_ranges) = structural_statements(context.function, &builds)?;
    let body_order = innermost_body_order(context, &builds)?;
    let slice_specs = discover_statement_slices(context, &builds, &structural, &body_order)?;
    let exits = discover_scop_exits(context.function, context.liveness, &root_blocks)?;
    let live_outs = union_exit_live_outs(&exits);
    validate_structural_scalar_uses(
        context.function,
        &structural,
        &slice_specs,
        &iterator_locals,
        &live_outs,
    )?;
    let statements = build_statements(
        context,
        &builds,
        space,
        &resolver,
        slice_specs,
        &iterator_locals,
        &symbol_locals,
        &live_outs,
        discovery_budget,
        &mut exact_budget,
    )?;
    let permutation_control_safety = builds
        .iter()
        .enumerate()
        .map(|(depth, build)| {
            prove_permutation_control_safety(
                &builds,
                space,
                depth,
                build,
                discovery_budget,
                &mut exact_budget,
            )
        })
        .collect::<Vec<_>>();
    let mut loops = Vec::with_capacity(builds.len());
    for (depth, ((build, update_statement_range), permutation_control_safety)) in builds
        .into_iter()
        .zip(update_ranges)
        .zip(permutation_control_safety)
        .enumerate()
    {
        let (start, _) = build.start.into_parts();
        let (bound, _) = build.bound.into_parts();
        loops.push(ScopLoop {
            loop_id: build.seed.loop_id,
            preheader: build.seed.preheader,
            header: build.seed.natural_loop.header,
            latch: build.seed.natural_loop.latch,
            exit: build.seed.exit,
            iterator: build.seed.iterator,
            dimension: Variable::Domain(depth),
            start,
            bound,
            step: build.seed.step,
            comparison: build.seed.comparison,
            start_statement_index: build.seed.start_point.statement_index(),
            guard_statement_index: build.seed.guard_point.statement_index(),
            guard_statement_range: build.seed.guard_statement_range,
            update_statement_range,
            continue_when_true: build.seed.continue_when_true,
            permutation_control_safety,
        });
    }
    let control_tree = build_strict_control_tree(loops.len(), &statements)?;
    let blocks = root_blocks.into_iter().collect::<Vec<_>>();
    Ok(ScopRegion {
        space,
        root_loop,
        loops,
        blocks,
        symbols,
        statements,
        control_tree,
        exits,
        live_outs,
    })
}

fn build_strict_control_tree(
    loop_count: usize,
    statements: &[ScopStatement],
) -> Result<ScopControlTree, ScopReject> {
    let mut tree = ScopControlTree::Sequence {
        children: statements
            .iter()
            .map(|statement| ScopControlTree::Statement(statement.id()))
            .collect(),
    };
    for depth in (0..loop_count).rev() {
        let node = u32::try_from(depth)
            .map(ScopLoopNodeId)
            .map_err(|_| ScopReject::RepresentationLimit)?;
        tree = ScopControlTree::Loop {
            node,
            body: Box::new(tree),
        };
    }
    Ok(tree)
}

fn validate_region_resource_shape(
    context: &ExtractionContext<'_>,
    root_loop: LoopId,
) -> Result<(), ScopReject> {
    let natural_loop = context
        .loop_info
        .loops
        .get(root_loop)
        .ok_or(ScopReject::ResidualCycle)?;
    if natural_loop.blocks.len() > MAX_SCOP_REGION_BLOCKS {
        return Err(ScopReject::RepresentationLimit);
    }
    let statement_count = natural_loop
        .blocks
        .iter()
        .try_fold(0_usize, |count, block_id| {
            let block = context.function.blocks.get(*block_id)?;
            count.checked_add(block.statements.len())
        })
        .ok_or(ScopReject::RepresentationLimit)?;
    if statement_count > MAX_SCOP_REGION_MIR_STATEMENTS {
        return Err(ScopReject::RepresentationLimit);
    }
    Ok(())
}

fn region_space_id(function: &MirFunction, header: BasicBlockId) -> SpaceId {
    let function_bits = u64::from(function.symbol.raw());
    let header_bits = u64::from(header.raw());
    SpaceId::new((function_bits << 32) | header_bits)
}

fn perfect_loop_chain(
    nest: &LoopNestAnalysis,
    root_loop: LoopId,
) -> Result<Vec<LoopId>, ScopReject> {
    let mut chain = Vec::new();
    let mut current = root_loop;
    loop {
        chain.push(current);
        match nest.children(current) {
            [] => return Ok(chain),
            [child] => current = *child,
            _ => return Err(ScopReject::NonPerfectNest),
        }
    }
}

fn validate_loop_topology(
    context: &ExtractionContext<'_>,
    loop_ids: &[LoopId],
) -> Result<(), ScopReject> {
    let region_ids = loop_ids.iter().copied().collect::<BTreeSet<_>>();
    for loop_id in loop_ids {
        let natural_loop = context
            .loop_info
            .loops
            .get(*loop_id)
            .ok_or(ScopReject::ResidualCycle)?;
        if context
            .loop_nest
            .loops_for_header(natural_loop.header)
            .len()
            != 1
        {
            return Err(ScopReject::DuplicateLoopHeader);
        }
        let blocks = natural_loop.blocks.iter().copied().collect::<BTreeSet<_>>();
        let inside_predecessors = context
            .cfg
            .predecessors(natural_loop.header)
            .iter()
            .filter(|predecessor| blocks.contains(predecessor))
            .count();
        if inside_predecessors != 1 {
            return Err(ScopReject::DuplicateLoopHeader);
        }
        for (candidate_id, candidate) in context.loop_info.loops.iter().enumerate() {
            if region_ids.contains(&candidate_id) {
                continue;
            }
            let candidate_blocks = candidate.blocks.iter().copied().collect::<BTreeSet<_>>();
            let overlap = blocks.intersection(&candidate_blocks).next().is_some();
            if overlap
                && !blocks.is_subset(&candidate_blocks)
                && !candidate_blocks.is_subset(&blocks)
            {
                return Err(ScopReject::OverlappingLoop);
            }
        }
    }
    Ok(())
}

fn discover_loop_seeds<'a>(
    context: &ExtractionContext<'a>,
    loop_ids: &[LoopId],
) -> Result<Vec<LoopSeed<'a>>, ScopReject> {
    let mut seeds = Vec::with_capacity(loop_ids.len());
    let selected_headers = loop_ids
        .iter()
        .filter_map(|loop_id| context.loop_info.loops.get(*loop_id))
        .map(|natural_loop| natural_loop.header)
        .collect::<BTreeSet<_>>();
    for loop_id in loop_ids {
        let natural_loop = context
            .loop_info
            .loops
            .get(*loop_id)
            .ok_or(ScopReject::ResidualCycle)?;
        let preheader = unique_goto_preheader(context.function, context.cfg, natural_loop)
            .ok_or(ScopReject::MissingGotoPreheader)?;
        let latch = context
            .function
            .blocks
            .get(natural_loop.latch)
            .ok_or(ScopReject::ResidualCycle)?;
        if !matches!(latch.terminator, Terminator::Goto(target) if target == natural_loop.header) {
            return if matches!(latch.terminator, Terminator::Call { .. }) {
                Err(ScopReject::Call)
            } else {
                Err(ScopReject::NonGotoLatch)
            };
        }

        let loop_blocks = natural_loop.blocks.iter().copied().collect::<BTreeSet<_>>();
        let mut exit_edges = Vec::new();
        for block in &natural_loop.blocks {
            for successor in context.cfg.successors(*block) {
                if !loop_blocks.contains(successor) {
                    exit_edges.push((*block, *successor));
                }
            }
        }
        if exit_edges.len() != 1 {
            return Err(ScopReject::MultipleLoopExits);
        }
        let (exit_source, exit) = exit_edges[0];
        if exit_source != natural_loop.header {
            return Err(ScopReject::UnsupportedInternalControl);
        }
        if context
            .cfg
            .predecessors(exit)
            .iter()
            .any(|predecessor| !loop_blocks.contains(predecessor))
        {
            return Err(ScopReject::NonDedicatedExit);
        }

        let header = context
            .function
            .blocks
            .get(natural_loop.header)
            .ok_or(ScopReject::ResidualCycle)?;
        let Terminator::SwitchBool {
            discr,
            false_target,
            true_target,
        } = &header.terminator
        else {
            return Err(ScopReject::NonAffineControl);
        };
        let (continue_when_true, continue_target) = match (
            loop_blocks.contains(true_target),
            loop_blocks.contains(false_target),
        ) {
            (true, false) => (true, *true_target),
            (false, true) => (false, *false_target),
            _ => return Err(ScopReject::MultipleLoopExits),
        };
        if context.cfg.successors(natural_loop.header).len() != 2 {
            return Err(ScopReject::NonAffineControl);
        }
        let (guard_index, guard_statement_range, guard_op, guard_lhs, guard_rhs) =
            direct_comparison_for_discriminant(header, discr)?;
        let guard_op = if continue_when_true {
            guard_op
        } else {
            negate_comparison(guard_op).ok_or(ScopReject::NonAffineControl)?
        };

        let mut matches = Vec::new();
        for add_rec in context
            .scev
            .loop_add_recs(natural_loop.header, natural_loop.latch)
        {
            if let Some((comparison, bound)) =
                normalize_guard(add_rec.local, guard_op, guard_lhs, guard_rhs)
            {
                matches.push((add_rec, comparison, bound));
            }
        }
        let [(add_rec, comparison, bound_operand)] = matches.as_slice() else {
            return if matches.is_empty() {
                Err(ScopReject::MissingCountedInduction)
            } else {
                Err(ScopReject::AmbiguousCountedInduction)
            };
        };
        validate_monotone_guard(add_rec.step, *comparison)?;
        let (start_index, start_rvalue) =
            direct_start_definition(context.function, preheader, add_rec)?;
        let (update_index, update_rvalue) =
            direct_update_definition(context.function, natural_loop, add_rec)?;
        if update_index + 1 != latch.statements.len() {
            return Err(ScopReject::UnsupportedInductionUpdate);
        }

        // Every non-header branch would be an affine-if or residual control
        // region. PPoly-3's first strict slice rejects it rather than attaching
        // an over-approximated predicate domain.
        for block_id in &natural_loop.blocks {
            let block = context
                .function
                .blocks
                .get(*block_id)
                .ok_or(ScopReject::ResidualCycle)?;
            match &block.terminator {
                Terminator::Goto(_) => {}
                Terminator::SwitchBool { .. } if selected_headers.contains(block_id) => {}
                Terminator::Call { .. } => return Err(ScopReject::Call),
                Terminator::SwitchBool { .. }
                | Terminator::SwitchInt { .. }
                | Terminator::Return(_)
                | Terminator::Unreachable => {
                    return Err(ScopReject::UnsupportedInternalControl);
                }
            }
        }

        // The continue edge must enter the unique linear body path. Its exact
        // target is checked later when the innermost schedule is enumerated.
        if !loop_blocks.contains(&continue_target) {
            return Err(ScopReject::NonAffineControl);
        }
        seeds.push(LoopSeed {
            loop_id: *loop_id,
            natural_loop,
            preheader,
            exit,
            iterator: add_rec.local,
            step: add_rec.step,
            comparison: *comparison,
            start_point: ProgramPoint::new(preheader, start_index),
            start_rvalue,
            guard_point: ProgramPoint::new(natural_loop.header, guard_index),
            guard_statement_range,
            bound_operand,
            update_point: ProgramPoint::new(natural_loop.latch, update_index),
            update_rvalue,
            continue_when_true,
        });
    }
    for pair in seeds.windows(2) {
        let [outer, inner] = pair else {
            return Err(ScopReject::NonPerfectNest);
        };
        if inner.preheader == outer.natural_loop.header
            || !outer.natural_loop.blocks.contains(&inner.preheader)
            || inner.exit != outer.natural_loop.latch
        {
            return Err(ScopReject::NonPerfectNest);
        }
    }
    Ok(seeds)
}

fn direct_comparison_for_discriminant<'a>(
    block: &'a crate::mir::BasicBlock,
    discr: &Operand,
) -> Result<(usize, Range<usize>, MirBinaryOp, &'a Operand, &'a Operand), ScopReject> {
    let Operand::Copy(place) = discr else {
        return if matches!(discr, Operand::Move(_)) {
            Err(ScopReject::MoveOperand)
        } else {
            Err(ScopReject::NonAffineControl)
        };
    };
    let Place::Local(discriminant) = place.as_ref() else {
        return Err(ScopReject::NonAffineControl);
    };
    let mut current = *discriminant;
    let mut use_index = block.statements.len();
    let mut visited = BTreeSet::new();

    loop {
        if !visited.insert(current) {
            return Err(ScopReject::NonAffineControl);
        }
        let mut definition = None;
        for (index, statement) in block.statements.iter().take(use_index).enumerate() {
            let Statement::Assign {
                place: Place::Local(destination),
                rvalue,
            } = statement
            else {
                continue;
            };
            if *destination == current {
                if definition.is_some() {
                    return Err(ScopReject::NonAffineControl);
                }
                definition = Some((index, rvalue));
            }
        }
        let Some((definition_index, rvalue)) = definition else {
            return Err(ScopReject::NonAffineControl);
        };
        match rvalue {
            Rvalue::Binary {
                op,
                lhs,
                rhs,
                ty: ScalarType::I32,
            } if matches!(
                op,
                MirBinaryOp::Lt | MirBinaryOp::Le | MirBinaryOp::Gt | MirBinaryOp::Ge
            ) =>
            {
                if !block.statements[definition_index + 1..]
                    .iter()
                    .all(is_pure_scalar_copy)
                {
                    return Err(ScopReject::NonAffineControl);
                }
                // Copy propagation can redirect the terminator to the compare
                // while leaving an unused `%tmp = copy %cmp` behind. Accept
                // only a pure scalar-copy suffix and mark all of it structural;
                // the later structural-use check still rejects any destination
                // that remains observable in the body or after the region.
                return Ok((
                    definition_index,
                    definition_index..block.statements.len(),
                    *op,
                    lhs,
                    rhs,
                ));
            }
            Rvalue::Use(Operand::Copy(source)) => {
                let Place::Local(source) = source.as_ref() else {
                    return Err(ScopReject::NonAffineControl);
                };
                current = *source;
                use_index = definition_index;
            }
            Rvalue::Use(Operand::Move(_)) => return Err(ScopReject::MoveOperand),
            _ => return Err(ScopReject::NonAffineControl),
        }
    }
}

fn is_pure_scalar_copy(statement: &Statement) -> bool {
    matches!(
        statement,
        Statement::Assign {
            place: Place::Local(_),
            rvalue: Rvalue::Use(Operand::Copy(source)),
        } if matches!(source.as_ref(), Place::Local(_))
    )
}

fn negate_comparison(op: MirBinaryOp) -> Option<MirBinaryOp> {
    match op {
        MirBinaryOp::Lt => Some(MirBinaryOp::Ge),
        MirBinaryOp::Le => Some(MirBinaryOp::Gt),
        MirBinaryOp::Gt => Some(MirBinaryOp::Le),
        MirBinaryOp::Ge => Some(MirBinaryOp::Lt),
        _ => None,
    }
}

fn swap_comparison(op: MirBinaryOp) -> Option<MirBinaryOp> {
    match op {
        MirBinaryOp::Lt => Some(MirBinaryOp::Gt),
        MirBinaryOp::Le => Some(MirBinaryOp::Ge),
        MirBinaryOp::Gt => Some(MirBinaryOp::Lt),
        MirBinaryOp::Ge => Some(MirBinaryOp::Le),
        _ => None,
    }
}

fn comparison_kind(op: MirBinaryOp) -> Option<ScopComparison> {
    match op {
        MirBinaryOp::Lt => Some(ScopComparison::LessThan),
        MirBinaryOp::Le => Some(ScopComparison::LessEqual),
        MirBinaryOp::Gt => Some(ScopComparison::GreaterThan),
        MirBinaryOp::Ge => Some(ScopComparison::GreaterEqual),
        _ => None,
    }
}

fn normalize_guard<'a>(
    iterator: LocalId,
    op: MirBinaryOp,
    lhs: &'a Operand,
    rhs: &'a Operand,
) -> Option<(ScopComparison, &'a Operand)> {
    if operand_is_exact_local(lhs, iterator) {
        return Some((comparison_kind(op)?, rhs));
    }
    if operand_is_exact_local(rhs, iterator) {
        return Some((comparison_kind(swap_comparison(op)?)?, lhs));
    }
    None
}

fn validate_monotone_guard(step: i32, comparison: ScopComparison) -> Result<(), ScopReject> {
    match (step.cmp(&0), comparison) {
        (std::cmp::Ordering::Greater, ScopComparison::LessThan | ScopComparison::LessEqual)
        | (std::cmp::Ordering::Less, ScopComparison::GreaterThan | ScopComparison::GreaterEqual) => {
            Ok(())
        }
        _ => Err(ScopReject::NonMonotoneGuard),
    }
}

fn direct_start_definition<'a>(
    function: &'a MirFunction,
    preheader: BasicBlockId,
    add_rec: &ScevAddRec,
) -> Result<(usize, &'a Rvalue), ScopReject> {
    let block = function
        .blocks
        .get(preheader)
        .ok_or(ScopReject::MissingGotoPreheader)?;
    let mut found = None;
    for (index, statement) in block.statements.iter().enumerate() {
        if let Statement::Assign {
            place: Place::Local(local),
            rvalue,
        } = statement
        {
            if *local == add_rec.local {
                if found.is_some() {
                    return Err(ScopReject::UnsupportedInductionUpdate);
                }
                found = Some((index, rvalue));
            }
        }
    }
    let result = found.ok_or(ScopReject::UnsupportedInductionUpdate)?;
    match (&add_rec.start, result.1) {
        (ScevValue::ConstI32(expected), Rvalue::Use(Operand::Const(ConstValue::I32(actual))))
            if expected == actual =>
        {
            Ok(result)
        }
        (ScevValue::Local(expected), Rvalue::Use(Operand::Copy(place)))
            if place.as_ref() == &Place::Local(*expected) =>
        {
            Ok(result)
        }
        (ScevValue::Unknown, _) | (ScevValue::ConstI32(_), _) | (ScevValue::Local(_), _) => {
            Err(ScopReject::NonAffineControl)
        }
    }
}

fn direct_update_definition<'a>(
    function: &'a MirFunction,
    natural_loop: &NaturalLoop,
    add_rec: &ScevAddRec,
) -> Result<(usize, &'a Rvalue), ScopReject> {
    let latch = function
        .blocks
        .get(natural_loop.latch)
        .ok_or(ScopReject::ResidualCycle)?;
    let mut found = None;
    for (index, statement) in latch.statements.iter().enumerate() {
        let Statement::Assign {
            place: Place::Local(local),
            rvalue,
        } = statement
        else {
            continue;
        };
        if *local != add_rec.local {
            continue;
        }
        let delayed_copy = matches!(rvalue, Rvalue::Use(Operand::Copy(place)) if matches!(place.as_ref(), Place::Local(_)));
        if found.is_some() || (direct_step(*local, rvalue) != Some(add_rec.step) && !delayed_copy) {
            return Err(ScopReject::UnsupportedInductionUpdate);
        }
        found = Some((index, rvalue));
    }
    found.ok_or(ScopReject::UnsupportedInductionUpdate)
}

fn direct_step(local: LocalId, rvalue: &Rvalue) -> Option<i32> {
    let Rvalue::Binary {
        op,
        lhs,
        rhs,
        ty: ScalarType::I32,
    } = rvalue
    else {
        return None;
    };
    match op {
        MirBinaryOp::Add if operand_is_exact_local(lhs, local) => const_i32(rhs),
        MirBinaryOp::Add if operand_is_exact_local(rhs, local) => const_i32(lhs),
        MirBinaryOp::Sub if operand_is_exact_local(lhs, local) => {
            const_i32(rhs).and_then(i32::checked_neg)
        }
        _ => None,
    }
}

fn const_i32(operand: &Operand) -> Option<i32> {
    match operand {
        Operand::Const(ConstValue::I32(value)) => Some(*value),
        Operand::Const(ConstValue::F32(_)) | Operand::Copy(_) | Operand::Move(_) => None,
    }
}

fn operand_is_exact_local(operand: &Operand, local: LocalId) -> bool {
    matches!(operand, Operand::Copy(place) if place.as_ref() == &Place::Local(local))
}

fn discover_symbols(
    context: &ExtractionContext<'_>,
    region_blocks: &BTreeSet<BasicBlockId>,
    root_preheader: BasicBlockId,
    iterators: &BTreeSet<LocalId>,
) -> Result<Vec<LocalId>, ScopReject> {
    let mut used = BTreeSet::new();
    let mut defined_in_region = BTreeSet::new();
    for block_id in region_blocks {
        let block = context
            .function
            .blocks
            .get(*block_id)
            .ok_or(ScopReject::ResidualCycle)?;
        for statement in &block.statements {
            visit_statement_use_locals(statement, &mut |local| {
                used.insert(local);
            });
            if let Statement::Assign {
                place: Place::Local(local),
                ..
            }
            | Statement::ZeroInit {
                place: Place::Local(local),
                ..
            } = statement
            {
                defined_in_region.insert(*local);
            }
        }
        visit_terminator_use_locals(&block.terminator, &mut |local| {
            used.insert(local);
        });
    }

    let mut symbols = Vec::new();
    for local in used {
        if iterators.contains(&local) || defined_in_region.contains(&local) {
            continue;
        }
        let declaration = context
            .function
            .locals
            .get(local)
            .ok_or(ScopReject::UnstableSymbol)?;
        if declaration.object.is_some() || declaration.ty != MirType::I32 {
            continue;
        }
        if declaration.kind != LocalKind::Param {
            let definitions = context
                .local_definitions
                .get(local.raw() as usize)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let [(block, statement_index)] = definitions else {
                return Err(ScopReject::UnstableSymbol);
            };
            if *block == root_preheader {
                if local_used_before_statement(
                    context.function,
                    root_preheader,
                    local,
                    *statement_index,
                )? {
                    return Err(ScopReject::UnstableSymbol);
                }
            } else if !context.dominators.dominates(*block, root_preheader) {
                return Err(ScopReject::UnstableSymbol);
            }
        }
        symbols.push(local);
    }
    symbols.sort_by_key(|local| local.raw());
    Ok(symbols)
}

fn validate_scalar_alias_contract(
    context: &ExtractionContext<'_>,
    region_blocks: &BTreeSet<BasicBlockId>,
) -> Result<(), ScopReject> {
    let mut referenced = BTreeSet::new();
    for block_id in region_blocks {
        let block = context
            .function
            .blocks
            .get(*block_id)
            .ok_or(ScopReject::ResidualCycle)?;
        for statement in &block.statements {
            visit_statement_use_locals(statement, &mut |local| {
                referenced.insert(local);
            });
            if let Statement::Assign {
                place: Place::Local(local),
                ..
            }
            | Statement::ZeroInit {
                place: Place::Local(local),
                ..
            } = statement
            {
                referenced.insert(*local);
            }
        }
        visit_terminator_use_locals(&block.terminator, &mut |local| {
            referenced.insert(local);
        });
    }

    for local in referenced {
        let declaration = context
            .function
            .locals
            .get(local)
            .ok_or(ScopReject::UnknownMemoryBase)?;
        if declaration.object.is_none()
            && matches!(declaration.ty, MirType::I32 | MirType::F32)
            && context.alias.place_base(&Place::Local(local)) != MemoryBase::Local(local.raw())
        {
            // An address-taken scalar can be observed or modified through a
            // dereference not represented by direct LocalId liveness. Until
            // the SCoP model carries indirect scalar effects, it is not a
            // schedulable scalar value.
            return Err(ScopReject::AddressTaken);
        }
    }
    Ok(())
}

fn build_local_definition_index(function: &MirFunction) -> Vec<Vec<(BasicBlockId, usize)>> {
    let mut definitions = vec![Vec::new(); function.locals.len()];
    for (block_id, block) in function.blocks.iter() {
        for (statement_index, statement) in block.statements.iter().enumerate() {
            let destination = match statement {
                Statement::Assign {
                    place: Place::Local(destination),
                    ..
                }
                | Statement::ZeroInit {
                    place: Place::Local(destination),
                    ..
                } => Some(*destination),
                Statement::Assign { .. } | Statement::Store { .. } | Statement::ZeroInit { .. } => {
                    None
                }
            };
            if let Some(per_local) =
                destination.and_then(|local| definitions.get_mut(local.raw() as usize))
            {
                per_local.push((block_id, statement_index));
            }
        }
        if let Terminator::Call {
            destination: Some(Place::Local(destination)),
            ..
        } = &block.terminator
        {
            if let Some(per_local) = definitions.get_mut(destination.raw() as usize) {
                per_local.push((block_id, block.statements.len()));
            }
        }
    }
    definitions
}

fn local_used_before_statement(
    function: &MirFunction,
    block: BasicBlockId,
    local: LocalId,
    statement_index: usize,
) -> Result<bool, ScopReject> {
    let body = function
        .blocks
        .get(block)
        .ok_or(ScopReject::UnstableSymbol)?;
    for statement in body.statements.iter().take(statement_index) {
        let mut used = false;
        visit_statement_use_locals(statement, &mut |candidate| used |= candidate == local);
        if used {
            return Ok(true);
        }
    }
    Ok(false)
}

fn validate_loop_expression_dimensions(
    loop_depth: usize,
    expression: &LinearExpr,
) -> Result<(), ScopReject> {
    for (variable, _) in expression.terms() {
        match variable {
            Variable::Domain(index) if index < loop_depth => {}
            Variable::Symbol(_) => {}
            Variable::Domain(_) | Variable::Range(_) | Variable::Local(_) => {
                return Err(ScopReject::NonAffineControl);
            }
        }
    }
    Ok(())
}

fn validate_update_expression(
    loop_depth: usize,
    step: i32,
    expression: &LinearExpr,
) -> Result<(), ScopReject> {
    if expression.constant_term() != &ExactInt::from_i128(i128::from(step))
        || expression.coefficient(Variable::Domain(loop_depth)) != Some(&ExactInt::ONE)
    {
        return Err(ScopReject::UnsupportedInductionUpdate);
    }
    for (variable, _) in expression.terms() {
        if variable != Variable::Domain(loop_depth) {
            return Err(ScopReject::UnsupportedInductionUpdate);
        }
    }
    Ok(())
}

fn prove_candidate_in_region(
    builds: &[LoopBuild<'_>],
    space: PresburgerSpace,
    candidate: &super::affine_value::AffineCandidate,
    discovery_budget: &mut ScopDiscoveryBudget,
    budget: &mut ExactBudget,
) -> Result<(), ScopReject> {
    if !candidate.no_wrap_obligations().is_empty() {
        // PERF: NoWrap uses a bounded exact solver per affine candidate. This
        // function-wide quota bounds the aggregate solver work when rejected
        // outer regions are retried as child SCoPs.
        discovery_budget.charge_required_no_wrap_candidate()?;
    }
    let mut reach_domains = ReachDomainMap::new();
    for obligation in candidate.no_wrap_obligations() {
        let point = obligation.point();
        if reach_domains.contains_key(&point) {
            continue;
        }
        let active_depth = point_active_depth(point, builds)?;
        validate_point_expression_depth(active_depth, obligation.result())?;
        let domain = build_iteration_domain(builds, space, active_depth, budget)?;
        reach_domains.insert(point, domain);
    }
    prove_candidate_no_wrap(
        candidate,
        &reach_domains,
        NoWrapProofLimits::bounded_default(),
    )
    .map_err(map_no_wrap_reject)
}

fn prove_permutation_control_safety(
    builds: &[LoopBuild<'_>],
    space: PresburgerSpace,
    depth: usize,
    build: &LoopBuild<'_>,
    discovery_budget: &mut ScopDiscoveryBudget,
    budget: &mut ExactBudget,
) -> PermutationControlSafety {
    if build.update.no_wrap_obligations().is_empty() {
        return PermutationControlSafety::Proven;
    }
    if !discovery_budget.charge_permutation_safety_candidate() {
        return PermutationControlSafety::Incomplete;
    }

    let mut reach_domains = ReachDomainMap::new();
    for obligation in build.update.no_wrap_obligations() {
        if obligation.result().terms().any(|(variable, _)| {
            !matches!(variable, Variable::Symbol(_)) && variable != Variable::Domain(depth)
        }) {
            return PermutationControlSafety::Incomplete;
        }
        if reach_domains.contains_key(&obligation.point()) {
            continue;
        }
        let Ok(domain) = build_standalone_loop_domain(builds, space, depth, budget) else {
            return PermutationControlSafety::Incomplete;
        };
        reach_domains.insert(obligation.point(), domain);
    }

    match prove_candidate_no_wrap(
        &build.update,
        &reach_domains,
        NoWrapProofLimits::bounded_default(),
    ) {
        Ok(()) => PermutationControlSafety::Proven,
        Err(NoWrapReject::PossibleWrap { .. }) => PermutationControlSafety::PossibleWrap,
        Err(
            NoWrapReject::MissingReachDomain { .. }
            | NoWrapReject::SpaceMismatch { .. }
            | NoWrapReject::UnsupportedDimension { .. }
            | NoWrapReject::SolverUnknown { .. },
        ) => PermutationControlSafety::Incomplete,
    }
}

/// Builds the exact reach-domain of one loop as an independent rectangular
/// control bundle. Other loop dimensions remain bounded i32 variables but do
/// not contribute reach predicates. This is deliberately stronger than the
/// original nested reach-domain used during SCoP extraction.
fn build_standalone_loop_domain(
    builds: &[LoopBuild<'_>],
    space: PresburgerSpace,
    depth: usize,
    budget: &mut ExactBudget,
) -> Result<IntegerSet, ScopReject> {
    let build = builds
        .get(depth)
        .ok_or(ScopReject::MissingExactReachDomain)?;
    let mut constraints = Vec::new();
    for symbol_index in 0..space.symbol_dimensions() {
        push_i32_bounds(
            space,
            Variable::Symbol(symbol_index),
            &mut constraints,
            budget,
        )?;
    }
    for domain_index in 0..space.domain_dimensions() {
        let variable = Variable::Domain(domain_index);
        push_i32_bounds(space, variable, &mut constraints, budget)?;
        if domain_index == depth {
            push_loop_body_constraints(space, variable, build, &mut constraints, budget)?;
        }
    }
    let conjunct = Conjunct::new(space, constraints, budget).map_err(map_presburger_reject)?;
    IntegerSet::new(space, vec![conjunct], budget).map_err(map_presburger_reject)
}

fn point_active_depth(point: ProgramPoint, builds: &[LoopBuild<'_>]) -> Result<usize, ScopReject> {
    for (depth, build) in builds.iter().enumerate() {
        if point.block() == build.seed.preheader {
            return Ok(depth);
        }
    }
    for (depth, build) in builds.iter().enumerate() {
        if point.block() == build.seed.natural_loop.header {
            // Header-side affine arithmetic must be invariant in the current
            // iterator. Its exact projected reach-domain is the surrounding
            // loops' body domain; the current guard predicate is not available
            // before the operation.
            return Ok(depth);
        }
    }
    let active_depth = builds
        .iter()
        .take_while(|build| build.seed.natural_loop.blocks.contains(&point.block()))
        .count();
    if active_depth != 0 {
        Ok(active_depth)
    } else {
        Err(ScopReject::MissingExactReachDomain)
    }
}

fn validate_point_expression_depth(
    active_depth: usize,
    expression: &LinearExpr,
) -> Result<(), ScopReject> {
    for (variable, _) in expression.terms() {
        match variable {
            Variable::Domain(index) if index < active_depth => {}
            Variable::Symbol(_) => {}
            Variable::Domain(_) | Variable::Range(_) | Variable::Local(_) => {
                return Err(ScopReject::MissingExactReachDomain);
            }
        }
    }
    Ok(())
}

fn build_iteration_domain(
    builds: &[LoopBuild<'_>],
    space: PresburgerSpace,
    active_depth: usize,
    budget: &mut ExactBudget,
) -> Result<IntegerSet, ScopReject> {
    let mut constraints = Vec::new();
    for symbol_index in 0..space.symbol_dimensions() {
        push_i32_bounds(
            space,
            Variable::Symbol(symbol_index),
            &mut constraints,
            budget,
        )?;
    }
    for domain_index in 0..space.domain_dimensions() {
        let variable = Variable::Domain(domain_index);
        push_i32_bounds(space, variable, &mut constraints, budget)?;
        if domain_index < active_depth {
            push_loop_body_constraints(
                space,
                variable,
                &builds[domain_index],
                &mut constraints,
                budget,
            )?;
        } else {
            constraints.push(
                Constraint::eq_zero(
                    LinearExpr::from_variable(space, variable, budget)
                        .map_err(map_presburger_reject)?,
                    budget,
                )
                .map_err(map_presburger_reject)?,
            );
        }
    }
    let conjunct = Conjunct::new(space, constraints, budget).map_err(map_presburger_reject)?;
    IntegerSet::new(space, vec![conjunct], budget).map_err(map_presburger_reject)
}

fn push_i32_bounds(
    space: PresburgerSpace,
    variable: Variable,
    constraints: &mut Vec<Constraint>,
    budget: &mut ExactBudget,
) -> Result<(), ScopReject> {
    let value =
        LinearExpr::from_variable(space, variable, budget).map_err(map_presburger_reject)?;
    let lower = LinearExpr::from_constant(space, ExactInt::from_i128(i128::from(i32::MIN)))
        .sub(&value, budget)
        .map_err(map_presburger_reject)?;
    constraints.push(Constraint::le_zero(lower, budget).map_err(map_presburger_reject)?);
    let value =
        LinearExpr::from_variable(space, variable, budget).map_err(map_presburger_reject)?;
    let upper = value
        .sub(
            &LinearExpr::from_constant(space, ExactInt::from_i128(i128::from(i32::MAX))),
            budget,
        )
        .map_err(map_presburger_reject)?;
    constraints.push(Constraint::le_zero(upper, budget).map_err(map_presburger_reject)?);
    Ok(())
}

fn push_loop_body_constraints(
    space: PresburgerSpace,
    variable: Variable,
    build: &LoopBuild<'_>,
    constraints: &mut Vec<Constraint>,
    budget: &mut ExactBudget,
) -> Result<(), ScopReject> {
    let value =
        LinearExpr::from_variable(space, variable, budget).map_err(map_presburger_reject)?;
    let start = build
        .start
        .expression()
        .lift_locals(space, budget)
        .map_err(map_presburger_reject)?;
    let direction = if build.seed.step > 0 {
        start.sub(&value, budget)
    } else {
        value.sub(&start, budget)
    }
    .map_err(map_presburger_reject)?;
    constraints.push(Constraint::le_zero(direction, budget).map_err(map_presburger_reject)?);

    let value =
        LinearExpr::from_variable(space, variable, budget).map_err(map_presburger_reject)?;
    let start = build
        .start
        .expression()
        .lift_locals(space, budget)
        .map_err(map_presburger_reject)?;
    let congruence = value.sub(&start, budget).map_err(map_presburger_reject)?;
    let modulus = ExactInt::from_i128(i128::from(build.seed.step).abs());
    constraints
        .push(Constraint::congruence(congruence, modulus, budget).map_err(map_presburger_reject)?);

    let value =
        LinearExpr::from_variable(space, variable, budget).map_err(map_presburger_reject)?;
    let bound = build
        .bound
        .expression()
        .lift_locals(space, budget)
        .map_err(map_presburger_reject)?;
    let predicate = match build.seed.comparison {
        ScopComparison::LessThan => value.sub(&bound, budget).and_then(|expression| {
            expression.add(&LinearExpr::from_constant(space, ExactInt::ONE), budget)
        }),
        ScopComparison::LessEqual => value.sub(&bound, budget),
        ScopComparison::GreaterThan => bound.sub(&value, budget).and_then(|expression| {
            expression.add(&LinearExpr::from_constant(space, ExactInt::ONE), budget)
        }),
        ScopComparison::GreaterEqual => bound.sub(&value, budget),
    }
    .map_err(map_presburger_reject)?;
    constraints.push(Constraint::le_zero(predicate, budget).map_err(map_presburger_reject)?);
    Ok(())
}

fn map_affine_control_reject(error: AffineReject) -> ScopReject {
    match error {
        AffineReject::Presburger(_) => ScopReject::RepresentationLimit,
        AffineReject::MoveOperand => ScopReject::MoveOperand,
        AffineReject::AddressValue => ScopReject::AddressTaken,
        AffineReject::UnsupportedPlace | AffineReject::MemoryRead => ScopReject::NonAffineControl,
        AffineReject::UnknownLocal { .. }
        | AffineReject::NonScalarI32Local { .. }
        | AffineReject::FloatingPointConstant
        | AffineReject::UnsupportedUnary
        | AffineReject::UnsupportedBinary { .. }
        | AffineReject::NonIntegerBinary { .. }
        | AffineReject::NonConstantProduct
        | AffineReject::NonIdentityCast { .. }
        | AffineReject::MissingDefinition { .. }
        | AffineReject::MultipleDefinitions { .. }
        | AffineReject::UnsupportedDefinition { .. }
        | AffineReject::DefinitionDoesNotDominate { .. }
        | AffineReject::DefinitionAfterUse { .. }
        | AffineReject::CyclicDefinition { .. }
        | AffineReject::ResolutionDepthExceeded { .. }
        | AffineReject::NoWrapObligationLimitExceeded { .. }
        | AffineReject::InvalidProgramPoint { .. } => ScopReject::NonAffineControl,
    }
}

fn map_affine_access_reject(error: AffineReject) -> ScopReject {
    match error {
        AffineReject::MoveOperand => ScopReject::MoveOperand,
        AffineReject::AddressValue => ScopReject::AddressTaken,
        AffineReject::Presburger(_) => ScopReject::RepresentationLimit,
        _ => ScopReject::NonAffineAccess,
    }
}

fn map_no_wrap_reject(error: NoWrapReject) -> ScopReject {
    match error {
        NoWrapReject::PossibleWrap { .. } => ScopReject::PossibleI32Wrap,
        NoWrapReject::SolverUnknown { .. } => ScopReject::SolverUnknown,
        NoWrapReject::MissingReachDomain { .. }
        | NoWrapReject::SpaceMismatch { .. }
        | NoWrapReject::UnsupportedDimension { .. } => ScopReject::MissingExactReachDomain,
    }
}

fn map_presburger_reject(_error: PresburgerError) -> ScopReject {
    ScopReject::RepresentationLimit
}

fn structural_statements(
    function: &MirFunction,
    builds: &[LoopBuild<'_>],
) -> Result<(BTreeSet<(BasicBlockId, usize)>, Vec<Range<usize>>), ScopReject> {
    let mut structural = BTreeSet::new();
    let mut update_ranges = Vec::with_capacity(builds.len());
    for build in builds {
        structural.insert((
            build.seed.start_point.block(),
            build.seed.start_point.statement_index(),
        ));
        structural.insert((
            build.seed.guard_point.block(),
            build.seed.guard_point.statement_index(),
        ));
        structural.extend(
            build
                .seed
                .guard_statement_range
                .clone()
                .map(|index| (build.seed.guard_point.block(), index)),
        );
        structural.insert((
            build.seed.update_point.block(),
            build.seed.update_point.statement_index(),
        ));
        for candidate in [&build.start, &build.bound, &build.update] {
            for obligation in candidate.no_wrap_obligations() {
                structural.insert((
                    obligation.point().block(),
                    obligation.point().statement_index(),
                ));
            }
        }
        update_ranges.push(mark_update_definition_slice(
            function,
            build,
            &mut structural,
        )?);
    }
    Ok((structural, update_ranges))
}

fn mark_update_definition_slice(
    function: &MirFunction,
    build: &LoopBuild<'_>,
    structural: &mut BTreeSet<(BasicBlockId, usize)>,
) -> Result<Range<usize>, ScopReject> {
    let block_id = build.seed.update_point.block();
    if !build.seed.natural_loop.blocks.contains(&block_id) {
        return Err(ScopReject::UnsupportedInductionUpdate);
    }
    let block = function
        .blocks
        .get(block_id)
        .ok_or(ScopReject::ResidualCycle)?;
    let final_index = build.seed.update_point.statement_index();
    let mut use_index = final_index;
    let mut rvalue = build.seed.update_rvalue;
    let mut visited = BTreeSet::new();
    let mut chain = BTreeSet::new();

    loop {
        chain.insert(use_index);
        if direct_step(build.seed.iterator, rvalue) == Some(build.seed.step) {
            let Some(first_index) = chain.first().copied() else {
                return Err(ScopReject::UnsupportedInductionUpdate);
            };
            // Statements interleaved with the IV def-use chain execute after
            // part of the control update but before the final IV copy. The
            // current schedule model has no coordinate for that structural
            // phase, so accepting such a gap could move an observable effect
            // across the update during regeneration. Reject it explicitly.
            if !(first_index..=final_index).all(|index| chain.contains(&index)) {
                return Err(ScopReject::UnsupportedInductionUpdate);
            }
            structural.extend(chain.into_iter().map(|index| (block_id, index)));
            return Ok(first_index..final_index + 1);
        }

        let Rvalue::Use(Operand::Copy(place)) = rvalue else {
            return Err(ScopReject::UnsupportedInductionUpdate);
        };
        let Place::Local(source) = place.as_ref() else {
            return Err(ScopReject::UnsupportedInductionUpdate);
        };
        if !visited.insert(*source) {
            return Err(ScopReject::UnsupportedInductionUpdate);
        }

        let mut definition = None;
        for (index, statement) in block.statements.iter().take(use_index).enumerate() {
            let Statement::Assign {
                place: Place::Local(destination),
                rvalue: candidate,
            } = statement
            else {
                continue;
            };
            if destination == source {
                if definition.is_some() {
                    return Err(ScopReject::UnsupportedInductionUpdate);
                }
                definition = Some((index, candidate));
            }
        }
        let Some((definition_index, definition_rvalue)) = definition else {
            return Err(ScopReject::UnsupportedInductionUpdate);
        };
        use_index = definition_index;
        rvalue = definition_rvalue;
    }
}

fn innermost_body_order(
    context: &ExtractionContext<'_>,
    builds: &[LoopBuild<'_>],
) -> Result<Vec<BasicBlockId>, ScopReject> {
    let innermost = builds.last().ok_or(ScopReject::NonPerfectNest)?;
    let header = context
        .function
        .blocks
        .get(innermost.seed.natural_loop.header)
        .ok_or(ScopReject::ResidualCycle)?;
    let Terminator::SwitchBool {
        false_target,
        true_target,
        ..
    } = &header.terminator
    else {
        return Err(ScopReject::NonAffineControl);
    };
    let loop_blocks = innermost
        .seed
        .natural_loop
        .blocks
        .iter()
        .copied()
        .collect::<BTreeSet<_>>();
    let mut current = match (
        loop_blocks.contains(true_target),
        loop_blocks.contains(false_target),
    ) {
        (true, false) => *true_target,
        (false, true) => *false_target,
        _ => return Err(ScopReject::MultipleLoopExits),
    };
    let mut order = Vec::new();
    let mut visited = BTreeSet::new();
    while current != innermost.seed.natural_loop.header {
        if !loop_blocks.contains(&current) || !visited.insert(current) {
            return Err(ScopReject::ResidualCycle);
        }
        order.push(current);
        let block = context
            .function
            .blocks
            .get(current)
            .ok_or(ScopReject::ResidualCycle)?;
        let Terminator::Goto(target) = block.terminator else {
            return Err(ScopReject::UnsupportedInternalControl);
        };
        current = target;
    }
    let expected = loop_blocks
        .into_iter()
        .filter(|block| *block != innermost.seed.natural_loop.header)
        .collect::<BTreeSet<_>>();
    if visited != expected {
        return Err(ScopReject::ResidualCycle);
    }
    Ok(order)
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SliceSpec {
    block: BasicBlockId,
    range: Range<usize>,
}

fn discover_statement_slices(
    context: &ExtractionContext<'_>,
    builds: &[LoopBuild<'_>],
    structural: &BTreeSet<(BasicBlockId, usize)>,
    body_order: &[BasicBlockId],
) -> Result<Vec<SliceSpec>, ScopReject> {
    let block_order = body_order
        .iter()
        .copied()
        .enumerate()
        .map(|(index, block)| (block, index))
        .collect::<BTreeMap<_, _>>();
    let root_blocks = builds[0]
        .seed
        .natural_loop
        .blocks
        .iter()
        .copied()
        .collect::<BTreeSet<_>>();
    let mut slices = Vec::new();
    for block_id in root_blocks {
        let block = context
            .function
            .blocks
            .get(block_id)
            .ok_or(ScopReject::ResidualCycle)?;
        let active_depth = builds
            .iter()
            .take_while(|build| build.seed.natural_loop.blocks.contains(&block_id))
            .count();
        let mut cursor = 0;
        while cursor < block.statements.len() {
            while cursor < block.statements.len() && structural.contains(&(block_id, cursor)) {
                cursor += 1;
            }
            let start = cursor;
            while cursor < block.statements.len() && !structural.contains(&(block_id, cursor)) {
                cursor += 1;
            }
            if start == cursor {
                continue;
            }
            if active_depth != builds.len() || !block_order.contains_key(&block_id) {
                return Err(ScopReject::NonPerfectNest);
            }
            slices.push(SliceSpec {
                block: block_id,
                range: start..cursor,
            });
        }
    }
    slices.sort_by_key(|slice| {
        (
            block_order.get(&slice.block).copied().unwrap_or(usize::MAX),
            slice.range.start,
        )
    });
    Ok(slices)
}

fn discover_scop_exits(
    function: &MirFunction,
    liveness: &IntegerPressureAnalysis,
    region_blocks: &BTreeSet<BasicBlockId>,
) -> Result<Vec<ScopExit>, ScopReject> {
    let mut definitions = BTreeSet::new();
    for block_id in region_blocks {
        let block = function
            .blocks
            .get(*block_id)
            .ok_or(ScopReject::ResidualCycle)?;
        for statement in &block.statements {
            if let Statement::Assign {
                place: Place::Local(local),
                ..
            }
            | Statement::ZeroInit {
                place: Place::Local(local),
                ..
            } = statement
            {
                if function.locals.get(*local).is_none() {
                    return Err(ScopReject::ResidualCycle);
                }
                definitions.insert(*local);
            }
        }
        if let Terminator::Call {
            destination: Some(Place::Local(local)),
            ..
        } = &block.terminator
        {
            if function.locals.get(*local).is_none() {
                return Err(ScopReject::ResidualCycle);
            }
            definitions.insert(*local);
        }
    }

    let mut exits = Vec::new();
    for block_id in region_blocks {
        let block = function
            .blocks
            .get(*block_id)
            .ok_or(ScopReject::ResidualCycle)?;
        for edge in terminator_edges(*block_id, &block.terminator) {
            if region_blocks.contains(&edge.to) {
                continue;
            }
            if function.blocks.get(edge.to).is_none() {
                return Err(ScopReject::ResidualCycle);
            }
            // This records each real terminator edge, including two switch
            // arms with the same target. The liveness query distinguishes a
            // direct observable use from one hidden behind a killing write.
            let live_outs = definitions
                .iter()
                .copied()
                .filter(|local| liveness.is_live_in(edge.to, *local))
                .collect();
            exits.push(ScopExit {
                source: edge.from,
                target: edge.to,
                slot: edge.slot,
                live_outs,
            });
        }
    }
    Ok(exits)
}

fn union_exit_live_outs(exits: &[ScopExit]) -> Vec<LocalId> {
    exits
        .iter()
        .flat_map(|exit| exit.live_outs.iter().copied())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

fn validate_structural_scalar_uses(
    function: &MirFunction,
    structural: &BTreeSet<(BasicBlockId, usize)>,
    slices: &[SliceSpec],
    iterators: &BTreeSet<LocalId>,
    live_outs: &[LocalId],
) -> Result<(), ScopReject> {
    let mut structural_definitions = BTreeSet::new();
    for &(block_id, statement_index) in structural {
        let statement = function
            .blocks
            .get(block_id)
            .and_then(|block| block.statements.get(statement_index))
            .ok_or(ScopReject::ResidualCycle)?;
        if let Statement::Assign {
            place: Place::Local(local),
            ..
        }
        | Statement::ZeroInit {
            place: Place::Local(local),
            ..
        } = statement
        {
            structural_definitions.insert(*local);
        }
    }
    structural_definitions.retain(|local| !iterators.contains(local));

    let mut externally_used = live_outs.iter().copied().collect::<BTreeSet<_>>();
    for slice in slices {
        let statements = function
            .blocks
            .get(slice.block)
            .and_then(|block| block.statements.get(slice.range.clone()))
            .ok_or(ScopReject::ResidualCycle)?;
        for statement in statements {
            visit_statement_use_locals(statement, &mut |local| {
                externally_used.insert(local);
            });
        }
    }

    if structural_definitions
        .intersection(&externally_used)
        .next()
        .is_some()
    {
        // The schedule model regenerates loop-control statements separately
        // and does not expose their scalar definitions as statement effects.
        // A body/live-out use would therefore be an unmodelled def-use edge.
        return Err(ScopReject::StructuralValueEscape);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn build_statements(
    context: &ExtractionContext<'_>,
    builds: &[LoopBuild<'_>],
    space: PresburgerSpace,
    resolver: &AffineValueResolver<'_>,
    slice_specs: Vec<SliceSpec>,
    iterators: &BTreeSet<LocalId>,
    symbols: &[LocalId],
    live_outs: &[LocalId],
    discovery_budget: &mut ScopDiscoveryBudget,
    budget: &mut ExactBudget,
) -> Result<Vec<ScopStatement>, ScopReject> {
    if slice_specs.is_empty() {
        return Err(ScopReject::EmptyRegion);
    }
    if slice_specs.len() > MAX_SCOP_STATEMENTS {
        return Err(ScopReject::RepresentationLimit);
    }
    let mut statements = Vec::with_capacity(slice_specs.len());
    for (sequence, slice) in slice_specs.into_iter().enumerate() {
        let id = u32::try_from(sequence)
            .map(ScopStatementId)
            .map_err(|_| ScopReject::RepresentationLimit)?;
        let block = context
            .function
            .blocks
            .get(slice.block)
            .ok_or(ScopReject::ResidualCycle)?;
        let statement_slice = block
            .statements
            .get(slice.range.clone())
            .ok_or(ScopReject::ResidualCycle)?;
        let mut accesses = Vec::new();
        for (relative_index, statement) in statement_slice.iter().enumerate() {
            let statement_index = slice
                .range
                .start
                .checked_add(relative_index)
                .ok_or(ScopReject::RepresentationLimit)?;
            collect_statement_accesses(
                context,
                builds,
                space,
                resolver,
                slice.block,
                statement_index,
                statement,
                &mut accesses,
                discovery_budget,
                budget,
            )?;
            if accesses.len() > MAX_SCOP_RAW_ACCESSES {
                return Err(ScopReject::RepresentationLimit);
            }
        }
        let mut coordinates = Vec::with_capacity(builds.len() + 1);
        for (depth, build) in builds.iter().enumerate() {
            coordinates.push(ScheduleCoordinate::Iteration {
                dimension: Variable::Domain(depth),
                orientation: if build.seed.step > 0 { 1 } else { -1 },
            });
        }
        coordinates.push(ScheduleCoordinate::Sequence(id.raw()));
        let iteration_domain = build_iteration_domain(builds, space, builds.len(), budget)?;
        statements.push(ScopStatement {
            id,
            block: slice.block,
            statement_range: slice.range,
            active_loop_depth: builds.len(),
            iteration_domain,
            original_schedule: OriginalSchedule { coordinates },
            accesses,
        });
    }
    let symbol_set = symbols.iter().copied().collect::<BTreeSet<_>>();
    filter_internal_scalar_effects(&mut statements, iterators, &symbol_set, live_outs);
    let access_count = statements.iter().try_fold(0_usize, |count, statement| {
        count.checked_add(statement.accesses.len())
    });
    if access_count.is_none_or(|count| count > MAX_SCOP_DEPENDENCE_ACCESSES) {
        return Err(ScopReject::RepresentationLimit);
    }
    Ok(statements)
}

#[allow(clippy::too_many_arguments)]
fn collect_statement_accesses(
    context: &ExtractionContext<'_>,
    builds: &[LoopBuild<'_>],
    space: PresburgerSpace,
    resolver: &AffineValueResolver<'_>,
    block: BasicBlockId,
    statement_index: usize,
    statement: &Statement,
    accesses: &mut Vec<ScopAccess>,
    discovery_budget: &mut ScopDiscoveryBudget,
    budget: &mut ExactBudget,
) -> Result<(), ScopReject> {
    match statement {
        Statement::Store { .. } => return Err(ScopReject::RawStore),
        Statement::ZeroInit { .. } => return Err(ScopReject::ZeroInitialization),
        Statement::Assign { place, rvalue } => {
            match rvalue {
                Rvalue::Use(operand) => collect_operand_read(
                    context,
                    builds,
                    space,
                    resolver,
                    block,
                    statement_index,
                    operand,
                    accesses,
                    discovery_budget,
                    budget,
                )?,
                Rvalue::Unary { arg, .. } | Rvalue::Cast { arg, .. } => collect_operand_read(
                    context,
                    builds,
                    space,
                    resolver,
                    block,
                    statement_index,
                    arg,
                    accesses,
                    discovery_budget,
                    budget,
                )?,
                Rvalue::Binary { lhs, rhs, .. } => {
                    collect_operand_read(
                        context,
                        builds,
                        space,
                        resolver,
                        block,
                        statement_index,
                        lhs,
                        accesses,
                        discovery_budget,
                        budget,
                    )?;
                    collect_operand_read(
                        context,
                        builds,
                        space,
                        resolver,
                        block,
                        statement_index,
                        rhs,
                        accesses,
                        discovery_budget,
                        budget,
                    )?;
                }
                Rvalue::AddressOf(_) => return Err(ScopReject::AddressTaken),
                Rvalue::Load(place) => collect_place_access(
                    context,
                    builds,
                    space,
                    resolver,
                    block,
                    statement_index,
                    place,
                    ScopAccessKind::Read,
                    accesses,
                    discovery_budget,
                    budget,
                )?,
            }
            collect_place_access(
                context,
                builds,
                space,
                resolver,
                block,
                statement_index,
                place,
                ScopAccessKind::Write,
                accesses,
                discovery_budget,
                budget,
            )?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn collect_operand_read(
    context: &ExtractionContext<'_>,
    builds: &[LoopBuild<'_>],
    space: PresburgerSpace,
    resolver: &AffineValueResolver<'_>,
    block: BasicBlockId,
    statement_index: usize,
    operand: &Operand,
    accesses: &mut Vec<ScopAccess>,
    discovery_budget: &mut ScopDiscoveryBudget,
    budget: &mut ExactBudget,
) -> Result<(), ScopReject> {
    match operand {
        Operand::Const(_) => Ok(()),
        Operand::Move(_) => Err(ScopReject::MoveOperand),
        Operand::Copy(place) => collect_place_access(
            context,
            builds,
            space,
            resolver,
            block,
            statement_index,
            place,
            ScopAccessKind::Read,
            accesses,
            discovery_budget,
            budget,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn collect_place_access(
    context: &ExtractionContext<'_>,
    builds: &[LoopBuild<'_>],
    space: PresburgerSpace,
    resolver: &AffineValueResolver<'_>,
    block: BasicBlockId,
    statement_index: usize,
    place: &Place,
    kind: ScopAccessKind,
    accesses: &mut Vec<ScopAccess>,
    discovery_budget: &mut ScopDiscoveryBudget,
    budget: &mut ExactBudget,
) -> Result<(), ScopReject> {
    match place {
        Place::Local(local) => {
            let declaration = context
                .function
                .locals
                .get(*local)
                .ok_or(ScopReject::UnknownMemoryBase)?;
            if declaration.object.is_some() {
                return Err(ScopReject::UnknownMemoryBase);
            }
            if matches!(declaration.ty, MirType::Pointer { .. }) {
                return Err(ScopReject::PointerValue);
            }
            push_access(
                accesses,
                kind,
                ScopAccessObject::Scalar(*local),
                None,
                scalar_type_size(declaration.ty)?,
            );
            Ok(())
        }
        Place::Global(symbol) => {
            push_access(
                accesses,
                kind,
                ScopAccessObject::Global(*symbol),
                Some(LinearExpr::zero(space)),
                4,
            );
            Ok(())
        }
        Place::Deref(_) => Err(ScopReject::PointerValue),
        Place::Index { element, .. } => {
            let element_size_bytes = scalar_size_bytes(*element);
            let (object, offset) = build_index_offset(
                context,
                builds,
                space,
                resolver,
                block,
                statement_index,
                place,
                element_size_bytes,
                accesses,
                1,
                discovery_budget,
                budget,
            )?;
            push_access(accesses, kind, object, Some(offset), element_size_bytes);
            Ok(())
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_index_offset(
    context: &ExtractionContext<'_>,
    builds: &[LoopBuild<'_>],
    space: PresburgerSpace,
    resolver: &AffineValueResolver<'_>,
    block: BasicBlockId,
    statement_index: usize,
    place: &Place,
    element_size_bytes: usize,
    scalar_accesses: &mut Vec<ScopAccess>,
    projection_depth: usize,
    discovery_budget: &mut ScopDiscoveryBudget,
    budget: &mut ExactBudget,
) -> Result<(ScopAccessObject, LinearExpr), ScopReject> {
    if projection_depth > MAX_SCOP_PLACE_DEPTH {
        return Err(ScopReject::RepresentationLimit);
    }
    match place {
        Place::Local(local) => {
            let declaration = context
                .function
                .locals
                .get(*local)
                .ok_or(ScopReject::UnknownMemoryBase)?;
            if declaration.object.is_none()
                || matches!(declaration.ty, MirType::Pointer { .. })
                || context.alias.place_base(place) != MemoryBase::Local(local.raw())
            {
                return Err(ScopReject::UnknownMemoryBase);
            }
            Ok((
                ScopAccessObject::LocalObject(*local),
                LinearExpr::zero(space),
            ))
        }
        Place::Global(symbol) => {
            if context.alias.place_base(place) != MemoryBase::Global(symbol.raw()) {
                return Err(ScopReject::UnknownMemoryBase);
            }
            Ok((ScopAccessObject::Global(*symbol), LinearExpr::zero(space)))
        }
        Place::Deref(_) => Err(ScopReject::PointerValue),
        Place::Index {
            base,
            index,
            stride,
            ..
        } => {
            let byte_stride = stride
                .checked_mul(element_size_bytes)
                .filter(|stride| *stride <= MAX_SCOP_BYTE_STRIDE)
                .ok_or(ScopReject::RepresentationLimit)?;
            let (object, base_offset) = build_index_offset(
                context,
                builds,
                space,
                resolver,
                block,
                statement_index,
                base,
                element_size_bytes,
                scalar_accesses,
                projection_depth
                    .checked_add(1)
                    .ok_or(ScopReject::RepresentationLimit)?,
                discovery_budget,
                budget,
            )?;
            collect_index_scalar_reads(context, index, scalar_accesses)?;
            let mut candidate = resolver
                .resolve_operand_at(index, block, statement_index, budget)
                .map_err(map_affine_access_reject)?;
            if !byte_stride.is_power_of_two() {
                // RV64 lowering uses word operations for a dynamic,
                // non-power-of-two scale. Prove that backend multiplication
                // agrees with this exact mathematical byte offset.
                candidate = candidate
                    .scale_with_i32_obligation(
                        ExactInt::from_i128(byte_stride as i128),
                        ProgramPoint::new(block, statement_index),
                        budget,
                    )
                    .map_err(map_affine_access_reject)?;
            }
            prove_candidate_in_region(builds, space, &candidate, discovery_budget, budget)?;
            let (index_expression, _) = candidate.into_parts();
            let scaled = if byte_stride.is_power_of_two() {
                index_expression
                    .scale(&ExactInt::from_i128(byte_stride as i128), budget)
                    .map_err(map_presburger_reject)?
            } else {
                index_expression
            };
            let offset = base_offset
                .add(&scaled, budget)
                .map_err(map_presburger_reject)?;
            Ok((object, offset))
        }
    }
}

fn collect_index_scalar_reads(
    context: &ExtractionContext<'_>,
    operand: &Operand,
    accesses: &mut Vec<ScopAccess>,
) -> Result<(), ScopReject> {
    if matches!(operand, Operand::Move(_)) {
        return Err(ScopReject::MoveOperand);
    }
    let mut locals = Vec::new();
    visit_operand_locals(operand, &mut |local| locals.push(local));
    for local in locals {
        let declaration = context
            .function
            .locals
            .get(local)
            .ok_or(ScopReject::NonAffineAccess)?;
        if declaration.object.is_some() {
            continue;
        }
        if matches!(declaration.ty, MirType::Pointer { .. }) {
            return Err(ScopReject::PointerValue);
        }
        push_access(
            accesses,
            ScopAccessKind::Read,
            ScopAccessObject::Scalar(local),
            None,
            scalar_type_size(declaration.ty)?,
        );
    }
    Ok(())
}

fn scalar_type_size(ty: MirType) -> Result<usize, ScopReject> {
    match ty {
        MirType::I32 | MirType::F32 => Ok(4),
        MirType::Pointer { .. } => Err(ScopReject::PointerValue),
        MirType::Void => Err(ScopReject::UnknownMemoryBase),
    }
}

fn scalar_size_bytes(ty: ScalarType) -> usize {
    match ty {
        ScalarType::I32 | ScalarType::F32 => 4,
    }
}

fn push_access(
    accesses: &mut Vec<ScopAccess>,
    kind: ScopAccessKind,
    object: ScopAccessObject,
    offset: Option<LinearExpr>,
    element_size_bytes: usize,
) {
    accesses.push(ScopAccess {
        order: accesses.len(),
        kind,
        object,
        offset,
        element_size_bytes,
    });
}

fn filter_internal_scalar_effects(
    statements: &mut [ScopStatement],
    iterators: &BTreeSet<LocalId>,
    symbols: &BTreeSet<LocalId>,
    live_outs: &[LocalId],
) {
    let live_outs = live_outs.iter().copied().collect::<BTreeSet<_>>();
    let mut effects = BTreeMap::<LocalId, Vec<(usize, usize, ScopAccessKind)>>::new();
    for (statement_index, statement) in statements.iter().enumerate() {
        for access in &statement.accesses {
            if let ScopAccessObject::Scalar(local) = access.object {
                effects.entry(local).or_default().push((
                    statement_index,
                    access.order,
                    access.kind,
                ));
            }
        }
    }
    let mut keep = BTreeSet::new();
    for (local, local_effects) in effects {
        if iterators.contains(&local) || symbols.contains(&local) {
            continue;
        }
        let writes = local_effects
            .iter()
            .filter(|(_, _, kind)| *kind == ScopAccessKind::Write)
            .count();
        if live_outs.contains(&local) {
            keep.insert(local);
            continue;
        }
        if writes == 0 {
            continue;
        }
        let statement_ids = local_effects
            .iter()
            .map(|(statement, _, _)| *statement)
            .collect::<BTreeSet<_>>();
        let first_is_write = local_effects
            .iter()
            .min_by_key(|(statement, order, _)| (*statement, *order))
            .is_some_and(|(_, _, kind)| *kind == ScopAccessKind::Write);
        if statement_ids.len() > 1 || writes > 1 || !first_is_write {
            keep.insert(local);
        }
    }
    for statement in statements {
        statement.accesses.retain(|access| match access.object {
            ScopAccessObject::Scalar(local) => keep.contains(&local),
            ScopAccessObject::LocalObject(_) | ScopAccessObject::Global(_) => true,
        });
    }
}

#[cfg(test)]
mod tests {
    use crate::collection::Arena;
    use crate::hir::symbol::{FunctionSig, SymbolId};
    use crate::hir::types::{ConstValue, HirType, ScalarType};
    use crate::mir::passes::MirPass;
    use crate::mir::passes::{cfg, copy_prop, dead_temp, loop_simplify, scalar_canonicalization};
    use crate::mir::{
        BasicBlock, BasicBlockId, LocalDecl, LocalId, LocalKind, MirBinaryOp, MirFunction,
        MirObjectType, MirType, Operand, Place, Rvalue, Statement, SwitchIntCase, Terminator,
    };

    use super::super::presburger::NormalizedConstraintRef;
    use super::*;

    struct SingleLoopFixture {
        function: MirFunction,
        iterator: LocalId,
        array: LocalId,
        condition: LocalId,
    }

    #[test]
    fn accepts_constant_stride_local_and_global_access_with_delayed_update() {
        let fixture = single_loop(0, 8, 1, MirBinaryOp::Lt);

        let analysis = ScopAnalysis::new(&fixture.function);

        assert_eq!(analysis.statistics().accepted(), 1);
        assert_eq!(analysis.regions().len(), 1);
        let Some(region) = analysis.regions().first() else {
            return;
        };
        assert_eq!(region.loops().len(), 1);
        assert_eq!(region.loops()[0].iterator(), fixture.iterator);
        assert_eq!(region.statements().len(), 1);
        let memory = region.statements()[0]
            .accesses()
            .iter()
            .filter(|access| {
                matches!(
                    access.object(),
                    ScopAccessObject::LocalObject(_) | ScopAccessObject::Global(_)
                )
            })
            .collect::<Vec<_>>();
        assert_eq!(memory.len(), 2);
        assert_eq!(
            memory[0].object(),
            ScopAccessObject::LocalObject(fixture.array)
        );
        assert_eq!(memory[0].element_size_bytes(), 4);
        assert_eq!(
            memory[0]
                .offset()
                .and_then(|offset| offset.coefficient(Variable::Domain(0))),
            Some(&ExactInt::from_i128(4))
        );
        assert_eq!(
            memory[1].object(),
            ScopAccessObject::Global(SymbolId::from_raw(9))
        );
        assert_eq!(
            memory[1]
                .offset()
                .and_then(|offset| offset.coefficient(Variable::Domain(0))),
            Some(&ExactInt::from_i128(8))
        );
        assert!(region.live_outs().contains(&fixture.iterator));
    }

    #[test]
    fn scop_live_out_keeps_direct_exit_use() {
        let fixture = single_loop(0, 8, 1, MirBinaryOp::Lt);

        let analysis = ScopAnalysis::new(&fixture.function);

        assert_eq!(analysis.regions().len(), 1);
        let region = &analysis.regions()[0];
        assert_eq!(region.exits().len(), 1);
        assert_eq!(region.exits()[0].source(), BasicBlockId::from_raw(1));
        assert_eq!(region.exits()[0].target(), BasicBlockId::from_raw(3));
        assert_eq!(region.exits()[0].slot(), EdgeSlot::SwitchFalse);
        assert!(region.exits()[0].live_outs().contains(&fixture.iterator));
        assert!(region.live_outs().contains(&fixture.iterator));
    }

    #[test]
    fn scop_live_out_ignores_use_after_exit_redefinition() {
        let mut fixture = single_loop(0, 8, 1, MirBinaryOp::Lt);
        let exit = fixture.function.blocks.get_mut(BasicBlockId::from_raw(3));
        assert!(exit.is_some());
        if let Some(exit) = exit {
            exit.statements.push(assign(
                fixture.iterator,
                Rvalue::Use(Operand::Const(ConstValue::I32(41))),
            ));
        }

        let analysis = ScopAnalysis::new(&fixture.function);

        assert_eq!(analysis.regions().len(), 1);
        let region = &analysis.regions()[0];
        assert_eq!(region.exits().len(), 1);
        assert_eq!(region.exits()[0].source(), BasicBlockId::from_raw(1));
        assert_eq!(region.exits()[0].target(), BasicBlockId::from_raw(3));
        assert_eq!(region.exits()[0].slot(), EdgeSlot::SwitchFalse);
        assert!(!region.exits()[0].live_outs().contains(&fixture.iterator));
        assert!(!region.live_outs().contains(&fixture.iterator));
    }

    #[test]
    fn scop_live_out_preserves_distinct_outgoing_edges() {
        let mut locals = Arena::new();
        let condition = push_local(
            &mut locals,
            "condition",
            MirType::I32,
            None,
            LocalKind::Temp,
        );
        let value = push_local(&mut locals, "value", MirType::I32, None, LocalKind::Source);
        let mut blocks = Arena::new();
        let region_block = blocks.push(BasicBlock {
            statements: vec![
                assign(condition, Rvalue::Use(Operand::Const(ConstValue::I32(0)))),
                assign(value, Rvalue::Use(Operand::Const(ConstValue::I32(7)))),
            ],
            terminator: Terminator::SwitchBool {
                discr: copy(condition),
                false_target: BasicBlockId::from_raw(1),
                true_target: BasicBlockId::from_raw(2),
            },
        });
        let killing_target = blocks.push(BasicBlock {
            statements: vec![assign(
                value,
                Rvalue::Use(Operand::Const(ConstValue::I32(41))),
            )],
            terminator: Terminator::Return(Some(copy(value))),
        });
        let observing_target = blocks.push(BasicBlock {
            statements: Vec::new(),
            terminator: Terminator::Return(Some(copy(value))),
        });
        let function = MirFunction {
            symbol: SymbolId::from_raw(1),
            sig: FunctionSig {
                params: Vec::new(),
                ret: HirType::I32,
            },
            locals,
            blocks,
            entry: region_block,
        };
        let cfg = Cfg::new(&function);
        let liveness = IntegerPressureAnalysis::new(&function, &cfg);
        let region_blocks = BTreeSet::from([region_block]);

        let exits = discover_scop_exits(&function, &liveness, &region_blocks);

        assert!(exits.is_ok());
        let Ok(exits) = exits else {
            return;
        };
        assert_eq!(exits.len(), 2);
        assert_eq!(exits[0].source(), region_block);
        assert_eq!(exits[0].target(), killing_target);
        assert_eq!(exits[0].slot(), EdgeSlot::SwitchFalse);
        assert!(exits[0].live_outs().is_empty());
        assert_eq!(exits[1].source(), region_block);
        assert_eq!(exits[1].target(), observing_target);
        assert_eq!(exits[1].slot(), EdgeSlot::SwitchTrue);
        assert_eq!(exits[1].live_outs(), &[value]);
        assert_eq!(union_exit_live_outs(&exits), vec![value]);
    }

    #[test]
    fn scop_exit_slot_distinguishes_switch_arms_with_same_target() {
        let mut locals = Arena::new();
        let condition = push_local(
            &mut locals,
            "condition",
            MirType::I32,
            None,
            LocalKind::Temp,
        );
        let value = push_local(&mut locals, "value", MirType::I32, None, LocalKind::Source);
        let mut blocks = Arena::new();
        let region_block = blocks.push(BasicBlock {
            statements: vec![
                assign(condition, Rvalue::Use(Operand::Const(ConstValue::I32(0)))),
                assign(value, Rvalue::Use(Operand::Const(ConstValue::I32(7)))),
            ],
            terminator: Terminator::SwitchBool {
                discr: copy(condition),
                false_target: BasicBlockId::from_raw(1),
                true_target: BasicBlockId::from_raw(1),
            },
        });
        let shared_target = blocks.push(BasicBlock {
            statements: Vec::new(),
            terminator: Terminator::Return(Some(copy(value))),
        });
        let function = MirFunction {
            symbol: SymbolId::from_raw(1),
            sig: FunctionSig {
                params: Vec::new(),
                ret: HirType::I32,
            },
            locals,
            blocks,
            entry: region_block,
        };
        let cfg = Cfg::new(&function);
        let liveness = IntegerPressureAnalysis::new(&function, &cfg);
        let region_blocks = BTreeSet::from([region_block]);

        let exits = discover_scop_exits(&function, &liveness, &region_blocks);

        assert!(exits.is_ok());
        let Ok(exits) = exits else {
            return;
        };
        assert_eq!(exits.len(), 2);
        assert_eq!(exits[0].source(), region_block);
        assert_eq!(exits[0].target(), shared_target);
        assert_eq!(exits[0].slot(), EdgeSlot::SwitchFalse);
        assert_eq!(exits[0].live_outs(), &[value]);
        assert_eq!(exits[1].source(), region_block);
        assert_eq!(exits[1].target(), shared_target);
        assert_eq!(exits[1].slot(), EdgeSlot::SwitchTrue);
        assert_eq!(exits[1].live_outs(), &[value]);
    }

    #[test]
    fn accepts_two_level_perfect_triangular_nest() {
        let function = triangular_nest();

        let analysis = ScopAnalysis::new(&function);

        assert_eq!(analysis.statistics().accepted(), 1);
        assert_eq!(analysis.regions().len(), 1);
        let Some(region) = analysis.regions().first() else {
            return;
        };
        assert_eq!(region.loops().len(), 2);
        assert_eq!(
            region.loops()[1].bound().coefficient(Variable::Domain(0)),
            Some(&ExactInt::ONE)
        );
        assert_eq!(region.statements().len(), 1);
        assert_eq!(region.statements()[0].active_loop_depth(), 2);
        assert_eq!(region.whole_perfect_band(), Some(region.loops()));
        let ScopControlTree::Loop {
            node: outer,
            body: inner,
        } = region.control_tree()
        else {
            panic!("strict two-level SCoP has no outer loop node");
        };
        let ScopControlTree::Loop {
            node: inner_node,
            body,
        } = inner.as_ref()
        else {
            panic!("strict two-level SCoP has no inner loop node");
        };
        assert_eq!(outer.raw(), 0);
        assert_eq!(inner_node.raw(), 1);
        assert!(matches!(
            body.as_ref(),
            ScopControlTree::Sequence { children }
                if matches!(children.as_slice(), [ScopControlTree::Statement(id)] if *id == region.statements()[0].id())
        ));
        assert_eq!(
            region.statements()[0].original_schedule().coordinates(),
            &[
                ScheduleCoordinate::Iteration {
                    dimension: Variable::Domain(0),
                    orientation: 1,
                },
                ScheduleCoordinate::Iteration {
                    dimension: Variable::Domain(1),
                    orientation: 1,
                },
                ScheduleCoordinate::Sequence(0),
            ]
        );
    }

    #[test]
    fn preserves_step_congruence_and_negative_execution_orientation() {
        let step_two = single_loop(0, 8, 2, MirBinaryOp::Lt);
        let step_two_analysis = ScopAnalysis::new(&step_two.function);
        let Some(step_two_region) = step_two_analysis.regions().first() else {
            assert_eq!(step_two_analysis.regions().len(), 1);
            return;
        };
        assert_eq!(step_two_region.loops()[0].step(), 2);
        let has_mod_two = step_two_region.statements()[0]
            .iteration_domain()
            .disjuncts()
            .iter()
            .flat_map(|conjunct| conjunct.constraints())
            .any(|constraint| {
                matches!(
                    constraint.normalized(),
                    NormalizedConstraintRef::Congruence { modulus, .. }
                        if modulus == &ExactInt::from_i128(2)
                )
            });
        assert!(has_mod_two);

        let descending = single_loop(8, 0, -1, MirBinaryOp::Gt);
        let descending_analysis = ScopAnalysis::new(&descending.function);
        let Some(descending_region) = descending_analysis.regions().first() else {
            assert_eq!(descending_analysis.regions().len(), 1);
            return;
        };
        assert_eq!(descending_region.loops()[0].step(), -1);
        assert!(matches!(
            descending_region.statements()[0]
                .original_schedule()
                .coordinates()[0],
            ScheduleCoordinate::Iteration {
                orientation: -1,
                ..
            }
        ));
    }

    #[test]
    fn rejects_latch_update_that_can_wrap_at_inclusive_maximum() {
        let fixture = single_loop(i32::MAX, i32::MAX, 1, MirBinaryOp::Le);

        let analysis = ScopAnalysis::new(&fixture.function);

        assert!(analysis.regions().is_empty());
        assert_eq!(
            analysis.statistics().rejected(ScopReject::PossibleI32Wrap),
            1
        );
    }

    #[test]
    fn rejects_side_effect_between_delayed_update_definitions() {
        let mut fixture = single_loop(0, 8, 1, MirBinaryOp::Lt);
        if let Some(latch) = fixture.function.blocks.get_mut(BasicBlockId::from_raw(2)) {
            // The induction value is still `next = i + 1; i = next`, but the
            // intervening store executes in a structural phase which the
            // current schedule cannot represent. The whole region must be
            // rejected instead of hiding the store as loop-control structure.
            latch.statements.insert(
                3,
                Statement::Store {
                    address: copy(fixture.iterator),
                    value: Operand::Const(ConstValue::I32(0)),
                    ty: ScalarType::I32,
                },
            );
        }

        let analysis = ScopAnalysis::new(&fixture.function);

        assert!(analysis.regions().is_empty());
        assert_eq!(
            analysis
                .statistics()
                .rejected(ScopReject::UnsupportedInductionUpdate),
            1
        );
    }

    #[test]
    fn rejects_structural_scalar_used_by_body_statement() {
        let mut fixture = single_loop(0, 8, 1, MirBinaryOp::Lt);
        if let Some(latch) = fixture.function.blocks.get_mut(BasicBlockId::from_raw(2)) {
            // The loop guard defines `condition` as structural control. Its
            // body use is a real def-use edge which cannot be represented by
            // statement-only dependence analysis.
            if let Some(Statement::Assign { rvalue, .. }) = latch.statements.first_mut() {
                *rvalue = Rvalue::Use(copy(fixture.condition));
            }
        }

        let analysis = ScopAnalysis::new(&fixture.function);

        assert!(analysis.regions().is_empty());
        assert_eq!(
            analysis
                .statistics()
                .rejected(ScopReject::StructuralValueEscape),
            1
        );
    }

    #[test]
    fn preflight_rejects_oversized_function_before_exact_analysis() {
        let mut fixture = single_loop(0, 8, 1, MirBinaryOp::Lt);
        while fixture.function.locals.len() <= MAX_SCOP_FUNCTION_LOCALS {
            push_local(
                &mut fixture.function.locals,
                "resource_limit_padding",
                MirType::I32,
                None,
                LocalKind::Temp,
            );
        }

        assert_eq!(
            ScopAnalysis::preflight(&fixture.function),
            Err(ScopReject::RepresentationLimit)
        );
        let analysis = ScopAnalysis::new(&fixture.function);
        assert!(analysis.regions().is_empty());
        assert_eq!(
            analysis
                .statistics()
                .rejected(ScopReject::RepresentationLimit),
            1
        );
    }

    #[test]
    fn preflight_rejects_deep_place_projection_iteratively() {
        let mut fixture = single_loop(0, 8, 1, MirBinaryOp::Lt);
        let mut place = Place::Local(fixture.array);
        for _ in 0..MAX_SCOP_PLACE_DEPTH {
            place = Place::Index {
                base: Box::new(place),
                index: Operand::Const(ConstValue::I32(0)),
                stride: 1,
                element: ScalarType::I32,
            };
        }
        if let Some(latch) = fixture.function.blocks.get_mut(BasicBlockId::from_raw(2)) {
            if let Some(Statement::Assign {
                place: destination, ..
            }) = latch.statements.first_mut()
            {
                *destination = place;
            }
        }

        assert_eq!(
            ScopAnalysis::preflight(&fixture.function),
            Err(ScopReject::RepresentationLimit)
        );
    }

    #[test]
    fn preflight_rejects_excessive_raw_cfg_edges() {
        let mut fixture = single_loop(0, 8, 1, MirBinaryOp::Lt);
        if let Some(entry) = fixture.function.blocks.get_mut(BasicBlockId::from_raw(0)) {
            entry.terminator = Terminator::SwitchInt {
                discr: Operand::Const(ConstValue::I32(0)),
                cases: (0..MAX_SCOP_FUNCTION_CFG_EDGES)
                    .map(|value| SwitchIntCase {
                        value: value as i32,
                        target: BasicBlockId::from_raw(1),
                    })
                    .collect(),
                default_target: BasicBlockId::from_raw(1),
            };
        }

        assert_eq!(
            ScopAnalysis::preflight(&fixture.function),
            Err(ScopReject::RepresentationLimit)
        );
    }

    #[test]
    fn rejects_non_power_of_two_backend_scale_that_can_wrap_word() {
        let mut fixture = single_loop(0, 10_000_000, 1, MirBinaryOp::Lt);
        if let Some(latch) = fixture.function.blocks.get_mut(BasicBlockId::from_raw(2)) {
            if let Some(Statement::Assign {
                place: Place::Index { stride, .. },
                ..
            }) = latch.statements.first_mut()
            {
                *stride = 63;
            }
        }

        let analysis = ScopAnalysis::new(&fixture.function);

        assert!(analysis.regions().is_empty());
        assert_eq!(
            analysis.statistics().rejected(ScopReject::PossibleI32Wrap),
            1
        );
    }

    #[test]
    fn accepts_symbolic_bound_after_nontrivial_entry_prefix() {
        let source = r#"
int main() {
    int a[16];
    int n = getint();
    int i = 0;
    while (i < n) {
        a[i] = i;
        i = i + 1;
    }
    return a[0];
}
"#;
        let Ok(mut program) = crate::build_mir(source) else {
            assert!(false, "real source must build MIR");
            return;
        };
        let mut passes: Vec<Box<dyn MirPass>> = vec![
            Box::new(cfg::SimplifyCfg),
            Box::new(scalar_canonicalization::ScalarCanonicalization),
            Box::new(copy_prop::CopyProp),
            Box::new(dead_temp::DeadTempElim),
            Box::new(loop_simplify::LoopSimplify),
        ];
        for pass in &mut passes {
            if let Err(error) = pass.run(&mut program) {
                assert!(false, "real MIR canonicalization failed: {error}");
                return;
            }
        }
        let Some(function) = program.functions.first() else {
            assert!(false, "real source must contain main");
            return;
        };

        let analysis = ScopAnalysis::new(function);

        assert_eq!(analysis.statistics().accepted(), 1, "{analysis:#?}");
        assert_eq!(analysis.regions().len(), 1);
        assert_eq!(analysis.regions()[0].symbols().len(), 1);
    }

    #[test]
    fn keeps_scalar_accumulator_but_drops_statement_internal_temp() {
        let mut fixture = single_loop(0, 8, 1, MirBinaryOp::Lt);
        let accumulator = push_local(
            &mut fixture.function.locals,
            "sum",
            MirType::I32,
            None,
            LocalKind::Source,
        );
        let internal = push_local(
            &mut fixture.function.locals,
            "internal",
            MirType::I32,
            None,
            LocalKind::Temp,
        );
        if let Some(preheader) = fixture.function.blocks.get_mut(BasicBlockId::from_raw(0)) {
            preheader.statements.push(assign(
                accumulator,
                Rvalue::Use(Operand::Const(ConstValue::I32(0))),
            ));
        }
        if let Some(latch) = fixture.function.blocks.get_mut(BasicBlockId::from_raw(2)) {
            latch.statements.insert(
                0,
                assign(
                    internal,
                    Rvalue::Binary {
                        op: MirBinaryOp::Add,
                        lhs: copy(fixture.iterator),
                        rhs: Operand::Const(ConstValue::I32(3)),
                        ty: ScalarType::I32,
                    },
                ),
            );
            latch.statements.insert(
                1,
                assign(
                    accumulator,
                    Rvalue::Binary {
                        op: MirBinaryOp::Add,
                        lhs: copy(accumulator),
                        rhs: copy(internal),
                        ty: ScalarType::I32,
                    },
                ),
            );
        }
        if let Some(exit) = fixture.function.blocks.get_mut(BasicBlockId::from_raw(3)) {
            exit.terminator = Terminator::Return(Some(copy(accumulator)));
        }

        let analysis = ScopAnalysis::new(&fixture.function);

        assert_eq!(analysis.regions().len(), 1);
        let accesses = analysis.regions()[0].statements()[0].accesses();
        assert!(accesses.iter().any(|access| {
            access.object() == ScopAccessObject::Scalar(accumulator)
                && access.kind() == ScopAccessKind::Write
        }));
        assert!(
            !accesses
                .iter()
                .any(|access| access.object() == ScopAccessObject::Scalar(internal))
        );
        assert!(analysis.regions()[0].live_outs().contains(&accumulator));
    }

    #[test]
    fn rejects_pointer_internal_branch_and_nonaffine_index() {
        let mut pointer_fixture = single_loop(0, 8, 1, MirBinaryOp::Lt);
        let pointer = push_local(
            &mut pointer_fixture.function.locals,
            "p",
            MirType::Pointer {
                pointee: ScalarType::I32,
            },
            None,
            LocalKind::Param,
        );
        if let Some(latch) = pointer_fixture
            .function
            .blocks
            .get_mut(BasicBlockId::from_raw(2))
        {
            latch.statements[0] = Statement::Assign {
                place: Place::Index {
                    base: Box::new(Place::Deref(pointer)),
                    index: copy(pointer_fixture.iterator),
                    stride: 1,
                    element: ScalarType::I32,
                },
                rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(1))),
            };
        }
        let pointer_analysis = ScopAnalysis::new(&pointer_fixture.function);
        assert!(pointer_analysis.regions().is_empty());
        assert_eq!(
            pointer_analysis
                .statistics()
                .rejected(ScopReject::PointerValue),
            1
        );

        let mut branch_fixture = single_loop(0, 8, 1, MirBinaryOp::Lt);
        add_internal_branch(&mut branch_fixture.function);
        let branch_analysis = ScopAnalysis::new(&branch_fixture.function);
        assert!(branch_analysis.regions().is_empty());
        assert_eq!(
            branch_analysis
                .statistics()
                .rejected(ScopReject::UnsupportedInternalControl),
            1
        );

        let mut nonaffine_fixture = single_loop(0, 8, 1, MirBinaryOp::Lt);
        add_nonaffine_index(&mut nonaffine_fixture);
        let nonaffine_analysis = ScopAnalysis::new(&nonaffine_fixture.function);
        assert!(nonaffine_analysis.regions().is_empty());
        assert_eq!(
            nonaffine_analysis
                .statistics()
                .rejected(ScopReject::NonAffineAccess),
            1
        );
    }

    #[test]
    fn rejects_raw_store_address_taken_call_and_unstable_bound() {
        let mut store_fixture = single_loop(0, 8, 1, MirBinaryOp::Lt);
        if let Some(latch) = store_fixture
            .function
            .blocks
            .get_mut(BasicBlockId::from_raw(2))
        {
            latch.statements[0] = Statement::Store {
                address: copy(store_fixture.iterator),
                value: Operand::Const(ConstValue::I32(0)),
                ty: ScalarType::I32,
            };
        }
        let store_analysis = ScopAnalysis::new(&store_fixture.function);
        assert_eq!(
            store_analysis.statistics().rejected(ScopReject::RawStore),
            1
        );

        let mut address_fixture = single_loop(0, 8, 1, MirBinaryOp::Lt);
        let scalar = push_local(
            &mut address_fixture.function.locals,
            "addressed_scalar",
            MirType::I32,
            None,
            LocalKind::Source,
        );
        let pointer = push_local(
            &mut address_fixture.function.locals,
            "scalar_pointer",
            MirType::Pointer {
                pointee: ScalarType::I32,
            },
            None,
            LocalKind::Temp,
        );
        if let Some(preheader) = address_fixture
            .function
            .blocks
            .get_mut(BasicBlockId::from_raw(0))
        {
            preheader
                .statements
                .push(assign(pointer, Rvalue::AddressOf(Place::Local(scalar))));
        }
        if let Some(latch) = address_fixture
            .function
            .blocks
            .get_mut(BasicBlockId::from_raw(2))
        {
            latch.statements.insert(
                2,
                assign(scalar, Rvalue::Use(Operand::Const(ConstValue::I32(7)))),
            );
        }
        let address_analysis = ScopAnalysis::new(&address_fixture.function);
        assert!(address_analysis.regions().is_empty());
        assert_eq!(
            address_analysis
                .statistics()
                .rejected(ScopReject::AddressTaken),
            1
        );

        let mut call_fixture = single_loop(0, 8, 1, MirBinaryOp::Lt);
        if let Some(latch) = call_fixture
            .function
            .blocks
            .get_mut(BasicBlockId::from_raw(2))
        {
            latch.terminator = Terminator::Call {
                callee: SymbolId::from_raw(88),
                args: Vec::new(),
                destination: None,
                target: BasicBlockId::from_raw(1),
            };
        }
        let call_analysis = ScopAnalysis::new(&call_fixture.function);
        assert_eq!(call_analysis.statistics().rejected(ScopReject::Call), 1);

        let mut unstable_fixture = single_loop(0, 8, 1, MirBinaryOp::Lt);
        let bound = push_local(
            &mut unstable_fixture.function.locals,
            "bound",
            MirType::I32,
            None,
            LocalKind::Source,
        );
        set_guard_bound(
            &mut unstable_fixture.function,
            Operand::Copy(Box::new(Place::Local(bound))),
        );
        if let Some(latch) = unstable_fixture
            .function
            .blocks
            .get_mut(BasicBlockId::from_raw(2))
        {
            latch.statements.insert(
                0,
                assign(bound, Rvalue::Use(Operand::Const(ConstValue::I32(8)))),
            );
        }
        let unstable_analysis = ScopAnalysis::new(&unstable_fixture.function);
        assert!(unstable_analysis.regions().is_empty());
        assert_eq!(
            unstable_analysis
                .statistics()
                .rejected(ScopReject::NonAffineControl),
            1
        );
    }

    #[test]
    fn optional_permutation_proofs_cannot_exhaust_required_nowrap_budget() {
        let mut budget = ScopDiscoveryBudget {
            remaining_required_no_wrap_candidates: 1,
            remaining_permutation_safety_candidates: 1,
        };

        assert!(budget.charge_permutation_safety_candidate());
        assert!(!budget.charge_permutation_safety_candidate());
        assert_eq!(budget.charge_required_no_wrap_candidate(), Ok(()));
        assert_eq!(
            budget.charge_required_no_wrap_candidate(),
            Err(ScopReject::RepresentationLimit)
        );
    }

    fn single_loop(
        start: i32,
        bound: i32,
        step: i32,
        comparison: MirBinaryOp,
    ) -> SingleLoopFixture {
        let mut locals = Arena::new();
        let array = push_local(
            &mut locals,
            "a",
            MirType::I32,
            Some(MirObjectType {
                element: ScalarType::I32,
                dims: vec![32],
            }),
            LocalKind::Source,
        );
        let iterator = push_local(&mut locals, "i", MirType::I32, None, LocalKind::Source);
        let condition = push_local(&mut locals, "cond", MirType::I32, None, LocalKind::Temp);
        let update = push_local(&mut locals, "next", MirType::I32, None, LocalKind::Temp);
        let mut blocks = Arena::new();
        blocks.push(BasicBlock {
            statements: vec![assign(
                iterator,
                Rvalue::Use(Operand::Const(ConstValue::I32(start))),
            )],
            terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
        });
        blocks.push(BasicBlock {
            statements: vec![assign(
                condition,
                Rvalue::Binary {
                    op: comparison,
                    lhs: copy(iterator),
                    rhs: Operand::Const(ConstValue::I32(bound)),
                    ty: ScalarType::I32,
                },
            )],
            terminator: Terminator::SwitchBool {
                discr: copy(condition),
                false_target: BasicBlockId::from_raw(3),
                true_target: BasicBlockId::from_raw(2),
            },
        });
        blocks.push(BasicBlock {
            statements: vec![
                Statement::Assign {
                    place: Place::Index {
                        base: Box::new(Place::Local(array)),
                        index: copy(iterator),
                        stride: 1,
                        element: ScalarType::I32,
                    },
                    rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(1))),
                },
                Statement::Assign {
                    place: Place::Index {
                        base: Box::new(Place::Global(SymbolId::from_raw(9))),
                        index: copy(iterator),
                        stride: 2,
                        element: ScalarType::I32,
                    },
                    rvalue: Rvalue::Use(Operand::Const(ConstValue::I32(2))),
                },
                assign(
                    update,
                    Rvalue::Binary {
                        op: MirBinaryOp::Add,
                        lhs: copy(iterator),
                        rhs: Operand::Const(ConstValue::I32(step)),
                        ty: ScalarType::I32,
                    },
                ),
                assign(iterator, Rvalue::Use(copy(update))),
            ],
            terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
        });
        blocks.push(BasicBlock {
            statements: Vec::new(),
            terminator: Terminator::Return(Some(copy(iterator))),
        });
        SingleLoopFixture {
            function: MirFunction {
                symbol: SymbolId::from_raw(1),
                sig: FunctionSig {
                    params: Vec::new(),
                    ret: HirType::I32,
                },
                locals,
                blocks,
                entry: BasicBlockId::from_raw(0),
            },
            iterator,
            array,
            condition,
        }
    }

    fn triangular_nest() -> MirFunction {
        let mut locals = Arena::new();
        let array = push_local(
            &mut locals,
            "a",
            MirType::I32,
            Some(MirObjectType {
                element: ScalarType::I32,
                dims: vec![16],
            }),
            LocalKind::Source,
        );
        let i = push_local(&mut locals, "i", MirType::I32, None, LocalKind::Source);
        let j = push_local(&mut locals, "j", MirType::I32, None, LocalKind::Source);
        let outer_cond = push_local(
            &mut locals,
            "outer_cond",
            MirType::I32,
            None,
            LocalKind::Temp,
        );
        let inner_cond = push_local(
            &mut locals,
            "inner_cond",
            MirType::I32,
            None,
            LocalKind::Temp,
        );
        let next_i = push_local(&mut locals, "next_i", MirType::I32, None, LocalKind::Temp);
        let next_j = push_local(&mut locals, "next_j", MirType::I32, None, LocalKind::Temp);
        let mut blocks = Arena::new();
        blocks.push(BasicBlock {
            statements: vec![assign(i, Rvalue::Use(Operand::Const(ConstValue::I32(0))))],
            terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
        });
        blocks.push(BasicBlock {
            statements: vec![assign(
                outer_cond,
                Rvalue::Binary {
                    op: MirBinaryOp::Lt,
                    lhs: copy(i),
                    rhs: Operand::Const(ConstValue::I32(4)),
                    ty: ScalarType::I32,
                },
            )],
            terminator: Terminator::SwitchBool {
                discr: copy(outer_cond),
                false_target: BasicBlockId::from_raw(6),
                true_target: BasicBlockId::from_raw(2),
            },
        });
        blocks.push(BasicBlock {
            statements: vec![assign(j, Rvalue::Use(Operand::Const(ConstValue::I32(0))))],
            terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
        });
        blocks.push(BasicBlock {
            statements: vec![assign(
                inner_cond,
                Rvalue::Binary {
                    op: MirBinaryOp::Lt,
                    lhs: copy(j),
                    rhs: copy(i),
                    ty: ScalarType::I32,
                },
            )],
            terminator: Terminator::SwitchBool {
                discr: copy(inner_cond),
                false_target: BasicBlockId::from_raw(5),
                true_target: BasicBlockId::from_raw(4),
            },
        });
        blocks.push(BasicBlock {
            statements: vec![
                Statement::Assign {
                    place: Place::Index {
                        base: Box::new(Place::Local(array)),
                        index: copy(j),
                        stride: 1,
                        element: ScalarType::I32,
                    },
                    rvalue: Rvalue::Use(copy(i)),
                },
                assign(
                    next_j,
                    Rvalue::Binary {
                        op: MirBinaryOp::Add,
                        lhs: copy(j),
                        rhs: Operand::Const(ConstValue::I32(1)),
                        ty: ScalarType::I32,
                    },
                ),
                assign(j, Rvalue::Use(copy(next_j))),
            ],
            terminator: Terminator::Goto(BasicBlockId::from_raw(3)),
        });
        blocks.push(BasicBlock {
            statements: vec![
                assign(
                    next_i,
                    Rvalue::Binary {
                        op: MirBinaryOp::Add,
                        lhs: copy(i),
                        rhs: Operand::Const(ConstValue::I32(1)),
                        ty: ScalarType::I32,
                    },
                ),
                assign(i, Rvalue::Use(copy(next_i))),
            ],
            terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
        });
        blocks.push(BasicBlock {
            statements: Vec::new(),
            terminator: Terminator::Return(Some(copy(i))),
        });
        MirFunction {
            symbol: SymbolId::from_raw(2),
            sig: FunctionSig {
                params: Vec::new(),
                ret: HirType::I32,
            },
            locals,
            blocks,
            entry: BasicBlockId::from_raw(0),
        }
    }

    fn add_internal_branch(function: &mut MirFunction) {
        let Some(original_latch) = function.blocks.get(BasicBlockId::from_raw(2)).cloned() else {
            return;
        };
        let latch = function.blocks.push(BasicBlock {
            statements: original_latch.statements[2..].to_vec(),
            terminator: Terminator::Goto(BasicBlockId::from_raw(1)),
        });
        if let Some(body) = function.blocks.get_mut(BasicBlockId::from_raw(2)) {
            body.statements.truncate(2);
            body.terminator = Terminator::SwitchBool {
                discr: Operand::Const(ConstValue::I32(1)),
                false_target: latch,
                true_target: latch,
            };
        }
    }

    fn add_nonaffine_index(fixture: &mut SingleLoopFixture) {
        let parameter = push_local(
            &mut fixture.function.locals,
            "n",
            MirType::I32,
            None,
            LocalKind::Param,
        );
        let index = push_local(
            &mut fixture.function.locals,
            "index",
            MirType::I32,
            None,
            LocalKind::Temp,
        );
        if let Some(latch) = fixture.function.blocks.get_mut(BasicBlockId::from_raw(2)) {
            latch.statements.insert(
                0,
                assign(
                    index,
                    Rvalue::Binary {
                        op: MirBinaryOp::Mul,
                        lhs: copy(fixture.iterator),
                        rhs: copy(parameter),
                        ty: ScalarType::I32,
                    },
                ),
            );
            if let Statement::Assign {
                place:
                    Place::Index {
                        index: destination_index,
                        ..
                    },
                ..
            } = &mut latch.statements[1]
            {
                *destination_index = copy(index);
            }
        }
    }

    fn set_guard_bound(function: &mut MirFunction, bound: Operand) {
        if let Some(header) = function.blocks.get_mut(BasicBlockId::from_raw(1)) {
            if let Some(Statement::Assign {
                rvalue: Rvalue::Binary { rhs, .. },
                ..
            }) = header.statements.first_mut()
            {
                *rhs = bound;
            }
        }
    }

    fn push_local(
        locals: &mut Arena<LocalDecl>,
        name: &str,
        ty: MirType,
        object: Option<MirObjectType>,
        kind: LocalKind,
    ) -> LocalId {
        locals.push(LocalDecl {
            name: Some(name.to_string()),
            ty,
            object,
            kind,
        })
    }

    fn copy(local: LocalId) -> Operand {
        Operand::Copy(Box::new(Place::Local(local)))
    }

    fn assign(local: LocalId, rvalue: Rvalue) -> Statement {
        Statement::Assign {
            place: Place::Local(local),
            rvalue,
        }
    }
}
