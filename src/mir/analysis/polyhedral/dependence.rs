use std::error::Error;
use std::fmt;

use super::cooper::{Emptiness, SolverBudget, SolverLimits, UnknownReason, decide_emptiness};
use super::exact_int::{ExactBudget, ExactInt};
use super::presburger::{
    Conjunct, Constraint, IntegerMap, IntegerSet, LinearExpr, NormalizedConstraintRef,
    PresburgerError, PresburgerSpace, SpaceId, Variable,
};
use super::schedule::ScheduledDependence;
use super::scop::{
    ScheduleCoordinate, ScopAccess, ScopAccessKind, ScopAccessObject, ScopRegion, ScopStatementId,
};

/// Hard compile-time caps for one dependence-analysis session.
///
/// These limits bound analysis work, not target profitability. A caller must
/// conservatively reject a transformation when any cap is exhausted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DependenceLimits {
    exact_work_limit: u64,
    solver_limits: SolverLimits,
    pair_limit: usize,
    build_node_limit: usize,
    query_limit: usize,
    schedule_dimension_limit: usize,
}

impl DependenceLimits {
    pub(crate) const fn new(
        exact_work_limit: u64,
        solver_limits: SolverLimits,
        pair_limit: usize,
        build_node_limit: usize,
        query_limit: usize,
        schedule_dimension_limit: usize,
    ) -> Self {
        Self {
            exact_work_limit,
            solver_limits,
            pair_limit,
            build_node_limit,
            query_limit,
            schedule_dimension_limit,
        }
    }

    pub(crate) const fn bounded_default() -> Self {
        Self::new(
            20_000_000,
            SolverLimits::bounded_default(),
            4_096,
            250_000,
            4_096,
            32,
        )
    }
}

/// Aggregate deterministic budget shared by all pairs and queries in a SCoP.
pub(crate) struct DependenceBudget {
    exact: ExactBudget,
    solver: SolverBudget,
    pair_limit: usize,
    remaining_pairs: usize,
    build_node_limit: usize,
    remaining_build_nodes: usize,
    query_limit: usize,
    remaining_queries: usize,
    schedule_dimension_limit: usize,
}

impl DependenceBudget {
    pub(crate) const fn new(limits: DependenceLimits) -> Self {
        Self {
            exact: ExactBudget::new(limits.exact_work_limit),
            solver: SolverBudget::new(limits.solver_limits),
            pair_limit: limits.pair_limit,
            remaining_pairs: limits.pair_limit,
            build_node_limit: limits.build_node_limit,
            remaining_build_nodes: limits.build_node_limit,
            query_limit: limits.query_limit,
            remaining_queries: limits.query_limit,
            schedule_dimension_limit: limits.schedule_dimension_limit,
        }
    }

    fn charge_pair(&mut self) -> Result<(), DependenceError> {
        if self.remaining_pairs == 0 {
            return Err(DependenceError::Limit {
                kind: DependenceLimit::Pairs,
                requested: self.pair_limit.saturating_add(1),
                limit: self.pair_limit,
            });
        }
        self.remaining_pairs -= 1;
        Ok(())
    }

    fn charge_build_nodes(&mut self, nodes: usize) -> Result<(), DependenceError> {
        if nodes > self.remaining_build_nodes {
            return Err(DependenceError::Limit {
                kind: DependenceLimit::BuildNodes,
                requested: self
                    .build_node_limit
                    .saturating_sub(self.remaining_build_nodes)
                    .saturating_add(nodes),
                limit: self.build_node_limit,
            });
        }
        self.remaining_build_nodes -= nodes;
        Ok(())
    }

    fn charge_query(&mut self) -> Result<(), DependenceError> {
        if self.remaining_queries == 0 {
            return Err(DependenceError::Limit {
                kind: DependenceLimit::Queries,
                requested: self.query_limit.saturating_add(1),
                limit: self.query_limit,
            });
        }
        self.remaining_queries -= 1;
        Ok(())
    }

    fn check_schedule_dimensions(&mut self, dimensions: usize) -> Result<(), DependenceError> {
        self.charge_build_nodes(dimensions.saturating_add(1))?;
        if dimensions > self.schedule_dimension_limit {
            return Err(DependenceError::Limit {
                kind: DependenceLimit::ScheduleDimensions,
                requested: dimensions,
                limit: self.schedule_dimension_limit,
            });
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DependenceLimit {
    Pairs,
    BuildNodes,
    Queries,
    ScheduleDimensions,
    RelationDisjuncts,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum DependenceError {
    Presburger(PresburgerError),
    Limit {
        kind: DependenceLimit,
        requested: usize,
        limit: usize,
    },
    DomainHasRangeDimensions {
        side: AccessSide,
        range_dimensions: usize,
    },
    ExpressionSpaceMismatch {
        side: AccessSide,
        expected: PresburgerSpace,
        actual: PresburgerSpace,
    },
    SymbolSchemaMismatch {
        source: PresburgerSpace,
        sink: PresburgerSpace,
    },
    ScheduleRankMismatch {
        source: usize,
        sink: usize,
    },
    DimensionOverflow,
}

impl fmt::Display for DependenceError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Presburger(error) => error.fmt(formatter),
            Self::Limit {
                kind,
                requested,
                limit,
            } => write!(
                formatter,
                "dependence {kind:?} budget exceeded: requested {requested}, limit {limit}"
            ),
            Self::DomainHasRangeDimensions {
                side,
                range_dimensions,
            } => write!(
                formatter,
                "{side:?} statement domain unexpectedly has {range_dimensions} range dimensions"
            ),
            Self::ExpressionSpaceMismatch {
                side,
                expected,
                actual,
            } => write!(
                formatter,
                "{side:?} affine expression uses {actual:?}, expected exact statement space {expected:?}"
            ),
            Self::SymbolSchemaMismatch { source, sink } => write!(
                formatter,
                "source and sink do not share one stable symbol schema: {source:?} versus {sink:?}"
            ),
            Self::ScheduleRankMismatch { source, sink } => write!(
                formatter,
                "source schedule has {source} dimensions, sink schedule has {sink}"
            ),
            Self::DimensionOverflow => {
                formatter.write_str("dependence relation dimension count overflowed usize")
            }
        }
    }
}

impl Error for DependenceError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Presburger(error) => Some(error),
            Self::Limit { .. }
            | Self::DomainHasRangeDimensions { .. }
            | Self::ExpressionSpaceMismatch { .. }
            | Self::SymbolSchemaMismatch { .. }
            | Self::ScheduleRankMismatch { .. }
            | Self::DimensionOverflow => None,
        }
    }
}

impl From<PresburgerError> for DependenceError {
    fn from(error: PresburgerError) -> Self {
        Self::Presburger(error)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AccessSide {
    Source,
    Sink,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AccessEffect {
    Read,
    Write,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DependenceKind {
    Raw,
    War,
    Waw,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct EffectOrder {
    statement: usize,
    effect: usize,
}

impl EffectOrder {
    pub(crate) const fn new(statement: usize, effect: usize) -> Self {
        Self { statement, effect }
    }
}

/// One access with a proven memory-object identity.
///
/// `O` is intentionally opaque. Equality must come from the SCoP extractor's
/// alias proof; this module never compares source names or pointer values.
pub(crate) struct DependenceAccess<'a, O> {
    object: &'a O,
    effect: AccessEffect,
    domain: &'a IntegerSet,
    byte_offset: &'a LinearExpr,
    original_schedule: &'a [LinearExpr],
    order: EffectOrder,
}

impl<'a, O> DependenceAccess<'a, O> {
    pub(crate) const fn new(
        object: &'a O,
        effect: AccessEffect,
        domain: &'a IntegerSet,
        byte_offset: &'a LinearExpr,
        original_schedule: &'a [LinearExpr],
        order: EffectOrder,
    ) -> Self {
        Self {
            object,
            effect,
            domain,
            byte_offset,
            original_schedule,
            order,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SkipReason {
    ReadRead,
    ProvenDistinctObjects,
}

/// A relation that may contain source-before-sink conflicting instances.
pub(crate) struct DependenceRelation {
    kind: DependenceKind,
    map: IntegerMap,
    source_space: PresburgerSpace,
    sink_space: PresburgerSpace,
}

impl DependenceRelation {
    pub(crate) const fn kind(&self) -> DependenceKind {
        self.kind
    }

    pub(crate) const fn map(&self) -> &IntegerMap {
        &self.map
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum ConservativeReason {
    NonEmpty,
    Unknown(UnknownReason),
}

/// Result for one ordered static access pair.
///
/// Only `Independent` is a proof. `MayDepend`, including its `Unknown` case,
/// must block transformations which could reverse the relation.
pub(crate) enum PairDependence {
    Skipped(SkipReason),
    Independent(DependenceKind),
    MayDepend {
        relation: DependenceRelation,
        reason: ConservativeReason,
    },
}

/// Why complete region-level dependence information could not be produced.
///
/// A caller must feed `Incomplete` to schedule legality. None of these cases
/// may be treated as an empty dependence set.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum RegionDependenceIncomplete {
    Contract(RegionDependenceContract),
    Dependence(DependenceError),
    Unknown(UnknownReason),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RegionDependenceContract {
    EmptyStatementSet,
    RegionHasRangeDimensions,
    LoopDimensionCountMismatch,
    SymbolCountMismatch,
    InvalidSymbolDimension {
        symbol: usize,
    },
    StatementIdMismatch {
        statement: usize,
    },
    StatementSpaceMismatch {
        statement: u32,
    },
    ActiveLoopDepthMismatch {
        statement: u32,
    },
    OriginalScheduleArityMismatch {
        statement: u32,
    },
    InvalidOriginalIteration {
        statement: u32,
        dimension: usize,
    },
    InvalidOriginalSequence {
        statement: u32,
    },
    AccessOrderMismatch {
        statement: u32,
        access: usize,
    },
    UnsupportedElementWidth {
        statement: u32,
        access: usize,
        bytes: usize,
    },
    MissingMemoryOffset {
        statement: u32,
        access: usize,
    },
    UnexpectedScalarOffset {
        statement: u32,
        access: usize,
    },
    OffsetSpaceMismatch {
        statement: u32,
        access: usize,
    },
    MisalignedByteOffset {
        statement: u32,
        access: usize,
    },
    AccessCountOverflow,
    PairTraversalIncomplete {
        expected: usize,
        actual: usize,
    },
    FusionSchemaMismatch,
    FusionControlMismatch {
        dimension: usize,
    },
}

/// One owned, proven-nonempty dependence relation.
///
/// Domains borrow the immutable SCoP, while the relation itself is owned.
/// This avoids a self-referential collection and lets schedule legality create
/// a short-lived borrowed view without cloning Presburger maps.
pub(crate) struct RegionDependenceRecord<'region> {
    source_statement: ScopStatementId,
    source_domain: &'region IntegerSet,
    sink_statement: ScopStatementId,
    sink_domain: &'region IntegerSet,
    relation: DependenceRelation,
    source_order: EffectOrder,
    sink_order: EffectOrder,
}

impl RegionDependenceRecord<'_> {
    pub(crate) const fn kind(&self) -> DependenceKind {
        self.relation.kind()
    }

    pub(crate) const fn source_order(&self) -> EffectOrder {
        self.source_order
    }

    pub(crate) const fn sink_order(&self) -> EffectOrder {
        self.sink_order
    }
}

/// Complete result for all ordered static access pairs in one SCoP.
pub(crate) struct RegionDependences<'region> {
    region_space: PresburgerSpace,
    pair_count: usize,
    records: Vec<RegionDependenceRecord<'region>>,
}

impl<'region> RegionDependences<'region> {
    pub(crate) const fn pair_count(&self) -> usize {
        self.pair_count
    }

    pub(crate) fn records(&self) -> &[RegionDependenceRecord<'region>] {
        &self.records
    }

    /// Builds the borrowed input expected by schedule legality.
    ///
    /// PERF: the vector length is bounded by the dependence pair budget. The
    /// expensive relation payloads remain borrowed and are never cloned.
    pub(super) const fn region_space(&self) -> PresburgerSpace {
        self.region_space
    }

    pub(super) fn scheduled_dependences<'borrow>(
        &'borrow self,
    ) -> Vec<ScheduledDependence<'borrow, ScopStatementId>>
    where
        'region: 'borrow,
    {
        self.records
            .iter()
            .map(|record| {
                ScheduledDependence::new(
                    record.source_statement,
                    record.source_domain,
                    record.sink_statement,
                    record.sink_domain,
                    &record.relation,
                    record.source_order,
                    record.sink_order,
                )
            })
            .collect()
    }
}

pub(crate) enum RegionDependenceAnalysis<'region> {
    Complete(RegionDependences<'region>),
    Incomplete(RegionDependenceIncomplete),
}

/// Bounded result of the complete left-to-right cross-region traversal.
///
/// The original sibling order makes every right-to-left source relation
/// empty. Enumerating `left accesses x right accesses` therefore covers every
/// cross-region RAW, WAR, and WAW conflict exactly once.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FusionDependenceSummary {
    pair_count: usize,
    relation_count: usize,
    schedule_work: usize,
}

impl FusionDependenceSummary {
    pub(crate) const fn pair_count(self) -> usize {
        self.pair_count
    }

    pub(crate) const fn relation_count(self) -> usize {
        self.relation_count
    }

    pub(crate) const fn schedule_work(self) -> usize {
        self.schedule_work
    }
}

/// Complete result for the sibling-fusion schedule.
///
/// `Illegal` is an exact counterexample. Every incomplete schema, solver
/// `Unknown`, or resource limit remains distinct and must reject the rewrite.
pub(crate) enum FusionDependenceAnalysis {
    Complete(FusionDependenceSummary),
    Illegal,
    Incomplete(RegionDependenceIncomplete),
}

struct PreparedFusionAccess {
    object: ScopAccessObject,
    effect: AccessEffect,
    byte_offset: LinearExpr,
    order: EffectOrder,
}

struct PreparedFusionStatement {
    domain: IntegerSet,
    original_schedule: Vec<LinearExpr>,
    candidate_schedule: Vec<LinearExpr>,
    accesses: Vec<PreparedFusionAccess>,
}

struct FusionDependenceRecord {
    source_statement: usize,
    sink_statement: usize,
    relation: DependenceRelation,
    source_order: EffectOrder,
    sink_order: EffectOrder,
}

struct PreparedScopAccess {
    object: ScopAccessObject,
    effect: AccessEffect,
    byte_offset: LinearExpr,
    order: EffectOrder,
    self_pair_injective: bool,
}

struct PreparedScopStatement<'region> {
    id: ScopStatementId,
    domain: &'region IntegerSet,
    original_schedule: Vec<LinearExpr>,
    accesses: Vec<PreparedScopAccess>,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum DirectionQuery {
    Empty,
    NonEmpty,
    Unknown(UnknownReason),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Direction {
    SourceBeforeSink,
    Equal,
    SourceAfterSink,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum LexicographicLegality {
    Legal,
    Illegal,
    Unknown(UnknownReason),
}

/// Enumerates every ordered access pair in a strict SCoP and retains every
/// relation that the exact solver proves nonempty.
///
/// This is the only production adapter from SCoP discovery into dependence
/// analysis. In particular, callers cannot supply an arbitrary schedule slice:
/// the extractor's identity schedule is revalidated and materialized here.
pub(crate) fn analyze_scop_region<'region>(
    region: &'region ScopRegion,
    budget: &mut DependenceBudget,
) -> RegionDependenceAnalysis<'region> {
    let prepared = match prepare_scop_region(region, budget) {
        Ok(prepared) => prepared,
        Err(reason) => return RegionDependenceAnalysis::Incomplete(reason),
    };
    let total_accesses = match prepared.iter().try_fold(0_usize, |total, statement| {
        total.checked_add(statement.accesses.len())
    }) {
        Some(total) => total,
        None => {
            return RegionDependenceAnalysis::Incomplete(RegionDependenceIncomplete::Contract(
                RegionDependenceContract::AccessCountOverflow,
            ));
        }
    };
    let expected_pairs = match total_accesses.checked_mul(total_accesses) {
        Some(pairs) => pairs,
        None => {
            return RegionDependenceAnalysis::Incomplete(RegionDependenceIncomplete::Contract(
                RegionDependenceContract::AccessCountOverflow,
            ));
        }
    };
    let relation_id = relation_space_id(region.space().id());
    let mut pair_count = 0_usize;
    let mut records = Vec::new();

    // PERF: ordered A x A enumeration is intentionally quadratic. It is the
    // completeness requirement which captures reverse carried WAR/WAW edges;
    // `DependenceBudget::charge_pair` caps the work before each pair is built.
    for source_statement in &prepared {
        for source in &source_statement.accesses {
            for sink_statement in &prepared {
                for sink in &sink_statement.accesses {
                    pair_count = match pair_count.checked_add(1) {
                        Some(count) => count,
                        None => {
                            return RegionDependenceAnalysis::Incomplete(
                                RegionDependenceIncomplete::Contract(
                                    RegionDependenceContract::AccessCountOverflow,
                                ),
                            );
                        }
                    };
                    if let Err(error) = budget.charge_pair() {
                        return RegionDependenceAnalysis::Incomplete(
                            RegionDependenceIncomplete::Dependence(error),
                        );
                    }
                    // PERF: a same-static-access pair has equal effect order,
                    // so the dependence relation requires two distinct dynamic
                    // iterations. A proven-injective affine address makes that
                    // impossible without invoking four-IV Cooper elimination.
                    // Pointer identity is deliberate: equal affine expressions
                    // from different static effects still carry same-iteration
                    // RAW/WAR/WAW dependences and must reach the exact solver.
                    if std::ptr::eq(source, sink)
                        && source.effect == AccessEffect::Write
                        && source.self_pair_injective
                    {
                        continue;
                    }
                    let result = analyze_access_pair_after_charge(
                        relation_id,
                        DependenceAccess::new(
                            &source.object,
                            source.effect,
                            source_statement.domain,
                            &source.byte_offset,
                            &source_statement.original_schedule,
                            source.order,
                        ),
                        DependenceAccess::new(
                            &sink.object,
                            sink.effect,
                            sink_statement.domain,
                            &sink.byte_offset,
                            &sink_statement.original_schedule,
                            sink.order,
                        ),
                        budget,
                    );
                    match result {
                        Ok(PairDependence::Skipped(_) | PairDependence::Independent(_)) => {}
                        Ok(PairDependence::MayDepend {
                            relation,
                            reason: ConservativeReason::NonEmpty,
                        }) => {
                            if let Err(error) = budget.charge_build_nodes(1) {
                                return RegionDependenceAnalysis::Incomplete(
                                    RegionDependenceIncomplete::Dependence(error),
                                );
                            }
                            records.push(RegionDependenceRecord {
                                source_statement: source_statement.id,
                                source_domain: source_statement.domain,
                                sink_statement: sink_statement.id,
                                sink_domain: sink_statement.domain,
                                relation,
                                source_order: source.order,
                                sink_order: sink.order,
                            });
                        }
                        Ok(PairDependence::MayDepend {
                            reason: ConservativeReason::Unknown(reason),
                            ..
                        }) => {
                            return RegionDependenceAnalysis::Incomplete(
                                RegionDependenceIncomplete::Unknown(reason),
                            );
                        }
                        Err(error) => {
                            return RegionDependenceAnalysis::Incomplete(
                                RegionDependenceIncomplete::Dependence(error),
                            );
                        }
                    }
                }
            }
        }
    }

    if pair_count != expected_pairs {
        return RegionDependenceAnalysis::Incomplete(RegionDependenceIncomplete::Contract(
            RegionDependenceContract::PairTraversalIncomplete {
                expected: expected_pairs,
                actual: pair_count,
            },
        ));
    }
    RegionDependenceAnalysis::Complete(RegionDependences {
        region_space: region.space(),
        pair_count,
        records,
    })
}

/// Proves the fused `[execution-order IVs..., sibling phase]` schedule.
///
/// The old schedule is the sibling phase alone: every dynamic instance of the
/// left SCoP executes before every instance of the right SCoP. The candidate
/// moves that phase below all oriented loop dimensions, so equal iteration
/// points execute left then right. This adapter owns the complete
/// `left-accesses x right-accesses` traversal; callers cannot accidentally
/// certify fusion with a hand-picked producer/consumer pair.
pub(crate) fn analyze_fusion_regions(
    left: &ScopRegion,
    right: &ScopRegion,
    budget: &mut DependenceBudget,
) -> FusionDependenceAnalysis {
    let (left_statements, right_statements, schedule_work) =
        match prepare_fusion_regions(left, right, budget) {
            Ok(prepared) => prepared,
            Err(reason) => return FusionDependenceAnalysis::Incomplete(reason),
        };
    let left_accesses = match fusion_access_count(&left_statements) {
        Some(count) => count,
        None => {
            return FusionDependenceAnalysis::Incomplete(RegionDependenceIncomplete::Contract(
                RegionDependenceContract::AccessCountOverflow,
            ));
        }
    };
    let right_accesses = match fusion_access_count(&right_statements) {
        Some(count) => count,
        None => {
            return FusionDependenceAnalysis::Incomplete(RegionDependenceIncomplete::Contract(
                RegionDependenceContract::AccessCountOverflow,
            ));
        }
    };
    let expected_pairs = match left_accesses.checked_mul(right_accesses) {
        Some(pairs) => pairs,
        None => {
            return FusionDependenceAnalysis::Incomplete(RegionDependenceIncomplete::Contract(
                RegionDependenceContract::AccessCountOverflow,
            ));
        }
    };
    let relation_id = fusion_relation_space_id(left.space().id(), right.space().id());
    let mut pair_count = 0_usize;
    let mut records = Vec::new();

    // PERF: fusion only needs the L x R cross product. The old leading phase
    // proves every R -> L ordered relation empty, while the explicit pair cap
    // bounds this remaining quadratic traversal before relation construction.
    for (source_statement_index, source_statement) in left_statements.iter().enumerate() {
        for source in &source_statement.accesses {
            for (sink_statement_index, sink_statement) in right_statements.iter().enumerate() {
                for sink in &sink_statement.accesses {
                    pair_count = match pair_count.checked_add(1) {
                        Some(count) => count,
                        None => {
                            return FusionDependenceAnalysis::Incomplete(
                                RegionDependenceIncomplete::Contract(
                                    RegionDependenceContract::AccessCountOverflow,
                                ),
                            );
                        }
                    };
                    if let Err(error) = budget.charge_pair() {
                        return FusionDependenceAnalysis::Incomplete(
                            RegionDependenceIncomplete::Dependence(error),
                        );
                    }
                    let result = analyze_access_pair_after_charge(
                        relation_id,
                        DependenceAccess::new(
                            &source.object,
                            source.effect,
                            &source_statement.domain,
                            &source.byte_offset,
                            &source_statement.original_schedule,
                            source.order,
                        ),
                        DependenceAccess::new(
                            &sink.object,
                            sink.effect,
                            &sink_statement.domain,
                            &sink.byte_offset,
                            &sink_statement.original_schedule,
                            sink.order,
                        ),
                        budget,
                    );
                    match result {
                        Ok(PairDependence::Skipped(_) | PairDependence::Independent(_)) => {}
                        Ok(PairDependence::MayDepend {
                            relation,
                            reason: ConservativeReason::NonEmpty,
                        }) => {
                            if let Err(error) = budget.charge_build_nodes(1) {
                                return FusionDependenceAnalysis::Incomplete(
                                    RegionDependenceIncomplete::Dependence(error),
                                );
                            }
                            records.push(FusionDependenceRecord {
                                source_statement: source_statement_index,
                                sink_statement: sink_statement_index,
                                relation,
                                source_order: source.order,
                                sink_order: sink.order,
                            });
                        }
                        Ok(PairDependence::MayDepend {
                            reason: ConservativeReason::Unknown(reason),
                            ..
                        }) => {
                            return FusionDependenceAnalysis::Incomplete(
                                RegionDependenceIncomplete::Unknown(reason),
                            );
                        }
                        Err(error) => {
                            return FusionDependenceAnalysis::Incomplete(
                                RegionDependenceIncomplete::Dependence(error),
                            );
                        }
                    }
                }
            }
        }
    }

    if pair_count != expected_pairs {
        return FusionDependenceAnalysis::Incomplete(RegionDependenceIncomplete::Contract(
            RegionDependenceContract::PairTraversalIncomplete {
                expected: expected_pairs,
                actual: pair_count,
            },
        ));
    }

    for record in &records {
        let Some(source) = left_statements.get(record.source_statement) else {
            return FusionDependenceAnalysis::Incomplete(RegionDependenceIncomplete::Contract(
                RegionDependenceContract::PairTraversalIncomplete {
                    expected: records.len(),
                    actual: record.source_statement,
                },
            ));
        };
        let Some(sink) = right_statements.get(record.sink_statement) else {
            return FusionDependenceAnalysis::Incomplete(RegionDependenceIncomplete::Contract(
                RegionDependenceContract::PairTraversalIncomplete {
                    expected: records.len(),
                    actual: record.sink_statement,
                },
            ));
        };
        let schedule = SchedulePair::new(
            &source.candidate_schedule,
            &sink.candidate_schedule,
            record.source_order,
            record.sink_order,
        );
        match prove_lexicographically_forward(&record.relation, schedule, budget) {
            Ok(LexicographicLegality::Legal) => {}
            Ok(LexicographicLegality::Illegal) => {
                return FusionDependenceAnalysis::Illegal;
            }
            Ok(LexicographicLegality::Unknown(reason)) => {
                return FusionDependenceAnalysis::Incomplete(RegionDependenceIncomplete::Unknown(
                    reason,
                ));
            }
            Err(error) => {
                return FusionDependenceAnalysis::Incomplete(
                    RegionDependenceIncomplete::Dependence(error),
                );
            }
        }
    }
    FusionDependenceAnalysis::Complete(FusionDependenceSummary {
        pair_count,
        relation_count: records.len(),
        schedule_work,
    })
}

fn prepare_fusion_regions(
    left: &ScopRegion,
    right: &ScopRegion,
    budget: &mut DependenceBudget,
) -> Result<
    (
        Vec<PreparedFusionStatement>,
        Vec<PreparedFusionStatement>,
        usize,
    ),
    RegionDependenceIncomplete,
> {
    validate_fusion_schema(left, right)?;
    let left_space = left.space();
    let right_space = right.space();
    let right_rebound_space = PresburgerSpace::new(
        left_space.id(),
        right_space.domain_dimensions(),
        right_space.range_dimensions(),
        right_space.symbol_dimensions(),
        right_space.local_dimensions(),
    )
    .map_err(DependenceError::from)
    .map_err(RegionDependenceIncomplete::Dependence)?;
    let left_statements = prepare_fusion_side(left, left_space, 0, 0, budget)?;
    let right_statement_offset = left.statements().len();
    let right_statements = prepare_fusion_side(
        right,
        right_rebound_space,
        1,
        right_statement_offset,
        budget,
    )?;
    let schedule_work = left_statements
        .iter()
        .chain(&right_statements)
        .try_fold(0_usize, |work, statement| {
            work.checked_add(statement.original_schedule.len())?
                .checked_add(statement.candidate_schedule.len())
        })
        .ok_or_else(|| {
            RegionDependenceIncomplete::Contract(RegionDependenceContract::AccessCountOverflow)
        })?;
    Ok((left_statements, right_statements, schedule_work))
}

fn validate_fusion_schema(
    left: &ScopRegion,
    right: &ScopRegion,
) -> Result<(), RegionDependenceIncomplete> {
    validate_region_schema(left)?;
    validate_region_schema(right)?;
    if left.loops().is_empty()
        || left.loops().len() != right.loops().len()
        || left.space().domain_dimensions() != right.space().domain_dimensions()
        || left.space().range_dimensions() != right.space().range_dimensions()
        || left.space().symbol_dimensions() != right.space().symbol_dimensions()
        || left.symbols().len() != right.symbols().len()
    {
        return Err(RegionDependenceIncomplete::Contract(
            RegionDependenceContract::FusionSchemaMismatch,
        ));
    }
    for (index, (left_symbol, right_symbol)) in
        left.symbols().iter().zip(right.symbols()).enumerate()
    {
        if left_symbol.local() != right_symbol.local()
            || left_symbol.dimension() != Variable::Symbol(index)
            || right_symbol.dimension() != Variable::Symbol(index)
        {
            return Err(RegionDependenceIncomplete::Contract(
                RegionDependenceContract::FusionSchemaMismatch,
            ));
        }
    }
    for (dimension, (left_loop, right_loop)) in left.loops().iter().zip(right.loops()).enumerate() {
        if left_loop.dimension() != Variable::Domain(dimension)
            || right_loop.dimension() != Variable::Domain(dimension)
            || !left_loop.has_same_control_as(right_loop)
        {
            return Err(RegionDependenceIncomplete::Contract(
                RegionDependenceContract::FusionControlMismatch { dimension },
            ));
        }
    }
    Ok(())
}

fn prepare_fusion_side(
    region: &ScopRegion,
    target_space: PresburgerSpace,
    phase: u32,
    statement_offset: usize,
    budget: &mut DependenceBudget,
) -> Result<Vec<PreparedFusionStatement>, RegionDependenceIncomplete> {
    budget
        .charge_build_nodes(region.statements().len().saturating_add(1))
        .map_err(RegionDependenceIncomplete::Dependence)?;
    let mut statements = Vec::with_capacity(region.statements().len());
    for (statement_index, statement) in region.statements().iter().enumerate() {
        let expected_id = u32::try_from(statement_index).map_err(|_| {
            RegionDependenceIncomplete::Contract(RegionDependenceContract::StatementIdMismatch {
                statement: statement_index,
            })
        })?;
        if statement.id().raw() != expected_id {
            return Err(RegionDependenceIncomplete::Contract(
                RegionDependenceContract::StatementIdMismatch {
                    statement: statement_index,
                },
            ));
        }
        validate_statement_schema(
            region,
            statement.id().raw(),
            statement.iteration_domain().space(),
            statement.active_loop_depth(),
        )?;
        let global_statement = statement_offset.checked_add(statement_index).ok_or(
            RegionDependenceIncomplete::Contract(RegionDependenceContract::AccessCountOverflow),
        )?;
        let domain = rebind_integer_set(statement.iteration_domain(), target_space, budget)?;
        let original_schedule = vec![LinearExpr::from_constant(
            target_space,
            ExactInt::from(u64::from(phase)),
        )];
        let candidate_schedule = fusion_candidate_schedule(region, target_space, phase, budget)?;
        budget
            .charge_build_nodes(
                original_schedule
                    .len()
                    .saturating_add(candidate_schedule.len())
                    .saturating_add(statement.accesses().len())
                    .saturating_add(1),
            )
            .map_err(RegionDependenceIncomplete::Dependence)?;
        let mut accesses = Vec::with_capacity(statement.accesses().len());
        let mut previous_order = None;
        for (access_index, access) in statement.accesses().iter().enumerate() {
            if previous_order.is_some_and(|previous| previous >= access.order()) {
                return Err(RegionDependenceIncomplete::Contract(
                    RegionDependenceContract::AccessOrderMismatch {
                        statement: statement.id().raw(),
                        access: access_index,
                    },
                ));
            }
            previous_order = Some(access.order());
            let offset = prepare_scop_byte_offset(
                region.space(),
                statement.id().raw(),
                access_index,
                access.object(),
                access.offset(),
                access.element_size_bytes(),
                budget,
            )?;
            accesses.push(PreparedFusionAccess {
                object: access.object(),
                effect: match access.kind() {
                    ScopAccessKind::Read => AccessEffect::Read,
                    ScopAccessKind::Write => AccessEffect::Write,
                },
                byte_offset: rebind_linear_expression(&offset, target_space, budget)?,
                order: EffectOrder::new(global_statement, access.order()),
            });
        }
        statements.push(PreparedFusionStatement {
            domain,
            original_schedule,
            candidate_schedule,
            accesses,
        });
    }
    Ok(statements)
}

fn fusion_candidate_schedule(
    region: &ScopRegion,
    target_space: PresburgerSpace,
    phase: u32,
    budget: &mut DependenceBudget,
) -> Result<Vec<LinearExpr>, RegionDependenceIncomplete> {
    let coordinate_count =
        region
            .loops()
            .len()
            .checked_add(1)
            .ok_or(RegionDependenceIncomplete::Contract(
                RegionDependenceContract::AccessCountOverflow,
            ))?;
    let mut schedule = Vec::with_capacity(coordinate_count);
    for (dimension, counted_loop) in region.loops().iter().enumerate() {
        let orientation = if counted_loop.step() > 0 {
            1_i32
        } else if counted_loop.step() < 0 {
            -1_i32
        } else {
            return Err(RegionDependenceIncomplete::Contract(
                RegionDependenceContract::FusionControlMismatch { dimension },
            ));
        };
        schedule.push(
            LinearExpr::new(
                target_space,
                ExactInt::ZERO,
                [(Variable::Domain(dimension), ExactInt::from(orientation))],
                &mut budget.exact,
            )
            .map_err(DependenceError::from)
            .map_err(RegionDependenceIncomplete::Dependence)?,
        );
    }
    schedule.push(LinearExpr::from_constant(
        target_space,
        ExactInt::from(u64::from(phase)),
    ));
    Ok(schedule)
}

fn fusion_access_count(statements: &[PreparedFusionStatement]) -> Option<usize> {
    statements.iter().try_fold(0_usize, |count, statement| {
        count.checked_add(statement.accesses.len())
    })
}

fn fusion_relation_space_id(left: SpaceId, right: SpaceId) -> SpaceId {
    SpaceId::new(left.get().rotate_left(13) ^ right.get().rotate_right(11) ^ 0x4655_5349_4f4e_4445)
}

fn rebind_integer_set(
    source: &IntegerSet,
    target_space: PresburgerSpace,
    budget: &mut DependenceBudget,
) -> Result<IntegerSet, RegionDependenceIncomplete> {
    require_rebind_compatible(source.space(), target_space)?;
    budget
        .charge_build_nodes(source.disjuncts().len().saturating_add(1))
        .map_err(RegionDependenceIncomplete::Dependence)?;
    let mut disjuncts = Vec::with_capacity(source.disjuncts().len());
    for conjunct in source.disjuncts() {
        if conjunct.is_structurally_false() {
            disjuncts.push(Conjunct::false_conjunct(target_space));
            continue;
        }
        budget
            .charge_build_nodes(conjunct.constraints().len().saturating_add(1))
            .map_err(RegionDependenceIncomplete::Dependence)?;
        let mut constraints = Vec::with_capacity(conjunct.constraints().len());
        for constraint in conjunct.constraints() {
            constraints.push(rebind_constraint(constraint, target_space, budget)?);
        }
        disjuncts.push(
            Conjunct::new(target_space, constraints, &mut budget.exact)
                .map_err(DependenceError::from)
                .map_err(RegionDependenceIncomplete::Dependence)?,
        );
    }
    IntegerSet::new(target_space, disjuncts, &mut budget.exact)
        .map_err(DependenceError::from)
        .map_err(RegionDependenceIncomplete::Dependence)
}

fn rebind_constraint(
    source: &Constraint,
    target_space: PresburgerSpace,
    budget: &mut DependenceBudget,
) -> Result<Constraint, RegionDependenceIncomplete> {
    match source.normalized() {
        NormalizedConstraintRef::Contradiction => Constraint::eq_zero(
            LinearExpr::from_constant(target_space, ExactInt::ONE),
            &mut budget.exact,
        ),
        NormalizedConstraintRef::EqZero(expression) => Constraint::eq_zero(
            rebind_linear_expression(expression, target_space, budget)?,
            &mut budget.exact,
        ),
        NormalizedConstraintRef::LeZero(expression) => Constraint::le_zero(
            rebind_linear_expression(expression, target_space, budget)?,
            &mut budget.exact,
        ),
        NormalizedConstraintRef::Congruence {
            expression,
            modulus,
        } => Constraint::congruence(
            rebind_linear_expression(expression, target_space, budget)?,
            budgeted_clone_integer(modulus, &mut budget.exact)
                .map_err(DependenceError::from)
                .map_err(RegionDependenceIncomplete::Dependence)?,
            &mut budget.exact,
        ),
    }
    .map_err(DependenceError::from)
    .map_err(RegionDependenceIncomplete::Dependence)
}

fn rebind_linear_expression(
    source: &LinearExpr,
    target_space: PresburgerSpace,
    budget: &mut DependenceBudget,
) -> Result<LinearExpr, RegionDependenceIncomplete> {
    require_rebind_compatible(source.space(), target_space)?;
    let constant = budgeted_clone_integer(source.constant_term(), &mut budget.exact)
        .map_err(DependenceError::from)
        .map_err(RegionDependenceIncomplete::Dependence)?;
    let mut terms = Vec::with_capacity(source.term_count());
    for (variable, coefficient) in source.terms() {
        terms.push((
            variable,
            budgeted_clone_integer(coefficient, &mut budget.exact)
                .map_err(DependenceError::from)
                .map_err(RegionDependenceIncomplete::Dependence)?,
        ));
    }
    LinearExpr::new(target_space, constant, terms, &mut budget.exact)
        .map_err(DependenceError::from)
        .map_err(RegionDependenceIncomplete::Dependence)
}

fn require_rebind_compatible(
    source: PresburgerSpace,
    target: PresburgerSpace,
) -> Result<(), RegionDependenceIncomplete> {
    if source.domain_dimensions() == target.domain_dimensions()
        && source.range_dimensions() == target.range_dimensions()
        && source.symbol_dimensions() == target.symbol_dimensions()
        && source.local_dimensions() == target.local_dimensions()
    {
        Ok(())
    } else {
        Err(RegionDependenceIncomplete::Contract(
            RegionDependenceContract::FusionSchemaMismatch,
        ))
    }
}

fn prepare_scop_region<'region>(
    region: &'region ScopRegion,
    budget: &mut DependenceBudget,
) -> Result<Vec<PreparedScopStatement<'region>>, RegionDependenceIncomplete> {
    validate_region_schema(region)?;
    budget
        .charge_build_nodes(region.statements().len().saturating_add(1))
        .map_err(RegionDependenceIncomplete::Dependence)?;

    let mut prepared = Vec::with_capacity(region.statements().len());
    for (statement_index, statement) in region.statements().iter().enumerate() {
        let expected_id = u32::try_from(statement_index).map_err(|_| {
            RegionDependenceIncomplete::Contract(RegionDependenceContract::StatementIdMismatch {
                statement: statement_index,
            })
        })?;
        if statement.id().raw() != expected_id {
            return Err(RegionDependenceIncomplete::Contract(
                RegionDependenceContract::StatementIdMismatch {
                    statement: statement_index,
                },
            ));
        }
        validate_statement_schema(
            region,
            statement.id().raw(),
            statement.iteration_domain().space(),
            statement.active_loop_depth(),
        )?;
        let original_schedule = materialize_scop_identity_schedule(
            region,
            statement.id().raw(),
            statement.original_schedule().coordinates(),
            budget,
        )?;
        budget
            .charge_build_nodes(statement.accesses().len().saturating_add(1))
            .map_err(RegionDependenceIncomplete::Dependence)?;
        let mut accesses = Vec::with_capacity(statement.accesses().len());
        let mut previous_order = None;
        for (access_index, access) in statement.accesses().iter().enumerate() {
            if previous_order.is_some_and(|previous| previous >= access.order()) {
                return Err(RegionDependenceIncomplete::Contract(
                    RegionDependenceContract::AccessOrderMismatch {
                        statement: statement.id().raw(),
                        access: access_index,
                    },
                ));
            }
            previous_order = Some(access.order());
            accesses.push(prepare_scop_access(
                region,
                statement_index,
                statement.id().raw(),
                access_index,
                access,
                budget,
            )?);
        }
        prepared.push(PreparedScopStatement {
            id: statement.id(),
            domain: statement.iteration_domain(),
            original_schedule,
            accesses,
        });
    }
    Ok(prepared)
}

fn validate_region_schema(region: &ScopRegion) -> Result<(), RegionDependenceIncomplete> {
    let space = region.space();
    if region.statements().is_empty() {
        return Err(RegionDependenceIncomplete::Contract(
            RegionDependenceContract::EmptyStatementSet,
        ));
    }
    if space.range_dimensions() != 0 {
        return Err(RegionDependenceIncomplete::Contract(
            RegionDependenceContract::RegionHasRangeDimensions,
        ));
    }
    if space.domain_dimensions() != region.loops().len() {
        return Err(RegionDependenceIncomplete::Contract(
            RegionDependenceContract::LoopDimensionCountMismatch,
        ));
    }
    if space.symbol_dimensions() != region.symbols().len() {
        return Err(RegionDependenceIncomplete::Contract(
            RegionDependenceContract::SymbolCountMismatch,
        ));
    }
    for (index, symbol) in region.symbols().iter().enumerate() {
        if symbol.dimension() != Variable::Symbol(index) {
            return Err(RegionDependenceIncomplete::Contract(
                RegionDependenceContract::InvalidSymbolDimension { symbol: index },
            ));
        }
    }
    Ok(())
}

fn validate_statement_schema(
    region: &ScopRegion,
    statement: u32,
    statement_space: PresburgerSpace,
    active_loop_depth: usize,
) -> Result<(), RegionDependenceIncomplete> {
    if statement_space != region.space() {
        return Err(RegionDependenceIncomplete::Contract(
            RegionDependenceContract::StatementSpaceMismatch { statement },
        ));
    }
    if active_loop_depth != region.loops().len() {
        return Err(RegionDependenceIncomplete::Contract(
            RegionDependenceContract::ActiveLoopDepthMismatch { statement },
        ));
    }
    Ok(())
}

fn materialize_scop_identity_schedule(
    region: &ScopRegion,
    statement: u32,
    coordinates: &[ScheduleCoordinate],
    budget: &mut DependenceBudget,
) -> Result<Vec<LinearExpr>, RegionDependenceIncomplete> {
    let expected_arity = match region.loops().len().checked_add(1) {
        Some(arity) => arity,
        None => {
            return Err(RegionDependenceIncomplete::Contract(
                RegionDependenceContract::OriginalScheduleArityMismatch { statement },
            ));
        }
    };
    if coordinates.len() != expected_arity {
        return Err(RegionDependenceIncomplete::Contract(
            RegionDependenceContract::OriginalScheduleArityMismatch { statement },
        ));
    }
    budget
        .charge_build_nodes(coordinates.len().saturating_add(1))
        .map_err(RegionDependenceIncomplete::Dependence)?;

    let space = region.space();
    let mut expressions = Vec::with_capacity(coordinates.len());
    for (dimension, scop_loop) in region.loops().iter().enumerate() {
        let expected_orientation = if scop_loop.step() > 0 {
            1
        } else if scop_loop.step() < 0 {
            -1
        } else {
            return Err(RegionDependenceIncomplete::Contract(
                RegionDependenceContract::InvalidOriginalIteration {
                    statement,
                    dimension,
                },
            ));
        };
        let Some(ScheduleCoordinate::Iteration {
            dimension: coordinate_dimension,
            orientation,
        }) = coordinates.get(dimension)
        else {
            return Err(RegionDependenceIncomplete::Contract(
                RegionDependenceContract::InvalidOriginalIteration {
                    statement,
                    dimension,
                },
            ));
        };
        if scop_loop.dimension() != Variable::Domain(dimension)
            || *coordinate_dimension != Variable::Domain(dimension)
            || *orientation != expected_orientation
        {
            return Err(RegionDependenceIncomplete::Contract(
                RegionDependenceContract::InvalidOriginalIteration {
                    statement,
                    dimension,
                },
            ));
        }
        expressions.push(
            LinearExpr::new(
                space,
                ExactInt::ZERO,
                [(
                    Variable::Domain(dimension),
                    ExactInt::from(i32::from(*orientation)),
                )],
                &mut budget.exact,
            )
            .map_err(DependenceError::from)
            .map_err(RegionDependenceIncomplete::Dependence)?,
        );
    }
    if coordinates.last() != Some(&ScheduleCoordinate::Sequence(statement)) {
        return Err(RegionDependenceIncomplete::Contract(
            RegionDependenceContract::InvalidOriginalSequence { statement },
        ));
    }
    expressions.push(LinearExpr::from_constant(
        space,
        ExactInt::from(u64::from(statement)),
    ));
    Ok(expressions)
}

fn prepare_scop_access(
    region: &ScopRegion,
    statement_index: usize,
    statement: u32,
    access_index: usize,
    access: &ScopAccess,
    budget: &mut DependenceBudget,
) -> Result<PreparedScopAccess, RegionDependenceIncomplete> {
    let byte_offset = prepare_scop_byte_offset(
        region.space(),
        statement,
        access_index,
        access.object(),
        access.offset(),
        access.element_size_bytes(),
        budget,
    )?;
    let effect = match access.kind() {
        ScopAccessKind::Read => AccessEffect::Read,
        ScopAccessKind::Write => AccessEffect::Write,
    };
    Ok(PreparedScopAccess {
        object: access.object(),
        effect,
        byte_offset,
        order: EffectOrder::new(statement_index, access.order()),
        self_pair_injective: scop_access_is_injective(region, access),
    })
}

fn scop_access_is_injective(region: &ScopRegion, access: &ScopAccess) -> bool {
    if matches!(access.object(), ScopAccessObject::Scalar(_)) {
        return false;
    }
    let Some(offset) = access.offset() else {
        return false;
    };
    if offset
        .terms()
        .any(|(variable, _)| matches!(variable, Variable::Range(_) | Variable::Local(_)))
    {
        return false;
    }
    let mut digits = Vec::with_capacity(region.loops().len());
    for counted_loop in region.loops() {
        let Some(index_span) = counted_loop.constant_execution_index_span() else {
            return false;
        };
        if index_span == 0 {
            continue;
        }
        let coefficient = match offset.coefficient(counted_loop.dimension()) {
            Some(coefficient) => match coefficient.to_i128() {
                Some(coefficient) => coefficient,
                None => return false,
            },
            None => 0,
        };
        let Some(unit) = coefficient
            .checked_mul(i128::from(counted_loop.step()))
            .and_then(i128::checked_abs)
            .and_then(|unit| u128::try_from(unit).ok())
        else {
            return false;
        };
        if unit == 0 {
            return false;
        }
        digits.push((unit, index_span));
    }
    affine_digits_are_injective(digits)
}

fn affine_digits_are_injective(mut digits: Vec<(u128, u128)>) -> bool {
    if digits.iter().any(|(unit, _)| *unit == 0) {
        return false;
    }
    match digits.as_slice() {
        // An empty/singleton iteration space has no distinct dynamic pair;
        // one varying affine digit is injective when its unit is non-zero.
        [] | [_] => return true,
        [(unit_0, span_0), (unit_1, span_1)] => {
            // For b0*k0 + b1*k1, every non-zero integer-kernel vector is a
            // multiple of (b1/g, -b0/g). The bounded rectangle is injective
            // exactly when that primitive vector cannot fit in at least one
            // coordinate. This proves useful non-radix shapes without search.
            let gcd = gcd_u128(*unit_0, *unit_1);
            return unit_1 / gcd > *span_0 || unit_0 / gcd > *span_1;
        }
        _ => {}
    }

    // For higher-dimensional accesses, retain a sufficient mixed-radix
    // certificate. Failure means only "not proven" and falls back to the
    // complete Presburger relation; it never classifies a pair independent.
    digits.sort_unstable_by_key(|(unit, _)| *unit);
    let mut lower_digit_span = 0_u128;
    for (unit, index_span) in digits {
        // If this digit's minimum non-zero contribution exceeds every value
        // representable by lower digits, two different tuples cannot cancel.
        if unit <= lower_digit_span {
            return false;
        }
        let Some(contribution) = unit.checked_mul(index_span) else {
            return false;
        };
        let Some(next_span) = lower_digit_span.checked_add(contribution) else {
            return false;
        };
        lower_digit_span = next_span;
    }
    true
}

fn gcd_u128(mut lhs: u128, mut rhs: u128) -> u128 {
    while rhs != 0 {
        let remainder = lhs % rhs;
        lhs = rhs;
        rhs = remainder;
    }
    lhs
}

fn prepare_scop_byte_offset(
    space: PresburgerSpace,
    statement: u32,
    access: usize,
    object: ScopAccessObject,
    offset: Option<&LinearExpr>,
    element_size_bytes: usize,
    budget: &mut DependenceBudget,
) -> Result<LinearExpr, RegionDependenceIncomplete> {
    if element_size_bytes != 4 {
        return Err(RegionDependenceIncomplete::Contract(
            RegionDependenceContract::UnsupportedElementWidth {
                statement,
                access,
                bytes: element_size_bytes,
            },
        ));
    }
    match (object, offset) {
        (ScopAccessObject::Scalar(_), None) => Ok(LinearExpr::zero(space)),
        (ScopAccessObject::Scalar(_), Some(_)) => Err(RegionDependenceIncomplete::Contract(
            RegionDependenceContract::UnexpectedScalarOffset { statement, access },
        )),
        (ScopAccessObject::LocalObject(_) | ScopAccessObject::Global(_), None) => {
            Err(RegionDependenceIncomplete::Contract(
                RegionDependenceContract::MissingMemoryOffset { statement, access },
            ))
        }
        (ScopAccessObject::LocalObject(_) | ScopAccessObject::Global(_), Some(offset)) => {
            if offset.space() != space {
                return Err(RegionDependenceIncomplete::Contract(
                    RegionDependenceContract::OffsetSpaceMismatch { statement, access },
                ));
            }
            budget
                .charge_build_nodes(offset.term_count().saturating_add(1))
                .map_err(RegionDependenceIncomplete::Dependence)?;
            if !exact_multiple_of_four(offset.constant_term(), &mut budget.exact)? {
                return Err(RegionDependenceIncomplete::Contract(
                    RegionDependenceContract::MisalignedByteOffset { statement, access },
                ));
            }
            for (_, coefficient) in offset.terms() {
                if !exact_multiple_of_four(coefficient, &mut budget.exact)? {
                    return Err(RegionDependenceIncomplete::Contract(
                        RegionDependenceContract::MisalignedByteOffset { statement, access },
                    ));
                }
            }
            offset
                .lift_locals(space, &mut budget.exact)
                .map_err(DependenceError::from)
                .map_err(RegionDependenceIncomplete::Dependence)
        }
    }
}

fn exact_multiple_of_four(
    value: &ExactInt,
    budget: &mut ExactBudget,
) -> Result<bool, RegionDependenceIncomplete> {
    let (_, remainder) = value
        .div_rem_euclid(&ExactInt::from(4_i32), budget)
        .map_err(PresburgerError::from)
        .map_err(DependenceError::from)
        .map_err(RegionDependenceIncomplete::Dependence)?;
    Ok(remainder.is_zero())
}

fn relation_space_id(region_id: SpaceId) -> SpaceId {
    // The ID names one stable relation schema; individual access pairs do not
    // need distinct IDs because they share tuple and symbol meanings.
    SpaceId::new(region_id.get().rotate_left(17) ^ 0x4445_5045_4e44_454e)
}

/// Builds and immediately classifies one exact conflicting-access relation.
pub(crate) fn analyze_access_pair<O: Eq>(
    relation_id: SpaceId,
    source: DependenceAccess<'_, O>,
    sink: DependenceAccess<'_, O>,
    budget: &mut DependenceBudget,
) -> Result<PairDependence, DependenceError> {
    budget.charge_pair()?;
    analyze_access_pair_after_charge(relation_id, source, sink, budget)
}

/// Classifies a pair after its complete A x A traversal slot was charged.
///
/// Keeping the charge outside this helper lets the region adapter use a
/// proven-injective self-pair shortcut without weakening pair resource caps.
fn analyze_access_pair_after_charge<O: Eq>(
    relation_id: SpaceId,
    source: DependenceAccess<'_, O>,
    sink: DependenceAccess<'_, O>,
    budget: &mut DependenceBudget,
) -> Result<PairDependence, DependenceError> {
    let Some(kind) = dependence_kind(source.effect, sink.effect) else {
        return Ok(PairDependence::Skipped(SkipReason::ReadRead));
    };
    if source.object != sink.object {
        return Ok(PairDependence::Skipped(SkipReason::ProvenDistinctObjects));
    }

    let relation = build_relation(relation_id, kind, &source, &sink, budget)?;
    budget.charge_query()?;
    let solver_set = flatten_relation(&relation, budget)?;
    match decide_emptiness(&solver_set, &mut budget.solver, &mut budget.exact) {
        Emptiness::Empty => Ok(PairDependence::Independent(kind)),
        Emptiness::NonEmpty => Ok(PairDependence::MayDepend {
            relation,
            reason: ConservativeReason::NonEmpty,
        }),
        Emptiness::Unknown(reason) => Ok(PairDependence::MayDepend {
            relation,
            reason: ConservativeReason::Unknown(reason),
        }),
    }
}

fn dependence_kind(source: AccessEffect, sink: AccessEffect) -> Option<DependenceKind> {
    match (source, sink) {
        (AccessEffect::Write, AccessEffect::Read) => Some(DependenceKind::Raw),
        (AccessEffect::Read, AccessEffect::Write) => Some(DependenceKind::War),
        (AccessEffect::Write, AccessEffect::Write) => Some(DependenceKind::Waw),
        (AccessEffect::Read, AccessEffect::Read) => None,
    }
}

fn build_relation<O>(
    relation_id: SpaceId,
    kind: DependenceKind,
    source: &DependenceAccess<'_, O>,
    sink: &DependenceAccess<'_, O>,
    budget: &mut DependenceBudget,
) -> Result<DependenceRelation, DependenceError> {
    let source_space = source.domain.space();
    let sink_space = sink.domain.space();
    validate_access(AccessSide::Source, source, source_space, budget)?;
    validate_access(AccessSide::Sink, sink, sink_space, budget)?;
    if source.original_schedule.len() != sink.original_schedule.len() {
        return Err(DependenceError::ScheduleRankMismatch {
            source: source.original_schedule.len(),
            sink: sink.original_schedule.len(),
        });
    }
    budget.check_schedule_dimensions(source.original_schedule.len())?;
    if source_space.id() != sink_space.id()
        || source_space.symbol_dimensions() != sink_space.symbol_dimensions()
    {
        return Err(DependenceError::SymbolSchemaMismatch {
            source: source_space,
            sink: sink_space,
        });
    }

    let local_dimensions = source_space
        .local_dimensions()
        .checked_add(sink_space.local_dimensions())
        .ok_or(DependenceError::DimensionOverflow)?;
    let relation_space = PresburgerSpace::new(
        relation_id,
        source_space.domain_dimensions(),
        sink_space.domain_dimensions(),
        source_space.symbol_dimensions(),
        local_dimensions,
    )?;

    let tie_is_forward = source.order < sink.order;
    let branch_count = source
        .original_schedule
        .len()
        .checked_add(usize::from(tie_is_forward))
        .ok_or(DependenceError::DimensionOverflow)?;
    let domain_pairs = source
        .domain
        .disjuncts()
        .len()
        .checked_mul(sink.domain.disjuncts().len())
        .ok_or(DependenceError::DimensionOverflow)?;
    let requested_disjuncts = domain_pairs
        .checked_mul(branch_count)
        .ok_or(DependenceError::DimensionOverflow)?;
    if requested_disjuncts > super::presburger::MAX_DNF_DISJUNCTS {
        return Err(DependenceError::Limit {
            kind: DependenceLimit::RelationDisjuncts,
            requested: requested_disjuncts,
            limit: super::presburger::MAX_DNF_DISJUNCTS,
        });
    }
    budget.charge_build_nodes(requested_disjuncts.saturating_add(domain_pairs))?;

    let mut disjuncts = Vec::with_capacity(requested_disjuncts);
    for source_domain in source.domain.disjuncts() {
        for sink_domain in sink.domain.disjuncts() {
            for branch in 0..branch_count {
                let mut constraints = Vec::new();
                append_domain_constraints(
                    source_domain,
                    source_space,
                    relation_space,
                    AccessSide::Source,
                    &mut constraints,
                    budget,
                )?;
                append_domain_constraints(
                    sink_domain,
                    sink_space,
                    relation_space,
                    AccessSide::Sink,
                    &mut constraints,
                    budget,
                )?;

                let offset_difference = embedded_difference(
                    source.byte_offset,
                    source_space,
                    sink.byte_offset,
                    sink_space,
                    relation_space,
                    &mut budget.exact,
                )?;
                constraints.push(Constraint::eq_zero(offset_difference, &mut budget.exact)?);
                append_lexicographic_branch(
                    source.original_schedule,
                    source_space,
                    sink.original_schedule,
                    sink_space,
                    relation_space,
                    branch,
                    &mut constraints,
                    &mut budget.exact,
                )?;
                budget.charge_build_nodes(constraints.len().saturating_add(1))?;
                let conjunct = Conjunct::new(relation_space, constraints, &mut budget.exact)?;
                if !conjunct.is_structurally_false() {
                    disjuncts.push(conjunct);
                }
            }
        }
    }

    let map = IntegerMap::new(relation_space, disjuncts, &mut budget.exact)?;
    Ok(DependenceRelation {
        kind,
        map,
        source_space,
        sink_space,
    })
}

fn validate_access<O>(
    side: AccessSide,
    access: &DependenceAccess<'_, O>,
    expected_space: PresburgerSpace,
    budget: &mut DependenceBudget,
) -> Result<(), DependenceError> {
    if expected_space.range_dimensions() != 0 {
        return Err(DependenceError::DomainHasRangeDimensions {
            side,
            range_dimensions: expected_space.range_dimensions(),
        });
    }
    validate_expression_space(side, access.byte_offset, expected_space)?;
    for expression in access.original_schedule {
        budget.charge_build_nodes(expression.term_count().saturating_add(1))?;
        validate_expression_space(side, expression, expected_space)?;
    }
    Ok(())
}

fn validate_expression_space(
    side: AccessSide,
    expression: &LinearExpr,
    expected: PresburgerSpace,
) -> Result<(), DependenceError> {
    let actual = expression.space();
    if actual != expected {
        Err(DependenceError::ExpressionSpaceMismatch {
            side,
            expected,
            actual,
        })
    } else {
        Ok(())
    }
}

fn append_domain_constraints(
    conjunct: &Conjunct,
    source_space: PresburgerSpace,
    target_space: PresburgerSpace,
    side: AccessSide,
    output: &mut Vec<Constraint>,
    budget: &mut DependenceBudget,
) -> Result<(), DependenceError> {
    let local_offset = match side {
        AccessSide::Source => 0,
        AccessSide::Sink => target_space
            .local_dimensions()
            .saturating_sub(source_space.local_dimensions()),
    };
    for constraint in conjunct.constraints() {
        budget.charge_build_nodes(1)?;
        output.push(remap_constraint(
            constraint,
            source_space,
            target_space,
            side,
            local_offset,
            &mut budget.exact,
        )?);
    }
    Ok(())
}

fn remap_constraint(
    constraint: &Constraint,
    source_space: PresburgerSpace,
    target_space: PresburgerSpace,
    side: AccessSide,
    local_offset: usize,
    budget: &mut ExactBudget,
) -> Result<Constraint, PresburgerError> {
    match constraint.normalized() {
        NormalizedConstraintRef::Contradiction => {
            let false_expression = LinearExpr::from_constant(target_space, ExactInt::ONE);
            Constraint::eq_zero(false_expression, budget)
        }
        NormalizedConstraintRef::EqZero(expression) => Constraint::eq_zero(
            remap_expression(
                expression,
                source_space,
                target_space,
                side,
                local_offset,
                budget,
            )?,
            budget,
        ),
        NormalizedConstraintRef::LeZero(expression) => Constraint::le_zero(
            remap_expression(
                expression,
                source_space,
                target_space,
                side,
                local_offset,
                budget,
            )?,
            budget,
        ),
        NormalizedConstraintRef::Congruence {
            expression,
            modulus,
        } => Constraint::congruence(
            remap_expression(
                expression,
                source_space,
                target_space,
                side,
                local_offset,
                budget,
            )?,
            budgeted_clone_integer(modulus, budget)?,
            budget,
        ),
    }
}

fn remap_expression(
    expression: &LinearExpr,
    source_space: PresburgerSpace,
    target_space: PresburgerSpace,
    side: AccessSide,
    local_offset: usize,
    budget: &mut ExactBudget,
) -> Result<LinearExpr, PresburgerError> {
    if expression.space() != source_space {
        return Err(PresburgerError::SpaceMismatch {
            expected: source_space,
            actual: expression.space(),
        });
    }
    let constant = budgeted_clone_integer(expression.constant_term(), budget)?;
    let mut terms = Vec::with_capacity(expression.term_count());
    for (variable, coefficient) in expression.terms() {
        let variable = remap_variable(variable, side, local_offset);
        terms.push((variable, budgeted_clone_integer(coefficient, budget)?));
    }
    LinearExpr::new(target_space, constant, terms, budget)
}

fn remap_variable(variable: Variable, side: AccessSide, local_offset: usize) -> Variable {
    match (side, variable) {
        (AccessSide::Source, Variable::Domain(index)) => Variable::Domain(index),
        (AccessSide::Sink, Variable::Domain(index)) => Variable::Range(index),
        (_, Variable::Symbol(index)) => Variable::Symbol(index),
        (AccessSide::Source, Variable::Local(index)) => Variable::Local(index),
        (AccessSide::Sink, Variable::Local(index)) => {
            Variable::Local(local_offset.saturating_add(index))
        }
        (_, Variable::Range(index)) => Variable::Range(index),
    }
}

fn embedded_difference(
    source: &LinearExpr,
    source_space: PresburgerSpace,
    sink: &LinearExpr,
    sink_space: PresburgerSpace,
    target_space: PresburgerSpace,
    budget: &mut ExactBudget,
) -> Result<LinearExpr, PresburgerError> {
    let source = remap_expression(
        source,
        source_space,
        target_space,
        AccessSide::Source,
        0,
        budget,
    )?;
    let sink = remap_expression(
        sink,
        sink_space,
        target_space,
        AccessSide::Sink,
        source_space.local_dimensions(),
        budget,
    )?;
    source.sub(&sink, budget)
}

fn append_lexicographic_branch(
    source_schedule: &[LinearExpr],
    source_space: PresburgerSpace,
    sink_schedule: &[LinearExpr],
    sink_space: PresburgerSpace,
    target_space: PresburgerSpace,
    branch: usize,
    constraints: &mut Vec<Constraint>,
    budget: &mut ExactBudget,
) -> Result<(), PresburgerError> {
    let prefix_length = branch.min(source_schedule.len());
    for dimension in 0..prefix_length {
        let difference = embedded_difference(
            &source_schedule[dimension],
            source_space,
            &sink_schedule[dimension],
            sink_space,
            target_space,
            budget,
        )?;
        constraints.push(Constraint::eq_zero(difference, budget)?);
    }
    if branch < source_schedule.len() {
        let difference = embedded_difference(
            &source_schedule[branch],
            source_space,
            &sink_schedule[branch],
            sink_space,
            target_space,
            budget,
        )?;
        // Over integers, source < sink iff source - sink + 1 <= 0.
        let strict = difference.add(
            &LinearExpr::from_constant(target_space, ExactInt::ONE),
            budget,
        )?;
        constraints.push(Constraint::le_zero(strict, budget)?);
    }
    Ok(())
}

fn budgeted_clone_integer(
    value: &ExactInt,
    budget: &mut ExactBudget,
) -> Result<ExactInt, PresburgerError> {
    // ExactInt's representation has a hard limb cap. Paying by limb count
    // before Clone keeps every relation reconstruction inside ExactBudget.
    budget.consume(value.limb_len().max(1) as u64)?;
    Ok(value.clone())
}

fn flatten_relation(
    relation: &DependenceRelation,
    budget: &mut DependenceBudget,
) -> Result<IntegerSet, DependenceError> {
    build_solver_set(relation, QueryBranches::Existence, budget)
}

enum QueryBranches<'a> {
    Existence,
    Direction {
        schedule: SchedulePair<'a>,
        dimension: usize,
        direction: Direction,
        require_equal_prefix: bool,
    },
    LexicographicViolation {
        schedule: SchedulePair<'a>,
    },
}

/// Source/sink schedule expressions for a legality query.
pub(crate) struct SchedulePair<'a> {
    source: &'a [LinearExpr],
    sink: &'a [LinearExpr],
    source_order: EffectOrder,
    sink_order: EffectOrder,
}

impl<'a> SchedulePair<'a> {
    pub(crate) const fn new(
        source: &'a [LinearExpr],
        sink: &'a [LinearExpr],
        source_order: EffectOrder,
        sink_order: EffectOrder,
    ) -> Self {
        Self {
            source,
            sink,
            source_order,
            sink_order,
        }
    }
}

/// Queries one exact direction after optionally fixing all earlier schedule
/// components equal. `Empty` proves that direction cannot occur.
pub(crate) fn query_direction(
    relation: &DependenceRelation,
    schedule: SchedulePair<'_>,
    dimension: usize,
    direction: Direction,
    require_equal_prefix: bool,
    budget: &mut DependenceBudget,
) -> Result<DirectionQuery, DependenceError> {
    validate_query_schedule(relation, &schedule, budget)?;
    if dimension >= schedule.source.len() {
        return Err(DependenceError::ScheduleRankMismatch {
            source: schedule.source.len(),
            sink: dimension.saturating_add(1),
        });
    }
    budget.charge_query()?;
    let set = build_solver_set(
        relation,
        QueryBranches::Direction {
            schedule,
            dimension,
            direction,
            require_equal_prefix,
        },
        budget,
    )?;
    Ok(
        match decide_emptiness(&set, &mut budget.solver, &mut budget.exact) {
            Emptiness::Empty => DirectionQuery::Empty,
            Emptiness::NonEmpty => DirectionQuery::NonEmpty,
            Emptiness::Unknown(reason) => DirectionQuery::Unknown(reason),
        },
    )
}

/// Proves that every existing dependence remains lexicographically forward
/// under a candidate schedule (for example, an interchange permutation).
pub(crate) fn prove_lexicographically_forward(
    relation: &DependenceRelation,
    schedule: SchedulePair<'_>,
    budget: &mut DependenceBudget,
) -> Result<LexicographicLegality, DependenceError> {
    validate_query_schedule(relation, &schedule, budget)?;
    budget.charge_query()?;
    let set = build_solver_set(
        relation,
        QueryBranches::LexicographicViolation { schedule },
        budget,
    )?;
    Ok(
        match decide_emptiness(&set, &mut budget.solver, &mut budget.exact) {
            Emptiness::Empty => LexicographicLegality::Legal,
            Emptiness::NonEmpty => LexicographicLegality::Illegal,
            Emptiness::Unknown(reason) => LexicographicLegality::Unknown(reason),
        },
    )
}

fn validate_query_schedule(
    relation: &DependenceRelation,
    schedule: &SchedulePair<'_>,
    budget: &mut DependenceBudget,
) -> Result<(), DependenceError> {
    if schedule.source.len() != schedule.sink.len() {
        return Err(DependenceError::ScheduleRankMismatch {
            source: schedule.source.len(),
            sink: schedule.sink.len(),
        });
    }
    budget.check_schedule_dimensions(schedule.source.len())?;
    for expression in schedule.source {
        validate_expression_space(AccessSide::Source, expression, relation.source_space)?;
    }
    for expression in schedule.sink {
        validate_expression_space(AccessSide::Sink, expression, relation.sink_space)?;
    }
    Ok(())
}

fn build_solver_set(
    relation: &DependenceRelation,
    query: QueryBranches<'_>,
    budget: &mut DependenceBudget,
) -> Result<IntegerSet, DependenceError> {
    let relation_space = relation.map.space();
    let solver_domain_dimensions = relation_space
        .domain_dimensions()
        .checked_add(relation_space.range_dimensions())
        .ok_or(DependenceError::DimensionOverflow)?;
    let solver_space = PresburgerSpace::set(
        relation_space.id(),
        solver_domain_dimensions,
        relation_space.symbol_dimensions(),
        relation_space.local_dimensions(),
    )?;
    let branch_count = query_branch_count(&query);
    let requested_disjuncts = relation
        .map
        .disjuncts()
        .len()
        .checked_mul(branch_count)
        .ok_or(DependenceError::DimensionOverflow)?;
    if requested_disjuncts > super::presburger::MAX_DNF_DISJUNCTS {
        return Err(DependenceError::Limit {
            kind: DependenceLimit::RelationDisjuncts,
            requested: requested_disjuncts,
            limit: super::presburger::MAX_DNF_DISJUNCTS,
        });
    }
    budget.charge_build_nodes(requested_disjuncts.saturating_add(1))?;

    let mut disjuncts = Vec::with_capacity(requested_disjuncts);
    for conjunct in relation.map.disjuncts() {
        for branch in 0..branch_count {
            let mut constraints = Vec::new();
            append_flattened_constraints(
                conjunct,
                relation_space,
                solver_space,
                &mut constraints,
                budget,
            )?;
            append_query_branch(
                relation,
                &query,
                branch,
                solver_space,
                &mut constraints,
                &mut budget.exact,
            )?;
            budget.charge_build_nodes(constraints.len().saturating_add(1))?;
            let conjunct = Conjunct::new(solver_space, constraints, &mut budget.exact)?;
            if !conjunct.is_structurally_false() {
                disjuncts.push(conjunct);
            }
        }
    }
    IntegerSet::new(solver_space, disjuncts, &mut budget.exact).map_err(Into::into)
}

fn query_branch_count(query: &QueryBranches<'_>) -> usize {
    match query {
        QueryBranches::Existence | QueryBranches::Direction { .. } => 1,
        QueryBranches::LexicographicViolation { schedule } => schedule
            .source
            .len()
            .saturating_add(usize::from(schedule.source_order >= schedule.sink_order)),
    }
}

fn append_flattened_constraints(
    conjunct: &Conjunct,
    relation_space: PresburgerSpace,
    solver_space: PresburgerSpace,
    output: &mut Vec<Constraint>,
    budget: &mut DependenceBudget,
) -> Result<(), DependenceError> {
    for constraint in conjunct.constraints() {
        budget.charge_build_nodes(1)?;
        output.push(flatten_constraint(
            constraint,
            relation_space,
            solver_space,
            &mut budget.exact,
        )?);
    }
    Ok(())
}

fn flatten_constraint(
    constraint: &Constraint,
    relation_space: PresburgerSpace,
    solver_space: PresburgerSpace,
    budget: &mut ExactBudget,
) -> Result<Constraint, PresburgerError> {
    let rebuild = |expression: &LinearExpr, budget: &mut ExactBudget| {
        flatten_expression(expression, relation_space, solver_space, budget)
    };
    match constraint.normalized() {
        NormalizedConstraintRef::Contradiction => Constraint::eq_zero(
            LinearExpr::from_constant(solver_space, ExactInt::ONE),
            budget,
        ),
        NormalizedConstraintRef::EqZero(expression) => {
            Constraint::eq_zero(rebuild(expression, budget)?, budget)
        }
        NormalizedConstraintRef::LeZero(expression) => {
            Constraint::le_zero(rebuild(expression, budget)?, budget)
        }
        NormalizedConstraintRef::Congruence {
            expression,
            modulus,
        } => Constraint::congruence(
            rebuild(expression, budget)?,
            budgeted_clone_integer(modulus, budget)?,
            budget,
        ),
    }
}

fn flatten_expression(
    expression: &LinearExpr,
    relation_space: PresburgerSpace,
    solver_space: PresburgerSpace,
    budget: &mut ExactBudget,
) -> Result<LinearExpr, PresburgerError> {
    if expression.space() != relation_space {
        return Err(PresburgerError::SpaceMismatch {
            expected: relation_space,
            actual: expression.space(),
        });
    }
    let constant = budgeted_clone_integer(expression.constant_term(), budget)?;
    let mut terms = Vec::with_capacity(expression.term_count());
    for (variable, coefficient) in expression.terms() {
        let variable = match variable {
            Variable::Domain(index) => Variable::Domain(index),
            Variable::Range(index) => {
                Variable::Domain(relation_space.domain_dimensions().saturating_add(index))
            }
            Variable::Symbol(index) => Variable::Symbol(index),
            Variable::Local(index) => Variable::Local(index),
        };
        terms.push((variable, budgeted_clone_integer(coefficient, budget)?));
    }
    LinearExpr::new(solver_space, constant, terms, budget)
}

fn append_query_branch(
    relation: &DependenceRelation,
    query: &QueryBranches<'_>,
    branch: usize,
    solver_space: PresburgerSpace,
    constraints: &mut Vec<Constraint>,
    budget: &mut ExactBudget,
) -> Result<(), PresburgerError> {
    match query {
        QueryBranches::Existence => Ok(()),
        QueryBranches::Direction {
            schedule,
            dimension,
            direction,
            require_equal_prefix,
        } => {
            if *require_equal_prefix {
                append_schedule_equalities(
                    relation,
                    schedule,
                    *dimension,
                    solver_space,
                    constraints,
                    budget,
                )?;
            }
            let difference = flattened_schedule_difference(
                relation,
                &schedule.source[*dimension],
                &schedule.sink[*dimension],
                solver_space,
                budget,
            )?;
            match direction {
                Direction::Equal => constraints.push(Constraint::eq_zero(difference, budget)?),
                Direction::SourceBeforeSink => {
                    let strict = difference.add(
                        &LinearExpr::from_constant(solver_space, ExactInt::ONE),
                        budget,
                    )?;
                    constraints.push(Constraint::le_zero(strict, budget)?);
                }
                Direction::SourceAfterSink => {
                    let strict = difference.scale(&ExactInt::from(-1_i32), budget)?.add(
                        &LinearExpr::from_constant(solver_space, ExactInt::ONE),
                        budget,
                    )?;
                    constraints.push(Constraint::le_zero(strict, budget)?);
                }
            }
            Ok(())
        }
        QueryBranches::LexicographicViolation { schedule } => {
            let rank = schedule.source.len();
            let prefix_length = branch.min(rank);
            append_schedule_equalities(
                relation,
                schedule,
                prefix_length,
                solver_space,
                constraints,
                budget,
            )?;
            if branch < rank {
                // Violation is source > sink at the first unequal component.
                let difference = flattened_schedule_difference(
                    relation,
                    &schedule.source[branch],
                    &schedule.sink[branch],
                    solver_space,
                    budget,
                )?;
                let strict = difference.scale(&ExactInt::from(-1_i32), budget)?.add(
                    &LinearExpr::from_constant(solver_space, ExactInt::ONE),
                    budget,
                )?;
                constraints.push(Constraint::le_zero(strict, budget)?);
            }
            Ok(())
        }
    }
}

fn append_schedule_equalities(
    relation: &DependenceRelation,
    schedule: &SchedulePair<'_>,
    count: usize,
    solver_space: PresburgerSpace,
    constraints: &mut Vec<Constraint>,
    budget: &mut ExactBudget,
) -> Result<(), PresburgerError> {
    for dimension in 0..count {
        let difference = flattened_schedule_difference(
            relation,
            &schedule.source[dimension],
            &schedule.sink[dimension],
            solver_space,
            budget,
        )?;
        constraints.push(Constraint::eq_zero(difference, budget)?);
    }
    Ok(())
}

fn flattened_schedule_difference(
    relation: &DependenceRelation,
    source: &LinearExpr,
    sink: &LinearExpr,
    solver_space: PresburgerSpace,
    budget: &mut ExactBudget,
) -> Result<LinearExpr, PresburgerError> {
    let source = remap_statement_expression_to_solver(
        source,
        relation.source_space,
        relation,
        AccessSide::Source,
        solver_space,
        budget,
    )?;
    let sink = remap_statement_expression_to_solver(
        sink,
        relation.sink_space,
        relation,
        AccessSide::Sink,
        solver_space,
        budget,
    )?;
    source.sub(&sink, budget)
}

fn remap_statement_expression_to_solver(
    expression: &LinearExpr,
    statement_space: PresburgerSpace,
    relation: &DependenceRelation,
    side: AccessSide,
    solver_space: PresburgerSpace,
    budget: &mut ExactBudget,
) -> Result<LinearExpr, PresburgerError> {
    if expression.space() != statement_space {
        return Err(PresburgerError::SpaceMismatch {
            expected: statement_space,
            actual: expression.space(),
        });
    }
    let constant = budgeted_clone_integer(expression.constant_term(), budget)?;
    let mut terms = Vec::with_capacity(expression.term_count());
    for (variable, coefficient) in expression.terms() {
        let variable = match (side, variable) {
            (AccessSide::Source, Variable::Domain(index)) => Variable::Domain(index),
            (AccessSide::Sink, Variable::Domain(index)) => Variable::Domain(
                relation
                    .source_space
                    .domain_dimensions()
                    .saturating_add(index),
            ),
            (_, Variable::Symbol(index)) => Variable::Symbol(index),
            (AccessSide::Source, Variable::Local(index)) => Variable::Local(index),
            (AccessSide::Sink, Variable::Local(index)) => Variable::Local(
                relation
                    .source_space
                    .local_dimensions()
                    .saturating_add(index),
            ),
            (_, Variable::Range(index)) => Variable::Range(index),
        };
        terms.push((variable, budgeted_clone_integer(coefficient, budget)?));
    }
    LinearExpr::new(solver_space, constant, terms, budget)
}

#[cfg(test)]
mod tests {
    use std::error::Error;
    use std::io;

    use crate::mir::passes::MirPass;
    use crate::mir::passes::{cfg, copy_prop, dead_temp, loop_simplify, scalar_canonicalization};
    use crate::mir::{MirFunction, MirProgram};

    use super::super::cooper::{SolverLimit, SolverLimits, UnknownReason};
    use super::super::presburger::SpaceId;
    use super::super::schedule::{
        Schedule, ScheduleBudget, ScheduleLegality, ScheduleLegalityReject,
    };
    use super::super::scop::{ScheduleCoordinate, ScopAccessObject, ScopAnalysis};
    use super::*;

    const TEST_SPACE_ID: SpaceId = SpaceId::new(0x4445_5045_4e44);
    const RELATION_ID: SpaceId = SpaceId::new(0x5245_4c41_5449_4f4e);

    #[derive(Debug, PartialEq, Eq)]
    enum Object {
        A,
        B,
    }

    struct Fixture {
        domain: IntegerSet,
        offset: LinearExpr,
        schedule: Vec<LinearExpr>,
    }

    impl Fixture {
        fn access<'a>(
            &'a self,
            object: &'a Object,
            effect: AccessEffect,
            order: EffectOrder,
        ) -> DependenceAccess<'a, Object> {
            DependenceAccess::new(
                object,
                effect,
                &self.domain,
                &self.offset,
                &self.schedule,
                order,
            )
        }
    }

    #[test]
    fn raw_war_and_waw_are_classified() -> Result<(), Box<dyn Error>> {
        for (source_effect, sink_effect, expected) in [
            (AccessEffect::Write, AccessEffect::Read, DependenceKind::Raw),
            (AccessEffect::Read, AccessEffect::Write, DependenceKind::War),
            (
                AccessEffect::Write,
                AccessEffect::Write,
                DependenceKind::Waw,
            ),
        ] {
            let space = PresburgerSpace::set(TEST_SPACE_ID, 1, 0, 0)?;
            let source = one_dimensional_fixture(space, 0, 0, 1, 0, 1)?;
            let sink = one_dimensional_fixture(space, 0, 0, 1, 0, 1)?;
            let object = Object::A;
            let mut budget = generous_budget();
            let result = analyze_access_pair(
                RELATION_ID,
                source.access(&object, source_effect, EffectOrder::new(0, 0)),
                sink.access(&object, sink_effect, EffectOrder::new(1, 0)),
                &mut budget,
            )?;
            assert!(matches!(
                result,
                PairDependence::MayDepend {
                    relation,
                    reason: ConservativeReason::NonEmpty,
                } if relation.kind() == expected
            ));
        }
        Ok(())
    }

    #[test]
    fn read_read_and_distinct_objects_skip_solver_work() -> Result<(), Box<dyn Error>> {
        let space = PresburgerSpace::set(TEST_SPACE_ID, 1, 0, 0)?;
        let source = one_dimensional_fixture(space, 0, 0, 1, 0, 1)?;
        let sink = one_dimensional_fixture(space, 0, 0, 1, 0, 1)?;
        let a = Object::A;
        let b = Object::B;

        let mut read_budget = zero_solver_budget();
        assert!(matches!(
            analyze_access_pair(
                RELATION_ID,
                source.access(&a, AccessEffect::Read, EffectOrder::new(0, 0)),
                sink.access(&a, AccessEffect::Read, EffectOrder::new(1, 0)),
                &mut read_budget,
            )?,
            PairDependence::Skipped(SkipReason::ReadRead)
        ));

        let mut distinct_budget = zero_solver_budget();
        assert!(matches!(
            analyze_access_pair(
                RELATION_ID,
                source.access(&a, AccessEffect::Write, EffectOrder::new(0, 0)),
                sink.access(&b, AccessEffect::Read, EffectOrder::new(1, 0)),
                &mut distinct_budget,
            )?,
            PairDependence::Skipped(SkipReason::ProvenDistinctObjects)
        ));
        Ok(())
    }

    #[test]
    fn same_iteration_effect_order_is_part_of_execution_order() -> Result<(), Box<dyn Error>> {
        let space = PresburgerSpace::set(TEST_SPACE_ID, 1, 0, 0)?;
        let source = one_dimensional_fixture(space, 0, 0, 1, 0, 1)?;
        let sink = one_dimensional_fixture(space, 0, 0, 1, 0, 1)?;
        let object = Object::A;

        let mut forward_budget = generous_budget();
        let relation = require_relation(analyze_access_pair(
            RELATION_ID,
            source.access(&object, AccessEffect::Write, EffectOrder::new(0, 0)),
            sink.access(&object, AccessEffect::Read, EffectOrder::new(0, 1)),
            &mut forward_budget,
        )?)?;
        // With equal dynamic coordinates, the final statement/effect order is
        // the only discriminator. It is legal while preserved and becomes an
        // explicit all-equal violation when a candidate reverses that order.
        assert_eq!(
            prove_lexicographically_forward(
                &relation,
                SchedulePair::new(
                    &source.schedule,
                    &sink.schedule,
                    EffectOrder::new(0, 0),
                    EffectOrder::new(0, 1),
                ),
                &mut forward_budget,
            )?,
            LexicographicLegality::Legal
        );
        assert_eq!(
            prove_lexicographically_forward(
                &relation,
                SchedulePair::new(
                    &source.schedule,
                    &sink.schedule,
                    EffectOrder::new(0, 1),
                    EffectOrder::new(0, 0),
                ),
                &mut forward_budget,
            )?,
            LexicographicLegality::Illegal
        );

        let mut reverse_budget = generous_budget();
        assert!(matches!(
            analyze_access_pair(
                RELATION_ID,
                source.access(&object, AccessEffect::Write, EffectOrder::new(0, 1)),
                sink.access(&object, AccessEffect::Read, EffectOrder::new(0, 0)),
                &mut reverse_budget,
            )?,
            PairDependence::Independent(DependenceKind::Raw)
        ));
        Ok(())
    }

    #[test]
    fn constant_stride_carried_dependence_has_exact_direction() -> Result<(), Box<dyn Error>> {
        let space = PresburgerSpace::set(TEST_SPACE_ID, 1, 0, 0)?;
        // sink(j) reads A[j - 1], so write source(i) reaches read sink(i + 1).
        let source = one_dimensional_fixture(space, 0, 3, 4, 0, 1)?;
        let sink = one_dimensional_fixture(space, 0, 3, 4, -4, 1)?;
        let object = Object::A;
        let mut budget = generous_budget();
        let relation = require_relation(analyze_access_pair(
            RELATION_ID,
            source.access(&object, AccessEffect::Write, EffectOrder::new(0, 0)),
            sink.access(&object, AccessEffect::Read, EffectOrder::new(1, 0)),
            &mut budget,
        )?)?;

        assert_eq!(
            query_direction(
                &relation,
                SchedulePair::new(
                    &source.schedule,
                    &sink.schedule,
                    EffectOrder::new(0, 0),
                    EffectOrder::new(1, 0),
                ),
                0,
                Direction::SourceBeforeSink,
                true,
                &mut budget,
            )?,
            DirectionQuery::NonEmpty
        );
        assert_eq!(
            query_direction(
                &relation,
                SchedulePair::new(
                    &source.schedule,
                    &sink.schedule,
                    EffectOrder::new(0, 0),
                    EffectOrder::new(1, 0),
                ),
                0,
                Direction::Equal,
                true,
                &mut budget,
            )?,
            DirectionQuery::Empty
        );
        assert_eq!(
            query_direction(
                &relation,
                SchedulePair::new(
                    &source.schedule,
                    &sink.schedule,
                    EffectOrder::new(0, 0),
                    EffectOrder::new(1, 0),
                ),
                0,
                Direction::SourceAfterSink,
                true,
                &mut budget,
            )?,
            DirectionQuery::Empty
        );

        let reverse_source = vec![affine(space, 0, [(Variable::Domain(0), -1)])?];
        let reverse_sink = vec![affine(space, 0, [(Variable::Domain(0), -1)])?];
        assert_eq!(
            prove_lexicographically_forward(
                &relation,
                SchedulePair::new(
                    &reverse_source,
                    &reverse_sink,
                    EffectOrder::new(0, 0),
                    EffectOrder::new(1, 0),
                ),
                &mut budget,
            )?,
            LexicographicLegality::Illegal
        );
        Ok(())
    }

    #[test]
    fn offset_equality_is_integer_exact_not_a_rational_relaxation() -> Result<(), Box<dyn Error>> {
        let space = PresburgerSpace::set(TEST_SPACE_ID, 1, 0, 0)?;
        let source = one_dimensional_fixture(space, 0, 3, 4, 0, 1)?;
        let sink = one_dimensional_fixture(space, 0, 3, 4, 2, 1)?;
        let object = Object::A;
        let mut budget = generous_budget();

        assert!(matches!(
            analyze_access_pair(
                RELATION_ID,
                source.access(&object, AccessEffect::Write, EffectOrder::new(0, 0)),
                sink.access(&object, AccessEffect::Read, EffectOrder::new(1, 0)),
                &mut budget,
            )?,
            PairDependence::Independent(DependenceKind::Raw)
        ));
        Ok(())
    }

    #[test]
    fn solver_unknown_remains_a_conservative_dependence() -> Result<(), Box<dyn Error>> {
        let space = PresburgerSpace::set(TEST_SPACE_ID, 1, 0, 0)?;
        let source = one_dimensional_fixture(space, 0, 0, 1, 0, 1)?;
        let sink = one_dimensional_fixture(space, 0, 0, 1, 0, 1)?;
        let object = Object::A;
        let mut budget = zero_solver_budget();

        assert!(matches!(
            analyze_access_pair(
                RELATION_ID,
                source.access(&object, AccessEffect::Write, EffectOrder::new(0, 0)),
                sink.access(&object, AccessEffect::Read, EffectOrder::new(1, 0)),
                &mut budget,
            )?,
            PairDependence::MayDepend {
                reason: ConservativeReason::Unknown(UnknownReason::Limit {
                    kind: SolverLimit::Nodes,
                    ..
                }),
                ..
            }
        ));
        Ok(())
    }

    #[test]
    fn negative_step_schedule_uses_execution_not_numeric_iv_order() -> Result<(), Box<dyn Error>> {
        let space = PresburgerSpace::set(TEST_SPACE_ID, 1, 0, 0)?;
        // sink(j) reads A[j + 1]. Under a descending loop, source(j + 1)
        // executes first even though its numeric IV is greater.
        let source = one_dimensional_fixture(space, 0, 3, 4, 0, -1)?;
        let sink = one_dimensional_fixture(space, 0, 3, 4, 4, -1)?;
        let object = Object::A;
        let mut budget = generous_budget();

        assert!(matches!(
            analyze_access_pair(
                RELATION_ID,
                source.access(&object, AccessEffect::Write, EffectOrder::new(0, 0)),
                sink.access(&object, AccessEffect::Read, EffectOrder::new(1, 0)),
                &mut budget,
            )?,
            PairDependence::MayDepend {
                reason: ConservativeReason::NonEmpty,
                ..
            }
        ));
        Ok(())
    }

    #[test]
    fn source_and_sink_existential_locals_are_alpha_renamed() -> Result<(), Box<dyn Error>> {
        let space = PresburgerSpace::set(TEST_SPACE_ID, 1, 0, 1)?;
        let source = fixture_with_local_witness(space, 11)?;
        let sink = fixture_with_local_witness(space, 29)?;
        let object = Object::A;
        let mut budget = generous_budget();
        let relation = require_relation(analyze_access_pair(
            RELATION_ID,
            source.access(&object, AccessEffect::Write, EffectOrder::new(0, 0)),
            sink.access(&object, AccessEffect::Read, EffectOrder::new(1, 0)),
            &mut budget,
        )?)?;

        assert_eq!(relation.map().space().local_dimensions(), 2);
        let mut saw_source_local = false;
        let mut saw_sink_local = false;
        for conjunct in relation.map().disjuncts() {
            for constraint in conjunct.constraints() {
                saw_source_local |= constraint
                    .expression()
                    .coefficient(Variable::Local(0))
                    .is_some();
                saw_sink_local |= constraint
                    .expression()
                    .coefficient(Variable::Local(1))
                    .is_some();
            }
        }
        assert!(saw_source_local && saw_sink_local);
        Ok(())
    }

    #[test]
    fn lexicographic_legality_rejects_unsafe_interchange() -> Result<(), Box<dyn Error>> {
        let space = PresburgerSpace::set(TEST_SPACE_ID, 2, 0, 0)?;
        let domain_source = rectangular_domain(space, [(0, 1), (0, 1)])?;
        let domain_sink = rectangular_domain(space, [(0, 1), (0, 1)])?;
        let source_schedule = vec![
            affine(space, 0, [(Variable::Domain(0), 1)])?,
            affine(space, 0, [(Variable::Domain(1), 1)])?,
        ];
        let sink_schedule = vec![
            affine(space, 0, [(Variable::Domain(0), 1)])?,
            affine(space, 0, [(Variable::Domain(1), 1)])?,
        ];
        let source = Fixture {
            domain: domain_source,
            offset: affine(
                space,
                0,
                [(Variable::Domain(0), 8), (Variable::Domain(1), 1)],
            )?,
            schedule: source_schedule,
        };
        // sink(i, j) reads A[i - 1][j + 1]. The carried direction is
        // (+, -), so swapping the two schedule dimensions is illegal.
        let sink = Fixture {
            domain: domain_sink,
            offset: affine(
                space,
                -7,
                [(Variable::Domain(0), 8), (Variable::Domain(1), 1)],
            )?,
            schedule: sink_schedule,
        };
        let object = Object::A;
        let mut budget = generous_budget();
        let relation = require_relation(analyze_access_pair(
            RELATION_ID,
            source.access(&object, AccessEffect::Write, EffectOrder::new(0, 0)),
            sink.access(&object, AccessEffect::Read, EffectOrder::new(1, 0)),
            &mut budget,
        )?)?;

        assert_eq!(
            prove_lexicographically_forward(
                &relation,
                SchedulePair::new(
                    &source.schedule,
                    &sink.schedule,
                    EffectOrder::new(0, 0),
                    EffectOrder::new(1, 0),
                ),
                &mut budget,
            )?,
            LexicographicLegality::Legal
        );

        let source_interchanged = vec![
            affine(space, 0, [(Variable::Domain(1), 1)])?,
            affine(space, 0, [(Variable::Domain(0), 1)])?,
        ];
        let sink_interchanged = vec![
            affine(space, 0, [(Variable::Domain(1), 1)])?,
            affine(space, 0, [(Variable::Domain(0), 1)])?,
        ];
        assert_eq!(
            prove_lexicographically_forward(
                &relation,
                SchedulePair::new(
                    &source_interchanged,
                    &sink_interchanged,
                    EffectOrder::new(0, 0),
                    EffectOrder::new(1, 0),
                ),
                &mut budget,
            )?,
            LexicographicLegality::Illegal
        );
        Ok(())
    }

    #[test]
    fn region_adapter_proves_injective_self_waw_without_solver() -> Result<(), Box<dyn Error>> {
        let program = canonicalized_program(
            r#"
            int a[32][32];
            int b[32][32];

            int injective_fixture() {
                int i = 0;
                while (i < 32) {
                    int j = 0;
                    while (j < 32) {
                        b[j][i] = a[j][i] + 1;
                        j = j + 1;
                    }
                    i = i + 1;
                }
                return 0;
            }

            int main() {
                return injective_fixture();
            }
            "#,
        )?;
        let function = named_function(&program, "injective_fixture")?;
        let scop = ScopAnalysis::new(function);
        let region = only_region(&scop)?;
        let accesses = region
            .statements()
            .iter()
            .flat_map(|statement| statement.accesses())
            .collect::<Vec<_>>();
        assert_eq!(accesses.len(), 2);
        assert!(
            accesses
                .iter()
                .all(|access| scop_access_is_injective(region, access))
        );

        // Read/read and distinct-object pairs already need no solver. The
        // remaining write-self WAW is discharged by injectivity, while all
        // four A x A slots are still represented in pair_count.
        let dependences =
            require_complete_region(analyze_scop_region(region, &mut zero_solver_budget()))?;
        assert_eq!(dependences.pair_count(), 4);
        assert!(dependences.records().is_empty());

        let limits =
            DependenceLimits::new(1_000_000, SolverLimits::bounded_default(), 3, 10_000, 16, 8);
        assert!(matches!(
            analyze_scop_region(region, &mut DependenceBudget::new(limits)),
            RegionDependenceAnalysis::Incomplete(RegionDependenceIncomplete::Dependence(
                DependenceError::Limit {
                    kind: DependenceLimit::Pairs,
                    ..
                }
            ))
        ));
        Ok(())
    }

    #[test]
    fn primitive_kernel_rejects_boundary_collision() -> Result<(), Box<dyn Error>> {
        let program = canonicalized_program(
            r#"
            int b[32][32];

            int collision_fixture() {
                int i = 0;
                while (i < 32) {
                    int j = 0;
                    while (j < 32) {
                        b[j][0] = i + j;
                        j = j + 1;
                    }
                    i = i + 1;
                }
                return 0;
            }

            int main() {
                return collision_fixture();
            }
            "#,
        )?;
        let function = named_function(&program, "collision_fixture")?;
        let scop = ScopAnalysis::new(function);
        let region = only_region(&scop)?;
        let access = region
            .statements()
            .iter()
            .flat_map(|statement| statement.accesses())
            .next()
            .ok_or_else(|| io::Error::other("collision fixture has no access"))?;

        // 128*d1 + 4*d0 has primitive kernel delta (32, -1). It is injective
        // for spans 31/31, but the span-32 boundary contains that collision.
        assert!(affine_digits_are_injective(vec![(4, 31), (128, 31)]));
        assert!(!affine_digits_are_injective(vec![(4, 32), (128, 32)]));

        // The valid source fixture independently exercises the adapter's
        // fallback: b[j][0] ignores the varying outer iterator, so its write
        // self-pair must be retained and solved rather than fast-skipped.
        assert!(!scop_access_is_injective(region, access));
        assert!(matches!(
            analyze_scop_region(region, &mut zero_solver_budget()),
            RegionDependenceAnalysis::Incomplete(RegionDependenceIncomplete::Unknown(_))
        ));
        let dependences =
            require_complete_region(analyze_scop_region(region, &mut generous_budget()))?;
        assert_eq!(dependences.pair_count(), 1);
        assert!(dependences.records().iter().any(|record| {
            record.kind() == DependenceKind::Waw && record.source_order() == record.sink_order()
        }));
        Ok(())
    }

    #[test]
    fn equal_injective_offsets_from_distinct_accesses_keep_waw() -> Result<(), Box<dyn Error>> {
        let program = canonicalized_program(
            r#"
            int b[32][32];

            int distinct_access_fixture() {
                int i = 0;
                while (i < 32) {
                    int j = 0;
                    while (j < 32) {
                        b[j][i] = 1;
                        b[j][i] = 2;
                        j = j + 1;
                    }
                    i = i + 1;
                }
                return 0;
            }

            int main() {
                return distinct_access_fixture();
            }
            "#,
        )?;
        let function = named_function(&program, "distinct_access_fixture")?;
        let scop = ScopAnalysis::new(function);
        let region = only_region(&scop)?;
        let accesses = region
            .statements()
            .iter()
            .flat_map(|statement| statement.accesses())
            .collect::<Vec<_>>();
        assert_eq!(accesses.len(), 2);
        assert!(
            accesses
                .iter()
                .all(|access| scop_access_is_injective(region, access))
        );

        // Equal expressions do not identify one static effect. The first
        // write still precedes the second at the same iteration, so a zero
        // solver budget must fail closed instead of taking the self shortcut.
        assert!(matches!(
            analyze_scop_region(region, &mut zero_solver_budget()),
            RegionDependenceAnalysis::Incomplete(RegionDependenceIncomplete::Unknown(_))
        ));
        let dependences =
            require_complete_region(analyze_scop_region(region, &mut generous_budget()))?;
        assert_eq!(dependences.pair_count(), 4);
        assert!(dependences.records().iter().any(|record| {
            record.kind() == DependenceKind::Waw && record.source_order() != record.sink_order()
        }));
        Ok(())
    }

    #[test]
    fn region_adapter_enumerates_reverse_carried_and_self_pairs() -> Result<(), Box<dyn Error>> {
        let program = canonicalized_program(region_dependence_source())?;
        let function = named_function(&program, "dependence_fixture")?;
        let scop = ScopAnalysis::new(function);
        let region = only_region(&scop)?;
        let access_count = region
            .statements()
            .iter()
            .try_fold(0_usize, |count, statement| {
                count.checked_add(statement.accesses().len())
            })
            .ok_or_else(|| io::Error::other("fixture access count overflowed"))?;
        let mut budget = generous_budget();
        let mut dependences = require_complete_region(analyze_scop_region(region, &mut budget))?;

        assert_eq!(
            dependences.pair_count(),
            access_count * access_count,
            "the complete result must include skipped and independent ordered pairs"
        );
        assert!(dependences.records().iter().any(|record| {
            record.kind() == DependenceKind::Waw && record.source_order() > record.sink_order()
        }));
        assert!(dependences.records().iter().any(|record| {
            record.kind() == DependenceKind::War && record.source_order() > record.sink_order()
        }));
        assert!(dependences.records().iter().any(|record| {
            record.kind() == DependenceKind::Waw && record.source_order() == record.sink_order()
        }));

        let mut schedule_budget = ScheduleBudget::bounded_default();
        let schedule = Schedule::identity_for_scop(region, &mut schedule_budget)?;
        assert_eq!(
            schedule.prove_scop_legality(
                &dependences,
                &mut schedule_budget,
                &mut generous_budget(),
            ),
            ScheduleLegality::Legal
        );

        // Even an empty relation payload remains bound to the SCoP which was
        // completely enumerated. A mismatched region cannot borrow that empty
        // result as a vacuous legality certificate.
        dependences.records.clear();
        dependences.region_space = PresburgerSpace::set(
            SpaceId::new(0x5752_4f4e_475f_5350),
            region.space().domain_dimensions(),
            region.space().symbol_dimensions(),
            region.space().local_dimensions(),
        )?;
        assert_eq!(
            schedule.prove_scop_legality(
                &dependences,
                &mut schedule_budget,
                &mut generous_budget(),
            ),
            ScheduleLegality::Rejected(ScheduleLegalityReject::DependenceSpaceMismatch)
        );
        Ok(())
    }

    #[test]
    fn region_adapter_never_promotes_unknown_or_budget_error_to_complete()
    -> Result<(), Box<dyn Error>> {
        let program = canonicalized_program(region_dependence_source())?;
        let function = named_function(&program, "dependence_fixture")?;
        let scop = ScopAnalysis::new(function);
        let region = only_region(&scop)?;

        assert!(matches!(
            analyze_scop_region(region, &mut zero_solver_budget()),
            RegionDependenceAnalysis::Incomplete(RegionDependenceIncomplete::Unknown(_))
        ));
        let limits =
            DependenceLimits::new(1_000_000, SolverLimits::bounded_default(), 0, 10_000, 16, 8);
        assert!(matches!(
            analyze_scop_region(region, &mut DependenceBudget::new(limits)),
            RegionDependenceAnalysis::Incomplete(RegionDependenceIncomplete::Dependence(
                DependenceError::Limit {
                    kind: DependenceLimit::Pairs,
                    ..
                }
            ))
        ));
        Ok(())
    }

    #[test]
    fn region_adapter_rejects_width_alignment_and_offset_shape() -> Result<(), Box<dyn Error>> {
        let space = PresburgerSpace::set(TEST_SPACE_ID, 1, 0, 0)?;
        let object = ScopAccessObject::Global(crate::hir::symbol::SymbolId::from_raw(7));
        let aligned = affine(space, 0, [(Variable::Domain(0), 4)])?;
        let misaligned = affine(space, 0, [(Variable::Domain(0), 2)])?;

        assert!(matches!(
            prepare_scop_byte_offset(
                space,
                0,
                0,
                object,
                Some(&aligned),
                8,
                &mut generous_budget(),
            ),
            Err(RegionDependenceIncomplete::Contract(
                RegionDependenceContract::UnsupportedElementWidth { bytes: 8, .. }
            ))
        ));
        assert!(matches!(
            prepare_scop_byte_offset(
                space,
                0,
                0,
                object,
                Some(&misaligned),
                4,
                &mut generous_budget(),
            ),
            Err(RegionDependenceIncomplete::Contract(
                RegionDependenceContract::MisalignedByteOffset { .. }
            ))
        ));
        assert!(matches!(
            prepare_scop_byte_offset(space, 0, 0, object, None, 4, &mut generous_budget(),),
            Err(RegionDependenceIncomplete::Contract(
                RegionDependenceContract::MissingMemoryOffset { .. }
            ))
        ));
        Ok(())
    }

    #[test]
    fn region_adapter_revalidates_symbol_space_and_identity_schedule() -> Result<(), Box<dyn Error>>
    {
        let program = canonicalized_program(region_dependence_source())?;
        let function = named_function(&program, "dependence_fixture")?;
        let scop = ScopAnalysis::new(function);
        let region = only_region(&scop)?;
        let statement = region
            .statements()
            .first()
            .ok_or_else(|| io::Error::other("fixture SCoP has no statement"))?;
        let mismatched_symbols = PresburgerSpace::set(
            region.space().id(),
            region.space().domain_dimensions(),
            region.space().symbol_dimensions().saturating_add(1),
            0,
        )?;
        assert!(matches!(
            validate_statement_schema(
                region,
                statement.id().raw(),
                mismatched_symbols,
                statement.active_loop_depth(),
            ),
            Err(RegionDependenceIncomplete::Contract(
                RegionDependenceContract::StatementSpaceMismatch { .. }
            ))
        ));

        let malformed = [
            ScheduleCoordinate::Iteration {
                dimension: Variable::Domain(0),
                orientation: -1,
            },
            ScheduleCoordinate::Sequence(statement.id().raw()),
        ];
        assert!(matches!(
            materialize_scop_identity_schedule(
                region,
                statement.id().raw(),
                &malformed,
                &mut generous_budget(),
            ),
            Err(RegionDependenceIncomplete::Contract(
                RegionDependenceContract::InvalidOriginalIteration { .. }
            ))
        ));
        Ok(())
    }

    #[test]
    fn fusion_adapter_accepts_pointwise_raw_after_complete_cross_product()
    -> Result<(), Box<dyn Error>> {
        let program = canonicalized_program(
            r#"
            int a[8][8];
            int b[8][8];

            int fusion_fixture() {
                int i = 0;
                while (i < 8) {
                    int j = 0;
                    while (j < 8) {
                        a[i][j] = i + j;
                        j = j + 1;
                    }
                    i = i + 1;
                }
                int k = 0;
                while (k < 8) {
                    int l = 0;
                    while (l < 8) {
                        b[k][l] = a[k][l] + 1;
                        l = l + 1;
                    }
                    k = k + 1;
                }
                return b[7][7];
            }

            int main() {
                return fusion_fixture();
            }
            "#,
        )?;
        let function = named_function(&program, "fusion_fixture")?;
        let scop = ScopAnalysis::new(function);
        let (left, right) = two_regions(&scop)?;
        let left_accesses = region_access_count(left)?;
        let right_accesses = region_access_count(right)?;

        let result = analyze_fusion_regions(left, right, &mut generous_budget());
        let FusionDependenceAnalysis::Complete(summary) = result else {
            return Err(io::Error::other("pointwise RAW fusion was not proven complete").into());
        };
        assert_eq!(
            summary.pair_count(),
            left_accesses * right_accesses,
            "the proof must account for every left x right access pair"
        );
        assert!(summary.relation_count() > 0);
        assert!(summary.schedule_work() > 0);

        // The public analysis facade must preserve the same fail-closed proof
        // while also accounting for both regions' internal dependences.
        assert!(super::super::prove_fusion_regions(left, right).is_ok());
        Ok(())
    }

    #[test]
    fn fusion_adapter_rejects_backward_raw_war_and_waw() -> Result<(), Box<dyn Error>> {
        for (name, source) in [
            (
                "RAW",
                r#"
                int a[8][8];
                int b[8][8];
                int raw_fixture() {
                    int i = 0;
                    while (i < 7) {
                        int j = 0;
                        while (j < 8) {
                            a[i][j] = i + j;
                            j = j + 1;
                        }
                        i = i + 1;
                    }
                    int k = 0;
                    while (k < 7) {
                        int l = 0;
                        while (l < 8) {
                            b[k][l] = a[k + 1][l];
                            l = l + 1;
                        }
                        k = k + 1;
                    }
                    return b[0][0];
                }
                int main() { return raw_fixture(); }
                "#,
            ),
            (
                "WAR",
                r#"
                int a[8][8];
                int b[8][8];
                int war_fixture() {
                    int i = 0;
                    while (i < 7) {
                        int j = 0;
                        while (j < 8) {
                            b[i][j] = a[i][j];
                            j = j + 1;
                        }
                        i = i + 1;
                    }
                    int k = 0;
                    while (k < 7) {
                        int l = 0;
                        while (l < 8) {
                            a[k + 1][l] = k + l;
                            l = l + 1;
                        }
                        k = k + 1;
                    }
                    return b[0][0];
                }
                int main() { return war_fixture(); }
                "#,
            ),
            (
                "WAW",
                r#"
                int a[8][8];
                int waw_fixture() {
                    int i = 0;
                    while (i < 7) {
                        int j = 0;
                        while (j < 8) {
                            a[i][j] = 1;
                            j = j + 1;
                        }
                        i = i + 1;
                    }
                    int k = 0;
                    while (k < 7) {
                        int l = 0;
                        while (l < 8) {
                            a[k + 1][l] = 2;
                            l = l + 1;
                        }
                        k = k + 1;
                    }
                    return a[0][0];
                }
                int main() { return waw_fixture(); }
                "#,
            ),
        ] {
            let program = canonicalized_program(source)?;
            let function_name = format!("{}_fixture", name.to_ascii_lowercase());
            let function = named_function(&program, &function_name)?;
            let scop = ScopAnalysis::new(function);
            let (left, right) = two_regions(&scop)?;
            if !matches!(
                analyze_fusion_regions(left, right, &mut generous_budget()),
                FusionDependenceAnalysis::Illegal
            ) {
                return Err(io::Error::other(format!(
                    "backward {name} dependence did not reject fusion"
                ))
                .into());
            }
            assert!(
                super::super::prove_fusion_regions(left, right).is_err(),
                "the high-level facade admitted backward {name}"
            );
        }
        Ok(())
    }

    #[test]
    fn fusion_adapter_rejects_symbol_schema_mismatch_and_solver_unknown()
    -> Result<(), Box<dyn Error>> {
        let mismatched_program = canonicalized_program(
            r#"
            int a[8][8];
            int b[8][8];
            int schema_fixture(int p, int q) {
                int i = 0;
                while (i < 8) {
                    int j = 0;
                    while (j < 8) {
                        a[i][j] = p;
                        j = j + 1;
                    }
                    i = i + 1;
                }
                int k = 0;
                while (k < 8) {
                    int l = 0;
                    while (l < 8) {
                        b[k][l] = q;
                        l = l + 1;
                    }
                    k = k + 1;
                }
                return a[0][0] + b[0][0];
            }
            int main() { return schema_fixture(1, 2); }
            "#,
        )?;
        let function = named_function(&mismatched_program, "schema_fixture")?;
        let mismatch_scop = ScopAnalysis::new(function);
        let (left, right) = two_regions(&mismatch_scop)?;
        assert!(matches!(
            analyze_fusion_regions(left, right, &mut generous_budget()),
            FusionDependenceAnalysis::Incomplete(RegionDependenceIncomplete::Contract(
                RegionDependenceContract::FusionSchemaMismatch
            ))
        ));
        assert!(super::super::prove_fusion_regions(left, right).is_err());

        let unknown_program = canonicalized_program(
            r#"
            int a[8][8];
            int b[8][8];
            int unknown_fixture() {
                int i = 0;
                while (i < 8) {
                    int j = 0;
                    while (j < 8) {
                        a[i][j] = i + j;
                        j = j + 1;
                    }
                    i = i + 1;
                }
                int k = 0;
                while (k < 8) {
                    int l = 0;
                    while (l < 8) {
                        b[k][l] = a[k][l];
                        l = l + 1;
                    }
                    k = k + 1;
                }
                return b[0][0];
            }
            int main() { return unknown_fixture(); }
            "#,
        )?;
        let function = named_function(&unknown_program, "unknown_fixture")?;
        let unknown_scop = ScopAnalysis::new(function);
        let (left, right) = two_regions(&unknown_scop)?;
        assert!(matches!(
            analyze_fusion_regions(left, right, &mut zero_solver_budget()),
            FusionDependenceAnalysis::Incomplete(RegionDependenceIncomplete::Unknown(_))
        ));
        Ok(())
    }

    fn require_relation(result: PairDependence) -> Result<DependenceRelation, Box<dyn Error>> {
        match result {
            PairDependence::MayDepend { relation, .. } => Ok(relation),
            PairDependence::Skipped(_) | PairDependence::Independent(_) => {
                Err(io::Error::other("expected a conservative dependence relation").into())
            }
        }
    }

    fn require_complete_region<'region>(
        result: RegionDependenceAnalysis<'region>,
    ) -> Result<RegionDependences<'region>, Box<dyn Error>> {
        match result {
            RegionDependenceAnalysis::Complete(dependences) => Ok(dependences),
            RegionDependenceAnalysis::Incomplete(reason) => Err(io::Error::other(format!(
                "expected complete dependence result, got {reason:?}"
            ))
            .into()),
        }
    }

    fn only_region<'analysis>(
        analysis: &'analysis ScopAnalysis,
    ) -> Result<&'analysis super::super::scop::ScopRegion, Box<dyn Error>> {
        let [region] = analysis.regions() else {
            return Err(io::Error::other(format!(
                "expected one strict SCoP, got {}; rejections: {:?}",
                analysis.regions().len(),
                analysis.rejections(),
            ))
            .into());
        };
        Ok(region)
    }

    fn two_regions<'analysis>(
        analysis: &'analysis ScopAnalysis,
    ) -> Result<
        (
            &'analysis super::super::scop::ScopRegion,
            &'analysis super::super::scop::ScopRegion,
        ),
        Box<dyn Error>,
    > {
        let [left, right] = analysis.regions() else {
            return Err(io::Error::other(format!(
                "expected two strict sibling SCoPs, got {}; rejections: {:?}",
                analysis.regions().len(),
                analysis.rejections(),
            ))
            .into());
        };
        Ok((left, right))
    }

    fn region_access_count(
        region: &super::super::scop::ScopRegion,
    ) -> Result<usize, Box<dyn Error>> {
        region
            .statements()
            .iter()
            .try_fold(0_usize, |count, statement| {
                count.checked_add(statement.accesses().len())
            })
            .ok_or_else(|| io::Error::other("fixture access count overflowed"))
            .map_err(Into::into)
    }

    fn named_function<'program>(
        program: &'program MirProgram,
        name: &str,
    ) -> Result<&'program MirFunction, Box<dyn Error>> {
        program
            .functions
            .iter()
            .find(|function| {
                program
                    .symbols
                    .get(function.symbol)
                    .is_some_and(|symbol| symbol.name == name)
            })
            .ok_or_else(|| io::Error::other(format!("missing MIR function {name}")))
            .map_err(Into::into)
    }

    fn canonicalized_program(source: &str) -> Result<MirProgram, Box<dyn Error>> {
        let mut program = crate::build_mir(source)?;
        let mut passes: Vec<Box<dyn MirPass>> = vec![
            Box::new(cfg::SimplifyCfg),
            Box::new(scalar_canonicalization::ScalarCanonicalization),
            Box::new(copy_prop::CopyProp),
            Box::new(dead_temp::DeadTempElim),
            Box::new(loop_simplify::LoopSimplify),
        ];
        for pass in &mut passes {
            pass.run(&mut program)?;
        }
        Ok(program)
    }

    fn region_dependence_source() -> &'static str {
        r#"
int a[16];
int b[16];
int c[16];

int dependence_fixture() {
    int i = 1;
    int live = 0;
    while (i < 7) {
        a[i - 1] = 1;
        a[i] = 2;
        b[i] = 3;
        live = b[i + 1];
        c[0] = i;
        i = i + 1;
    }
    return live;
}

int main() {
    return dependence_fixture();
}
"#
    }

    fn generous_budget() -> DependenceBudget {
        DependenceBudget::new(DependenceLimits::new(
            20_000_000,
            SolverLimits::new(2_000_000, 32, 256, 4_096, 200_000, 20_000),
            64,
            500_000,
            64,
            8,
        ))
    }

    fn zero_solver_budget() -> DependenceBudget {
        DependenceBudget::new(DependenceLimits::new(
            20_000_000,
            SolverLimits::new(0, 32, 256, 4_096, 200_000, 20_000),
            64,
            500_000,
            64,
            8,
        ))
    }

    fn one_dimensional_fixture(
        space: PresburgerSpace,
        lower: i32,
        upper: i32,
        offset_coefficient: i32,
        offset_constant: i32,
        schedule_coefficient: i32,
    ) -> Result<Fixture, PresburgerError> {
        Ok(Fixture {
            domain: rectangular_domain(space, [(lower, upper)])?,
            offset: affine(
                space,
                offset_constant,
                [(Variable::Domain(0), offset_coefficient)],
            )?,
            schedule: vec![affine(
                space,
                0,
                [(Variable::Domain(0), schedule_coefficient)],
            )?],
        })
    }

    fn fixture_with_local_witness(
        space: PresburgerSpace,
        witness: i32,
    ) -> Result<Fixture, PresburgerError> {
        let mut budget = ExactBudget::new(100_000);
        let iterator = affine(space, 0, [(Variable::Domain(0), 1)])?;
        let lower = affine(space, 0, [(Variable::Domain(0), -1)])?;
        let upper = affine(space, 0, [(Variable::Domain(0), 1)])?;
        let local = affine(space, -witness, [(Variable::Local(0), 1)])?;
        let constraints = vec![
            Constraint::le_zero(lower, &mut budget)?,
            Constraint::le_zero(upper, &mut budget)?,
            Constraint::eq_zero(local, &mut budget)?,
        ];
        let conjunct = Conjunct::new(space, constraints, &mut budget)?;
        Ok(Fixture {
            domain: IntegerSet::new(space, vec![conjunct], &mut budget)?,
            offset: affine(space, 0, [(Variable::Domain(0), 1)])?,
            schedule: vec![iterator],
        })
    }

    fn rectangular_domain<const N: usize>(
        space: PresburgerSpace,
        bounds: [(i32, i32); N],
    ) -> Result<IntegerSet, PresburgerError> {
        let mut budget = ExactBudget::new(200_000);
        let mut constraints = Vec::with_capacity(N.saturating_mul(2));
        for (dimension, (lower, upper)) in bounds.into_iter().enumerate() {
            let lower_constraint = LinearExpr::new(
                space,
                ExactInt::from(lower),
                [(Variable::Domain(dimension), ExactInt::from(-1_i32))],
                &mut budget,
            )?;
            let upper_constraint = LinearExpr::new(
                space,
                ExactInt::from(-upper),
                [(Variable::Domain(dimension), ExactInt::ONE)],
                &mut budget,
            )?;
            constraints.push(Constraint::le_zero(lower_constraint, &mut budget)?);
            constraints.push(Constraint::le_zero(upper_constraint, &mut budget)?);
        }
        let conjunct = Conjunct::new(space, constraints, &mut budget)?;
        IntegerSet::new(space, vec![conjunct], &mut budget)
    }

    fn affine<const N: usize>(
        space: PresburgerSpace,
        constant: i32,
        terms: [(Variable, i32); N],
    ) -> Result<LinearExpr, PresburgerError> {
        let mut budget = ExactBudget::new(100_000);
        LinearExpr::new(
            space,
            ExactInt::from(constant),
            terms
                .into_iter()
                .map(|(variable, coefficient)| (variable, ExactInt::from(coefficient))),
            &mut budget,
        )
    }
}
