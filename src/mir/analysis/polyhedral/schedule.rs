use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fmt;

use super::cooper::UnknownReason;
use super::dependence::{
    DependenceBudget, DependenceError, DependenceLimits, DependenceRelation, EffectOrder,
    LexicographicLegality, RegionDependences, SchedulePair, prove_lexicographically_forward,
};
use super::exact_int::{ExactBudget, ExactInt};
use super::presburger::{IntegerSet, LinearExpr, PresburgerSpace, Variable};
use super::scop::{
    ScheduleCoordinate as OriginalCoordinate, ScopRegion, ScopStatement, ScopStatementId,
};

/// Hard representation bounds for one affine schedule.
///
/// These caps prevent a valid but adversarial SCoP from allocating an
/// unbounded tree before the exact dependence solver gets a chance to reject
/// it. `ScheduleBudget` additionally bounds aggregate construction work.
const MAX_SCHEDULE_STATEMENTS: usize = 1_024;
const MAX_COORDINATES_PER_STATEMENT: usize = 128;
const MAX_SCHEDULE_NODES: usize = 8_192;
/// Exhaustive permutation search grows factorially. Three dimensions contain
/// exactly five non-identity candidates, which is enough for the first
/// production consumer without making exact legality work input-exponential.
const MAX_EXHAUSTIVE_PERMUTATION_DEPTH: usize = 3;
const MATERIALIZATION_EXACT_WORK_LIMIT: u64 = 16_384;

/// Mutable work accounting shared by schedule construction and validation.
///
/// This is a compile-time resource limit, not a target profitability model.
/// Exhaustion is always a conservative rejection.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct ScheduleBudget {
    limit: usize,
    remaining: usize,
}

impl ScheduleBudget {
    pub(crate) const fn new(work_units: usize) -> Self {
        Self {
            limit: work_units,
            remaining: work_units,
        }
    }

    pub(crate) const fn bounded_default() -> Self {
        Self::new(200_000)
    }

    pub(crate) const fn spent(&self) -> usize {
        self.limit - self.remaining
    }

    fn charge(&mut self, work_units: usize) -> Result<(), ScheduleError> {
        if work_units > self.remaining {
            return Err(ScheduleError::BudgetExhausted {
                requested: self
                    .limit
                    .saturating_sub(self.remaining)
                    .saturating_add(work_units),
                limit: self.limit,
            });
        }
        self.remaining -= work_units;
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ScheduleMark {
    Identity,
    Permuted,
}

/// One dynamic member of a schedule band.
///
/// The orientation is part of the coordinate: `-IV` is the monotonically
/// increasing execution coordinate for a negative-step source loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BandMember {
    dimension: usize,
    orientation: i8,
}

impl BandMember {
    pub(crate) const fn dimension(self) -> usize {
        self.dimension
    }

    pub(crate) const fn orientation(self) -> i8 {
        self.orientation
    }
}

/// A bounded schedule tree over stable statement identifiers.
///
/// `Sequence` child order is semantic. A `Band` consumes consecutive dynamic
/// coordinates, while `Filter` restricts the statement set without consuming
/// a coordinate. `Leaf` terminates exactly one statement schedule.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum ScheduleTree<Id> {
    Domain {
        space: PresburgerSpace,
        statements: Vec<Id>,
        child: Box<ScheduleTree<Id>>,
    },
    Sequence {
        children: Vec<ScheduleTree<Id>>,
    },
    Band {
        members: Vec<BandMember>,
        child: Box<ScheduleTree<Id>>,
    },
    Filter {
        statements: Vec<Id>,
        child: Box<ScheduleTree<Id>>,
    },
    Mark {
        mark: ScheduleMark,
        child: Box<ScheduleTree<Id>>,
    },
    Leaf,
}

/// Borrowed statement contract consumed by deterministic schedule building.
///
/// Keeping this view generic lets focused tests exercise malformed schedules
/// without manufacturing a complete MIR function. Production construction is
/// still connected directly through `Schedule::identity_for_scop`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ScheduleStatement<'a, Id> {
    id: Id,
    domain: &'a IntegerSet,
    active_loop_depth: usize,
    original_schedule: &'a [OriginalCoordinate],
}

impl<'a> ScheduleStatement<'a, ScopStatementId> {
    fn from_scop(statement: &'a ScopStatement) -> Self {
        Self {
            id: statement.id(),
            domain: statement.iteration_domain(),
            active_loop_depth: statement.active_loop_depth(),
            original_schedule: statement.original_schedule().coordinates(),
        }
    }
}

/// One statement's owned, bounded schedule mapping.
///
/// The vector has no `Clone` implementation on purpose. All production copies
/// flow through schedule construction or permutation and are charged to a
/// `ScheduleBudget` before allocation.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct StatementSchedule<Id> {
    id: Id,
    space: PresburgerSpace,
    coordinates: Vec<OriginalCoordinate>,
}

impl<Id: Copy> StatementSchedule<Id> {
    pub(crate) const fn id(&self) -> Id {
        self.id
    }

    pub(crate) const fn space(&self) -> PresburgerSpace {
        self.space
    }

    pub(crate) fn coordinates(&self) -> &[OriginalCoordinate] {
        &self.coordinates
    }

    /// Materializes the abstract coordinates in this statement's own set
    /// space, as required by exact dependence construction.
    pub(crate) fn materialize(
        &self,
        domain: &IntegerSet,
        schedule_budget: &mut ScheduleBudget,
    ) -> Result<Vec<LinearExpr>, ScheduleError> {
        if domain.space() != self.space {
            return Err(ScheduleError::SpaceMismatch);
        }

        schedule_budget.charge(self.coordinates.len())?;
        // Every coordinate has at most one unit coefficient and a bounded
        // u32 constant. A private exact cap prevents callers from bypassing
        // aggregate schedule limits with an arbitrarily large ExactBudget.
        let mut exact_budget = ExactBudget::new(MATERIALIZATION_EXACT_WORK_LIMIT);
        let mut expressions = Vec::with_capacity(self.coordinates.len());
        for coordinate in &self.coordinates {
            let expression = match *coordinate {
                OriginalCoordinate::Iteration {
                    dimension,
                    orientation,
                } => {
                    let Variable::Domain(index) = dimension else {
                        return Err(ScheduleError::InvalidIterationDimension);
                    };
                    if index >= self.space.domain_dimensions() {
                        return Err(ScheduleError::InvalidIterationDimension);
                    }
                    if !matches!(orientation, -1 | 1) {
                        return Err(ScheduleError::InvalidOrientation { orientation });
                    }
                    LinearExpr::new(
                        self.space,
                        ExactInt::ZERO,
                        [(
                            Variable::Domain(index),
                            ExactInt::from(i32::from(orientation)),
                        )],
                        &mut exact_budget,
                    )?
                }
                OriginalCoordinate::Sequence(order) => {
                    LinearExpr::from_constant(self.space, ExactInt::from(u64::from(order)))
                }
            };
            expressions.push(expression);
        }
        Ok(expressions)
    }
}

/// A validated schedule tree together with its exact per-statement mapping.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Schedule<Id> {
    tree: ScheduleTree<Id>,
    mappings: Vec<StatementSchedule<Id>>,
}

/// One exact dependence and the statement schedules used to query it.
///
/// The relation and domains stay borrowed; legality checking never clones a
/// potentially large Presburger map.
pub(super) struct ScheduledDependence<'a, Id> {
    source_statement: Id,
    source_domain: &'a IntegerSet,
    sink_statement: Id,
    sink_domain: &'a IntegerSet,
    relation: &'a DependenceRelation,
    source_order: EffectOrder,
    sink_order: EffectOrder,
}

impl<'a, Id: Copy> ScheduledDependence<'a, Id> {
    pub(super) const fn new(
        source_statement: Id,
        source_domain: &'a IntegerSet,
        sink_statement: Id,
        sink_domain: &'a IntegerSet,
        relation: &'a DependenceRelation,
        source_order: EffectOrder,
        sink_order: EffectOrder,
    ) -> Self {
        Self {
            source_statement,
            source_domain,
            sink_statement,
            sink_domain,
            relation,
            source_order,
            sink_order,
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum ScheduleLegality {
    Legal,
    Rejected(ScheduleLegalityReject),
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum ScheduleLegalityReject {
    DependenceSpaceMismatch,
    MissingStatementMapping,
    IllegalDependence,
    UnknownDependence(UnknownReason),
    Schedule(ScheduleError),
    Dependence(DependenceError),
}

impl Schedule<ScopStatementId> {
    /// Reconstructs the exact original schedule of a discovered SCoP.
    pub(crate) fn identity_for_scop(
        region: &ScopRegion,
        budget: &mut ScheduleBudget,
    ) -> Result<Self, ScheduleError> {
        enforce_limit(
            "schedule statements",
            region.statements().len(),
            MAX_SCHEDULE_STATEMENTS,
        )?;
        if region
            .statements()
            .iter()
            .any(|statement| statement.active_loop_depth() != region.space().domain_dimensions())
        {
            // A production identity schedule must cover every varying domain
            // dimension. Omitting an inactive-looking dimension would make
            // the mapping non-injective and could hide a carried dependence.
            return Err(ScheduleError::ActiveLoopDepthMismatch);
        }
        // Charge the borrowed adapter vector before allocating it. The normal
        // mapping builder charges again for the semantic validation work.
        budget.charge(region.statements().len())?;
        let statements = region
            .statements()
            .iter()
            .map(ScheduleStatement::from_scop)
            .collect::<Vec<_>>();
        Self::identity_from_statements(region.space(), &statements, budget)
    }

    /// Proves a schedule against the unforgeable complete result produced by
    /// `analyze_scop_region`.
    ///
    /// The capability carries the originating SCoP space even when no pair
    /// has a dependence. Consequently, an empty dependence vector cannot be
    /// detached from its region and used to certify an unrelated schedule.
    pub(crate) fn prove_scop_legality(
        &self,
        dependences: &RegionDependences<'_>,
        schedule_budget: &mut ScheduleBudget,
        dependence_budget: &mut DependenceBudget,
    ) -> ScheduleLegality {
        let schedule_space = match self.domain_space() {
            Ok(space) => space,
            Err(error) => {
                return ScheduleLegality::Rejected(ScheduleLegalityReject::Schedule(error));
            }
        };
        if schedule_space != dependences.region_space() {
            return ScheduleLegality::Rejected(ScheduleLegalityReject::DependenceSpaceMismatch);
        }
        let scheduled = dependences.scheduled_dependences();
        self.prove_complete_dependences(&scheduled, schedule_budget, dependence_budget)
    }

    /// Filters a complete, deterministic permutation set through exact region
    /// legality. The caller must have obtained `dependences` from
    /// `analyze_scop_region`; an exact illegal candidate is omitted, while an
    /// incomplete proof aborts the entire search instead of returning a
    /// misleading partial set.
    pub(super) fn prove_permutation_candidates(
        &self,
        permutations: Vec<SchedulePermutation>,
        dependences: &RegionDependences<'_>,
        schedule_budget: &mut ScheduleBudget,
        candidate_dependence_limits: DependenceLimits,
    ) -> Result<ProvenPermutationCandidates, ScheduleLegalityReject> {
        let schedule_space = self
            .domain_space()
            .map_err(ScheduleLegalityReject::Schedule)?;
        if schedule_space != dependences.region_space() {
            return Err(ScheduleLegalityReject::DependenceSpaceMismatch);
        }

        // PERF: construct the bounded borrowed adapter once for the whole
        // search. Rebuilding it per candidate would add O(P * D) allocation
        // work before the exact P * D legality queries themselves.
        let scheduled = dependences.scheduled_dependences();
        let considered = permutations.len();
        schedule_budget
            .charge(considered)
            .map_err(ScheduleLegalityReject::Schedule)?;
        let mut legal = Vec::with_capacity(considered);
        let mut rejected_illegal = 0_usize;

        for permutation in permutations {
            let candidate = self
                .permuted(&permutation, schedule_budget)
                .map_err(ScheduleLegalityReject::Schedule)?;
            // Each candidate receives the same exact-query allowance. Sharing
            // one decrementing solver budget would make later candidates fail
            // based on enumeration order. The depth cap still bounds total
            // work to five times this per-candidate limit.
            let mut dependence_budget = DependenceBudget::new(candidate_dependence_limits);
            match candidate.prove_complete_dependences(
                &scheduled,
                schedule_budget,
                &mut dependence_budget,
            ) {
                ScheduleLegality::Legal => legal.push(permutation),
                ScheduleLegality::Rejected(ScheduleLegalityReject::IllegalDependence) => {
                    // `rejected_illegal <= considered <= 5` follows from the
                    // exhaustive depth cap, so this increment cannot overflow.
                    rejected_illegal += 1;
                }
                ScheduleLegality::Rejected(reason) => return Err(reason),
            }
        }

        Ok(ProvenPermutationCandidates {
            legal,
            considered,
            rejected_illegal,
        })
    }
}

impl<Id> Schedule<Id>
where
    Id: Copy + Ord,
{
    pub(crate) fn tree(&self) -> &ScheduleTree<Id> {
        &self.tree
    }

    pub(crate) fn mappings(&self) -> &[StatementSchedule<Id>] {
        &self.mappings
    }

    pub(crate) fn mapping(&self, id: Id) -> Option<&StatementSchedule<Id>> {
        self.mappings
            .binary_search_by_key(&id, StatementSchedule::id)
            .ok()
            .and_then(|index| self.mappings.get(index))
    }

    fn identity_from_statements(
        space: PresburgerSpace,
        statements: &[ScheduleStatement<'_, Id>],
        budget: &mut ScheduleBudget,
    ) -> Result<Self, ScheduleError> {
        Self::from_statements_with_mark(space, statements, ScheduleMark::Identity, budget)
    }

    fn from_statements_with_mark(
        space: PresburgerSpace,
        statements: &[ScheduleStatement<'_, Id>],
        mark: ScheduleMark,
        budget: &mut ScheduleBudget,
    ) -> Result<Self, ScheduleError> {
        if statements.is_empty() {
            return Err(ScheduleError::EmptyStatementSet);
        }
        enforce_limit(
            "schedule statements",
            statements.len(),
            MAX_SCHEDULE_STATEMENTS,
        )?;

        let mut seen = BTreeSet::new();
        let mut mappings = Vec::with_capacity(statements.len());
        for statement in statements {
            budget.charge(1)?;
            if statement.domain.space() != space {
                return Err(ScheduleError::SpaceMismatch);
            }
            if !seen.insert(statement.id) {
                return Err(ScheduleError::DuplicateStatement);
            }
            validate_original_coordinates(
                space,
                statement.active_loop_depth,
                statement.original_schedule,
                budget,
            )?;

            // PERF: schedule coordinates are copied once into a representation
            // capped at 128 coordinates per statement. Later permutations copy
            // through the same budgeted path instead of cloning whole maps.
            budget.charge(statement.original_schedule.len())?;
            let mut coordinates = Vec::with_capacity(statement.original_schedule.len());
            coordinates.extend_from_slice(statement.original_schedule);
            mappings.push(StatementSchedule {
                id: statement.id,
                space,
                coordinates,
            });
        }
        mappings.sort_by_key(StatementSchedule::id);

        Self::from_owned_mappings_with_mark(space, mappings, mark, budget)
    }

    /// Applies a loop-dimension permutation while preserving static sequence
    /// coordinates as the final statement/effect tie-breaks.
    pub(crate) fn permuted(
        &self,
        permutation: &SchedulePermutation,
        budget: &mut ScheduleBudget,
    ) -> Result<Self, ScheduleError> {
        let space = self.domain_space()?;
        let mut owned_coordinates = Vec::with_capacity(self.mappings.len());

        for mapping in &self.mappings {
            // One copy creates the candidate mapping; two bounded scratch
            // arrays identify iteration slots and retain their old members.
            budget.charge(
                mapping
                    .coordinates
                    .len()
                    .saturating_mul(3)
                    .saturating_add(1),
            )?;
            let mut coordinates = Vec::with_capacity(mapping.coordinates.len());
            coordinates.extend_from_slice(&mapping.coordinates);
            apply_permutation(&mut coordinates, permutation)?;
            owned_coordinates.push(StatementSchedule {
                id: mapping.id,
                space: mapping.space,
                coordinates,
            });
        }

        Self::from_owned_mappings_with_mark(
            space,
            owned_coordinates,
            ScheduleMark::Permuted,
            budget,
        )
    }

    pub(crate) fn validate(&self, budget: &mut ScheduleBudget) -> Result<(), ScheduleError> {
        let mut all_statements = BTreeSet::new();
        for mapping in &self.mappings {
            budget.charge(1)?;
            if !all_statements.insert(mapping.id) {
                return Err(ScheduleError::DuplicateStatement);
            }
        }
        if all_statements.is_empty() {
            return Err(ScheduleError::EmptyStatementSet);
        }

        let covered = validate_root(&self.tree, &self.mappings, &all_statements, budget)?;
        if covered != all_statements {
            return Err(ScheduleError::MissingStatement);
        }
        Ok(())
    }

    /// Proves that every complete, enumerated dependence remains forward under
    /// this schedule. `Unknown`, solver limits, and missing enumeration all
    /// reject; only an exact empty violation set can contribute to `Legal`.
    fn prove_complete_dependences(
        &self,
        dependences: &[ScheduledDependence<'_, Id>],
        schedule_budget: &mut ScheduleBudget,
        dependence_budget: &mut DependenceBudget,
    ) -> ScheduleLegality {
        for dependence in dependences {
            if let Err(error) = schedule_budget.charge(1) {
                return ScheduleLegality::Rejected(ScheduleLegalityReject::Schedule(error));
            }
            let Some(source) = self.mapping(dependence.source_statement) else {
                return ScheduleLegality::Rejected(ScheduleLegalityReject::MissingStatementMapping);
            };
            let Some(sink) = self.mapping(dependence.sink_statement) else {
                return ScheduleLegality::Rejected(ScheduleLegalityReject::MissingStatementMapping);
            };
            let source_schedule =
                match source.materialize(dependence.source_domain, schedule_budget) {
                    Ok(schedule) => schedule,
                    Err(error) => {
                        return ScheduleLegality::Rejected(ScheduleLegalityReject::Schedule(error));
                    }
                };
            let sink_schedule = match sink.materialize(dependence.sink_domain, schedule_budget) {
                Ok(schedule) => schedule,
                Err(error) => {
                    return ScheduleLegality::Rejected(ScheduleLegalityReject::Schedule(error));
                }
            };
            let pair = SchedulePair::new(
                &source_schedule,
                &sink_schedule,
                dependence.source_order,
                dependence.sink_order,
            );
            match prove_lexicographically_forward(dependence.relation, pair, dependence_budget) {
                Ok(LexicographicLegality::Legal) => {}
                Ok(LexicographicLegality::Illegal) => {
                    return ScheduleLegality::Rejected(ScheduleLegalityReject::IllegalDependence);
                }
                Ok(LexicographicLegality::Unknown(reason)) => {
                    return ScheduleLegality::Rejected(ScheduleLegalityReject::UnknownDependence(
                        reason,
                    ));
                }
                Err(error) => {
                    return ScheduleLegality::Rejected(ScheduleLegalityReject::Dependence(error));
                }
            }
        }
        ScheduleLegality::Legal
    }

    fn domain_space(&self) -> Result<PresburgerSpace, ScheduleError> {
        match &self.tree {
            ScheduleTree::Domain { space, .. } => Ok(*space),
            _ => Err(ScheduleError::InvalidRoot),
        }
    }

    fn from_owned_mappings_with_mark(
        space: PresburgerSpace,
        mappings: Vec<StatementSchedule<Id>>,
        mark: ScheduleMark,
        budget: &mut ScheduleBudget,
    ) -> Result<Self, ScheduleError> {
        let mut node_count = 0_usize;
        budget.charge(mappings.len())?;
        let references = mappings.iter().collect::<Vec<_>>();
        let body = build_identity_subtree(&references, 0, budget, &mut node_count)?;
        charge_node(budget, &mut node_count)?;
        let marked = ScheduleTree::Mark {
            mark,
            child: Box::new(body),
        };
        charge_node(budget, &mut node_count)?;
        budget.charge(mappings.len())?;
        let tree = ScheduleTree::Domain {
            space,
            statements: mappings.iter().map(StatementSchedule::id).collect(),
            child: Box::new(marked),
        };

        let schedule = Self { tree, mappings };
        schedule.validate(budget)?;
        Ok(schedule)
    }
}

/// A bijection from new band position to old band position.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct SchedulePermutation {
    order: Vec<usize>,
}

impl SchedulePermutation {
    pub(crate) fn new(
        order: Vec<usize>,
        budget: &mut ScheduleBudget,
    ) -> Result<Self, ScheduleError> {
        if order.is_empty() || order.len() > MAX_COORDINATES_PER_STATEMENT {
            return Err(ScheduleError::InvalidPermutation);
        }
        budget.charge(order.len())?;
        let mut seen = BTreeSet::new();
        for old_position in &order {
            if *old_position >= order.len() || !seen.insert(*old_position) {
                return Err(ScheduleError::InvalidPermutation);
            }
        }
        Ok(Self { order })
    }

    pub(crate) fn len(&self) -> usize {
        self.order.len()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.order.is_empty()
    }

    pub(crate) fn order(&self) -> &[usize] {
        &self.order
    }

    /// Enumerates all non-identity permutations in lexicographic order.
    ///
    /// The hard depth limit is part of the compile-time contract. Exhausting
    /// either it or `budget` is an incomplete search and therefore an error,
    /// never an empty candidate set.
    pub(super) fn exhaustive_non_identity(
        dimensions: usize,
        budget: &mut ScheduleBudget,
    ) -> Result<Vec<Self>, ScheduleError> {
        enforce_limit(
            "exhaustive permutation depth",
            dimensions,
            MAX_EXHAUSTIVE_PERMUTATION_DEPTH,
        )?;
        if dimensions < 2 {
            return Ok(Vec::new());
        }

        // `dimensions >= 2` here, so the factorial includes the identity and
        // subtraction is exact. The depth cap also makes multiplication safe.
        let candidate_count = permutation_count(dimensions) - 1;
        budget.charge(dimensions)?;
        let mut order = (0..dimensions).collect::<Vec<_>>();
        budget.charge(candidate_count)?;
        let mut permutations = Vec::with_capacity(candidate_count);

        // PERF: lexicographic successor generation is allocation-free. Each
        // retained order is copied once and charged before allocation; with
        // the depth cap this loop executes at most five times.
        while next_lexicographic_permutation(&mut order) {
            budget.charge(dimensions)?;
            permutations.push(Self::new(order.clone(), budget)?);
        }
        Ok(permutations)
    }
}

pub(super) struct ProvenPermutationCandidates {
    legal: Vec<SchedulePermutation>,
    considered: usize,
    rejected_illegal: usize,
}

impl ProvenPermutationCandidates {
    pub(super) fn into_parts(self) -> (Vec<SchedulePermutation>, usize, usize) {
        (self.legal, self.considered, self.rejected_illegal)
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum ScheduleError {
    BudgetExhausted {
        requested: usize,
        limit: usize,
    },
    RepresentationLimitExceeded {
        kind: &'static str,
        requested: usize,
        limit: usize,
    },
    EmptyStatementSet,
    DuplicateStatement,
    MissingStatement,
    SpaceMismatch,
    CoordinateArityMismatch,
    CoordinateKindMismatch,
    InvalidIterationDimension,
    InvalidOrientation {
        orientation: i8,
    },
    ActiveLoopDepthMismatch,
    DuplicateSchedulePoint,
    InvalidRoot,
    MalformedDomain,
    MalformedSequence,
    MalformedBand,
    MalformedFilter,
    MalformedTree,
    InvalidPermutation,
    Presburger(super::presburger::PresburgerError),
}

impl From<super::presburger::PresburgerError> for ScheduleError {
    fn from(error: super::presburger::PresburgerError) -> Self {
        Self::Presburger(error)
    }
}

impl fmt::Display for ScheduleError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "invalid or unsupported polyhedral schedule: {self:?}"
        )
    }
}

impl Error for ScheduleError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Presburger(error) => Some(error),
            _ => None,
        }
    }
}

fn validate_original_coordinates(
    space: PresburgerSpace,
    active_loop_depth: usize,
    coordinates: &[OriginalCoordinate],
    budget: &mut ScheduleBudget,
) -> Result<(), ScheduleError> {
    enforce_limit(
        "coordinates per statement",
        coordinates.len(),
        MAX_COORDINATES_PER_STATEMENT,
    )?;
    if active_loop_depth > space.domain_dimensions() {
        return Err(ScheduleError::ActiveLoopDepthMismatch);
    }

    let mut iteration_dimensions = BTreeSet::new();
    for coordinate in coordinates {
        budget.charge(1)?;
        let OriginalCoordinate::Iteration {
            dimension,
            orientation,
        } = *coordinate
        else {
            continue;
        };
        let Variable::Domain(index) = dimension else {
            return Err(ScheduleError::InvalidIterationDimension);
        };
        if index >= active_loop_depth || !iteration_dimensions.insert(index) {
            return Err(ScheduleError::InvalidIterationDimension);
        }
        if !matches!(orientation, -1 | 1) {
            return Err(ScheduleError::InvalidOrientation { orientation });
        }
    }

    if iteration_dimensions.len() != active_loop_depth
        || !iteration_dimensions
            .iter()
            .copied()
            .eq(0..active_loop_depth)
    {
        return Err(ScheduleError::ActiveLoopDepthMismatch);
    }
    Ok(())
}

fn build_identity_subtree<Id>(
    statements: &[&StatementSchedule<Id>],
    depth: usize,
    budget: &mut ScheduleBudget,
    node_count: &mut usize,
) -> Result<ScheduleTree<Id>, ScheduleError>
where
    Id: Copy + Ord,
{
    budget.charge(statements.len().saturating_add(1))?;
    let Some(first) = statements.first() else {
        return Err(ScheduleError::EmptyStatementSet);
    };
    let Some(first_coordinate) = first.coordinates.get(depth) else {
        if statements
            .iter()
            .any(|statement| statement.coordinates.len() != depth)
        {
            return Err(ScheduleError::CoordinateArityMismatch);
        }
        if statements.len() != 1 {
            return Err(ScheduleError::DuplicateSchedulePoint);
        }
        charge_node(budget, node_count)?;
        return Ok(ScheduleTree::Leaf);
    };

    match *first_coordinate {
        OriginalCoordinate::Iteration { .. } => {
            let mut members = Vec::new();
            let mut band_depth = depth;
            loop {
                let Some(coordinate) = first.coordinates.get(band_depth) else {
                    break;
                };
                let OriginalCoordinate::Iteration {
                    dimension,
                    orientation,
                } = *coordinate
                else {
                    break;
                };
                let Variable::Domain(dimension) = dimension else {
                    return Err(ScheduleError::InvalidIterationDimension);
                };
                let member = BandMember {
                    dimension,
                    orientation,
                };
                for statement in statements {
                    budget.charge(1)?;
                    if statement.coordinates.get(band_depth) != Some(coordinate) {
                        return Err(ScheduleError::MalformedBand);
                    }
                }
                members.push(member);
                band_depth += 1;
            }
            if members.is_empty() {
                return Err(ScheduleError::MalformedBand);
            }
            let child = build_identity_subtree(statements, band_depth, budget, node_count)?;
            charge_node(budget, node_count)?;
            Ok(ScheduleTree::Band {
                members,
                child: Box::new(child),
            })
        }
        OriginalCoordinate::Sequence(_) => {
            let mut groups = BTreeMap::<u32, Vec<&StatementSchedule<Id>>>::new();
            for statement in statements {
                budget.charge(1)?;
                let Some(OriginalCoordinate::Sequence(order)) =
                    statement.coordinates.get(depth).copied()
                else {
                    return Err(ScheduleError::CoordinateKindMismatch);
                };
                groups.entry(order).or_default().push(*statement);
            }

            let mut children = Vec::with_capacity(groups.len());
            for group in groups.into_values() {
                let mut statements = group
                    .iter()
                    .map(|statement| statement.id)
                    .collect::<Vec<_>>();
                statements.sort_unstable();
                budget.charge(statements.len())?;
                let child = build_identity_subtree(&group, depth + 1, budget, node_count)?;
                charge_node(budget, node_count)?;
                children.push(ScheduleTree::Filter {
                    statements,
                    child: Box::new(child),
                });
            }
            if children.is_empty() {
                return Err(ScheduleError::MalformedSequence);
            }
            charge_node(budget, node_count)?;
            Ok(ScheduleTree::Sequence { children })
        }
    }
}

fn validate_root<Id>(
    tree: &ScheduleTree<Id>,
    mappings: &[StatementSchedule<Id>],
    all_statements: &BTreeSet<Id>,
    budget: &mut ScheduleBudget,
) -> Result<BTreeSet<Id>, ScheduleError>
where
    Id: Copy + Ord,
{
    budget.charge(1)?;
    let ScheduleTree::Domain {
        space,
        statements,
        child,
    } = tree
    else {
        return Err(ScheduleError::InvalidRoot);
    };
    let domain = checked_statement_set(statements, budget)?;
    if &domain != all_statements {
        return Err(ScheduleError::MalformedDomain);
    }
    if mappings.iter().any(|mapping| mapping.space != *space) {
        return Err(ScheduleError::SpaceMismatch);
    }
    validate_node(child, mappings, &domain, 0, budget, false)
}

fn validate_node<Id>(
    tree: &ScheduleTree<Id>,
    mappings: &[StatementSchedule<Id>],
    incoming: &BTreeSet<Id>,
    depth: usize,
    budget: &mut ScheduleBudget,
    inside_sequence: bool,
) -> Result<BTreeSet<Id>, ScheduleError>
where
    Id: Copy + Ord,
{
    budget.charge(incoming.len().saturating_add(1))?;
    match tree {
        ScheduleTree::Domain { .. } => Err(ScheduleError::MalformedDomain),
        ScheduleTree::Mark { child, .. } => {
            validate_node(child, mappings, incoming, depth, budget, inside_sequence)
        }
        ScheduleTree::Band { members, child } => {
            if members.is_empty() {
                return Err(ScheduleError::MalformedBand);
            }
            for id in incoming {
                let Some(mapping) = find_mapping(mappings, *id) else {
                    return Err(ScheduleError::MissingStatement);
                };
                for (offset, member) in members.iter().copied().enumerate() {
                    if member.dimension >= mapping.space.domain_dimensions()
                        || mapping.coordinates.get(depth + offset)
                            != Some(&OriginalCoordinate::Iteration {
                                dimension: Variable::Domain(member.dimension),
                                orientation: member.orientation,
                            })
                    {
                        return Err(ScheduleError::MalformedBand);
                    }
                }
            }
            validate_node(
                child,
                mappings,
                incoming,
                depth + members.len(),
                budget,
                inside_sequence,
            )
        }
        ScheduleTree::Sequence { children } => {
            if children.is_empty() {
                return Err(ScheduleError::MalformedSequence);
            }
            let expected_groups = expected_sequence_groups(mappings, incoming, depth, budget)?;
            if expected_groups.len() != children.len() {
                return Err(ScheduleError::MalformedSequence);
            }

            let mut covered = BTreeSet::new();
            for ((_, expected), child) in expected_groups.into_iter().zip(children) {
                let ScheduleTree::Filter { statements, child } = child else {
                    return Err(ScheduleError::MalformedFilter);
                };
                let filtered = checked_statement_set(statements, budget)?;
                if filtered != expected || !filtered.is_subset(incoming) {
                    return Err(ScheduleError::MalformedFilter);
                }
                let child_covered =
                    validate_node(child, mappings, &filtered, depth + 1, budget, true)?;
                if child_covered != filtered || !covered.is_disjoint(&child_covered) {
                    return Err(ScheduleError::MalformedSequence);
                }
                covered.extend(child_covered);
            }
            if covered != *incoming {
                return Err(ScheduleError::MalformedSequence);
            }
            Ok(covered)
        }
        ScheduleTree::Filter { statements, child } => {
            if inside_sequence {
                return Err(ScheduleError::MalformedFilter);
            }
            let filtered = checked_statement_set(statements, budget)?;
            if filtered.is_empty() || !filtered.is_subset(incoming) {
                return Err(ScheduleError::MalformedFilter);
            }
            validate_node(child, mappings, &filtered, depth, budget, false)
        }
        ScheduleTree::Leaf => {
            if incoming.len() != 1 {
                return Err(ScheduleError::DuplicateSchedulePoint);
            }
            let Some(id) = incoming.first().copied() else {
                return Err(ScheduleError::MissingStatement);
            };
            let Some(mapping) = find_mapping(mappings, id) else {
                return Err(ScheduleError::MissingStatement);
            };
            if mapping.coordinates.len() != depth {
                return Err(ScheduleError::CoordinateArityMismatch);
            }
            let mut covered = BTreeSet::new();
            covered.insert(id);
            Ok(covered)
        }
    }
}

fn expected_sequence_groups<Id>(
    mappings: &[StatementSchedule<Id>],
    incoming: &BTreeSet<Id>,
    depth: usize,
    budget: &mut ScheduleBudget,
) -> Result<BTreeMap<u32, BTreeSet<Id>>, ScheduleError>
where
    Id: Copy + Ord,
{
    let mut groups = BTreeMap::<u32, BTreeSet<Id>>::new();
    for id in incoming {
        budget.charge(1)?;
        let Some(mapping) = find_mapping(mappings, *id) else {
            return Err(ScheduleError::MissingStatement);
        };
        let Some(OriginalCoordinate::Sequence(order)) = mapping.coordinates.get(depth).copied()
        else {
            return Err(ScheduleError::MalformedSequence);
        };
        groups.entry(order).or_default().insert(*id);
    }
    Ok(groups)
}

fn checked_statement_set<Id: Copy + Ord>(
    statements: &[Id],
    budget: &mut ScheduleBudget,
) -> Result<BTreeSet<Id>, ScheduleError> {
    budget.charge(statements.len())?;
    let set = statements.iter().copied().collect::<BTreeSet<_>>();
    if set.len() != statements.len() {
        Err(ScheduleError::DuplicateStatement)
    } else {
        Ok(set)
    }
}

fn find_mapping<Id: Copy + Ord>(
    mappings: &[StatementSchedule<Id>],
    id: Id,
) -> Option<&StatementSchedule<Id>> {
    mappings
        .binary_search_by_key(&id, StatementSchedule::id)
        .ok()
        .and_then(|index| mappings.get(index))
}

fn apply_permutation(
    coordinates: &mut [OriginalCoordinate],
    permutation: &SchedulePermutation,
) -> Result<(), ScheduleError> {
    // `order[new] = old` is a bijection over dynamic coordinates. Copying the
    // complete `(dimension, orientation)` pair preserves negative-step
    // execution order, while leaving every static sequence coordinate in its
    // original slot preserves the statement/effect tie-break convention.
    let positions = coordinates
        .iter()
        .enumerate()
        .filter_map(|(index, coordinate)| {
            matches!(coordinate, OriginalCoordinate::Iteration { .. }).then_some(index)
        })
        .collect::<Vec<_>>();
    if positions.len() != permutation.len() {
        return Err(ScheduleError::InvalidPermutation);
    }

    let old_members = positions
        .iter()
        .map(|position| coordinates[*position])
        .collect::<Vec<_>>();
    for (new_position, old_position) in permutation.order().iter().copied().enumerate() {
        coordinates[positions[new_position]] = old_members[old_position];
    }
    Ok(())
}

fn permutation_count(dimensions: usize) -> usize {
    // The caller has already enforced `dimensions <= 3`; the largest result
    // is therefore `3!`, well below `usize::MAX` on every supported target.
    (2..=dimensions).product()
}

/// Advances a permutation to its lexicographic successor in place.
///
/// Starting enumeration from `[0, 1, ..., N-1]` and advancing before
/// retention excludes identity without a separate comparison or hash set.
fn next_lexicographic_permutation(order: &mut [usize]) -> bool {
    let Some(pivot) = order.windows(2).rposition(|pair| pair[0] < pair[1]) else {
        return false;
    };
    // `pivot + 1` is larger by construction. Retaining the last larger value
    // chooses the smallest successor because the suffix is non-increasing.
    let mut successor = pivot + 1;
    for index in (pivot + 2)..order.len() {
        if order[pivot] < order[index] {
            successor = index;
        }
    }
    order.swap(pivot, successor);
    order[(pivot + 1)..].reverse();
    true
}

fn charge_node(budget: &mut ScheduleBudget, node_count: &mut usize) -> Result<(), ScheduleError> {
    budget.charge(1)?;
    let requested = node_count.saturating_add(1);
    enforce_limit("schedule tree nodes", requested, MAX_SCHEDULE_NODES)?;
    *node_count = requested;
    Ok(())
}

fn enforce_limit(kind: &'static str, requested: usize, limit: usize) -> Result<(), ScheduleError> {
    if requested > limit {
        Err(ScheduleError::RepresentationLimitExceeded {
            kind,
            requested,
            limit,
        })
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::cooper::SolverLimits;
    use super::super::dependence::{
        AccessEffect, DependenceAccess, DependenceLimits, PairDependence, analyze_access_pair,
    };
    use super::super::presburger::SpaceId;
    use super::*;

    type TestResult = Result<(), Box<dyn Error>>;

    fn ample_schedule_budget() -> ScheduleBudget {
        ScheduleBudget::new(100_000)
    }

    fn test_space(stable_id: u64, dimensions: usize) -> Result<PresburgerSpace, ScheduleError> {
        Ok(PresburgerSpace::set(
            SpaceId::new(stable_id),
            dimensions,
            0,
            0,
        )?)
    }

    fn universe(space: PresburgerSpace) -> Result<IntegerSet, ScheduleError> {
        let mut exact = ExactBudget::new(10_000);
        Ok(IntegerSet::universe(space, &mut exact)?)
    }

    fn two_statement_schedule() -> Result<(Schedule<u32>, IntegerSet), ScheduleError> {
        let space = test_space(0x5100, 2)?;
        let domain = universe(space)?;
        let first = [
            OriginalCoordinate::Iteration {
                dimension: Variable::Domain(0),
                orientation: 1,
            },
            OriginalCoordinate::Iteration {
                dimension: Variable::Domain(1),
                orientation: -1,
            },
            OriginalCoordinate::Sequence(0),
        ];
        let second = [
            OriginalCoordinate::Iteration {
                dimension: Variable::Domain(0),
                orientation: 1,
            },
            OriginalCoordinate::Iteration {
                dimension: Variable::Domain(1),
                orientation: -1,
            },
            OriginalCoordinate::Sequence(1),
        ];
        let statements = [
            ScheduleStatement {
                id: 20,
                domain: &domain,
                active_loop_depth: 2,
                original_schedule: &second,
            },
            ScheduleStatement {
                id: 10,
                domain: &domain,
                active_loop_depth: 2,
                original_schedule: &first,
            },
        ];
        let mut budget = ample_schedule_budget();
        let schedule = Schedule::identity_from_statements(space, &statements, &mut budget)?;
        Ok((schedule, domain))
    }

    fn identity_sequence_children_mut<Id>(
        tree: &mut ScheduleTree<Id>,
    ) -> Result<&mut Vec<ScheduleTree<Id>>, ScheduleError> {
        let ScheduleTree::Domain { child, .. } = tree else {
            return Err(ScheduleError::InvalidRoot);
        };
        let ScheduleTree::Mark { child, .. } = child.as_mut() else {
            return Err(ScheduleError::MalformedTree);
        };
        let ScheduleTree::Band { child, .. } = child.as_mut() else {
            return Err(ScheduleError::MalformedBand);
        };
        let ScheduleTree::Sequence { children } = child.as_mut() else {
            return Err(ScheduleError::MalformedSequence);
        };
        Ok(children)
    }

    #[test]
    fn identity_tree_round_trips_original_mapping() -> TestResult {
        let (schedule, _) = two_statement_schedule()?;
        assert_eq!(schedule.mappings().len(), 2);
        assert_eq!(schedule.mappings()[0].id(), 10);
        assert_eq!(schedule.mappings()[1].id(), 20);
        assert_eq!(
            schedule.mappings()[0].coordinates(),
            &[
                OriginalCoordinate::Iteration {
                    dimension: Variable::Domain(0),
                    orientation: 1,
                },
                OriginalCoordinate::Iteration {
                    dimension: Variable::Domain(1),
                    orientation: -1,
                },
                OriginalCoordinate::Sequence(0),
            ]
        );

        let ScheduleTree::Domain { child, .. } = schedule.tree() else {
            return Err(Box::new(ScheduleError::InvalidRoot));
        };
        let ScheduleTree::Mark { mark, child } = child.as_ref() else {
            return Err(Box::new(ScheduleError::MalformedTree));
        };
        assert_eq!(*mark, ScheduleMark::Identity);
        let ScheduleTree::Band { members, child } = child.as_ref() else {
            return Err(Box::new(ScheduleError::MalformedBand));
        };
        assert_eq!(members.len(), 2);
        assert_eq!(members[0].dimension(), 0);
        assert_eq!(members[1].orientation(), -1);
        assert!(matches!(child.as_ref(), ScheduleTree::Sequence { .. }));
        Ok(())
    }

    #[test]
    fn negative_step_materializes_increasing_execution_coordinate() -> TestResult {
        let (schedule, domain) = two_statement_schedule()?;
        let Some(mapping) = schedule.mapping(10) else {
            return Err(Box::new(ScheduleError::MissingStatement));
        };
        let mut budget = ample_schedule_budget();
        let expressions = mapping.materialize(&domain, &mut budget)?;
        assert_eq!(
            expressions[1].coefficient(Variable::Domain(1)),
            Some(&ExactInt::from(-1_i32))
        );
        assert_eq!(expressions[1].constant_term(), &ExactInt::ZERO);
        Ok(())
    }

    #[test]
    fn sequence_children_follow_static_order_not_statement_id() -> TestResult {
        let space = test_space(0x5101, 1)?;
        let domain = universe(space)?;
        let late = [
            OriginalCoordinate::Iteration {
                dimension: Variable::Domain(0),
                orientation: 1,
            },
            OriginalCoordinate::Sequence(10),
        ];
        let early = [
            OriginalCoordinate::Iteration {
                dimension: Variable::Domain(0),
                orientation: 1,
            },
            OriginalCoordinate::Sequence(2),
        ];
        let statements = [
            ScheduleStatement {
                id: 1_u32,
                domain: &domain,
                active_loop_depth: 1,
                original_schedule: &late,
            },
            ScheduleStatement {
                id: 99_u32,
                domain: &domain,
                active_loop_depth: 1,
                original_schedule: &early,
            },
        ];
        let mut budget = ample_schedule_budget();
        let mut schedule = Schedule::identity_from_statements(space, &statements, &mut budget)?;
        let children = identity_sequence_children_mut(&mut schedule.tree)?;
        let ScheduleTree::Filter { statements, .. } = &children[0] else {
            return Err(Box::new(ScheduleError::MalformedFilter));
        };
        assert_eq!(statements, &[99]);
        let ScheduleTree::Filter { statements, .. } = &children[1] else {
            return Err(Box::new(ScheduleError::MalformedFilter));
        };
        assert_eq!(statements, &[1]);
        Ok(())
    }

    #[test]
    fn permutation_reorders_only_iteration_coordinates() -> TestResult {
        let (schedule, _) = two_statement_schedule()?;
        let mut budget = ample_schedule_budget();
        let permutation = SchedulePermutation::new(vec![1, 0], &mut budget)?;
        let permuted = schedule.permuted(&permutation, &mut budget)?;
        let Some(mapping) = permuted.mapping(10) else {
            return Err(Box::new(ScheduleError::MissingStatement));
        };
        assert_eq!(
            mapping.coordinates(),
            &[
                OriginalCoordinate::Iteration {
                    dimension: Variable::Domain(1),
                    orientation: -1,
                },
                OriginalCoordinate::Iteration {
                    dimension: Variable::Domain(0),
                    orientation: 1,
                },
                OriginalCoordinate::Sequence(0),
            ]
        );
        let ScheduleTree::Domain { child, .. } = permuted.tree() else {
            return Err(Box::new(ScheduleError::InvalidRoot));
        };
        let ScheduleTree::Mark { mark, .. } = child.as_ref() else {
            return Err(Box::new(ScheduleError::MalformedTree));
        };
        assert_eq!(*mark, ScheduleMark::Permuted);
        Ok(())
    }

    #[test]
    fn exhaustive_three_dimensional_permutations_are_lexicographic() -> TestResult {
        let permutations =
            SchedulePermutation::exhaustive_non_identity(3, &mut ample_schedule_budget())?;
        let orders = permutations
            .iter()
            .map(|permutation| permutation.order())
            .collect::<Vec<_>>();
        assert_eq!(
            orders,
            vec![&[0, 2, 1], &[1, 0, 2], &[1, 2, 0], &[2, 0, 1], &[2, 1, 0],]
        );
        Ok(())
    }

    #[test]
    fn exhaustive_permutation_boundaries_fail_closed() -> TestResult {
        assert!(
            SchedulePermutation::exhaustive_non_identity(1, &mut ample_schedule_budget())?
                .is_empty()
        );
        assert!(matches!(
            SchedulePermutation::exhaustive_non_identity(4, &mut ample_schedule_budget()),
            Err(ScheduleError::RepresentationLimitExceeded {
                kind: "exhaustive permutation depth",
                requested: 4,
                limit: MAX_EXHAUSTIVE_PERMUTATION_DEPTH,
            })
        ));
        assert!(matches!(
            SchedulePermutation::exhaustive_non_identity(2, &mut ScheduleBudget::new(0)),
            Err(ScheduleError::BudgetExhausted { .. })
        ));
        Ok(())
    }

    #[test]
    fn invalid_or_incomplete_permutation_is_rejected() -> TestResult {
        let mut budget = ample_schedule_budget();
        assert!(matches!(
            SchedulePermutation::new(vec![0, 0], &mut budget),
            Err(ScheduleError::InvalidPermutation)
        ));
        let incomplete = SchedulePermutation::new(vec![0], &mut budget)?;
        let (schedule, _) = two_statement_schedule()?;
        assert!(matches!(
            schedule.permuted(&incomplete, &mut budget),
            Err(ScheduleError::InvalidPermutation)
        ));
        Ok(())
    }

    #[test]
    fn duplicate_and_missing_domain_statements_are_rejected() -> TestResult {
        let (mut duplicate, _) = two_statement_schedule()?;
        let ScheduleTree::Domain { statements, .. } = &mut duplicate.tree else {
            return Err(Box::new(ScheduleError::InvalidRoot));
        };
        statements.push(10);
        assert!(matches!(
            duplicate.validate(&mut ample_schedule_budget()),
            Err(ScheduleError::DuplicateStatement)
        ));

        let (mut missing, _) = two_statement_schedule()?;
        let ScheduleTree::Domain { statements, .. } = &mut missing.tree else {
            return Err(Box::new(ScheduleError::InvalidRoot));
        };
        statements.pop();
        assert!(matches!(
            missing.validate(&mut ample_schedule_budget()),
            Err(ScheduleError::MalformedDomain)
        ));
        Ok(())
    }

    #[test]
    fn malformed_filter_and_sequence_order_are_rejected() -> TestResult {
        let (mut malformed_filter, _) = two_statement_schedule()?;
        let children = identity_sequence_children_mut(&mut malformed_filter.tree)?;
        let ScheduleTree::Filter { statements, .. } = &mut children[0] else {
            return Err(Box::new(ScheduleError::MalformedFilter));
        };
        statements.clear();
        assert!(matches!(
            malformed_filter.validate(&mut ample_schedule_budget()),
            Err(ScheduleError::MalformedFilter)
        ));

        let (mut reversed, _) = two_statement_schedule()?;
        let children = identity_sequence_children_mut(&mut reversed.tree)?;
        children.swap(0, 1);
        assert!(matches!(
            reversed.validate(&mut ample_schedule_budget()),
            Err(ScheduleError::MalformedFilter)
        ));
        Ok(())
    }

    #[test]
    fn malformed_band_dimension_is_rejected() -> TestResult {
        let (mut schedule, _) = two_statement_schedule()?;
        let ScheduleTree::Domain { child, .. } = &mut schedule.tree else {
            return Err(Box::new(ScheduleError::InvalidRoot));
        };
        let ScheduleTree::Mark { child, .. } = child.as_mut() else {
            return Err(Box::new(ScheduleError::MalformedTree));
        };
        let ScheduleTree::Band { members, .. } = child.as_mut() else {
            return Err(Box::new(ScheduleError::MalformedBand));
        };
        let Some(member) = members.first_mut() else {
            return Err(Box::new(ScheduleError::MalformedBand));
        };
        member.dimension = 1;
        assert!(matches!(
            schedule.validate(&mut ample_schedule_budget()),
            Err(ScheduleError::MalformedBand)
        ));
        Ok(())
    }

    #[test]
    fn duplicate_schedule_point_is_not_a_total_order() -> TestResult {
        let space = test_space(0x5102, 1)?;
        let domain = universe(space)?;
        let coordinates = [
            OriginalCoordinate::Iteration {
                dimension: Variable::Domain(0),
                orientation: 1,
            },
            OriginalCoordinate::Sequence(0),
        ];
        let statements = [
            ScheduleStatement {
                id: 0_u32,
                domain: &domain,
                active_loop_depth: 1,
                original_schedule: &coordinates,
            },
            ScheduleStatement {
                id: 1_u32,
                domain: &domain,
                active_loop_depth: 1,
                original_schedule: &coordinates,
            },
        ];
        assert!(matches!(
            Schedule::identity_from_statements(space, &statements, &mut ample_schedule_budget()),
            Err(ScheduleError::DuplicateSchedulePoint)
        ));
        Ok(())
    }

    #[test]
    fn mismatched_space_and_active_depth_are_rejected() -> TestResult {
        let space = test_space(0x5103, 1)?;
        let other_space = test_space(0x5104, 1)?;
        let other_domain = universe(other_space)?;
        let coordinates = [OriginalCoordinate::Iteration {
            dimension: Variable::Domain(0),
            orientation: 1,
        }];
        let wrong_space = [ScheduleStatement {
            id: 0_u32,
            domain: &other_domain,
            active_loop_depth: 1,
            original_schedule: &coordinates,
        }];
        assert!(matches!(
            Schedule::identity_from_statements(space, &wrong_space, &mut ample_schedule_budget()),
            Err(ScheduleError::SpaceMismatch)
        ));

        let domain = universe(space)?;
        let wrong_depth = [ScheduleStatement {
            id: 0_u32,
            domain: &domain,
            active_loop_depth: 0,
            original_schedule: &coordinates,
        }];
        assert!(matches!(
            Schedule::identity_from_statements(space, &wrong_depth, &mut ample_schedule_budget()),
            Err(ScheduleError::InvalidIterationDimension)
        ));
        Ok(())
    }

    #[test]
    fn construction_stops_at_schedule_budget() -> TestResult {
        let space = test_space(0x5105, 1)?;
        let domain = universe(space)?;
        let coordinates = [OriginalCoordinate::Iteration {
            dimension: Variable::Domain(0),
            orientation: 1,
        }];
        let statements = [ScheduleStatement {
            id: 0_u32,
            domain: &domain,
            active_loop_depth: 1,
            original_schedule: &coordinates,
        }];
        let mut budget = ScheduleBudget::new(1);
        assert!(matches!(
            Schedule::identity_from_statements(space, &statements, &mut budget),
            Err(ScheduleError::BudgetExhausted { .. })
        ));
        Ok(())
    }

    fn one_statement_schedule() -> Result<(Schedule<u32>, IntegerSet), ScheduleError> {
        let space = test_space(0x5106, 1)?;
        let domain = universe(space)?;
        let coordinates = [
            OriginalCoordinate::Iteration {
                dimension: Variable::Domain(0),
                orientation: 1,
            },
            OriginalCoordinate::Sequence(0),
        ];
        let statements = [ScheduleStatement {
            id: 0_u32,
            domain: &domain,
            active_loop_depth: 1,
            original_schedule: &coordinates,
        }];
        let schedule =
            Schedule::identity_from_statements(space, &statements, &mut ample_schedule_budget())?;
        Ok((schedule, domain))
    }

    fn self_dependence_relation(
        schedule: &Schedule<u32>,
        domain: &IntegerSet,
    ) -> Result<super::super::dependence::DependenceRelation, Box<dyn Error>> {
        let Some(mapping) = schedule.mapping(0) else {
            return Err(Box::new(ScheduleError::MissingStatement));
        };
        let original = mapping.materialize(domain, &mut ample_schedule_budget())?;
        let mut exact = ExactBudget::new(10_000);
        let offset = LinearExpr::from_variable(domain.space(), Variable::Domain(0), &mut exact)?;
        let object = 7_u32;
        let source = DependenceAccess::new(
            &object,
            AccessEffect::Write,
            domain,
            &offset,
            &original,
            EffectOrder::new(0, 0),
        );
        let sink = DependenceAccess::new(
            &object,
            AccessEffect::Read,
            domain,
            &offset,
            &original,
            EffectOrder::new(0, 1),
        );
        let mut dependence_budget = DependenceBudget::new(DependenceLimits::bounded_default());
        let result =
            analyze_access_pair(SpaceId::new(0xD5106), source, sink, &mut dependence_budget)?;
        let PairDependence::MayDepend { relation, .. } = result else {
            return Err(Box::new(ScheduleError::MalformedTree));
        };
        Ok(relation)
    }

    #[test]
    fn complete_exact_dependences_accept_identity_schedule() -> TestResult {
        let (schedule, domain) = one_statement_schedule()?;
        let relation = self_dependence_relation(&schedule, &domain)?;
        let dependence = [ScheduledDependence::new(
            0_u32,
            &domain,
            0_u32,
            &domain,
            &relation,
            EffectOrder::new(0, 0),
            EffectOrder::new(0, 1),
        )];
        let legality = schedule.prove_complete_dependences(
            &dependence,
            &mut ample_schedule_budget(),
            &mut DependenceBudget::new(DependenceLimits::bounded_default()),
        );
        assert_eq!(legality, ScheduleLegality::Legal);
        Ok(())
    }

    #[test]
    fn unknown_dependence_information_rejects() -> TestResult {
        let (schedule, domain) = one_statement_schedule()?;
        let relation = self_dependence_relation(&schedule, &domain)?;
        let dependence = [ScheduledDependence::new(
            0_u32,
            &domain,
            0_u32,
            &domain,
            &relation,
            EffectOrder::new(0, 0),
            EffectOrder::new(0, 1),
        )];
        let zero_solver = SolverLimits::new(0, 64, 256, 256, 20_000, 2_048);
        let limits = DependenceLimits::new(1_000_000, zero_solver, 16, 10_000, 16, 32);
        let legality = schedule.prove_complete_dependences(
            &dependence,
            &mut ample_schedule_budget(),
            &mut DependenceBudget::new(limits),
        );
        assert!(matches!(
            legality,
            ScheduleLegality::Rejected(ScheduleLegalityReject::UnknownDependence(_))
        ));
        Ok(())
    }
}
