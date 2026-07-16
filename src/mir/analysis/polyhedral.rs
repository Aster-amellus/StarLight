//! Exact integer-set machinery used to prove affine loop transformations.
//!
//! The budgets in this module bound compiler work and coefficient growth. They
//! are not a target profitability model: runtime/assembly decisions remain in
//! transformation passes and are validated against the external benchmark
//! harness.

mod affine_value;
mod cooper;
mod dependence;
mod exact_int;
mod exact_rational;
mod nowrap;
mod presburger;
mod schedule;
pub(crate) mod scop;

use crate::mir::LocalId;
use dependence::{
    DependenceError, DependenceLimits, FusionDependenceAnalysis, RegionDependenceAnalysis,
    RegionDependenceIncomplete, analyze_fusion_regions, analyze_scop_region,
};
use schedule::{
    Schedule, ScheduleBudget, ScheduleError, ScheduleLegality, ScheduleLegalityReject,
    SchedulePermutation,
};

use scop::{ScopAccess, ScopAccessKind, ScopAccessObject, ScopComparison, ScopLoop, ScopRegion};

/// Bounded work/result counts from proving the original schedule of one SCoP.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RegionProofSummary {
    access_pairs: usize,
    dependence_relations: usize,
    schedule_work: usize,
}

impl RegionProofSummary {
    pub(crate) const fn access_pairs(self) -> usize {
        self.access_pairs
    }

    pub(crate) const fn dependence_relations(self) -> usize {
        self.dependence_relations
    }

    pub(crate) const fn schedule_work(self) -> usize {
        self.schedule_work
    }
}

/// Stable high-level failure classes exposed to pass statistics.
///
/// Low-level schedule/dependence builders deliberately stay private so a
/// transformation cannot bypass complete region-level A x A enumeration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RegionProofReject {
    ScheduleResourceLimit,
    ScheduleContract,
    DependenceResourceLimit,
    DependenceContract,
    DependenceUnknown,
    IllegalSchedule,
    LegalityUnknown,
    LegalityContract,
}

/// Exact one-time guard proof for a dynamic row-major fusion candidate.
///
/// This is a legality result, not a profitability model. The consumer still
/// decides whether cloning the fast loop is worthwhile for the target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FusionVersioningProof {
    inner_bound: LocalId,
    max_extent: i32,
    conflicting_pairs: usize,
}

impl FusionVersioningProof {
    pub(crate) const fn inner_bound(self) -> LocalId {
        self.inner_bound
    }

    pub(crate) const fn max_extent(self) -> i32 {
        self.max_extent
    }

    pub(crate) const fn conflicting_pairs(self) -> usize {
        self.conflicting_pairs
    }
}

/// Fail-closed reasons why an exact runtime fusion guard cannot be formed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FusionVersioningReject {
    Domain,
    MemoryConflict,
    AddressShape,
    PairCountOverflow,
}

/// Proves a dynamic rectangular row-major domain injective under one extent guard.
///
/// For `address(i, j) = c + inner * (radix * i + j)`, equality of two
/// addresses implies `radix * (i1 - i2) = j2 - j1`. If the inner dimension
/// ranges over `[0, cols)` and `cols <= radix`, the right-hand side has
/// magnitude strictly below `radix`, regardless of the outer row count. Both
/// iteration differences must therefore be zero. Complete L x R enumeration
/// below additionally requires every potentially conflicting cross-phase
/// access to use the same address map. Fusion can therefore only interleave
/// effects belonging to the same original iteration.
pub(crate) fn prove_row_major_fusion_guard(
    left: &ScopRegion,
    right: &ScopRegion,
) -> Result<FusionVersioningProof, FusionVersioningReject> {
    let (left_inner_bound, left_outer, left_inner) = row_major_dynamic_domain(left)?;
    let (right_inner_bound, _, _) = row_major_dynamic_domain(right)?;
    if left_inner_bound != right_inner_bound {
        return Err(FusionVersioningReject::Domain);
    }

    let mut max_extent = None;
    let mut conflicting_pairs = 0_usize;
    for left_statement in left.statements() {
        for left_access in left_statement.accesses() {
            for right_statement in right.statements() {
                for right_access in right_statement.accesses() {
                    if left_access.object() != right_access.object()
                        || (left_access.kind() == ScopAccessKind::Read
                            && right_access.kind() == ScopAccessKind::Read)
                    {
                        continue;
                    }
                    conflicting_pairs = conflicting_pairs
                        .checked_add(1)
                        .ok_or(FusionVersioningReject::PairCountOverflow)?;
                    if matches!(left_access.object(), ScopAccessObject::Scalar(_))
                        || !left_access.has_same_address_as(right_access)
                    {
                        return Err(FusionVersioningReject::MemoryConflict);
                    }
                    let radix = row_major_radix(left_access, left_outer, left_inner)
                        .ok_or(FusionVersioningReject::AddressShape)?;
                    max_extent = Some(max_extent.map_or(radix, |current: i32| current.min(radix)));
                }
            }
        }
    }

    Ok(FusionVersioningProof {
        inner_bound: left_inner_bound,
        max_extent: max_extent.ok_or(FusionVersioningReject::MemoryConflict)?,
        conflicting_pairs,
    })
}

fn row_major_dynamic_domain(
    region: &ScopRegion,
) -> Result<(LocalId, &ScopLoop, &ScopLoop), FusionVersioningReject> {
    let [outer, inner] = region.loops() else {
        return Err(FusionVersioningReject::Domain);
    };
    // The outer bound need not equal the inner bound, but retaining the
    // zero-based unit-step contract keeps the cloned schedule identical to
    // the domain understood by the row-major proof.
    zero_based_unit_loop_bound(region, outer).ok_or(FusionVersioningReject::Domain)?;
    let inner_bound =
        zero_based_unit_loop_bound(region, inner).ok_or(FusionVersioningReject::Domain)?;
    Ok((inner_bound, outer, inner))
}

fn zero_based_unit_loop_bound(region: &ScopRegion, loop_: &ScopLoop) -> Option<LocalId> {
    if loop_.step() != 1
        || loop_.comparison() != ScopComparison::LessThan
        || loop_.start().term_count() != 0
        || !loop_.start().constant_term().is_zero()
        || loop_.bound().term_count() != 1
        || !loop_.bound().constant_term().is_zero()
    {
        return None;
    }
    region.symbols().iter().find_map(|symbol| {
        loop_
            .bound()
            .coefficient(symbol.dimension())
            .is_some_and(|coefficient| coefficient.is_one())
            .then_some(symbol.local())
    })
}

fn row_major_radix(access: &ScopAccess, outer: &ScopLoop, inner: &ScopLoop) -> Option<i32> {
    let offset = access.offset()?;
    if offset.term_count() != 2
        || offset
            .terms()
            .any(|(variable, _)| variable != outer.dimension() && variable != inner.dimension())
    {
        return None;
    }
    let outer_coefficient = offset.coefficient(outer.dimension())?.to_i128()?;
    let inner_coefficient = offset.coefficient(inner.dimension())?.to_i128()?;
    if outer_coefficient <= 0
        || inner_coefficient <= 0
        || outer_coefficient % inner_coefficient != 0
    {
        return None;
    }
    let radix = outer_coefficient / inner_coefficient;
    if radix <= 0 {
        return None;
    }
    if radix > i128::from(i32::MAX) {
        Some(i32::MAX)
    } else {
        i32::try_from(radix).ok()
    }
}

/// Assembly-oriented locality evidence for swapping a strict two-loop band.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct InterchangeLocalitySummary {
    accesses: usize,
    materially_improved_accesses: usize,
}

impl InterchangeLocalitySummary {
    pub(crate) const fn accesses(self) -> usize {
        self.accesses
    }

    pub(crate) const fn materially_improved_accesses(self) -> usize {
        self.materially_improved_accesses
    }
}

/// Fail-closed profitability classes for the first schedule transformation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum InterchangeLocalityReject {
    NotTwoDimensional,
    ScalarEffect,
    CoefficientOutOfRange,
    AccessWorsens,
    NoMaterialImprovement,
}

/// Proves that the extracted identity schedule is a total order preserving
/// every exact RAW/WAR/WAW dependence in the complete region adapter.
///
/// This is an analysis admission check, not a profitability decision. Any
/// incomplete fact, solver `Unknown`, or budget exhaustion rejects.
pub(crate) fn prove_identity_region(
    region: &ScopRegion,
) -> Result<RegionProofSummary, RegionProofReject> {
    let mut schedule_budget = ScheduleBudget::bounded_default();
    let schedule = Schedule::identity_for_scop(region, &mut schedule_budget)
        .map_err(classify_schedule_error)?;
    let mut dependence_budget =
        dependence::DependenceBudget::new(DependenceLimits::bounded_default());
    let dependences = match analyze_scop_region(region, &mut dependence_budget) {
        RegionDependenceAnalysis::Complete(dependences) => dependences,
        RegionDependenceAnalysis::Incomplete(reason) => {
            return Err(classify_incomplete_dependence(reason));
        }
    };
    let summary = RegionProofSummary {
        access_pairs: dependences.pair_count(),
        dependence_relations: dependences.records().len(),
        schedule_work: schedule_budget.spent(),
    };
    match schedule.prove_scop_legality(&dependences, &mut schedule_budget, &mut dependence_budget) {
        ScheduleLegality::Legal => Ok(RegionProofSummary {
            schedule_work: schedule_budget.spent(),
            ..summary
        }),
        ScheduleLegality::Rejected(reason) => Err(classify_legality_reject(reason)),
    }
}

/// Proves the exact `[inner, outer]` schedule for a two-loop SCoP.
///
/// This function deliberately owns the complete A x A dependence adapter so
/// callers cannot certify a candidate using a partial or hand-picked pair set.
pub(crate) fn prove_interchange_region(
    region: &ScopRegion,
) -> Result<RegionProofSummary, RegionProofReject> {
    if region.loops().len() != 2 {
        return Err(RegionProofReject::ScheduleContract);
    }

    let mut schedule_budget = ScheduleBudget::bounded_default();
    let identity = Schedule::identity_for_scop(region, &mut schedule_budget)
        .map_err(classify_schedule_error)?;
    let permutation = SchedulePermutation::new(vec![1, 0], &mut schedule_budget)
        .map_err(classify_schedule_error)?;
    let candidate = identity
        .permuted(&permutation, &mut schedule_budget)
        .map_err(classify_schedule_error)?;

    let mut dependence_budget =
        dependence::DependenceBudget::new(DependenceLimits::bounded_default());
    let dependences = match analyze_scop_region(region, &mut dependence_budget) {
        RegionDependenceAnalysis::Complete(dependences) => dependences,
        RegionDependenceAnalysis::Incomplete(reason) => {
            return Err(classify_incomplete_dependence(reason));
        }
    };
    let summary = RegionProofSummary {
        access_pairs: dependences.pair_count(),
        dependence_relations: dependences.records().len(),
        schedule_work: schedule_budget.spent(),
    };
    match candidate.prove_scop_legality(&dependences, &mut schedule_budget, &mut dependence_budget)
    {
        ScheduleLegality::Legal => Ok(RegionProofSummary {
            schedule_work: schedule_budget.spent(),
            ..summary
        }),
        ScheduleLegality::Rejected(reason) => Err(classify_legality_reject(reason)),
    }
}

/// Proves fusion of two equal-control sibling SCoPs.
///
/// Each region's complete identity proof covers dependences whose source and
/// sink stay in that sibling; fusion preserves those per-sibling iteration
/// orders. The cross-region adapter separately enumerates every left-to-right
/// access pair under the original phase order and proves the candidate
/// `[execution-order IVs..., phase]` schedule. No caller can omit a conflicting
/// pair, and every incomplete result remains a rejection.
pub(crate) fn prove_fusion_regions(
    left: &ScopRegion,
    right: &ScopRegion,
) -> Result<RegionProofSummary, RegionProofReject> {
    let left_identity = prove_identity_region(left)?;
    let right_identity = prove_identity_region(right)?;
    let mut dependence_budget =
        dependence::DependenceBudget::new(DependenceLimits::bounded_default());
    let cross = match analyze_fusion_regions(left, right, &mut dependence_budget) {
        FusionDependenceAnalysis::Complete(summary) => summary,
        FusionDependenceAnalysis::Illegal => {
            return Err(RegionProofReject::IllegalSchedule);
        }
        FusionDependenceAnalysis::Incomplete(reason) => {
            return Err(classify_incomplete_dependence(reason));
        }
    };

    let access_pairs = left_identity
        .access_pairs
        .checked_add(right_identity.access_pairs)
        .and_then(|pairs| pairs.checked_add(cross.pair_count()))
        .ok_or(RegionProofReject::DependenceResourceLimit)?;
    let dependence_relations = left_identity
        .dependence_relations
        .checked_add(right_identity.dependence_relations)
        .and_then(|relations| relations.checked_add(cross.relation_count()))
        .ok_or(RegionProofReject::DependenceResourceLimit)?;
    let schedule_work = left_identity
        .schedule_work
        .checked_add(right_identity.schedule_work)
        .and_then(|work| work.checked_add(cross.schedule_work()))
        .ok_or(RegionProofReject::ScheduleResourceLimit)?;
    Ok(RegionProofSummary {
        access_pairs,
        dependence_relations,
        schedule_work,
    })
}

/// Requires a schedule swap to improve byte-stride locality for every real
/// memory effect, with at least one cache-line-to-element-size improvement.
///
/// The byte offset already includes element size. Multiplying its coefficient
/// by the corresponding loop step therefore gives the exact byte delta between
/// consecutive dynamic iterations of that loop.
pub(crate) fn assess_interchange_locality(
    region: &ScopRegion,
) -> Result<InterchangeLocalitySummary, InterchangeLocalityReject> {
    let [outer, inner] = region.loops() else {
        return Err(InterchangeLocalityReject::NotTwoDimensional);
    };
    let mut accesses = 0_usize;
    let mut materially_improved_accesses = 0_usize;

    for statement in region.statements() {
        for access in statement.accesses() {
            if matches!(access.object(), ScopAccessObject::Scalar(_)) {
                return Err(InterchangeLocalityReject::ScalarEffect);
            }
            let Some(offset) = access.offset() else {
                return Err(InterchangeLocalityReject::ScalarEffect);
            };
            let old_inner_stride = byte_stride(offset, inner.dimension(), inner.step())?;
            let new_inner_stride = byte_stride(offset, outer.dimension(), outer.step())?;

            // PERF: the first transform is admitted only when every memory
            // stream is no worse and one stream changes from at least one
            // 64-byte cache line per iteration to a 4-byte scalar step. This
            // avoids trading one favorable stream for hidden extra traffic.
            if new_inner_stride > old_inner_stride {
                return Err(InterchangeLocalityReject::AccessWorsens);
            }
            if old_inner_stride >= 64 && new_inner_stride <= 4 {
                materially_improved_accesses += 1;
            }
            accesses += 1;
        }
    }

    if materially_improved_accesses == 0 {
        return Err(InterchangeLocalityReject::NoMaterialImprovement);
    }
    Ok(InterchangeLocalitySummary {
        accesses,
        materially_improved_accesses,
    })
}

fn byte_stride(
    offset: &presburger::LinearExpr,
    dimension: presburger::Variable,
    step: i32,
) -> Result<i128, InterchangeLocalityReject> {
    let coefficient = match offset.coefficient(dimension) {
        Some(coefficient) => coefficient
            .to_i128()
            .ok_or(InterchangeLocalityReject::CoefficientOutOfRange)?,
        None => 0,
    };
    coefficient
        .checked_mul(i128::from(step))
        .and_then(i128::checked_abs)
        .ok_or(InterchangeLocalityReject::CoefficientOutOfRange)
}

fn classify_schedule_error(error: ScheduleError) -> RegionProofReject {
    match error {
        ScheduleError::BudgetExhausted { .. }
        | ScheduleError::RepresentationLimitExceeded { .. }
        | ScheduleError::Presburger(_) => RegionProofReject::ScheduleResourceLimit,
        ScheduleError::EmptyStatementSet
        | ScheduleError::DuplicateStatement
        | ScheduleError::MissingStatement
        | ScheduleError::SpaceMismatch
        | ScheduleError::CoordinateArityMismatch
        | ScheduleError::CoordinateKindMismatch
        | ScheduleError::InvalidIterationDimension
        | ScheduleError::InvalidOrientation { .. }
        | ScheduleError::ActiveLoopDepthMismatch
        | ScheduleError::DuplicateSchedulePoint
        | ScheduleError::InvalidRoot
        | ScheduleError::MalformedDomain
        | ScheduleError::MalformedSequence
        | ScheduleError::MalformedBand
        | ScheduleError::MalformedFilter
        | ScheduleError::MalformedTree
        | ScheduleError::InvalidPermutation => RegionProofReject::ScheduleContract,
    }
}

fn classify_incomplete_dependence(reason: RegionDependenceIncomplete) -> RegionProofReject {
    match reason {
        RegionDependenceIncomplete::Contract(_) => RegionProofReject::DependenceContract,
        RegionDependenceIncomplete::Unknown(_) => RegionProofReject::DependenceUnknown,
        RegionDependenceIncomplete::Dependence(DependenceError::Limit { .. })
        | RegionDependenceIncomplete::Dependence(DependenceError::Presburger(_)) => {
            RegionProofReject::DependenceResourceLimit
        }
        RegionDependenceIncomplete::Dependence(_) => RegionProofReject::DependenceContract,
    }
}

fn classify_legality_reject(reason: ScheduleLegalityReject) -> RegionProofReject {
    match reason {
        ScheduleLegalityReject::IllegalDependence => RegionProofReject::IllegalSchedule,
        ScheduleLegalityReject::UnknownDependence(_) => RegionProofReject::LegalityUnknown,
        ScheduleLegalityReject::Schedule(error) => classify_schedule_error(error),
        ScheduleLegalityReject::Dependence(DependenceError::Limit { .. })
        | ScheduleLegalityReject::Dependence(DependenceError::Presburger(_)) => {
            RegionProofReject::DependenceResourceLimit
        }
        ScheduleLegalityReject::Dependence(_)
        | ScheduleLegalityReject::DependenceSpaceMismatch
        | ScheduleLegalityReject::MissingStatementMapping => RegionProofReject::LegalityContract,
    }
}
