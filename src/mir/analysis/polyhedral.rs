//! Exact integer-set machinery used to prove affine loop transformations.
//!
//! The budgets in this module bound compiler work and coefficient growth. They
//! are not a target profitability model: runtime/assembly decisions remain in
//! transformation passes and are validated against the external benchmark
//! harness.

use std::collections::BTreeSet;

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

/// Complete set of exactly legal non-identity loop permutations considered by
/// the bounded exhaustive search.
///
/// The set is ordered lexicographically by `candidate_orders`. It is returned
/// only when every enumerated candidate was either proved legal or proved
/// illegal; solver `Unknown` and resource exhaustion reject the whole query.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct PermutationCandidateSet {
    permutations: Vec<SchedulePermutation>,
    considered: usize,
    rejected_illegal: usize,
    proof: RegionProofSummary,
}

impl PermutationCandidateSet {
    pub(crate) fn candidate_orders(
        &self,
    ) -> impl ExactSizeIterator<Item = &[usize]> + DoubleEndedIterator {
        self.permutations
            .iter()
            .map(|permutation| permutation.order())
    }

    pub(crate) const fn considered(&self) -> usize {
        self.considered
    }

    pub(crate) const fn rejected_illegal(&self) -> usize {
        self.rejected_illegal
    }

    pub(crate) const fn proof(&self) -> RegionProofSummary {
        self.proof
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

/// Assembly-oriented locality evidence for one strict-band permutation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PermutationLocalitySummary {
    accesses: usize,
    materially_improved_accesses: usize,
    /// Aggregate byte strides from the proposed innermost level outwards.
    /// Lexicographic comparison first optimizes the dynamically hottest level.
    stride_signature: Vec<i128>,
}

impl PermutationLocalitySummary {
    pub(crate) const fn accesses(&self) -> usize {
        self.accesses
    }

    pub(crate) const fn materially_improved_accesses(&self) -> usize {
        self.materially_improved_accesses
    }

    /// Target-independent reuse-distance ordering, not a cycle cost model.
    /// Final admission still comes from external ASM/BOOM validation.
    pub(crate) fn stride_signature(&self) -> &[i128] {
        &self.stride_signature
    }
}

/// Fail-closed profitability classes for a strict-band permutation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PermutationLocalityReject {
    InvalidPermutation,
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

/// Enumerates and exactly proves every bounded non-identity loop permutation.
///
/// Dependences are analyzed once through the complete region A x A adapter,
/// which includes RAW, WAR, and WAW pairs. This API intentionally performs no
/// profitability ranking and does not materialize MIR: it is a legality-only
/// capability for later consumers.
pub(crate) fn enumerate_legal_permutations(
    region: &ScopRegion,
) -> Result<PermutationCandidateSet, RegionProofReject> {
    let mut schedule_budget = ScheduleBudget::bounded_default();
    let permutations =
        SchedulePermutation::exhaustive_non_identity(region.loops().len(), &mut schedule_budget)
            .map_err(classify_schedule_error)?;
    if permutations.is_empty() {
        return Ok(PermutationCandidateSet {
            permutations,
            considered: 0,
            rejected_illegal: 0,
            proof: RegionProofSummary {
                access_pairs: 0,
                dependence_relations: 0,
                schedule_work: schedule_budget.spent(),
            },
        });
    }

    let identity = Schedule::identity_for_scop(region, &mut schedule_budget)
        .map_err(classify_schedule_error)?;
    let mut dependence_budget =
        dependence::DependenceBudget::new(DependenceLimits::bounded_default());
    let dependences = match analyze_scop_region(region, &mut dependence_budget) {
        RegionDependenceAnalysis::Complete(dependences) => dependences,
        RegionDependenceAnalysis::Incomplete(reason) => {
            return Err(classify_incomplete_dependence(reason));
        }
    };
    let access_pairs = dependences.pair_count();
    let dependence_relations = dependences.records().len();
    let proven = identity
        .prove_permutation_candidates(
            permutations,
            &dependences,
            &mut schedule_budget,
            DependenceLimits::bounded_default(),
        )
        .map_err(classify_legality_reject)?;
    let (permutations, considered, rejected_illegal) = proven.into_parts();

    Ok(PermutationCandidateSet {
        permutations,
        considered,
        rejected_illegal,
        proof: RegionProofSummary {
            access_pairs,
            dependence_relations,
            schedule_work: schedule_budget.spent(),
        },
    })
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

/// Requires a schedule permutation to improve byte-stride locality for every
/// real memory effect, with at least one cache-line-to-element-size gain.
///
/// The byte offset already includes element size. Multiplying its coefficient
/// by the corresponding loop step therefore gives the exact byte delta between
/// consecutive dynamic iterations of that loop.
pub(crate) fn assess_permutation_locality(
    region: &ScopRegion,
    order: &[usize],
) -> Result<PermutationLocalitySummary, PermutationLocalityReject> {
    let loops = region.loops();
    if loops.len() < 2 || order.len() != loops.len() {
        return Err(PermutationLocalityReject::InvalidPermutation);
    }
    let mut seen = BTreeSet::new();
    if order
        .iter()
        .any(|old_position| *old_position >= loops.len() || !seen.insert(*old_position))
    {
        return Err(PermutationLocalityReject::InvalidPermutation);
    }
    let Some(old_inner) = loops.last() else {
        return Err(PermutationLocalityReject::InvalidPermutation);
    };
    let Some(new_inner) = order.last().and_then(|position| loops.get(*position)) else {
        return Err(PermutationLocalityReject::InvalidPermutation);
    };
    let mut accesses = 0_usize;
    let mut materially_improved_accesses = 0_usize;
    let mut stride_signature = vec![0_i128; loops.len()];

    for statement in region.statements() {
        for access in statement.accesses() {
            if matches!(access.object(), ScopAccessObject::Scalar(_)) {
                return Err(PermutationLocalityReject::ScalarEffect);
            }
            let Some(offset) = access.offset() else {
                return Err(PermutationLocalityReject::ScalarEffect);
            };
            let old_inner_stride = byte_stride(offset, old_inner.dimension(), old_inner.step())?;
            let new_inner_stride = byte_stride(offset, new_inner.dimension(), new_inner.step())?;

            // PERF: the first transform is admitted only when every memory
            // stream is no worse and one stream changes from at least one
            // 64-byte cache line per iteration to one element. This avoids
            // trading one favorable stream for hidden extra traffic while the
            // external ASM model remains responsible for target acceptance.
            if new_inner_stride > old_inner_stride {
                return Err(PermutationLocalityReject::AccessWorsens);
            }
            let element_size = i128::try_from(access.element_size_bytes())
                .map_err(|_| PermutationLocalityReject::CoefficientOutOfRange)?;
            if old_inner_stride >= 64 && new_inner_stride <= element_size {
                materially_improved_accesses += 1;
            }
            for (signature_level, old_position) in order.iter().rev().copied().enumerate() {
                let Some(counted_loop) = loops.get(old_position) else {
                    return Err(PermutationLocalityReject::InvalidPermutation);
                };
                let stride = byte_stride(offset, counted_loop.dimension(), counted_loop.step())?;
                stride_signature[signature_level] = stride_signature[signature_level]
                    .checked_add(stride)
                    .ok_or(PermutationLocalityReject::CoefficientOutOfRange)?;
            }
            accesses += 1;
        }
    }

    if materially_improved_accesses == 0 {
        return Err(PermutationLocalityReject::NoMaterialImprovement);
    }
    Ok(PermutationLocalitySummary {
        accesses,
        materially_improved_accesses,
        stride_signature,
    })
}

fn byte_stride(
    offset: &presburger::LinearExpr,
    dimension: presburger::Variable,
    step: i32,
) -> Result<i128, PermutationLocalityReject> {
    let coefficient = match offset.coefficient(dimension) {
        Some(coefficient) => coefficient
            .to_i128()
            .ok_or(PermutationLocalityReject::CoefficientOutOfRange)?,
        None => 0,
    };
    coefficient
        .checked_mul(i128::from(step))
        .and_then(i128::checked_abs)
        .ok_or(PermutationLocalityReject::CoefficientOutOfRange)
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

#[cfg(test)]
mod tests {
    use crate::build_mir;
    use crate::mir::MirProgram;
    use crate::mir::passes::MirPass;
    use crate::mir::passes::cfg::SimplifyCfg;
    use crate::mir::passes::copy_prop::CopyProp;
    use crate::mir::passes::dead_temp::DeadTempElim;
    use crate::mir::passes::loop_simplify::LoopSimplify;
    use crate::mir::passes::scalar_canonicalization::ScalarCanonicalization;

    use super::scop::ScopAnalysis;
    use super::*;

    #[test]
    fn independent_three_dimensional_scop_accepts_every_permutation() {
        let program = prepared_program(
            r#"
            int A[4][4][4];
            int main() {
                int i = 0;
                while (i < 4) {
                    int j = 0;
                    while (j < 4) {
                        int k = 0;
                        while (k < 4) {
                            A[i][j][k] = i + j + k;
                            k = k + 1;
                        }
                        j = j + 1;
                    }
                    i = i + 1;
                }
                return A[3][3][3];
            }
            "#,
        );
        let analysis = scop_analysis(&program);
        let region = only_region(&analysis);

        let candidates = match enumerate_legal_permutations(region) {
            Ok(candidates) => candidates,
            Err(reason) => panic!("independent 3D candidate search failed: {reason:?}"),
        };

        assert_eq!(candidates.considered(), 5);
        assert_eq!(candidates.rejected_illegal(), 0);
        assert_eq!(
            candidates.candidate_orders().collect::<Vec<_>>(),
            vec![&[0, 2, 1], &[1, 0, 2], &[1, 2, 0], &[2, 0, 1], &[2, 1, 0],]
        );
        assert!(candidates.proof().access_pairs() > 0);
    }

    #[test]
    fn exact_three_dimensional_dependences_reject_every_reordering() {
        let program = prepared_program(
            r#"
            int A[4][4][4];
            int B[4][4][4];
            int main() {
                int i = 1;
                while (i < 3) {
                    int j = 1;
                    while (j < 3) {
                        int k = 0;
                        while (k < 3) {
                            A[i][j][k] = A[i - 1][j + 1][k] + 1;
                            B[i][j][k] = B[i][j - 1][k + 1] + 1;
                            k = k + 1;
                        }
                        j = j + 1;
                    }
                    i = i + 1;
                }
                return A[2][2][2] + B[2][2][2];
            }
            "#,
        );
        let analysis = scop_analysis(&program);
        let region = only_region(&analysis);

        let candidates = match enumerate_legal_permutations(region) {
            Ok(candidates) => candidates,
            Err(reason) => panic!("dependent 3D candidate search failed: {reason:?}"),
        };

        assert_eq!(candidates.considered(), 5);
        assert_eq!(candidates.rejected_illegal(), 5);
        assert_eq!(candidates.candidate_orders().len(), 0);
        assert!(candidates.proof().dependence_relations() >= 2);
    }

    #[test]
    fn one_dimensional_scop_has_no_non_identity_candidate() {
        let program = prepared_program(
            r#"
            int A[4];
            int main() {
                int i = 0;
                while (i < 4) {
                    A[i] = i;
                    i = i + 1;
                }
                return A[3];
            }
            "#,
        );
        let analysis = scop_analysis(&program);
        let region = only_region(&analysis);

        let candidates = match enumerate_legal_permutations(region) {
            Ok(candidates) => candidates,
            Err(reason) => panic!("1D candidate boundary failed: {reason:?}"),
        };

        assert_eq!(candidates.considered(), 0);
        assert_eq!(candidates.rejected_illegal(), 0);
        assert_eq!(candidates.candidate_orders().len(), 0);
        assert_eq!(candidates.proof().access_pairs(), 0);
    }

    fn prepared_program(source: &str) -> MirProgram {
        let mut program = match build_mir(source) {
            Ok(program) => program,
            Err(error) => panic!("failed to build permutation fixture: {error}"),
        };
        run_pass(&mut program, &mut SimplifyCfg);
        run_pass(&mut program, &mut ScalarCanonicalization);
        run_pass(&mut program, &mut CopyProp);
        run_pass(&mut program, &mut DeadTempElim);
        run_pass(&mut program, &mut LoopSimplify);
        program
    }

    fn run_pass(program: &mut MirProgram, pass: &mut dyn MirPass) {
        if let Err(error) = pass.run(program) {
            panic!("failed to prepare permutation fixture: {error}");
        }
    }

    fn scop_analysis(program: &MirProgram) -> ScopAnalysis {
        let Some(function) = program.functions.first() else {
            panic!("permutation fixture did not contain a function");
        };
        ScopAnalysis::new(function)
    }

    fn only_region(analysis: &ScopAnalysis) -> &ScopRegion {
        let [region] = analysis.regions() else {
            panic!(
                "expected one accepted SCoP, got {}: {analysis:#?}",
                analysis.regions().len()
            );
        };
        assert_eq!(region.loops().len(), region.space().domain_dimensions());
        region
    }
}
