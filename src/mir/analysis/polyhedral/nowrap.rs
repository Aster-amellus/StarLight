use std::collections::BTreeMap;
use std::fmt;

use super::affine_value::{AffineCandidate, ProgramPoint};
use super::cooper::{Emptiness, SolverBudget, SolverLimits, UnknownReason, decide_emptiness};
use super::exact_int::{ExactBudget, ExactInt};
use super::presburger::{
    Conjunct, Constraint, IntegerSet, LinearExpr, PresburgerError, PresburgerSpace, Variable,
};

/// Exact statement reach-domains indexed by the operation's MIR boundary.
///
/// A no-wrap proof must use the domain immediately before the operation named
/// by a [`ProgramPoint`]. In particular, a predicate learned after that point
/// cannot justify evaluating an earlier overflowing operation. Keeping the
/// point in the lookup key makes that temporal dependency explicit.
pub(crate) type ReachDomainMap = BTreeMap<ProgramPoint, IntegerSet>;

/// Deterministic compile-time limits shared by all obligations in one value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct NoWrapProofLimits {
    exact_work_limit: u64,
    solver_limits: SolverLimits,
}

impl NoWrapProofLimits {
    pub(crate) const fn new(exact_work_limit: u64, solver_limits: SolverLimits) -> Self {
        Self {
            exact_work_limit,
            solver_limits,
        }
    }

    pub(crate) const fn bounded_default() -> Self {
        Self::new(5_000_000, SolverLimits::bounded_default())
    }
}

/// Which exact out-of-range set was found reachable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WrapDirection {
    BelowI32Minimum,
    AboveI32Maximum,
}

/// Conservative reason why an affine value did not obtain a no-wrap proof.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum NoWrapReject {
    MissingReachDomain {
        point: ProgramPoint,
    },
    SpaceMismatch {
        point: ProgramPoint,
        obligation_space: PresburgerSpace,
        domain_space: PresburgerSpace,
    },
    UnsupportedDimension {
        point: ProgramPoint,
        variable: Variable,
    },
    PossibleWrap {
        point: ProgramPoint,
        direction: WrapDirection,
    },
    SolverUnknown {
        point: ProgramPoint,
        direction: WrapDirection,
        reason: UnknownReason,
    },
}

impl fmt::Display for NoWrapReject {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingReachDomain { point } => {
                write!(formatter, "missing exact reach-domain for {point:?}")
            }
            Self::SpaceMismatch {
                point,
                obligation_space,
                domain_space,
            } => write!(
                formatter,
                "no-wrap obligation at {point:?} uses {obligation_space:?}, but its reach-domain uses {domain_space:?}"
            ),
            Self::UnsupportedDimension { point, variable } => write!(
                formatter,
                "no-wrap obligation at {point:?} depends on unsupported dimension {variable:?}"
            ),
            Self::PossibleWrap { point, direction } => {
                write!(formatter, "operation at {point:?} may wrap {direction:?}")
            }
            Self::SolverUnknown {
                point,
                direction,
                reason,
            } => write!(
                formatter,
                "could not decide the {direction:?} hazard at {point:?}: {reason:?}"
            ),
        }
    }
}

/// Proves every transitive i32 operation in an affine candidate is no-wrap.
///
/// The affine resolver preserves obligations in operation order, including
/// intermediates which later algebra cancels. Both strict out-of-range sets
/// must be proven empty. `NonEmpty` and solver exhaustion are deliberately
/// rejections, never proofs.
pub(crate) fn prove_candidate_no_wrap(
    candidate: &AffineCandidate,
    reach_domains: &ReachDomainMap,
    limits: NoWrapProofLimits,
) -> Result<(), NoWrapReject> {
    let mut exact_budget = ExactBudget::new(limits.exact_work_limit);
    let mut solver_budget = SolverBudget::new(limits.solver_limits);

    for obligation in candidate.no_wrap_obligations() {
        let point = obligation.point();
        let Some(domain) = reach_domains.get(&point) else {
            return Err(NoWrapReject::MissingReachDomain { point });
        };
        validate_obligation_space(point, obligation.result(), domain)?;

        // An unreachable operation has no concrete evaluation to overflow.
        // Validate its schema first so malformed analysis state is not hidden.
        if domain.disjuncts().is_empty() {
            continue;
        }

        for direction in [
            WrapDirection::BelowI32Minimum,
            WrapDirection::AboveI32Maximum,
        ] {
            let hazard =
                build_hazard_set(obligation.result(), domain, direction, &mut exact_budget)
                    .map_err(|error| NoWrapReject::SolverUnknown {
                        point,
                        direction,
                        reason: error.into(),
                    })?;

            // PERF: One solver and one exact-arithmetic budget are shared by
            // the whole candidate. A long definition DAG therefore has a
            // deterministic aggregate cap instead of receiving a fresh large
            // search allowance for each intermediate operation.
            match decide_emptiness(&hazard, &mut solver_budget, &mut exact_budget) {
                Emptiness::Empty => {}
                Emptiness::NonEmpty => {
                    return Err(NoWrapReject::PossibleWrap { point, direction });
                }
                Emptiness::Unknown(reason) => {
                    return Err(NoWrapReject::SolverUnknown {
                        point,
                        direction,
                        reason,
                    });
                }
            }
        }
    }
    Ok(())
}

fn validate_obligation_space(
    point: ProgramPoint,
    result: &LinearExpr,
    domain: &IntegerSet,
) -> Result<(), NoWrapReject> {
    // Floor-division locals in a reach-domain are existential witnesses owned
    // by that domain. An affine MIR value may not refer to them: intersecting
    // a separately built hazard set would otherwise lose the correlation by
    // correctly alpha-renaming the two sets' existential dimensions.
    for (variable, _) in result.terms() {
        if matches!(variable, Variable::Local(_) | Variable::Range(_)) {
            return Err(NoWrapReject::UnsupportedDimension { point, variable });
        }
    }

    let result_space = result.space();
    let domain_space = domain.space();
    if result_space.id() != domain_space.id()
        || result_space.domain_dimensions() != domain_space.domain_dimensions()
        || result_space.range_dimensions() != 0
        || domain_space.range_dimensions() != 0
        || result_space.symbol_dimensions() != domain_space.symbol_dimensions()
    {
        return Err(NoWrapReject::SpaceMismatch {
            point,
            obligation_space: result_space,
            domain_space,
        });
    }
    Ok(())
}

fn build_hazard_set(
    result: &LinearExpr,
    domain: &IntegerSet,
    direction: WrapDirection,
    budget: &mut ExactBudget,
) -> Result<IntegerSet, PresburgerError> {
    let expression = clone_visible_expression(result, budget)?;
    let hazard_space = expression.space();
    let expression = match direction {
        WrapDirection::BelowI32Minimum => {
            // result < MIN is result <= MIN - 1 over integers, encoded as
            // result - (MIN - 1) <= 0.
            let offset = ExactInt::from_i128(-i128::from(i32::MIN) + 1);
            expression.add(&LinearExpr::from_constant(hazard_space, offset), budget)?
        }
        WrapDirection::AboveI32Maximum => {
            // result > MAX is result >= MAX + 1, encoded as
            // (MAX + 1) - result <= 0.
            let negated = expression.scale(&ExactInt::from(-1_i32), budget)?;
            negated.add(
                &LinearExpr::from_constant(
                    hazard_space,
                    ExactInt::from_i128(i128::from(i32::MAX) + 1),
                ),
                budget,
            )?
        }
    };
    let constraint = Constraint::le_zero(expression, budget)?;
    let conjunct = Conjunct::new(hazard_space, vec![constraint], budget)?;
    let hazard = IntegerSet::new(hazard_space, vec![conjunct], budget)?;

    // The hazard has no existential dimensions. Top-level intersection may
    // therefore alpha-rename the reach-domain's private locals without losing
    // a correlation to the affine result.
    domain.intersect(&hazard, budget)
}

fn clone_visible_expression(
    expression: &LinearExpr,
    budget: &mut ExactBudget,
) -> Result<LinearExpr, PresburgerError> {
    let source_space = expression.space();
    let visible_space = PresburgerSpace::new(
        source_space.id(),
        source_space.domain_dimensions(),
        0,
        source_space.symbol_dimensions(),
        0,
    )?;

    let constant = budgeted_clone_integer(expression.constant_term(), budget)?;
    let mut terms = Vec::with_capacity(expression.term_count());
    for (variable, coefficient) in expression.terms() {
        // `validate_obligation_space` has already rejected other dimensions;
        // retain this boundary check so the helper remains correct on its own.
        match variable {
            Variable::Domain(index) => {
                terms.push((
                    Variable::Domain(index),
                    budgeted_clone_integer(coefficient, budget)?,
                ));
            }
            Variable::Symbol(index) => {
                terms.push((
                    Variable::Symbol(index),
                    budgeted_clone_integer(coefficient, budget)?,
                ));
            }
            Variable::Range(_) | Variable::Local(_) => {
                return Err(PresburgerError::VariableOutsideSpace {
                    variable,
                    space: visible_space,
                });
            }
        }
    }
    LinearExpr::new(visible_space, constant, terms, budget)
}

fn budgeted_clone_integer(
    value: &ExactInt,
    budget: &mut ExactBudget,
) -> Result<ExactInt, PresburgerError> {
    // Exact integers are capped at 256 limbs, so this conversion is lossless
    // on every supported StarLight host and target.
    budget.consume(value.limb_len().max(1) as u64)?;
    Ok(value.clone())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::error::Error;

    use crate::collection::Arena;
    use crate::hir::symbol::{FunctionSig, SymbolId};
    use crate::hir::types::{ConstValue, HirType, ScalarType};
    use crate::mir::analysis::{Cfg, DominatorTree};
    use crate::mir::{
        BasicBlock, BasicBlockId, LocalDecl, LocalId, LocalKind, MirBinaryOp, MirFunction, MirType,
        Operand, Place, Rvalue, Statement, Terminator,
    };

    use super::super::affine_value::{AffineCandidate, AffineValueResolver};
    use super::super::cooper::{SolverLimit, SolverLimits, UnknownReason};
    use super::super::presburger::{SpaceId, Variable};
    use super::*;

    const CANDIDATE_SPACE_ID: SpaceId = SpaceId::new(0x4e4f_5752_4150);

    #[test]
    fn bounded_add_is_proven_safe() -> Result<(), Box<dyn Error>> {
        let (candidate, point, space) = add_candidate(CANDIDATE_SPACE_ID, 1)?;
        let domain = interval(space, 0, 9)?;
        let domains = BTreeMap::from([(point, domain)]);

        assert_eq!(
            prove_candidate_no_wrap(&candidate, &domains, generous_limits()),
            Ok(())
        );
        Ok(())
    }

    #[test]
    fn reachable_out_of_range_result_is_possible_wrap() -> Result<(), Box<dyn Error>> {
        let (candidate, point, space) = add_candidate(CANDIDATE_SPACE_ID, 1)?;
        let domain = interval(space, i128::from(i32::MAX), i128::from(i32::MAX))?;
        let domains = BTreeMap::from([(point, domain)]);

        assert_eq!(
            prove_candidate_no_wrap(&candidate, &domains, generous_limits()),
            Err(NoWrapReject::PossibleWrap {
                point,
                direction: WrapDirection::AboveI32Maximum,
            })
        );
        Ok(())
    }

    #[test]
    fn i32_endpoints_are_in_range_but_one_below_minimum_is_not() -> Result<(), Box<dyn Error>> {
        let (identity, identity_point, space) = add_candidate(CANDIDATE_SPACE_ID, 0)?;
        let full_i32_domain = interval(space, i128::from(i32::MIN), i128::from(i32::MAX))?;
        let identity_domains = BTreeMap::from([(identity_point, full_i32_domain)]);
        assert_eq!(
            prove_candidate_no_wrap(&identity, &identity_domains, generous_limits()),
            Ok(())
        );

        let (decrement, decrement_point, space) = add_candidate(CANDIDATE_SPACE_ID, -1)?;
        let minimum = interval(space, i128::from(i32::MIN), i128::from(i32::MIN))?;
        let decrement_domains = BTreeMap::from([(decrement_point, minimum)]);
        assert_eq!(
            prove_candidate_no_wrap(&decrement, &decrement_domains, generous_limits()),
            Err(NoWrapReject::PossibleWrap {
                point: decrement_point,
                direction: WrapDirection::BelowI32Minimum,
            })
        );
        Ok(())
    }

    #[test]
    fn overflowing_intermediate_is_not_hidden_by_final_cancellation() -> Result<(), Box<dyn Error>>
    {
        let (candidate, points, space) = cancellation_candidate(CANDIDATE_SPACE_ID)?;
        let first_domain = interval(space, 1, 1)?;
        let second_domain = interval(space, 1, 1)?;
        let domains = BTreeMap::from([(points[0], first_domain), (points[1], second_domain)]);

        assert_eq!(candidate.expression().constant_term(), &ExactInt::ZERO);
        assert_eq!(
            prove_candidate_no_wrap(&candidate, &domains, generous_limits()),
            Err(NoWrapReject::PossibleWrap {
                point: points[0],
                direction: WrapDirection::AboveI32Maximum,
            })
        );
        Ok(())
    }

    #[test]
    fn later_path_predicate_cannot_justify_earlier_operation() -> Result<(), Box<dyn Error>> {
        let (candidate, points, space) = cancellation_candidate(CANDIDATE_SPACE_ID)?;
        let before_overflowing_add = interval(space, 1, 1)?;
        let later_safe_predicate = interval(space, 0, 0)?;
        let domains = BTreeMap::from([
            (points[0], before_overflowing_add),
            (points[1], later_safe_predicate),
        ]);

        assert_eq!(
            prove_candidate_no_wrap(&candidate, &domains, generous_limits()),
            Err(NoWrapReject::PossibleWrap {
                point: points[0],
                direction: WrapDirection::AboveI32Maximum,
            })
        );
        Ok(())
    }

    #[test]
    fn solver_unknown_is_a_rejection() -> Result<(), Box<dyn Error>> {
        let (candidate, point, space) = add_candidate(CANDIDATE_SPACE_ID, 1)?;
        let domain = interval(space, 0, 9)?;
        let domains = BTreeMap::from([(point, domain)]);
        let limits = NoWrapProofLimits::new(100_000, SolverLimits::new(0, 4, 64, 8, 8, 8));

        assert!(matches!(
            prove_candidate_no_wrap(&candidate, &domains, limits),
            Err(NoWrapReject::SolverUnknown {
                point: rejected_point,
                direction: WrapDirection::BelowI32Minimum,
                reason: UnknownReason::Limit {
                    kind: SolverLimit::Nodes,
                    ..
                },
            }) if rejected_point == point
        ));
        Ok(())
    }

    #[test]
    fn same_shape_with_wrong_space_id_is_rejected() -> Result<(), Box<dyn Error>> {
        let (candidate, point, candidate_space) = add_candidate(CANDIDATE_SPACE_ID, 1)?;
        let domain_space = PresburgerSpace::set(SpaceId::new(0x5752_4f4e_475f_4944), 1, 0, 0)?;
        let domain = interval(domain_space, 0, 9)?;
        let domains = BTreeMap::from([(point, domain)]);

        assert_eq!(
            prove_candidate_no_wrap(&candidate, &domains, generous_limits()),
            Err(NoWrapReject::SpaceMismatch {
                point,
                obligation_space: candidate_space,
                domain_space,
            })
        );
        Ok(())
    }

    #[test]
    fn local_and_range_results_are_rejected() -> Result<(), Box<dyn Error>> {
        let local_space = PresburgerSpace::set(SpaceId::new(0x4c4f_4341_4c), 0, 0, 1)?;
        let (local_candidate, local_point) =
            candidate_with_binding(local_space, Variable::Local(0), 1)?;
        let mut budget = ExactBudget::new(100_000);
        let local_domain = IntegerSet::universe(local_space, &mut budget)?;
        let local_domains = BTreeMap::from([(local_point, local_domain)]);
        assert_eq!(
            prove_candidate_no_wrap(&local_candidate, &local_domains, generous_limits()),
            Err(NoWrapReject::UnsupportedDimension {
                point: local_point,
                variable: Variable::Local(0),
            })
        );

        let range_id = SpaceId::new(0x5241_4e47_45);
        let range_space = PresburgerSpace::new(range_id, 0, 1, 0, 0)?;
        let (range_candidate, range_point) =
            candidate_with_binding(range_space, Variable::Range(0), 1)?;
        let range_domain_space = PresburgerSpace::set(range_id, 0, 0, 0)?;
        let range_domain = IntegerSet::universe(range_domain_space, &mut budget)?;
        let range_domains = BTreeMap::from([(range_point, range_domain)]);
        assert_eq!(
            prove_candidate_no_wrap(&range_candidate, &range_domains, generous_limits()),
            Err(NoWrapReject::UnsupportedDimension {
                point: range_point,
                variable: Variable::Range(0),
            })
        );
        Ok(())
    }

    #[test]
    fn reach_domain_existential_local_is_alpha_renamed_from_hazard() -> Result<(), Box<dyn Error>> {
        let (candidate, point, candidate_space) = add_candidate(CANDIDATE_SPACE_ID, 1)?;
        let domain_space = candidate_space.with_local_dimensions(1)?;
        let domain = interval_with_local_witness(domain_space, 0, 0, 37)?;
        let domains = BTreeMap::from([(point, domain)]);

        assert_eq!(
            prove_candidate_no_wrap(&candidate, &domains, generous_limits()),
            Ok(())
        );
        Ok(())
    }

    fn generous_limits() -> NoWrapProofLimits {
        NoWrapProofLimits::new(
            5_000_000,
            SolverLimits::new(1_000_000, 16, 128, 4_096, 100_000, 10_000),
        )
    }

    fn add_candidate(
        id: SpaceId,
        constant: i32,
    ) -> Result<(AffineCandidate, ProgramPoint, PresburgerSpace), Box<dyn Error>> {
        let space = PresburgerSpace::set(id, 1, 0, 0)?;
        let (candidate, point) = candidate_with_binding(space, Variable::Domain(0), constant)?;
        Ok((candidate, point, space))
    }

    fn candidate_with_binding(
        space: PresburgerSpace,
        variable: Variable,
        constant: i32,
    ) -> Result<(AffineCandidate, ProgramPoint), Box<dyn Error>> {
        let mut locals = Arena::new();
        let iterator = push_i32_local(&mut locals, "i");
        let result = push_i32_local(&mut locals, "result");
        let mut blocks = Arena::new();
        let entry = blocks.push(BasicBlock {
            statements: vec![assign(
                result,
                Rvalue::Binary {
                    op: MirBinaryOp::Add,
                    lhs: copy(iterator),
                    rhs: int(constant),
                    ty: ScalarType::I32,
                },
            )],
            terminator: Terminator::Return(None),
        });
        let function = function(locals, blocks, entry);
        let cfg = Cfg::new(&function);
        let dominators = DominatorTree::new(&function, &cfg);
        let resolver = AffineValueResolver::new(
            &function,
            &dominators,
            space,
            BTreeMap::from([(iterator, variable)]),
        )?;
        let mut budget = ExactBudget::new(100_000);
        let candidate = resolver.resolve_local_at(result, entry, 1, &mut budget)?;
        let point = candidate.no_wrap_obligations()[0].point();
        Ok((candidate, point))
    }

    fn cancellation_candidate(
        id: SpaceId,
    ) -> Result<(AffineCandidate, [ProgramPoint; 2], PresburgerSpace), Box<dyn Error>> {
        let mut locals = Arena::new();
        let iterator = push_i32_local(&mut locals, "i");
        let offset = push_i32_local(&mut locals, "offset");
        let restored = push_i32_local(&mut locals, "restored");
        let mut blocks = Arena::new();
        let entry = blocks.push(BasicBlock {
            statements: vec![
                assign(
                    offset,
                    Rvalue::Binary {
                        op: MirBinaryOp::Add,
                        lhs: copy(iterator),
                        rhs: int(i32::MAX),
                        ty: ScalarType::I32,
                    },
                ),
                assign(
                    restored,
                    Rvalue::Binary {
                        op: MirBinaryOp::Sub,
                        lhs: copy(offset),
                        rhs: int(i32::MAX),
                        ty: ScalarType::I32,
                    },
                ),
            ],
            terminator: Terminator::Return(None),
        });
        let function = function(locals, blocks, entry);
        let cfg = Cfg::new(&function);
        let dominators = DominatorTree::new(&function, &cfg);
        let space = PresburgerSpace::set(id, 1, 0, 0)?;
        let resolver = AffineValueResolver::new(
            &function,
            &dominators,
            space,
            BTreeMap::from([(iterator, Variable::Domain(0))]),
        )?;
        let mut budget = ExactBudget::new(100_000);
        let candidate = resolver.resolve_local_at(restored, entry, 2, &mut budget)?;
        let obligations = candidate.no_wrap_obligations();
        let points = [obligations[0].point(), obligations[1].point()];
        Ok((candidate, points, space))
    }

    fn interval(
        space: PresburgerSpace,
        lower: i128,
        upper: i128,
    ) -> Result<IntegerSet, PresburgerError> {
        let mut budget = ExactBudget::new(100_000);
        let variable = Variable::Domain(0);
        let lower = LinearExpr::new(
            space,
            ExactInt::from_i128(lower),
            [(variable, ExactInt::from(-1_i32))],
            &mut budget,
        )?;
        let upper = LinearExpr::new(
            space,
            ExactInt::from_i128(-upper),
            [(variable, ExactInt::ONE)],
            &mut budget,
        )?;
        let constraints = vec![
            Constraint::le_zero(lower, &mut budget)?,
            Constraint::le_zero(upper, &mut budget)?,
        ];
        let conjunct = Conjunct::new(space, constraints, &mut budget)?;
        IntegerSet::new(space, vec![conjunct], &mut budget)
    }

    fn interval_with_local_witness(
        space: PresburgerSpace,
        lower: i128,
        upper: i128,
        witness: i128,
    ) -> Result<IntegerSet, PresburgerError> {
        let mut budget = ExactBudget::new(100_000);
        let iterator = Variable::Domain(0);
        let local = Variable::Local(0);
        let lower = LinearExpr::new(
            space,
            ExactInt::from_i128(lower),
            [(iterator, ExactInt::from(-1_i32))],
            &mut budget,
        )?;
        let upper = LinearExpr::new(
            space,
            ExactInt::from_i128(-upper),
            [(iterator, ExactInt::ONE)],
            &mut budget,
        )?;
        let witness = LinearExpr::new(
            space,
            ExactInt::from_i128(-witness),
            [(local, ExactInt::ONE)],
            &mut budget,
        )?;
        let constraints = vec![
            Constraint::le_zero(lower, &mut budget)?,
            Constraint::le_zero(upper, &mut budget)?,
            Constraint::eq_zero(witness, &mut budget)?,
        ];
        let conjunct = Conjunct::new(space, constraints, &mut budget)?;
        IntegerSet::new(space, vec![conjunct], &mut budget)
    }

    fn function(
        locals: Arena<LocalDecl>,
        blocks: Arena<BasicBlock>,
        entry: BasicBlockId,
    ) -> MirFunction {
        MirFunction {
            symbol: SymbolId::from_raw(0),
            sig: FunctionSig {
                ret: HirType::I32,
                params: Vec::new(),
            },
            locals,
            blocks,
            entry,
        }
    }

    fn push_i32_local(locals: &mut Arena<LocalDecl>, name: &str) -> LocalId {
        locals.push(LocalDecl {
            name: Some(name.to_string()),
            ty: MirType::I32,
            object: None,
            kind: LocalKind::Temp,
        })
    }

    fn int(value: i32) -> Operand {
        Operand::Const(ConstValue::I32(value))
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
