use std::cmp::Ordering;

use super::exact_int::{ExactBudget, ExactError, ExactInt, ExactSign};
use super::presburger::{
    Conjunct, IntegerSet, LinearExpr, NormalizedConstraintRef, PresburgerError, PresburgerSpace,
    Variable,
};

/// Why an exact emptiness query could not finish within its compile-time cap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SolverLimit {
    Nodes,
    Variables,
    CoefficientBits,
    Residues,
    GeneratedConstraints,
    GeneratedDisjuncts,
}

/// A bounded exact query never turns resource exhaustion into a proof.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum UnknownReason {
    Limit {
        kind: SolverLimit,
        requested: usize,
        limit: usize,
    },
    Exact(ExactError),
    Presburger(PresburgerError),
    Malformed(&'static str),
}

impl From<ExactError> for UnknownReason {
    fn from(error: ExactError) -> Self {
        Self::Exact(error)
    }
}

impl From<PresburgerError> for UnknownReason {
    fn from(error: PresburgerError) -> Self {
        match error {
            PresburgerError::Exact(error) => Self::Exact(error),
            error => Self::Presburger(error),
        }
    }
}

/// Three-valued result used by dependence proofs.
///
/// Only `Empty` is a proof that a dependence does not exist. Callers must keep
/// a transformation conservative for both `NonEmpty` and `Unknown`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Emptiness {
    Empty,
    NonEmpty,
    Unknown(UnknownReason),
}

/// Independent search limits for Cooper elimination.
///
/// `ExactBudget` separately bounds limb arithmetic. These limits bound the
/// combinatorial search tree and aggregate generated representation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SolverLimits {
    node_limit: usize,
    variable_limit: usize,
    coefficient_bit_limit: usize,
    residue_limit: usize,
    generated_constraint_limit: usize,
    generated_disjunct_limit: usize,
}

impl SolverLimits {
    pub(crate) const fn new(
        node_limit: usize,
        variable_limit: usize,
        coefficient_bit_limit: usize,
        residue_limit: usize,
        generated_constraint_limit: usize,
        generated_disjunct_limit: usize,
    ) -> Self {
        Self {
            node_limit,
            variable_limit,
            coefficient_bit_limit,
            residue_limit,
            generated_constraint_limit,
            generated_disjunct_limit,
        }
    }

    /// Conservative production defaults. A caller may use a smaller budget
    /// for a pass-wide quota, but may not infer emptiness from exhaustion.
    pub(crate) const fn bounded_default() -> Self {
        Self::new(100_000, 64, 256, 256, 20_000, 2_048)
    }
}

/// Mutable accounting for one exact emptiness query.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SolverBudget {
    limits: SolverLimits,
    remaining_nodes: usize,
    generated_constraints: usize,
    generated_disjuncts: usize,
}

impl SolverBudget {
    pub(crate) const fn new(limits: SolverLimits) -> Self {
        Self {
            limits,
            remaining_nodes: limits.node_limit,
            generated_constraints: 0,
            generated_disjuncts: 0,
        }
    }

    fn charge_nodes(&mut self, nodes: usize) -> Result<(), UnknownReason> {
        if nodes > self.remaining_nodes {
            return Err(UnknownReason::Limit {
                kind: SolverLimit::Nodes,
                requested: self
                    .limits
                    .node_limit
                    .saturating_sub(self.remaining_nodes)
                    .saturating_add(nodes),
                limit: self.limits.node_limit,
            });
        }
        self.remaining_nodes -= nodes;
        Ok(())
    }

    fn charge_generated_constraint(&mut self) -> Result<(), UnknownReason> {
        let requested = self.generated_constraints.saturating_add(1);
        if requested > self.limits.generated_constraint_limit {
            return Err(UnknownReason::Limit {
                kind: SolverLimit::GeneratedConstraints,
                requested,
                limit: self.limits.generated_constraint_limit,
            });
        }
        self.generated_constraints = requested;
        self.charge_nodes(1)
    }

    fn charge_generated_disjuncts(&mut self, count: usize) -> Result<(), UnknownReason> {
        let requested = self.generated_disjuncts.saturating_add(count);
        if requested > self.limits.generated_disjunct_limit {
            return Err(UnknownReason::Limit {
                kind: SolverLimit::GeneratedDisjuncts,
                requested,
                limit: self.limits.generated_disjunct_limit,
            });
        }
        self.generated_disjuncts = requested;
        self.charge_nodes(count)
    }

    fn check_expression(&mut self, expression: &LinearExpr) -> Result<(), UnknownReason> {
        // PERF: Pay for the full coefficient scan before max_bit_width walks
        // the map. Representation caps make the walk finite; this precharge
        // also makes a smaller query budget stop before doing that work.
        self.charge_nodes(expression.term_count().saturating_add(1))?;
        let width = expression.max_bit_width();
        if width > self.limits.coefficient_bit_limit {
            Err(UnknownReason::Limit {
                kind: SolverLimit::CoefficientBits,
                requested: width,
                limit: self.limits.coefficient_bit_limit,
            })
        } else {
            Ok(())
        }
    }

    fn check_integer(&mut self, value: &ExactInt) -> Result<(), UnknownReason> {
        self.charge_nodes(1)?;
        let width = value.bit_len();
        if width > self.limits.coefficient_bit_limit {
            Err(UnknownReason::Limit {
                kind: SolverLimit::CoefficientBits,
                requested: width,
                limit: self.limits.coefficient_bit_limit,
            })
        } else {
            Ok(())
        }
    }

    fn check_product_width(&self, lhs_width: usize, rhs_width: usize) -> Result<(), UnknownReason> {
        if lhs_width == 0 || rhs_width == 0 {
            return Ok(());
        }
        let requested = lhs_width.saturating_add(rhs_width);
        if requested > self.limits.coefficient_bit_limit.saturating_add(1) {
            Err(UnknownReason::Limit {
                kind: SolverLimit::CoefficientBits,
                requested: requested.saturating_sub(1),
                limit: self.limits.coefficient_bit_limit,
            })
        } else {
            Ok(())
        }
    }

    fn check_sum_width(&self, lhs_width: usize, rhs_width: usize) -> Result<(), UnknownReason> {
        let requested = lhs_width.max(rhs_width).saturating_add(1);
        if requested > self.limits.coefficient_bit_limit {
            Err(UnknownReason::Limit {
                kind: SolverLimit::CoefficientBits,
                requested,
                limit: self.limits.coefficient_bit_limit,
            })
        } else {
            Ok(())
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Atom {
    Eq(LinearExpr),
    Le(LinearExpr),
    Congruence {
        expression: LinearExpr,
        modulus: ExactInt,
    },
}

impl Atom {
    fn expression(&self) -> &LinearExpr {
        match self {
            Self::Eq(expression) | Self::Le(expression) | Self::Congruence { expression, .. } => {
                expression
            }
        }
    }

    fn coefficient(&self, variable: Variable) -> Option<&ExactInt> {
        self.expression().coefficient(variable)
    }

    fn check_width(&self, budget: &mut SolverBudget) -> Result<(), UnknownReason> {
        budget.check_expression(self.expression())?;
        if let Self::Congruence { modulus, .. } = self {
            budget.check_integer(modulus)?;
        }
        Ok(())
    }
}

enum SimplifiedAtoms {
    Contradiction,
    Atoms(Vec<Atom>),
}

enum CanonicalizedAtom {
    Contradiction,
    Atom(Atom),
}

/// Decides whether a finite-DNF integer set is empty under deterministic caps.
pub(crate) fn decide_emptiness(
    set: &IntegerSet,
    solver_budget: &mut SolverBudget,
    exact_budget: &mut ExactBudget,
) -> Emptiness {
    if set.disjuncts().is_empty() {
        return Emptiness::Empty;
    }
    let variables = match variables_for_space(set.space(), solver_budget) {
        Ok(variables) => variables,
        Err(reason) => return Emptiness::Unknown(reason),
    };

    let mut first_unknown = None;
    for conjunct in set.disjuncts() {
        if let Err(reason) = solver_budget.charge_nodes(1) {
            return Emptiness::Unknown(reason);
        }
        if conjunct.is_structurally_false() {
            continue;
        }
        let atoms = match clone_conjunct(conjunct, solver_budget, exact_budget) {
            Ok(atoms) => atoms,
            Err(reason) => {
                if first_unknown.is_none() {
                    first_unknown = Some(reason);
                }
                continue;
            }
        };
        match solve_conjunction(atoms, &variables, solver_budget, exact_budget) {
            Emptiness::NonEmpty => return Emptiness::NonEmpty,
            Emptiness::Empty => {}
            Emptiness::Unknown(reason) => {
                if first_unknown.is_none() {
                    first_unknown = Some(reason);
                }
            }
        }
    }

    match first_unknown {
        Some(reason) => Emptiness::Unknown(reason),
        None => Emptiness::Empty,
    }
}

fn variables_for_space(
    space: PresburgerSpace,
    solver_budget: &mut SolverBudget,
) -> Result<Vec<Variable>, UnknownReason> {
    let count = space.total_dimensions();
    if count > solver_budget.limits.variable_limit {
        return Err(UnknownReason::Limit {
            kind: SolverLimit::Variables,
            requested: count,
            limit: solver_budget.limits.variable_limit,
        });
    }
    solver_budget.charge_nodes(count)?;

    let mut variables = Vec::with_capacity(count);
    // Existential locals usually carry floor divisions and are cheapest to
    // remove first; visible dimensions then follow a stable schema order.
    variables.extend((0..space.local_dimensions()).map(Variable::Local));
    variables.extend((0..space.domain_dimensions()).map(Variable::Domain));
    variables.extend((0..space.range_dimensions()).map(Variable::Range));
    variables.extend((0..space.symbol_dimensions()).map(Variable::Symbol));
    Ok(variables)
}

fn clone_conjunct(
    conjunct: &Conjunct,
    solver_budget: &mut SolverBudget,
    exact_budget: &mut ExactBudget,
) -> Result<Vec<Atom>, UnknownReason> {
    let mut atoms = Vec::with_capacity(conjunct.constraints().len());
    for constraint in conjunct.constraints() {
        solver_budget.charge_nodes(1)?;
        let atom = match constraint.normalized() {
            NormalizedConstraintRef::Contradiction => {
                return Ok(vec![Atom::Eq(LinearExpr::from_constant(
                    conjunct.space(),
                    ExactInt::ONE,
                ))]);
            }
            NormalizedConstraintRef::EqZero(expression) => {
                Atom::Eq(clone_expression(expression, solver_budget, exact_budget)?)
            }
            NormalizedConstraintRef::LeZero(expression) => {
                Atom::Le(clone_expression(expression, solver_budget, exact_budget)?)
            }
            NormalizedConstraintRef::Congruence {
                expression,
                modulus,
            } => Atom::Congruence {
                expression: clone_expression(expression, solver_budget, exact_budget)?,
                modulus: clone_integer(modulus, solver_budget, exact_budget)?,
            },
        };
        atom.check_width(solver_budget)?;
        atoms.push(atom);
    }
    Ok(atoms)
}

fn clone_expression(
    expression: &LinearExpr,
    solver_budget: &mut SolverBudget,
    exact_budget: &mut ExactBudget,
) -> Result<LinearExpr, UnknownReason> {
    solver_budget.check_expression(expression)?;
    solver_budget.charge_nodes(expression.term_count().saturating_add(1))?;
    let clone_cost = expression.terms().fold(
        expression.constant_term().limb_len().max(1),
        |cost, (_, value)| cost.saturating_add(value.limb_len().max(1)),
    );
    // PERF: Charge aggregate coefficient cloning before allocating. This is
    // separate from limb arithmetic and closes an otherwise cheap node that
    // could copy thousands of bounded-but-large coefficients.
    solver_budget.charge_nodes(clone_cost)?;
    exact_budget.consume(expression.constant_term().limb_len().max(1) as u64)?;
    let constant = expression.constant_term().clone();
    let mut terms = Vec::with_capacity(expression.term_count());
    for (variable, coefficient) in expression.terms() {
        exact_budget.consume(coefficient.limb_len().max(1) as u64)?;
        terms.push((variable, coefficient.clone()));
    }
    Ok(LinearExpr::new(
        expression.space(),
        constant,
        terms,
        exact_budget,
    )?)
}

fn clone_integer(
    value: &ExactInt,
    solver_budget: &mut SolverBudget,
    exact_budget: &mut ExactBudget,
) -> Result<ExactInt, UnknownReason> {
    solver_budget.check_integer(value)?;
    solver_budget.charge_nodes(value.limb_len().max(1))?;
    exact_budget.consume(value.limb_len().max(1) as u64)?;
    Ok(value.clone())
}

fn solve_conjunction(
    atoms: Vec<Atom>,
    variables: &[Variable],
    solver_budget: &mut SolverBudget,
    exact_budget: &mut ExactBudget,
) -> Emptiness {
    if let Err(reason) = solver_budget.charge_nodes(1) {
        return Emptiness::Unknown(reason);
    }
    let atoms = match simplify_atoms(atoms, solver_budget, exact_budget) {
        Ok(SimplifiedAtoms::Contradiction) => return Emptiness::Empty,
        Ok(SimplifiedAtoms::Atoms(atoms)) => atoms,
        Err(reason) => return Emptiness::Unknown(reason),
    };
    if atoms.is_empty() {
        return Emptiness::NonEmpty;
    }

    let (variable_index, variable) =
        match choose_projection_variable(&atoms, variables, solver_budget) {
            Ok(Some(selection)) => selection,
            Ok(None) => {
                return Emptiness::Unknown(UnknownReason::Malformed(
                    "a non-constant atom retained an already eliminated variable",
                ));
            }
            Err(reason) => return Emptiness::Unknown(reason),
        };

    // PERF: Variable order is an algorithmic choice, not a semantic one: all
    // dimensions in an emptiness query are existential. Removing the cheapest
    // current pivot avoids the 32-residue expansion produced by schema order
    // for injective flattened-array equalities. Charge the bounded copy before
    // allocating the remaining-variable list once for all child branches.
    if let Err(reason) = solver_budget.charge_nodes(variables.len()) {
        return Emptiness::Unknown(reason);
    }
    let mut remaining = Vec::with_capacity(variables.len().saturating_sub(1));
    remaining.extend_from_slice(&variables[..variable_index]);
    remaining.extend_from_slice(&variables[variable_index.saturating_add(1)..]);

    let branches = match project_variable(atoms, variable, solver_budget, exact_budget) {
        Ok(branches) => branches,
        Err(reason) => return Emptiness::Unknown(reason),
    };
    let mut first_unknown = None;
    for branch in branches {
        match solve_conjunction(branch, &remaining, solver_budget, exact_budget) {
            Emptiness::NonEmpty => return Emptiness::NonEmpty,
            Emptiness::Empty => {}
            Emptiness::Unknown(reason) => {
                if first_unknown.is_none() {
                    first_unknown = Some(reason);
                }
            }
        }
    }
    match first_unknown {
        Some(reason) => Emptiness::Unknown(reason),
        None => Emptiness::Empty,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct ProjectionScore {
    has_no_equality: bool,
    pivot_is_non_unit: bool,
    residue_risk_bits: usize,
    non_unit_coefficients: usize,
    lower_bounds: usize,
    dependent_atoms: usize,
    pivot_terms: usize,
    stable_index: usize,
}

fn choose_projection_variable(
    atoms: &[Atom],
    variables: &[Variable],
    solver_budget: &mut SolverBudget,
) -> Result<Option<(usize, Variable)>, UnknownReason> {
    // PERF: The scan replaces potentially exponential residue branching. Pay
    // its full rectangular upper bound before inspecting coefficients so an
    // adversarial conjunction cannot hide selection work outside node limits.
    solver_budget.charge_nodes(
        variables
            .len()
            .saturating_mul(atoms.len().saturating_add(1)),
    )?;

    let mut best = None;
    for (stable_index, &variable) in variables.iter().enumerate() {
        let mut dependent_atoms = 0_usize;
        let mut non_unit_coefficients = 0_usize;
        let mut lower_bounds = 0_usize;
        let mut residue_risk_bits = 0_usize;
        let mut best_equality: Option<(bool, usize, usize)> = None;

        for atom in atoms {
            let Some(coefficient) = atom.coefficient(variable) else {
                continue;
            };
            dependent_atoms = dependent_atoms.saturating_add(1);
            let coefficient_bits = coefficient.bit_len();
            let coefficient_is_non_unit = coefficient_bits != 1;
            non_unit_coefficients =
                non_unit_coefficients.saturating_add(usize::from(coefficient_is_non_unit));
            residue_risk_bits = residue_risk_bits.max(coefficient_bits);

            match atom {
                Atom::Eq(expression) => {
                    let equality_score = (
                        coefficient_is_non_unit,
                        coefficient_bits,
                        expression.term_count(),
                    );
                    best_equality = Some(
                        best_equality.map_or(equality_score, |current| current.min(equality_score)),
                    );
                }
                Atom::Le(_) if coefficient.sign() == ExactSign::Negative => {
                    lower_bounds = lower_bounds.saturating_add(1);
                }
                Atom::Congruence { modulus, .. } => {
                    residue_risk_bits = residue_risk_bits.max(modulus.bit_len());
                }
                Atom::Le(_) => {}
            }
        }

        if dependent_atoms == 0 {
            continue;
        }
        let (has_no_equality, pivot_is_non_unit, pivot_terms) = match best_equality {
            Some((non_unit, _, terms)) => (false, non_unit, terms),
            None => (true, non_unit_coefficients != 0, usize::MAX),
        };
        let score = ProjectionScore {
            has_no_equality,
            pivot_is_non_unit,
            residue_risk_bits,
            non_unit_coefficients,
            lower_bounds,
            dependent_atoms,
            pivot_terms,
            stable_index,
        };
        if best.is_none_or(|(best_score, _, _)| score < best_score) {
            best = Some((score, stable_index, variable));
        }
    }
    Ok(best.map(|(_, index, variable)| (index, variable)))
}

fn simplify_atoms(
    atoms: Vec<Atom>,
    solver_budget: &mut SolverBudget,
    exact_budget: &mut ExactBudget,
) -> Result<SimplifiedAtoms, UnknownReason> {
    let mut retained: Vec<Atom> = Vec::with_capacity(atoms.len());
    for atom in atoms {
        solver_budget.charge_nodes(1)?;
        atom.check_width(solver_budget)?;
        let atom = match canonicalize_atom(atom, solver_budget, exact_budget)? {
            CanonicalizedAtom::Contradiction => return Ok(SimplifiedAtoms::Contradiction),
            CanonicalizedAtom::Atom(atom) => atom,
        };
        atom.check_width(solver_budget)?;
        if atom.expression().term_count() != 0 {
            match &atom {
                Atom::Le(expression) => {
                    charge_atom_comparison_scan(&retained, expression, solver_budget)?;
                    if let Some(index) = retained.iter().position(|candidate| {
                        matches!(candidate, Atom::Le(existing) if same_linear_terms(existing, expression))
                    }) {
                        let Atom::Le(existing) = &retained[index] else {
                            return Err(UnknownReason::Malformed(
                                "matched inequality changed kind",
                            ));
                        };
                        if expression
                            .constant_term()
                            .compare(existing.constant_term(), exact_budget)?
                            == Ordering::Greater
                        {
                            retained[index] = atom;
                        }
                        continue;
                    }
                }
                Atom::Eq(expression) => {
                    charge_atom_comparison_scan(&retained, expression, solver_budget)?;
                    if let Some(existing) = retained.iter().find_map(|candidate| {
                        let Atom::Eq(existing) = candidate else {
                            return None;
                        };
                        same_linear_terms(existing, expression).then_some(existing)
                    }) {
                        if expression
                            .constant_term()
                            .compare(existing.constant_term(), exact_budget)?
                            != Ordering::Equal
                        {
                            return Ok(SimplifiedAtoms::Contradiction);
                        }
                        continue;
                    }
                }
                Atom::Congruence { .. } => {}
            }
            retained.push(atom);
            continue;
        }
        let true_atom = match &atom {
            Atom::Eq(expression) => {
                expression
                    .constant_term()
                    .compare(&ExactInt::ZERO, exact_budget)?
                    == Ordering::Equal
            }
            Atom::Le(expression) => {
                expression
                    .constant_term()
                    .compare(&ExactInt::ZERO, exact_budget)?
                    != Ordering::Greater
            }
            Atom::Congruence {
                expression,
                modulus,
            } => {
                let (_, remainder) = expression
                    .constant_term()
                    .div_rem_euclid(modulus, exact_budget)?;
                remainder.is_zero()
            }
        };
        if !true_atom {
            return Ok(SimplifiedAtoms::Contradiction);
        }
    }
    Ok(SimplifiedAtoms::Atoms(retained))
}

fn canonicalize_atom(
    atom: Atom,
    solver_budget: &mut SolverBudget,
    exact_budget: &mut ExactBudget,
) -> Result<CanonicalizedAtom, UnknownReason> {
    match atom {
        Atom::Eq(expression) => canonicalize_constraint_atom(
            super::presburger::Constraint::eq_zero(expression, exact_budget)?,
            solver_budget,
            exact_budget,
        ),
        Atom::Le(expression) => Ok(CanonicalizedAtom::Atom(Atom::Le(
            canonicalize_integer_inequality(expression, solver_budget, exact_budget)?,
        ))),
        Atom::Congruence {
            expression,
            modulus,
        } => canonicalize_constraint_atom(
            super::presburger::Constraint::congruence(expression, modulus, exact_budget)?,
            solver_budget,
            exact_budget,
        ),
    }
}

fn canonicalize_constraint_atom(
    constraint: super::presburger::Constraint,
    solver_budget: &mut SolverBudget,
    exact_budget: &mut ExactBudget,
) -> Result<CanonicalizedAtom, UnknownReason> {
    let atom = match constraint.normalized() {
        NormalizedConstraintRef::Contradiction => return Ok(CanonicalizedAtom::Contradiction),
        NormalizedConstraintRef::EqZero(expression) => {
            Atom::Eq(clone_expression(expression, solver_budget, exact_budget)?)
        }
        NormalizedConstraintRef::LeZero(expression) => {
            Atom::Le(clone_expression(expression, solver_budget, exact_budget)?)
        }
        NormalizedConstraintRef::Congruence {
            expression,
            modulus,
        } => Atom::Congruence {
            expression: clone_expression(expression, solver_budget, exact_budget)?,
            modulus: clone_integer(modulus, solver_budget, exact_budget)?,
        },
    };
    Ok(CanonicalizedAtom::Atom(atom))
}

fn canonicalize_integer_inequality(
    expression: LinearExpr,
    solver_budget: &mut SolverBudget,
    exact_budget: &mut ExactBudget,
) -> Result<LinearExpr, UnknownReason> {
    if expression.term_count() == 0 {
        return Ok(expression);
    }

    // For integer z, `g*z + c <= 0` is exactly
    // `z + ceil(c/g) <= 0`. Unlike rational division, rounding the constant
    // upward preserves every integer solution while removing artificial LCM
    // factors introduced by equality substitution.
    solver_budget.charge_nodes(expression.term_count().saturating_mul(2).saturating_add(2))?;
    let mut divisor = ExactInt::ZERO;
    for (_, coefficient) in expression.terms() {
        divisor = divisor.gcd(coefficient, exact_budget)?;
        if divisor.is_one() {
            break;
        }
    }
    if divisor.is_zero() || divisor.is_one() {
        return Ok(expression);
    }

    let (quotient, remainder) = expression
        .constant_term()
        .div_rem_euclid(&divisor, exact_budget)?;
    let constant = if remainder.is_zero() {
        quotient
    } else {
        quotient.add(&ExactInt::ONE, exact_budget)?
    };
    let mut terms = Vec::with_capacity(expression.term_count());
    for (variable, coefficient) in expression.terms() {
        terms.push((variable, coefficient.div_exact(&divisor, exact_budget)?));
    }
    let normalized = LinearExpr::new(expression.space(), constant, terms, exact_budget)?;
    solver_budget.check_expression(&normalized)?;
    Ok(normalized)
}

fn charge_atom_comparison_scan(
    retained: &[Atom],
    expression: &LinearExpr,
    solver_budget: &mut SolverBudget,
) -> Result<(), UnknownReason> {
    let nodes = retained.iter().fold(0_usize, |nodes, candidate| {
        nodes.saturating_add(
            candidate
                .expression()
                .term_count()
                .max(expression.term_count())
                .saturating_add(1),
        )
    });
    solver_budget.charge_nodes(nodes)
}

fn same_linear_terms(lhs: &LinearExpr, rhs: &LinearExpr) -> bool {
    let (_, lhs_terms) = lhs.normalized_parts();
    let (_, rhs_terms) = rhs.normalized_parts();
    lhs.space() == rhs.space() && lhs_terms == rhs_terms
}

fn project_variable(
    atoms: Vec<Atom>,
    variable: Variable,
    solver_budget: &mut SolverBudget,
    exact_budget: &mut ExactBudget,
) -> Result<Vec<Vec<Atom>>, UnknownReason> {
    // PERF: Scoring every equality avoids coefficient blow-up, but the scan
    // itself is bounded work and therefore belongs to the node budget.
    solver_budget.charge_nodes(atoms.len())?;
    let equality_index = atoms
        .iter()
        .enumerate()
        .filter_map(|(index, atom)| {
            let Atom::Eq(expression) = atom else {
                return None;
            };
            let coefficient = expression.coefficient(variable)?;
            (!coefficient.is_zero()).then_some((
                index,
                coefficient.bit_len(),
                expression.term_count(),
            ))
        })
        .min_by_key(|(index, coefficient_bits, terms)| (*coefficient_bits, *terms, *index))
        .map(|(index, _, _)| index);
    if let Some(equality_index) = equality_index {
        // PERF: all candidate equalities are exact substitution choices, but
        // using the first one can turn a unit equality such as `i == i'` into
        // a 32-residue Cooper expansion after substituting a flattened array
        // address equality. Prefer the narrowest, sparsest pivot to minimize
        // coefficient growth without changing the integer solution set.
        return project_with_equality(atoms, equality_index, variable, solver_budget, exact_budget);
    }
    project_with_cooper(atoms, variable, solver_budget, exact_budget)
}

fn project_with_equality(
    atoms: Vec<Atom>,
    equality_index: usize,
    variable: Variable,
    solver_budget: &mut SolverBudget,
    exact_budget: &mut ExactBudget,
) -> Result<Vec<Vec<Atom>>, UnknownReason> {
    let equality = atoms.get(equality_index).ok_or(UnknownReason::Malformed(
        "selected equality is outside the conjunction",
    ))?;
    let mut coefficient = clone_integer(
        equality
            .coefficient(variable)
            .ok_or(UnknownReason::Malformed(
                "selected equality does not contain the eliminated variable",
            ))?,
        solver_budget,
        exact_budget,
    )?;
    let mut tail = without_variable(equality.expression(), variable, solver_budget, exact_budget)?;
    if coefficient.sign() == ExactSign::Negative {
        coefficient = coefficient.neg(exact_budget)?;
        tail = scale_expression(&tail, &ExactInt::from(-1_i32), solver_budget, exact_budget)?;
    }

    let mut projected = Vec::with_capacity(atoms.len());
    if !coefficient.is_one() {
        push_generated_atom(
            &mut projected,
            Atom::Congruence {
                expression: clone_expression(&tail, solver_budget, exact_budget)?,
                modulus: clone_integer(&coefficient, solver_budget, exact_budget)?,
            },
            solver_budget,
        )?;
    }

    for (index, atom) in atoms.into_iter().enumerate() {
        if index == equality_index {
            continue;
        }
        let Some(variable_coefficient) = atom.coefficient(variable) else {
            push_cloned_atom(&mut projected, &atom, solver_budget, exact_budget)?;
            continue;
        };
        if variable_coefficient.is_zero() {
            push_cloned_atom(&mut projected, &atom, solver_budget, exact_budget)?;
            continue;
        }
        let variable_coefficient =
            clone_integer(variable_coefficient, solver_budget, exact_budget)?;
        let remainder = without_variable(atom.expression(), variable, solver_budget, exact_budget)?;
        let scaled_remainder =
            scale_expression(&remainder, &coefficient, solver_budget, exact_budget)?;
        let scaled_tail =
            scale_expression(&tail, &variable_coefficient, solver_budget, exact_budget)?;
        let expression =
            sub_expression(&scaled_remainder, &scaled_tail, solver_budget, exact_budget)?;
        let projected_atom = match atom {
            Atom::Eq(_) => Atom::Eq(expression),
            Atom::Le(_) => Atom::Le(expression),
            Atom::Congruence { modulus, .. } => {
                let modulus =
                    multiply_integers(&modulus, &coefficient, solver_budget, exact_budget)?;
                Atom::Congruence {
                    expression,
                    modulus,
                }
            }
        };
        push_generated_atom(&mut projected, projected_atom, solver_budget)?;
    }
    solver_budget.charge_generated_disjuncts(1)?;
    Ok(vec![projected])
}

fn project_with_cooper(
    atoms: Vec<Atom>,
    variable: Variable,
    solver_budget: &mut SolverBudget,
    exact_budget: &mut ExactBudget,
) -> Result<Vec<Vec<Atom>>, UnknownReason> {
    let space = atoms
        .first()
        .map(Atom::expression)
        .map(LinearExpr::space)
        .ok_or(UnknownReason::Malformed(
            "Cooper projection requires a non-empty conjunction",
        ))?;
    let mut multiple = ExactInt::ONE;
    for atom in &atoms {
        if matches!(atom, Atom::Le(_) | Atom::Congruence { .. }) {
            if let Some(coefficient) = atom.coefficient(variable) {
                if !coefficient.is_zero() {
                    let absolute = coefficient.abs(exact_budget)?;
                    multiple =
                        least_common_multiple(&multiple, &absolute, solver_budget, exact_budget)?;
                }
            }
        }
    }

    let mut independent = Vec::new();
    let mut dependent = Vec::new();
    for atom in &atoms {
        let Some(coefficient) = atom.coefficient(variable) else {
            push_cloned_atom(&mut independent, atom, solver_budget, exact_budget)?;
            continue;
        };
        if coefficient.is_zero() {
            push_cloned_atom(&mut independent, atom, solver_budget, exact_budget)?;
            continue;
        }
        match atom {
            Atom::Eq(_) => {
                // A non-zero equality would have selected the exact path.
                return Err(UnknownReason::Malformed(
                    "non-zero equality reached inequality-only projection",
                ));
            }
            Atom::Le(expression) => {
                let absolute = coefficient.abs(exact_budget)?;
                let factor = multiple.div_exact(&absolute, exact_budget)?;
                let tail = without_variable(expression, variable, solver_budget, exact_budget)?;
                let scaled_tail = scale_expression(&tail, &factor, solver_budget, exact_budget)?;
                let unit = signed_unit_expression(
                    expression.space(),
                    variable,
                    coefficient.sign(),
                    solver_budget,
                    exact_budget,
                )?;
                let expression = add_expression(&unit, &scaled_tail, solver_budget, exact_budget)?;
                push_generated_atom(&mut dependent, Atom::Le(expression), solver_budget)?;
            }
            Atom::Congruence {
                expression,
                modulus,
            } => {
                let absolute = coefficient.abs(exact_budget)?;
                let factor = multiple.div_exact(&absolute, exact_budget)?;
                let tail = without_variable(expression, variable, solver_budget, exact_budget)?;
                let scaled_tail = scale_expression(&tail, &factor, solver_budget, exact_budget)?;
                let unit = LinearExpr::from_variable(expression.space(), variable, exact_budget)?;
                let expression = if coefficient.sign() == ExactSign::Negative {
                    let negated_tail = scale_expression(
                        &scaled_tail,
                        &ExactInt::from(-1_i32),
                        solver_budget,
                        exact_budget,
                    )?;
                    add_expression(&unit, &negated_tail, solver_budget, exact_budget)?
                } else {
                    add_expression(&unit, &scaled_tail, solver_budget, exact_budget)?
                };
                let modulus = multiply_integers(modulus, &factor, solver_budget, exact_budget)?;
                push_generated_atom(
                    &mut dependent,
                    Atom::Congruence {
                        expression,
                        modulus,
                    },
                    solver_budget,
                )?;
            }
        }
    }

    if !multiple.is_one() {
        let expression = LinearExpr::from_variable(space, variable, exact_budget)?;
        push_generated_atom(
            &mut dependent,
            Atom::Congruence {
                expression,
                modulus: clone_integer(&multiple, solver_budget, exact_budget)?,
            },
            solver_budget,
        )?;
    }

    let mut lowers = Vec::new();
    let mut congruence_moduli = Vec::new();
    for atom in &dependent {
        match atom {
            Atom::Le(expression) => {
                let coefficient =
                    expression
                        .coefficient(variable)
                        .ok_or(UnknownReason::Malformed(
                            "unit inequality lost its eliminated-variable coefficient",
                        ))?;
                if coefficient.sign() == ExactSign::Negative {
                    lowers.push(without_variable(
                        expression,
                        variable,
                        solver_budget,
                        exact_budget,
                    )?);
                }
            }
            Atom::Congruence { modulus, .. } => {
                congruence_moduli.push(clone_integer(modulus, solver_budget, exact_budget)?);
            }
            Atom::Eq(_) => {}
        }
    }

    let mut period = ExactInt::ONE;
    for modulus in congruence_moduli {
        period = least_common_multiple(&period, &modulus, solver_budget, exact_budget)?;
    }
    let residue_count = residue_count(&period, solver_budget)?;
    let branch_count = if lowers.is_empty() {
        residue_count
    } else {
        lowers
            .len()
            .checked_mul(residue_count)
            .ok_or(UnknownReason::Limit {
                kind: SolverLimit::GeneratedDisjuncts,
                requested: usize::MAX,
                limit: solver_budget.limits.generated_disjunct_limit,
            })?
    };
    solver_budget.charge_generated_disjuncts(branch_count)?;

    let mut branches = Vec::with_capacity(branch_count);
    if lowers.is_empty() {
        for residue in 0..residue_count {
            let replacement = LinearExpr::from_constant(space, residue_integer(residue)?);
            branches.push(build_cooper_branch(
                &independent,
                &dependent,
                variable,
                &replacement,
                false,
                solver_budget,
                exact_budget,
            )?);
        }
    } else {
        for lower in &lowers {
            for residue in 0..residue_count {
                let offset = LinearExpr::from_constant(space, residue_integer(residue)?);
                let replacement = add_expression(lower, &offset, solver_budget, exact_budget)?;
                branches.push(build_cooper_branch(
                    &independent,
                    &dependent,
                    variable,
                    &replacement,
                    true,
                    solver_budget,
                    exact_budget,
                )?);
            }
        }
    }
    Ok(branches)
}

fn build_cooper_branch(
    independent: &[Atom],
    dependent: &[Atom],
    variable: Variable,
    replacement: &LinearExpr,
    retain_inequalities: bool,
    solver_budget: &mut SolverBudget,
    exact_budget: &mut ExactBudget,
) -> Result<Vec<Atom>, UnknownReason> {
    let mut branch = Vec::new();
    for atom in independent {
        push_cloned_atom(&mut branch, atom, solver_budget, exact_budget)?;
    }
    for atom in dependent {
        if matches!(atom, Atom::Le(_)) && !retain_inequalities {
            // With no lower bound, any satisfying residue can be shifted by a
            // negative multiple of the common period until every upper bound
            // holds. Keeping those bounds would incorrectly test only y=r.
            continue;
        }
        let expression = substitute_expression(
            atom.expression(),
            variable,
            replacement,
            solver_budget,
            exact_budget,
        )?;
        let substituted = match atom {
            Atom::Eq(_) => Atom::Eq(expression),
            Atom::Le(_) => Atom::Le(expression),
            Atom::Congruence { modulus, .. } => Atom::Congruence {
                expression,
                modulus: clone_integer(modulus, solver_budget, exact_budget)?,
            },
        };
        push_generated_atom(&mut branch, substituted, solver_budget)?;
    }
    Ok(branch)
}

fn without_variable(
    expression: &LinearExpr,
    variable: Variable,
    solver_budget: &mut SolverBudget,
    exact_budget: &mut ExactBudget,
) -> Result<LinearExpr, UnknownReason> {
    solver_budget.check_expression(expression)?;
    exact_budget.consume(expression.constant_term().limb_len().max(1) as u64)?;
    let constant = expression.constant_term().clone();
    let mut terms = Vec::with_capacity(expression.term_count().saturating_sub(1));
    for (term_variable, coefficient) in expression.terms() {
        solver_budget.charge_nodes(1)?;
        if term_variable == variable {
            continue;
        }
        exact_budget.consume(coefficient.limb_len().max(1) as u64)?;
        terms.push((term_variable, coefficient.clone()));
    }
    let result = LinearExpr::new(expression.space(), constant, terms, exact_budget)?;
    solver_budget.check_expression(&result)?;
    Ok(result)
}

fn signed_unit_expression(
    space: PresburgerSpace,
    variable: Variable,
    sign: ExactSign,
    solver_budget: &mut SolverBudget,
    exact_budget: &mut ExactBudget,
) -> Result<LinearExpr, UnknownReason> {
    let unit = LinearExpr::from_variable(space, variable, exact_budget)?;
    if sign == ExactSign::Negative {
        scale_expression(&unit, &ExactInt::from(-1_i32), solver_budget, exact_budget)
    } else {
        Ok(unit)
    }
}

fn substitute_expression(
    expression: &LinearExpr,
    variable: Variable,
    replacement: &LinearExpr,
    solver_budget: &mut SolverBudget,
    exact_budget: &mut ExactBudget,
) -> Result<LinearExpr, UnknownReason> {
    let coefficient_width = expression
        .coefficient(variable)
        .map_or(0, ExactInt::bit_len);
    solver_budget.check_product_width(replacement.max_bit_width(), coefficient_width)?;
    solver_budget.check_sum_width(expression.max_bit_width(), replacement.max_bit_width())?;
    let result = expression.substitute(variable, replacement, exact_budget)?;
    solver_budget.check_expression(&result)?;
    Ok(result)
}

fn scale_expression(
    expression: &LinearExpr,
    factor: &ExactInt,
    solver_budget: &mut SolverBudget,
    exact_budget: &mut ExactBudget,
) -> Result<LinearExpr, UnknownReason> {
    solver_budget.check_product_width(expression.max_bit_width(), factor.bit_len())?;
    let result = expression.scale(factor, exact_budget)?;
    solver_budget.check_expression(&result)?;
    Ok(result)
}

fn add_expression(
    lhs: &LinearExpr,
    rhs: &LinearExpr,
    solver_budget: &mut SolverBudget,
    exact_budget: &mut ExactBudget,
) -> Result<LinearExpr, UnknownReason> {
    solver_budget.check_sum_width(lhs.max_bit_width(), rhs.max_bit_width())?;
    let result = lhs.add(rhs, exact_budget)?;
    solver_budget.check_expression(&result)?;
    Ok(result)
}

fn sub_expression(
    lhs: &LinearExpr,
    rhs: &LinearExpr,
    solver_budget: &mut SolverBudget,
    exact_budget: &mut ExactBudget,
) -> Result<LinearExpr, UnknownReason> {
    solver_budget.check_sum_width(lhs.max_bit_width(), rhs.max_bit_width())?;
    let result = lhs.sub(rhs, exact_budget)?;
    solver_budget.check_expression(&result)?;
    Ok(result)
}

fn multiply_integers(
    lhs: &ExactInt,
    rhs: &ExactInt,
    solver_budget: &mut SolverBudget,
    exact_budget: &mut ExactBudget,
) -> Result<ExactInt, UnknownReason> {
    solver_budget.check_product_width(lhs.bit_len(), rhs.bit_len())?;
    let result = lhs.mul(rhs, exact_budget)?;
    solver_budget.check_integer(&result)?;
    Ok(result)
}

fn least_common_multiple(
    lhs: &ExactInt,
    rhs: &ExactInt,
    solver_budget: &mut SolverBudget,
    exact_budget: &mut ExactBudget,
) -> Result<ExactInt, UnknownReason> {
    if lhs.is_zero() || rhs.is_zero() {
        return Ok(ExactInt::ZERO);
    }
    let gcd = lhs.gcd(rhs, exact_budget)?;
    let quotient = lhs.div_exact(&gcd, exact_budget)?;
    multiply_integers(&quotient, rhs, solver_budget, exact_budget)
}

fn residue_count(period: &ExactInt, solver_budget: &SolverBudget) -> Result<usize, UnknownReason> {
    let count = period
        .to_i128()
        .and_then(|value| usize::try_from(value).ok())
        .ok_or(UnknownReason::Limit {
            kind: SolverLimit::Residues,
            requested: usize::MAX,
            limit: solver_budget.limits.residue_limit,
        })?;
    if count > solver_budget.limits.residue_limit {
        Err(UnknownReason::Limit {
            kind: SolverLimit::Residues,
            requested: count,
            limit: solver_budget.limits.residue_limit,
        })
    } else {
        Ok(count)
    }
}

fn residue_integer(residue: usize) -> Result<ExactInt, UnknownReason> {
    let residue = u64::try_from(residue).map_err(|_| UnknownReason::Limit {
        kind: SolverLimit::Residues,
        requested: residue,
        limit: u64::MAX as usize,
    })?;
    Ok(ExactInt::from(residue))
}

fn push_generated_atom(
    atoms: &mut Vec<Atom>,
    atom: Atom,
    solver_budget: &mut SolverBudget,
) -> Result<(), UnknownReason> {
    atom.check_width(solver_budget)?;
    solver_budget.charge_generated_constraint()?;
    atoms.push(atom);
    Ok(())
}

fn push_cloned_atom(
    atoms: &mut Vec<Atom>,
    atom: &Atom,
    solver_budget: &mut SolverBudget,
    exact_budget: &mut ExactBudget,
) -> Result<(), UnknownReason> {
    solver_budget.charge_nodes(1)?;
    let cloned = match atom {
        Atom::Eq(expression) => {
            Atom::Eq(clone_expression(expression, solver_budget, exact_budget)?)
        }
        Atom::Le(expression) => {
            Atom::Le(clone_expression(expression, solver_budget, exact_budget)?)
        }
        Atom::Congruence {
            expression,
            modulus,
        } => Atom::Congruence {
            expression: clone_expression(expression, solver_budget, exact_budget)?,
            modulus: clone_integer(modulus, solver_budget, exact_budget)?,
        },
    };
    solver_budget.charge_generated_constraint()?;
    atoms.push(cloned);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::presburger::Constraint;
    use super::super::presburger::SpaceId;
    use super::*;

    const TEST_SPACE_ID: SpaceId = SpaceId::new(0x434f_4f50_4552);

    fn generous_solver_budget() -> SolverBudget {
        SolverBudget::new(SolverLimits::new(
            5_000_000, 16, 128, 4_096, 200_000, 20_000,
        ))
    }

    fn exact_budget() -> ExactBudget {
        ExactBudget::new(50_000_000)
    }

    fn space(
        domain_dimensions: usize,
        local_dimensions: usize,
    ) -> Result<PresburgerSpace, PresburgerError> {
        PresburgerSpace::set(TEST_SPACE_ID, domain_dimensions, 0, local_dimensions)
    }

    fn expression(
        space: PresburgerSpace,
        constant: i64,
        terms: &[(Variable, i64)],
        budget: &mut ExactBudget,
    ) -> Result<LinearExpr, PresburgerError> {
        LinearExpr::new(
            space,
            ExactInt::from(constant),
            terms
                .iter()
                .map(|(variable, coefficient)| (*variable, ExactInt::from(*coefficient))),
            budget,
        )
    }

    fn make_set(
        space: PresburgerSpace,
        constraints: Vec<Constraint>,
        budget: &mut ExactBudget,
    ) -> Result<IntegerSet, PresburgerError> {
        let conjunct = Conjunct::new(space, constraints, budget)?;
        IntegerSet::new(space, vec![conjunct], budget)
    }

    fn injective_lexicographic_branch(
        space: PresburgerSpace,
        branch: usize,
        budget: &mut ExactBudget,
    ) -> Result<Conjunct, PresburgerError> {
        let variables = [
            Variable::Domain(0),
            Variable::Domain(1),
            Variable::Domain(2),
            Variable::Domain(3),
        ];
        let mut constraints = Vec::new();
        for variable in variables {
            // Preserve the redundant i32 bounds emitted by the real SCoP
            // extractor: the regression must cover its production shape.
            constraints.push(Constraint::le_zero(
                expression(space, i64::from(i32::MIN), &[(variable, -1)], budget)?,
                budget,
            )?);
            constraints.push(Constraint::le_zero(
                expression(space, -i64::from(i32::MAX), &[(variable, 1)], budget)?,
                budget,
            )?);
            constraints.push(Constraint::le_zero(
                expression(space, 0, &[(variable, -1)], budget)?,
                budget,
            )?);
            constraints.push(Constraint::le_zero(
                expression(space, -31, &[(variable, 1)], budget)?,
                budget,
            )?);
        }
        constraints.push(Constraint::eq_zero(
            expression(
                space,
                0,
                &[
                    (variables[0], 1),
                    (variables[1], 32),
                    (variables[2], -1),
                    (variables[3], -32),
                ],
                budget,
            )?,
            budget,
        )?);
        match branch {
            0 => constraints.push(Constraint::le_zero(
                expression(space, 1, &[(variables[0], 1), (variables[2], -1)], budget)?,
                budget,
            )?),
            _ => {
                constraints.push(Constraint::eq_zero(
                    expression(space, 0, &[(variables[0], 1), (variables[2], -1)], budget)?,
                    budget,
                )?);
                constraints.push(Constraint::le_zero(
                    expression(space, 1, &[(variables[1], 1), (variables[3], -1)], budget)?,
                    budget,
                )?);
            }
        }
        Conjunct::new(space, constraints, budget)
    }

    fn no_lower_congruence_set(
        space: PresburgerSpace,
        combined_constant: i64,
        budget: &mut ExactBudget,
    ) -> Result<IntegerSet, PresburgerError> {
        let x = Variable::Domain(0);
        let y = Variable::Domain(1);
        let upper = Constraint::le_zero(expression(space, 100, &[(x, 1)], budget)?, budget)?;
        let x_mod_five = Constraint::congruence(
            expression(space, -2, &[(x, 1)], budget)?,
            ExactInt::from(5_i32),
            budget,
        )?;
        let y_is_one = Constraint::eq_zero(expression(space, -1, &[(y, 1)], budget)?, budget)?;
        let combined = Constraint::congruence(
            expression(space, combined_constant, &[(x, 1), (y, 1)], budget)?,
            ExactInt::from(5_i32),
            budget,
        )?;
        make_set(space, vec![upper, x_mod_five, y_is_one, combined], budget)
    }

    fn decide(set: &IntegerSet) -> Emptiness {
        let mut solver = generous_solver_budget();
        let mut exact = exact_budget();
        decide_emptiness(set, &mut solver, &mut exact)
    }

    #[test]
    fn bounded_interval_and_crossed_bounds() -> Result<(), PresburgerError> {
        let space = space(1, 0)?;
        let x = Variable::Domain(0);
        let mut budget = exact_budget();
        let lower =
            Constraint::le_zero(expression(space, 0, &[(x, -1)], &mut budget)?, &mut budget)?;
        let upper =
            Constraint::le_zero(expression(space, -4, &[(x, 1)], &mut budget)?, &mut budget)?;
        let nonempty = make_set(space, vec![lower, upper], &mut budget)?;
        assert_eq!(decide(&nonempty), Emptiness::NonEmpty);

        let lower =
            Constraint::le_zero(expression(space, 1, &[(x, -1)], &mut budget)?, &mut budget)?;
        let upper =
            Constraint::le_zero(expression(space, 0, &[(x, 1)], &mut budget)?, &mut budget)?;
        let empty = make_set(space, vec![lower, upper], &mut budget)?;
        assert_eq!(decide(&empty), Emptiness::Empty);
        Ok(())
    }

    #[test]
    fn coefficient_unitization_preserves_the_original_integer_lattice()
    -> Result<(), PresburgerError> {
        let space = space(1, 0)?;
        let x = Variable::Domain(0);
        let mut budget = exact_budget();
        // Together these bounds require 2*x == 1. Cooper's y = 2*x
        // unitization must retain the divisibility constraint 2 | y.
        let lower =
            Constraint::le_zero(expression(space, 1, &[(x, -2)], &mut budget)?, &mut budget)?;
        let upper =
            Constraint::le_zero(expression(space, -1, &[(x, 2)], &mut budget)?, &mut budget)?;
        let set = make_set(space, vec![lower, upper], &mut budget)?;
        assert_eq!(decide(&set), Emptiness::Empty);
        Ok(())
    }

    #[test]
    fn injective_affine_lexicographic_query_fits_a_small_budget() -> Result<(), PresburgerError> {
        let space = space(4, 0)?;
        let mut construction_budget = exact_budget();
        let first = injective_lexicographic_branch(space, 0, &mut construction_budget)?;
        let second = injective_lexicographic_branch(space, 1, &mut construction_budget)?;
        let set = IntegerSet::new(space, vec![first, second], &mut construction_budget)?;

        // This is the exact 4-IV mixed-radix relation used by the 32x32
        // interchange fixture. Schema-order elimination exceeded 20k generated
        // constraints; dynamic pivots prove it empty below one tenth that cap.
        let mut solver = SolverBudget::new(SolverLimits::new(50_000, 8, 128, 64, 2_000, 512));
        let mut exact = ExactBudget::new(10_000_000);
        assert_eq!(
            decide_emptiness(&set, &mut solver, &mut exact),
            Emptiness::Empty
        );
        Ok(())
    }

    #[test]
    fn integer_inequality_gcd_rounding_matches_exhaustive_search() -> Result<(), PresburgerError> {
        let space = space(1, 0)?;
        let x = Variable::Domain(0);
        for coefficient in -8_i64..=8 {
            if coefficient == 0 {
                continue;
            }
            for constant in -12_i64..=12 {
                let expected_nonempty =
                    (-4_i64..=4).any(|value| coefficient * value + constant <= 0);
                let mut construction_budget = exact_budget();
                let lower = Constraint::le_zero(
                    expression(space, -4, &[(x, -1)], &mut construction_budget)?,
                    &mut construction_budget,
                )?;
                let upper = Constraint::le_zero(
                    expression(space, -4, &[(x, 1)], &mut construction_budget)?,
                    &mut construction_budget,
                )?;
                let scaled = Constraint::le_zero(
                    expression(
                        space,
                        constant,
                        &[(x, coefficient)],
                        &mut construction_budget,
                    )?,
                    &mut construction_budget,
                )?;
                let set = make_set(space, vec![lower, upper, scaled], &mut construction_budget)?;
                let expected = if expected_nonempty {
                    Emptiness::NonEmpty
                } else {
                    Emptiness::Empty
                };
                assert_eq!(
                    decide(&set),
                    expected,
                    "coefficient={coefficient}, constant={constant}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn non_unit_equality_preserves_integrality() -> Result<(), PresburgerError> {
        let space = space(1, 0)?;
        let x = Variable::Domain(0);
        let mut budget = exact_budget();
        let odd = Constraint::eq_zero(expression(space, -1, &[(x, 2)], &mut budget)?, &mut budget)?;
        let odd_set = make_set(space, vec![odd], &mut budget)?;
        assert_eq!(decide(&odd_set), Emptiness::Empty);

        let even =
            Constraint::eq_zero(expression(space, -2, &[(x, 2)], &mut budget)?, &mut budget)?;
        let even_set = make_set(space, vec![even], &mut budget)?;
        assert_eq!(decide(&even_set), Emptiness::NonEmpty);
        Ok(())
    }

    #[test]
    fn congruence_and_negative_coefficients_are_exact() -> Result<(), PresburgerError> {
        let space = space(1, 0)?;
        let x = Variable::Domain(0);
        let mut budget = exact_budget();
        let negative = Constraint::congruence(
            expression(space, 1, &[(x, -1)], &mut budget)?,
            ExactInt::from(3_i32),
            &mut budget,
        )?;
        let one = Constraint::eq_zero(expression(space, -1, &[(x, 1)], &mut budget)?, &mut budget)?;
        let matching = make_set(space, vec![negative.clone(), one], &mut budget)?;
        assert_eq!(decide(&matching), Emptiness::NonEmpty);

        let two = Constraint::eq_zero(expression(space, -2, &[(x, 1)], &mut budget)?, &mut budget)?;
        let mismatch = make_set(space, vec![negative, two], &mut budget)?;
        assert_eq!(decide(&mismatch), Emptiness::Empty);
        Ok(())
    }

    #[test]
    fn incompatible_and_compatible_parity_constraints() -> Result<(), PresburgerError> {
        let space = space(1, 0)?;
        let x = Variable::Domain(0);
        let mut budget = exact_budget();
        let even = Constraint::congruence(
            expression(space, 0, &[(x, 1)], &mut budget)?,
            ExactInt::from(2_i32),
            &mut budget,
        )?;
        let odd = Constraint::congruence(
            expression(space, -1, &[(x, 1)], &mut budget)?,
            ExactInt::from(2_i32),
            &mut budget,
        )?;
        let incompatible = make_set(space, vec![even.clone(), odd], &mut budget)?;
        assert_eq!(decide(&incompatible), Emptiness::Empty);

        let two_mod_four = Constraint::congruence(
            expression(space, -2, &[(x, 1)], &mut budget)?,
            ExactInt::from(4_i32),
            &mut budget,
        )?;
        let compatible = make_set(space, vec![even, two_mod_four], &mut budget)?;
        assert_eq!(decide(&compatible), Emptiness::NonEmpty);
        Ok(())
    }

    #[test]
    fn no_lower_bound_searches_the_whole_congruence_class() -> Result<(), PresburgerError> {
        let space = space(2, 0)?;
        let mut budget = exact_budget();

        // x has only an upper bound. The representative x=2 does not satisfy
        // x<=-100, but x=2-5*k does for a large enough k. The no-lower Cooper
        // branch must therefore keep the residue constraints while allowing a
        // negative period shift instead of testing only the small residue.
        let nonempty = no_lower_congruence_set(space, -3, &mut budget)?;
        assert_eq!(decide(&nonempty), Emptiness::NonEmpty);

        let empty = no_lower_congruence_set(space, -4, &mut budget)?;
        assert_eq!(decide(&empty), Emptiness::Empty);
        Ok(())
    }

    #[test]
    fn finite_dnf_is_empty_only_when_every_branch_is_empty() -> Result<(), PresburgerError> {
        let space = space(1, 0)?;
        let x = Variable::Domain(0);
        let mut budget = exact_budget();
        let impossible = Conjunct::new(
            space,
            vec![
                Constraint::le_zero(expression(space, 1, &[(x, -1)], &mut budget)?, &mut budget)?,
                Constraint::le_zero(expression(space, 0, &[(x, 1)], &mut budget)?, &mut budget)?,
            ],
            &mut budget,
        )?;
        let possible = Conjunct::new(
            space,
            vec![Constraint::eq_zero(
                expression(space, -3, &[(x, 1)], &mut budget)?,
                &mut budget,
            )?],
            &mut budget,
        )?;
        let mixed = IntegerSet::new(space, vec![impossible.clone(), possible], &mut budget)?;
        assert_eq!(decide(&mixed), Emptiness::NonEmpty);

        let empty = IntegerSet::new(space, vec![impossible], &mut budget)?;
        assert_eq!(decide(&empty), Emptiness::Empty);
        Ok(())
    }

    #[test]
    fn strict_integer_inequality_encoding_is_respected() -> Result<(), PresburgerError> {
        let space = space(1, 0)?;
        let x = Variable::Domain(0);
        let mut budget = exact_budget();
        // x < 0 is x + 1 <= 0 over integers; combine it with x >= 0.
        let strict_upper =
            Constraint::le_zero(expression(space, 1, &[(x, 1)], &mut budget)?, &mut budget)?;
        let lower =
            Constraint::le_zero(expression(space, 0, &[(x, -1)], &mut budget)?, &mut budget)?;
        let set = make_set(space, vec![strict_upper, lower], &mut budget)?;
        assert_eq!(decide(&set), Emptiness::Empty);
        Ok(())
    }

    #[test]
    fn existential_locals_remain_independent() -> Result<(), PresburgerError> {
        let space = space(0, 2)?;
        let l0 = Variable::Local(0);
        let l1 = Variable::Local(1);
        let mut budget = exact_budget();
        let first =
            Constraint::eq_zero(expression(space, 0, &[(l0, 1)], &mut budget)?, &mut budget)?;
        let second =
            Constraint::eq_zero(expression(space, -1, &[(l1, 1)], &mut budget)?, &mut budget)?;
        let set = make_set(space, vec![first, second], &mut budget)?;
        assert_eq!(decide(&set), Emptiness::NonEmpty);
        Ok(())
    }

    #[test]
    fn search_exhaustion_is_unknown() -> Result<(), PresburgerError> {
        let space = space(1, 0)?;
        let mut construction_budget = exact_budget();
        let set = IntegerSet::universe(space, &mut construction_budget)?;
        let mut solver = SolverBudget::new(SolverLimits::new(0, 4, 64, 8, 8, 8));
        let mut exact = exact_budget();
        assert!(matches!(
            decide_emptiness(&set, &mut solver, &mut exact),
            Emptiness::Unknown(UnknownReason::Limit {
                kind: SolverLimit::Nodes,
                ..
            })
        ));
        Ok(())
    }

    #[test]
    fn residue_and_generation_caps_return_unknown() -> Result<(), PresburgerError> {
        let space = space(1, 0)?;
        let x = Variable::Domain(0);
        let mut construction_budget = exact_budget();
        let congruence = Constraint::congruence(
            expression(space, 0, &[(x, 1)], &mut construction_budget)?,
            ExactInt::from(7_i32),
            &mut construction_budget,
        )?;
        let lower = Constraint::le_zero(
            expression(space, 0, &[(x, -1)], &mut construction_budget)?,
            &mut construction_budget,
        )?;
        let set = make_set(space, vec![congruence, lower], &mut construction_budget)?;

        let mut residue_limited = SolverBudget::new(SolverLimits::new(10_000, 4, 64, 4, 100, 100));
        let mut exact = exact_budget();
        assert!(matches!(
            decide_emptiness(&set, &mut residue_limited, &mut exact),
            Emptiness::Unknown(UnknownReason::Limit {
                kind: SolverLimit::Residues,
                ..
            })
        ));

        let mut disjunct_limited = SolverBudget::new(SolverLimits::new(10_000, 4, 64, 8, 100, 4));
        let mut exact = exact_budget();
        assert!(matches!(
            decide_emptiness(&set, &mut disjunct_limited, &mut exact),
            Emptiness::Unknown(UnknownReason::Limit {
                kind: SolverLimit::GeneratedDisjuncts,
                ..
            })
        ));
        Ok(())
    }

    #[derive(Clone, Copy)]
    enum RawKind {
        Eq,
        Le,
        Congruence(i64),
    }

    #[derive(Clone, Copy)]
    struct RawConstraint {
        x: i64,
        y: i64,
        constant: i64,
        kind: RawKind,
    }

    impl RawConstraint {
        fn evaluate(self, x: i64, y: i64) -> bool {
            let value = self.x * x + self.y * y + self.constant;
            match self.kind {
                RawKind::Eq => value == 0,
                RawKind::Le => value <= 0,
                RawKind::Congruence(modulus) => value.rem_euclid(modulus) == 0,
            }
        }
    }

    #[derive(Clone, Copy)]
    struct RawConstraint3 {
        coefficients: [i64; 3],
        constant: i64,
        kind: RawKind,
    }

    impl RawConstraint3 {
        fn evaluate(self, values: [i64; 3]) -> bool {
            let value = self.constant
                + self.coefficients[0] * values[0]
                + self.coefficients[1] * values[1]
                + self.coefficients[2] * values[2];
            match self.kind {
                RawKind::Eq => value == 0,
                RawKind::Le => value <= 0,
                RawKind::Congruence(modulus) => value.rem_euclid(modulus) == 0,
            }
        }
    }

    fn next_random(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        *state
    }

    fn random_signed(state: &mut u64, magnitude: i64) -> i64 {
        let width = (magnitude * 2 + 1) as u64;
        (next_random(state) % width) as i64 - magnitude
    }

    fn raw_to_constraint(
        raw: RawConstraint,
        space: PresburgerSpace,
        budget: &mut ExactBudget,
    ) -> Result<Constraint, PresburgerError> {
        let expression = expression(
            space,
            raw.constant,
            &[(Variable::Domain(0), raw.x), (Variable::Domain(1), raw.y)],
            budget,
        )?;
        match raw.kind {
            RawKind::Eq => Constraint::eq_zero(expression, budget),
            RawKind::Le => Constraint::le_zero(expression, budget),
            RawKind::Congruence(modulus) => {
                Constraint::congruence(expression, ExactInt::from(modulus), budget)
            }
        }
    }

    fn raw3_to_constraint(
        raw: RawConstraint3,
        space: PresburgerSpace,
        budget: &mut ExactBudget,
    ) -> Result<Constraint, PresburgerError> {
        let expression = expression(
            space,
            raw.constant,
            &[
                (Variable::Domain(0), raw.coefficients[0]),
                (Variable::Domain(1), raw.coefficients[1]),
                (Variable::Domain(2), raw.coefficients[2]),
            ],
            budget,
        )?;
        match raw.kind {
            RawKind::Eq => Constraint::eq_zero(expression, budget),
            RawKind::Le => Constraint::le_zero(expression, budget),
            RawKind::Congruence(modulus) => {
                Constraint::congruence(expression, ExactInt::from(modulus), budget)
            }
        }
    }

    #[test]
    fn fixed_seed_small_domain_matches_exhaustive_search() -> Result<(), PresburgerError> {
        let space = space(2, 0)?;
        let bounds = [
            RawConstraint {
                x: -1,
                y: 0,
                constant: -2,
                kind: RawKind::Le,
            },
            RawConstraint {
                x: 1,
                y: 0,
                constant: -2,
                kind: RawKind::Le,
            },
            RawConstraint {
                x: 0,
                y: -1,
                constant: -2,
                kind: RawKind::Le,
            },
            RawConstraint {
                x: 0,
                y: 1,
                constant: -2,
                kind: RawKind::Le,
            },
        ];
        let mut state = 0x51a7_1e5d_c00c_0001_u64;
        for case_index in 0..128 {
            let mut raw = bounds.to_vec();
            for _ in 0..4 {
                let selector = next_random(&mut state) % 3;
                let kind = match selector {
                    0 => RawKind::Eq,
                    1 => RawKind::Le,
                    _ => RawKind::Congruence((next_random(&mut state) % 3 + 2) as i64),
                };
                raw.push(RawConstraint {
                    x: random_signed(&mut state, 3),
                    y: random_signed(&mut state, 3),
                    constant: random_signed(&mut state, 5),
                    kind,
                });
            }

            let expected_nonempty = (-2..=2)
                .any(|x| (-2..=2).any(|y| raw.iter().all(|constraint| constraint.evaluate(x, y))));
            let mut construction_budget = exact_budget();
            let mut constraints = Vec::new();
            for constraint in raw {
                constraints.push(raw_to_constraint(
                    constraint,
                    space,
                    &mut construction_budget,
                )?);
            }
            let set = make_set(space, constraints, &mut construction_budget)?;
            let expected = if expected_nonempty {
                Emptiness::NonEmpty
            } else {
                Emptiness::Empty
            };
            assert_eq!(decide(&set), expected, "differential case {case_index}");
        }
        Ok(())
    }

    #[test]
    fn fixed_seed_three_variable_systems_match_exhaustive_search() -> Result<(), PresburgerError> {
        let space = space(3, 0)?;
        let bounds = [
            RawConstraint3 {
                coefficients: [-1, 0, 0],
                constant: -2,
                kind: RawKind::Le,
            },
            RawConstraint3 {
                coefficients: [1, 0, 0],
                constant: -2,
                kind: RawKind::Le,
            },
            RawConstraint3 {
                coefficients: [0, -1, 0],
                constant: -2,
                kind: RawKind::Le,
            },
            RawConstraint3 {
                coefficients: [0, 1, 0],
                constant: -2,
                kind: RawKind::Le,
            },
            RawConstraint3 {
                coefficients: [0, 0, -1],
                constant: -2,
                kind: RawKind::Le,
            },
            RawConstraint3 {
                coefficients: [0, 0, 1],
                constant: -2,
                kind: RawKind::Le,
            },
        ];
        let mut state = 0x3356_4152_434f_4f50_u64;
        let mut decided_cases = 0usize;
        for case_index in 0..96 {
            let mut raw = bounds.to_vec();
            for _ in 0..4 {
                let kind = match next_random(&mut state) % 3 {
                    0 => RawKind::Eq,
                    1 => RawKind::Le,
                    _ => RawKind::Congruence((next_random(&mut state) % 3 + 2) as i64),
                };
                raw.push(RawConstraint3 {
                    coefficients: [
                        random_signed(&mut state, 2),
                        random_signed(&mut state, 2),
                        random_signed(&mut state, 2),
                    ],
                    constant: random_signed(&mut state, 5),
                    kind,
                });
            }

            let expected_nonempty = (-2..=2).any(|x| {
                (-2..=2).any(|y| {
                    (-2..=2).any(|z| raw.iter().all(|constraint| constraint.evaluate([x, y, z])))
                })
            });
            let mut construction_budget = exact_budget();
            let mut constraints = Vec::new();
            for constraint in raw {
                constraints.push(raw3_to_constraint(
                    constraint,
                    space,
                    &mut construction_budget,
                )?);
            }
            let set = make_set(space, constraints, &mut construction_budget)?;
            let expected = if expected_nonempty {
                Emptiness::NonEmpty
            } else {
                Emptiness::Empty
            };
            match decide(&set) {
                Emptiness::Empty => {
                    decided_cases += 1;
                    assert_eq!(
                        expected,
                        Emptiness::Empty,
                        "false Empty in 3D differential case {case_index}"
                    );
                }
                Emptiness::NonEmpty => {
                    decided_cases += 1;
                    assert_eq!(
                        expected,
                        Emptiness::NonEmpty,
                        "false NonEmpty in 3D differential case {case_index}"
                    );
                }
                Emptiness::Unknown(_) => {
                    // Resource exhaustion is part of the production contract:
                    // it rejects a transform rather than inventing a result.
                }
            }
        }
        assert!(
            decided_cases >= 48,
            "3D differential decided only {decided_cases} of 96 bounded systems"
        );
        Ok(())
    }
}
