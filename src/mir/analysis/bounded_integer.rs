#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Feasibility {
    Empty,
    NonEmpty,
    Unknown,
}

#[derive(Debug, Clone)]
pub(crate) struct LinearConstraint {
    coefficients: Vec<i128>,
    constant: i128,
    equality: bool,
}

impl LinearConstraint {
    pub(crate) fn equality(coefficients: Vec<i128>, constant: i128) -> Self {
        Self {
            coefficients,
            constant,
            equality: true,
        }
    }

    pub(crate) fn greater_equal(coefficients: Vec<i128>, constant: i128) -> Self {
        Self {
            coefficients,
            constant,
            equality: false,
        }
    }
}

pub(crate) struct BoundedIntegerSystem {
    bounds: Vec<(i128, i128)>,
    constraints: Vec<LinearConstraint>,
}

const MAX_VARIABLES: usize = 12;
const MAX_CONSTRAINTS: usize = 96;
const MAX_SEARCH_NODES: usize = 4096;

impl BoundedIntegerSystem {
    pub(crate) fn new(bounds: Vec<(i128, i128)>, constraints: Vec<LinearConstraint>) -> Self {
        Self {
            bounds,
            constraints,
        }
    }

    pub(crate) fn feasibility(&self) -> Feasibility {
        if self.bounds.len() > MAX_VARIABLES
            || self.constraints.len() > MAX_CONSTRAINTS
            || self.bounds.iter().any(|(lower, upper)| lower > upper)
            || self
                .constraints
                .iter()
                .any(|constraint| constraint.coefficients.len() != self.bounds.len())
        {
            return Feasibility::Unknown;
        }
        let mut nodes = 0;
        self.search(self.bounds.clone(), &mut nodes)
    }

    fn search(&self, mut bounds: Vec<(i128, i128)>, nodes: &mut usize) -> Feasibility {
        *nodes = nodes.saturating_add(1);
        if *nodes > MAX_SEARCH_NODES {
            return Feasibility::Unknown;
        }
        match self.propagate(&mut bounds) {
            Propagation::Contradiction => return Feasibility::Empty,
            Propagation::Unknown => return Feasibility::Unknown,
            Propagation::Stable => {}
        }
        if self.constraints.iter().all(|constraint| {
            constraint_interval(constraint, &bounds).is_some_and(|(minimum, maximum)| {
                if constraint.equality {
                    minimum == 0 && maximum == 0
                } else {
                    minimum >= 0
                }
            })
        }) {
            return Feasibility::NonEmpty;
        }
        let Some(variable) = self.branch_variable(&bounds) else {
            return Feasibility::NonEmpty;
        };
        let (lower, upper) = bounds[variable];
        let mut saw_unknown = false;
        for value in lower..=upper {
            let mut child = bounds.clone();
            child[variable] = (value, value);
            match self.search(child, nodes) {
                Feasibility::NonEmpty => return Feasibility::NonEmpty,
                Feasibility::Unknown => saw_unknown = true,
                Feasibility::Empty => {}
            }
            if *nodes > MAX_SEARCH_NODES {
                return Feasibility::Unknown;
            }
        }
        if saw_unknown {
            Feasibility::Unknown
        } else {
            Feasibility::Empty
        }
    }

    fn propagate(&self, bounds: &mut [(i128, i128)]) -> Propagation {
        loop {
            let mut changed = false;
            for constraint in &self.constraints {
                let Some((minimum, maximum)) = constraint_interval(constraint, bounds) else {
                    return Propagation::Unknown;
                };
                if (constraint.equality && (minimum > 0 || maximum < 0))
                    || (!constraint.equality && maximum < 0)
                    || (constraint.equality && !equality_gcd_is_satisfiable(constraint))
                {
                    return Propagation::Contradiction;
                }
                for variable in 0..bounds.len() {
                    let coefficient = constraint.coefficients[variable];
                    if coefficient == 0 {
                        continue;
                    }
                    let Some((other_minimum, other_maximum)) =
                        interval_without(constraint, bounds, variable)
                    else {
                        return Propagation::Unknown;
                    };
                    let necessary = if constraint.equality {
                        equality_bounds(coefficient, other_minimum, other_maximum)
                    } else {
                        inequality_bounds(coefficient, other_maximum)
                    };
                    let Some((necessary_lower, necessary_upper)) = necessary else {
                        return Propagation::Unknown;
                    };
                    let next = (
                        bounds[variable].0.max(necessary_lower),
                        bounds[variable].1.min(necessary_upper),
                    );
                    if next.0 > next.1 {
                        return Propagation::Contradiction;
                    }
                    changed |= next != bounds[variable];
                    bounds[variable] = next;
                }
            }
            if !changed {
                return Propagation::Stable;
            }
        }
    }

    fn branch_variable(&self, bounds: &[(i128, i128)]) -> Option<usize> {
        self.constraints
            .iter()
            .flat_map(|constraint| {
                constraint
                    .coefficients
                    .iter()
                    .enumerate()
                    .filter(|(_, coefficient)| **coefficient != 0)
                    .map(|(variable, _)| variable)
            })
            .filter(|variable| bounds[*variable].0 != bounds[*variable].1)
            .min_by_key(|variable| bounds[*variable].1.saturating_sub(bounds[*variable].0))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Propagation {
    Stable,
    Contradiction,
    Unknown,
}

fn constraint_interval(
    constraint: &LinearConstraint,
    bounds: &[(i128, i128)],
) -> Option<(i128, i128)> {
    interval_terms(
        constraint.constant,
        constraint
            .coefficients
            .iter()
            .copied()
            .zip(bounds.iter().copied()),
    )
}

fn interval_without(
    constraint: &LinearConstraint,
    bounds: &[(i128, i128)],
    excluded: usize,
) -> Option<(i128, i128)> {
    interval_terms(
        constraint.constant,
        constraint
            .coefficients
            .iter()
            .copied()
            .zip(bounds.iter().copied())
            .enumerate()
            .filter_map(|(variable, term)| (variable != excluded).then_some(term)),
    )
}

fn interval_terms(
    constant: i128,
    terms: impl Iterator<Item = (i128, (i128, i128))>,
) -> Option<(i128, i128)> {
    let mut minimum = constant;
    let mut maximum = constant;
    for (coefficient, (lower, upper)) in terms {
        let first = coefficient.checked_mul(lower)?;
        let second = coefficient.checked_mul(upper)?;
        minimum = minimum.checked_add(first.min(second))?;
        maximum = maximum.checked_add(first.max(second))?;
    }
    Some((minimum, maximum))
}

fn equality_bounds(
    coefficient: i128,
    other_minimum: i128,
    other_maximum: i128,
) -> Option<(i128, i128)> {
    if coefficient > 0 {
        Some((
            div_ceil(other_maximum.checked_neg()?, coefficient),
            div_floor(other_minimum.checked_neg()?, coefficient),
        ))
    } else {
        let divisor = coefficient.checked_neg()?;
        Some((
            div_ceil(other_minimum, divisor),
            div_floor(other_maximum, divisor),
        ))
    }
}

fn inequality_bounds(coefficient: i128, other_maximum: i128) -> Option<(i128, i128)> {
    if coefficient > 0 {
        Some((
            div_ceil(other_maximum.checked_neg()?, coefficient),
            i128::MAX,
        ))
    } else {
        Some((
            i128::MIN,
            div_floor(other_maximum, coefficient.checked_neg()?),
        ))
    }
}

fn equality_gcd_is_satisfiable(constraint: &LinearConstraint) -> bool {
    let divisor = constraint
        .coefficients
        .iter()
        .fold(0u128, |gcd, coefficient| {
            gcd_u128(gcd, coefficient.unsigned_abs())
        });
    divisor == 0 || constraint.constant.unsigned_abs() % divisor == 0
}

fn div_floor(dividend: i128, divisor: i128) -> i128 {
    let quotient = dividend / divisor;
    let remainder = dividend % divisor;
    if remainder < 0 {
        quotient - 1
    } else {
        quotient
    }
}

fn div_ceil(dividend: i128, divisor: i128) -> i128 {
    let quotient = dividend / divisor;
    let remainder = dividend % divisor;
    if remainder > 0 {
        quotient + 1
    } else {
        quotient
    }
}

const fn gcd_u128(mut lhs: u128, mut rhs: u128) -> u128 {
    while rhs != 0 {
        let remainder = lhs % rhs;
        lhs = rhs;
        rhs = remainder;
    }
    lhs
}
