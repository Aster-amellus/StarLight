use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::collections::btree_map::Entry;
use std::error::Error;
use std::fmt;

use super::exact_int::{ExactBudget, ExactError, ExactInt, ExactSign};

/// Hard representation bounds for the exact Presburger substrate.
///
/// These limits bound storage independently of the deterministic work budget.
/// `ExactBudget` pays for arithmetic and representation construction; a future
/// decision procedure must use a separate node budget for solver search.
pub const MAX_PRESBURGER_TERMS: usize = 4_096;
pub const MAX_CONJUNCT_CONSTRAINTS: usize = 1_024;
pub const MAX_DNF_DISJUNCTS: usize = 1_024;
pub const MAX_LOCAL_DIMENSIONS: usize = 256;

/// Stable caller-provided identity for one tuple/symbol schema.
///
/// Dimension counts alone are insufficient identity: two statements may both
/// have one iterator and one symbol while those dimensions mean different
/// things. The caller derives this identifier from its stable IR identity; no
/// process-global allocator is used, so analysis results remain deterministic.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SpaceId(u64);

impl SpaceId {
    pub const fn new(stable_id: u64) -> Self {
        Self(stable_id)
    }

    pub const fn get(self) -> u64 {
        self.0
    }
}

/// A dimension in a Presburger relation.
///
/// Domain and range dimensions describe the relation's visible input and
/// output tuples. Symbols are loop-invariant parameters, while locals are
/// existential dimensions introduced by operations such as floor division.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Variable {
    Domain(usize),
    Range(usize),
    Symbol(usize),
    Local(usize),
}

/// The typed dimensions shared by every expression in a Presburger object.
///
/// Storing the complete space on expressions costs a few words, but prevents
/// accidentally combining a loop iterator with an unrelated statement's
/// iterator merely because both happen to use dimension zero.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PresburgerSpace {
    id: SpaceId,
    domain_dimensions: usize,
    range_dimensions: usize,
    symbol_dimensions: usize,
    local_dimensions: usize,
    total_dimensions: usize,
}

impl PresburgerSpace {
    pub fn new(
        id: SpaceId,
        domain_dimensions: usize,
        range_dimensions: usize,
        symbol_dimensions: usize,
        local_dimensions: usize,
    ) -> Result<Self, PresburgerError> {
        enforce_representation_limit("local dimensions", local_dimensions, MAX_LOCAL_DIMENSIONS)?;
        let Some(total_dimensions) = domain_dimensions
            .checked_add(range_dimensions)
            .and_then(|count| count.checked_add(symbol_dimensions))
            .and_then(|count| count.checked_add(local_dimensions))
        else {
            return Err(PresburgerError::DimensionCountOverflow);
        };

        Ok(Self {
            id,
            domain_dimensions,
            range_dimensions,
            symbol_dimensions,
            local_dimensions,
            total_dimensions,
        })
    }

    pub fn set(
        id: SpaceId,
        domain_dimensions: usize,
        symbol_dimensions: usize,
        local_dimensions: usize,
    ) -> Result<Self, PresburgerError> {
        Self::new(
            id,
            domain_dimensions,
            0,
            symbol_dimensions,
            local_dimensions,
        )
    }

    pub const fn id(self) -> SpaceId {
        self.id
    }

    /// Changes only the number of existential dimensions in this schema.
    ///
    /// Visible tuple and symbol identity cannot be changed through this API.
    /// Relation operations use it when alpha-renaming or lifting locals.
    pub fn with_local_dimensions(self, local_dimensions: usize) -> Result<Self, PresburgerError> {
        Self::new(
            self.id,
            self.domain_dimensions,
            self.range_dimensions,
            self.symbol_dimensions,
            local_dimensions,
        )
    }

    pub const fn domain_dimensions(self) -> usize {
        self.domain_dimensions
    }

    pub const fn range_dimensions(self) -> usize {
        self.range_dimensions
    }

    pub const fn symbol_dimensions(self) -> usize {
        self.symbol_dimensions
    }

    pub const fn local_dimensions(self) -> usize {
        self.local_dimensions
    }

    pub const fn total_dimensions(self) -> usize {
        self.total_dimensions
    }

    pub const fn contains(self, variable: Variable) -> bool {
        match variable {
            Variable::Domain(index) => index < self.domain_dimensions,
            Variable::Range(index) => index < self.range_dimensions,
            Variable::Symbol(index) => index < self.symbol_dimensions,
            Variable::Local(index) => index < self.local_dimensions,
        }
    }

    pub fn validate(self, variable: Variable) -> Result<(), PresburgerError> {
        if self.contains(variable) {
            Ok(())
        } else {
            Err(PresburgerError::VariableOutsideSpace {
                variable,
                space: self,
            })
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PresburgerError {
    Exact(ExactError),
    DimensionCountOverflow,
    VariableOutsideSpace {
        variable: Variable,
        space: PresburgerSpace,
    },
    SpaceMismatch {
        expected: PresburgerSpace,
        actual: PresburgerSpace,
    },
    SetHasRangeDimensions {
        range_dimensions: usize,
    },
    NonPositiveModulus {
        modulus: ExactInt,
    },
    RepresentationSizeOverflow {
        operation: &'static str,
    },
    RepresentationLimitExceeded {
        kind: &'static str,
        requested: usize,
        limit: usize,
    },
    InvalidLocalRemapLength {
        expected: usize,
        actual: usize,
    },
    DuplicateLocalRemapTarget {
        target: usize,
    },
}

impl fmt::Display for PresburgerError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Exact(error) => error.fmt(formatter),
            Self::DimensionCountOverflow => {
                formatter.write_str("Presburger dimension count overflowed usize")
            }
            Self::VariableOutsideSpace { variable, space } => write!(
                formatter,
                "variable {variable:?} is outside Presburger space {space:?}"
            ),
            Self::SpaceMismatch { expected, actual } => write!(
                formatter,
                "Presburger space mismatch: expected {expected:?}, got {actual:?}"
            ),
            Self::SetHasRangeDimensions { range_dimensions } => write!(
                formatter,
                "an integer set cannot have {range_dimensions} range dimensions"
            ),
            Self::NonPositiveModulus { modulus } => write!(
                formatter,
                "a congruence modulus must be positive, got {modulus:?}"
            ),
            Self::RepresentationSizeOverflow { operation } => write!(
                formatter,
                "Presburger representation size overflow while computing {operation}"
            ),
            Self::RepresentationLimitExceeded {
                kind,
                requested,
                limit,
            } => write!(
                formatter,
                "Presburger {kind} count {requested} exceeds the hard limit of {limit}"
            ),
            Self::InvalidLocalRemapLength { expected, actual } => write!(
                formatter,
                "local remap has {actual} entries, but the source space requires {expected}"
            ),
            Self::DuplicateLocalRemapTarget { target } => write!(
                formatter,
                "local remap maps more than one source dimension to Local({target})"
            ),
        }
    }
}

impl Error for PresburgerError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Exact(error) => Some(error),
            Self::DimensionCountOverflow
            | Self::VariableOutsideSpace { .. }
            | Self::SpaceMismatch { .. }
            | Self::SetHasRangeDimensions { .. }
            | Self::NonPositiveModulus { .. }
            | Self::RepresentationSizeOverflow { .. }
            | Self::RepresentationLimitExceeded { .. }
            | Self::InvalidLocalRemapLength { .. }
            | Self::DuplicateLocalRemapTarget { .. } => None,
        }
    }
}

impl From<ExactError> for PresburgerError {
    fn from(error: ExactError) -> Self {
        Self::Exact(error)
    }
}

/// An exact affine expression over a single validated Presburger space.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LinearExpr {
    space: PresburgerSpace,
    constant: ExactInt,
    coefficients: BTreeMap<Variable, ExactInt>,
}

impl LinearExpr {
    /// Builds an expression and combines duplicate variables exactly.
    ///
    /// Zero coefficients are never stored. Charging each duplicate merge
    /// before arithmetic also gives callers a deterministic cutoff for input
    /// streams containing many repeated dimensions.
    pub fn new<I>(
        space: PresburgerSpace,
        constant: ExactInt,
        terms: I,
        budget: &mut ExactBudget,
    ) -> Result<Self, PresburgerError>
    where
        I: IntoIterator<Item = (Variable, ExactInt)>,
    {
        let mut coefficients = BTreeMap::new();
        let mut input_terms = 0_usize;
        for (variable, coefficient) in terms {
            input_terms = checked_increment(input_terms, "linear expression input terms")?;
            enforce_representation_limit(
                "linear expression input terms",
                input_terms,
                MAX_PRESBURGER_TERMS,
            )?;
            // Charge traversal before inspecting even a zero coefficient. This
            // prevents a zero budget from accepting an arbitrarily long stream
            // whose canonical representation happens to be empty.
            charge_representation_work(budget, 1)?;
            space.validate(variable)?;
            if coefficient.is_zero() {
                continue;
            }
            let unique_terms =
                checked_increment(coefficients.len(), "linear expression unique terms")?;
            match coefficients.entry(variable) {
                Entry::Vacant(entry) => {
                    enforce_representation_limit(
                        "linear expression unique terms",
                        unique_terms,
                        MAX_PRESBURGER_TERMS,
                    )?;
                    charge_representation_work(budget, 1)?;
                    entry.insert(coefficient);
                }
                Entry::Occupied(mut entry) => {
                    let combined = entry.get().add(&coefficient, budget)?;
                    if combined.is_zero() {
                        entry.remove();
                    } else {
                        *entry.get_mut() = combined;
                    }
                }
            }
        }
        Ok(Self {
            space,
            constant,
            coefficients,
        })
    }

    pub fn zero(space: PresburgerSpace) -> Self {
        Self {
            space,
            constant: ExactInt::ZERO,
            coefficients: BTreeMap::new(),
        }
    }

    pub fn from_constant(space: PresburgerSpace, constant: ExactInt) -> Self {
        Self {
            space,
            constant,
            coefficients: BTreeMap::new(),
        }
    }

    pub fn from_variable(
        space: PresburgerSpace,
        variable: Variable,
        budget: &mut ExactBudget,
    ) -> Result<Self, PresburgerError> {
        space.validate(variable)?;
        charge_representation_work(budget, 1)?;
        let mut coefficients = BTreeMap::new();
        coefficients.insert(variable, ExactInt::ONE);
        Ok(Self {
            space,
            constant: ExactInt::ZERO,
            coefficients,
        })
    }

    pub const fn space(&self) -> PresburgerSpace {
        self.space
    }

    pub fn constant_term(&self) -> &ExactInt {
        &self.constant
    }

    pub fn coefficient(&self, variable: Variable) -> Option<&ExactInt> {
        self.coefficients.get(&variable)
    }

    pub fn terms(&self) -> impl ExactSizeIterator<Item = (Variable, &ExactInt)> {
        self.coefficients
            .iter()
            .map(|(variable, coefficient)| (*variable, coefficient))
    }

    pub fn term_count(&self) -> usize {
        self.coefficients.len()
    }

    /// Returns the largest magnitude width among the constant and coefficients.
    ///
    /// This query performs no arithmetic and is used to reject elimination
    /// steps before they create excessively wide intermediate coefficients.
    pub fn max_bit_width(&self) -> usize {
        self.coefficients
            .values()
            .fold(self.constant.bit_len(), |width, coefficient| {
                width.max(coefficient.bit_len())
            })
    }

    pub fn add(&self, rhs: &Self, budget: &mut ExactBudget) -> Result<Self, PresburgerError> {
        require_same_space(self.space, rhs.space)?;
        let constant = self.constant.add(&rhs.constant, budget)?;
        let mut coefficients = BTreeMap::new();
        for (variable, coefficient) in &self.coefficients {
            charge_exact_clone(budget, coefficient)?;
            coefficients.insert(*variable, coefficient.clone());
        }
        for (variable, rhs_coefficient) in &rhs.coefficients {
            charge_representation_work(budget, 1)?;
            let unique_terms =
                checked_increment(coefficients.len(), "linear expression addition terms")?;
            match coefficients.entry(*variable) {
                Entry::Vacant(entry) => {
                    enforce_representation_limit(
                        "linear expression addition terms",
                        unique_terms,
                        MAX_PRESBURGER_TERMS,
                    )?;
                    charge_exact_clone(budget, rhs_coefficient)?;
                    entry.insert(rhs_coefficient.clone());
                }
                Entry::Occupied(mut entry) => {
                    let coefficient = entry.get().add(rhs_coefficient, budget)?;
                    if coefficient.is_zero() {
                        entry.remove();
                    } else {
                        *entry.get_mut() = coefficient;
                    }
                }
            }
        }
        Ok(Self {
            space: self.space,
            constant,
            coefficients,
        })
    }

    pub fn sub(&self, rhs: &Self, budget: &mut ExactBudget) -> Result<Self, PresburgerError> {
        require_same_space(self.space, rhs.space)?;
        let constant = self.constant.sub(&rhs.constant, budget)?;
        let mut coefficients = BTreeMap::new();
        for (variable, coefficient) in &self.coefficients {
            charge_exact_clone(budget, coefficient)?;
            coefficients.insert(*variable, coefficient.clone());
        }
        for (variable, rhs_coefficient) in &rhs.coefficients {
            charge_representation_work(budget, 1)?;
            let unique_terms =
                checked_increment(coefficients.len(), "linear expression subtraction terms")?;
            match coefficients.entry(*variable) {
                Entry::Vacant(entry) => {
                    enforce_representation_limit(
                        "linear expression subtraction terms",
                        unique_terms,
                        MAX_PRESBURGER_TERMS,
                    )?;
                    entry.insert(rhs_coefficient.neg(budget)?);
                }
                Entry::Occupied(mut entry) => {
                    let coefficient = entry.get().sub(rhs_coefficient, budget)?;
                    if coefficient.is_zero() {
                        entry.remove();
                    } else {
                        *entry.get_mut() = coefficient;
                    }
                }
            }
        }
        Ok(Self {
            space: self.space,
            constant,
            coefficients,
        })
    }

    pub fn scale(
        &self,
        factor: &ExactInt,
        budget: &mut ExactBudget,
    ) -> Result<Self, PresburgerError> {
        // PERF: Scaling by zero or one occurs frequently during elimination;
        // keep those cases allocation-free and avoid charging phantom limb work.
        if factor.is_zero() {
            return Ok(Self::zero(self.space));
        }
        if factor.is_one() {
            return self.lift_locals(self.space, budget);
        }

        let constant = self.constant.mul(factor, budget)?;
        let mut coefficients = BTreeMap::new();
        for (variable, coefficient) in &self.coefficients {
            let coefficient = coefficient.mul(factor, budget)?;
            if !coefficient.is_zero() {
                charge_representation_work(budget, 1)?;
                coefficients.insert(*variable, coefficient);
            }
        }
        Ok(Self {
            space: self.space,
            constant,
            coefficients,
        })
    }

    /// Replaces one dimension with another affine expression in the same space.
    pub fn substitute(
        &self,
        variable: Variable,
        replacement: &Self,
        budget: &mut ExactBudget,
    ) -> Result<Self, PresburgerError> {
        self.space.validate(variable)?;
        require_same_space(self.space, replacement.space)?;
        let Some(coefficient) = self.coefficients.get(&variable) else {
            return self.lift_locals(self.space, budget);
        };

        let scaled_replacement = replacement.scale(coefficient, budget)?;
        let mut remainder = self.lift_locals(self.space, budget)?;
        remainder.coefficients.remove(&variable);
        remainder.add(&scaled_replacement, budget)
    }

    /// Remaps every existential dimension into an injective target dimension.
    ///
    /// Visible dimensions and `SpaceId` must be unchanged. Requiring an
    /// injective mapping prevents an alpha-renaming API from accidentally
    /// identifying two independent existential variables.
    pub fn remap_locals(
        &self,
        target_space: PresburgerSpace,
        local_mapping: &[usize],
        budget: &mut ExactBudget,
    ) -> Result<Self, PresburgerError> {
        if local_mapping.len() != self.space.local_dimensions {
            return Err(PresburgerError::InvalidLocalRemapLength {
                expected: self.space.local_dimensions,
                actual: local_mapping.len(),
            });
        }
        self.remap_locals_with(target_space, LocalRemap::Explicit(local_mapping), budget)
    }

    /// Lifts an expression into the same visible schema with additional locals.
    pub fn lift_locals(
        &self,
        target_space: PresburgerSpace,
        budget: &mut ExactBudget,
    ) -> Result<Self, PresburgerError> {
        if target_space.local_dimensions < self.space.local_dimensions {
            return Err(PresburgerError::VariableOutsideSpace {
                variable: Variable::Local(self.space.local_dimensions.saturating_sub(1)),
                space: target_space,
            });
        }
        self.remap_locals_with(target_space, LocalRemap::Identity, budget)
    }

    fn shift_locals(
        &self,
        target_space: PresburgerSpace,
        offset: usize,
        budget: &mut ExactBudget,
    ) -> Result<Self, PresburgerError> {
        self.remap_locals_with(target_space, LocalRemap::Offset(offset), budget)
    }

    fn remap_locals_with(
        &self,
        target_space: PresburgerSpace,
        mapping: LocalRemap<'_>,
        budget: &mut ExactBudget,
    ) -> Result<Self, PresburgerError> {
        validate_local_remap(self.space, target_space, mapping, budget)?;

        charge_exact_clone(budget, &self.constant)?;
        let mut coefficients = BTreeMap::new();
        for (variable, coefficient) in &self.coefficients {
            charge_exact_clone(budget, coefficient)?;
            let variable = match variable {
                Variable::Local(index) => Variable::Local(mapping.target(*index)?),
                Variable::Domain(index) => Variable::Domain(*index),
                Variable::Range(index) => Variable::Range(*index),
                Variable::Symbol(index) => Variable::Symbol(*index),
            };
            target_space.validate(variable)?;
            coefficients.insert(variable, coefficient.clone());
        }
        Ok(Self {
            space: target_space,
            constant: self.constant.clone(),
            coefficients,
        })
    }

    pub(crate) fn normalized_parts(&self) -> (&ExactInt, &BTreeMap<Variable, ExactInt>) {
        (&self.constant, &self.coefficients)
    }
}

#[derive(Clone, Copy)]
enum LocalRemap<'a> {
    Identity,
    Offset(usize),
    Explicit(&'a [usize]),
}

impl LocalRemap<'_> {
    fn target(self, source: usize) -> Result<usize, PresburgerError> {
        match self {
            Self::Identity => Ok(source),
            Self::Offset(offset) => {
                source
                    .checked_add(offset)
                    .ok_or(PresburgerError::RepresentationSizeOverflow {
                        operation: "local alpha-renaming",
                    })
            }
            Self::Explicit(mapping) => {
                mapping
                    .get(source)
                    .copied()
                    .ok_or(PresburgerError::InvalidLocalRemapLength {
                        expected: source.saturating_add(1),
                        actual: mapping.len(),
                    })
            }
        }
    }
}

/// A normalized atomic Presburger constraint.
///
/// The variants remain private so equality primitivity, congruence modulus
/// positivity, and coefficient canonicalization cannot be bypassed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Constraint {
    kind: ConstraintKind,
    structurally_false: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ConstraintKind {
    EqZero(LinearExpr),
    LeZero(LinearExpr),
    Congruence {
        expression: LinearExpr,
        modulus: ExactInt,
    },
}

/// Read-only access to a constraint's normalized representation.
///
/// This is crate-private deliberately: a future Cooper eliminator may consume
/// normalized atoms, but consumers cannot manufacture an invalid atom.
pub(crate) enum NormalizedConstraintRef<'a> {
    Contradiction,
    EqZero(&'a LinearExpr),
    LeZero(&'a LinearExpr),
    Congruence {
        expression: &'a LinearExpr,
        modulus: &'a ExactInt,
    },
}

impl Constraint {
    pub fn eq_zero(
        expression: LinearExpr,
        budget: &mut ExactBudget,
    ) -> Result<Self, PresburgerError> {
        charge_representation_work(budget, 1)?;
        Ok(Self {
            kind: ConstraintKind::EqZero(normalize_equality(expression, budget)?),
            structurally_false: false,
        })
    }

    pub fn le_zero(
        expression: LinearExpr,
        budget: &mut ExactBudget,
    ) -> Result<Self, PresburgerError> {
        charge_representation_work(budget, 1)?;
        Ok(Self {
            kind: ConstraintKind::LeZero(expression),
            structurally_false: false,
        })
    }

    pub fn congruence(
        expression: LinearExpr,
        modulus: ExactInt,
        budget: &mut ExactBudget,
    ) -> Result<Self, PresburgerError> {
        charge_representation_work(budget, 1)?;
        if modulus.sign() != ExactSign::Positive {
            return Err(PresburgerError::NonPositiveModulus { modulus });
        }
        let (expression, modulus, structurally_false) =
            normalize_congruence(expression, modulus, budget)?;
        Ok(Self {
            kind: ConstraintKind::Congruence {
                expression,
                modulus,
            },
            structurally_false,
        })
    }

    pub fn space(&self) -> PresburgerSpace {
        self.expression().space
    }

    pub fn expression(&self) -> &LinearExpr {
        match &self.kind {
            ConstraintKind::EqZero(expression)
            | ConstraintKind::LeZero(expression)
            | ConstraintKind::Congruence { expression, .. } => expression,
        }
    }

    pub(crate) fn normalized(&self) -> NormalizedConstraintRef<'_> {
        if self.structurally_false {
            return NormalizedConstraintRef::Contradiction;
        }
        match &self.kind {
            ConstraintKind::EqZero(expression) => NormalizedConstraintRef::EqZero(expression),
            ConstraintKind::LeZero(expression) => NormalizedConstraintRef::LeZero(expression),
            ConstraintKind::Congruence {
                expression,
                modulus,
            } => NormalizedConstraintRef::Congruence {
                expression,
                modulus,
            },
        }
    }

    pub fn remap_locals(
        &self,
        target_space: PresburgerSpace,
        local_mapping: &[usize],
        budget: &mut ExactBudget,
    ) -> Result<Self, PresburgerError> {
        self.remap_expression(
            self.expression()
                .remap_locals(target_space, local_mapping, budget)?,
            budget,
        )
    }

    pub fn lift_locals(
        &self,
        target_space: PresburgerSpace,
        budget: &mut ExactBudget,
    ) -> Result<Self, PresburgerError> {
        self.remap_expression(self.expression().lift_locals(target_space, budget)?, budget)
    }

    fn shift_locals(
        &self,
        target_space: PresburgerSpace,
        offset: usize,
        budget: &mut ExactBudget,
    ) -> Result<Self, PresburgerError> {
        self.remap_expression(
            self.expression()
                .shift_locals(target_space, offset, budget)?,
            budget,
        )
    }

    fn remap_expression(
        &self,
        expression: LinearExpr,
        budget: &mut ExactBudget,
    ) -> Result<Self, PresburgerError> {
        // An injective rename preserves the represented set, but an arbitrary
        // local permutation can change which coefficient is first in BTreeMap
        // order. Re-run the constructors so equality sign canonicalization is
        // restored instead of exposing a subtly non-normal form to Cooper.
        match &self.kind {
            ConstraintKind::EqZero(_) => Self::eq_zero(expression, budget),
            ConstraintKind::LeZero(_) => Self::le_zero(expression, budget),
            ConstraintKind::Congruence { modulus, .. } => {
                charge_exact_clone(budget, modulus)?;
                Self::congruence(expression, modulus.clone(), budget)
            }
        }
    }

    fn constant_truth(&self, budget: &mut ExactBudget) -> Result<Option<bool>, PresburgerError> {
        if self.structurally_false {
            return Ok(Some(false));
        }
        match &self.kind {
            ConstraintKind::EqZero(expression) if expression.coefficients.is_empty() => Ok(Some(
                expression.constant.compare(&ExactInt::ZERO, budget)? == Ordering::Equal,
            )),
            ConstraintKind::LeZero(expression) if expression.coefficients.is_empty() => Ok(Some(
                expression.constant.compare(&ExactInt::ZERO, budget)? != Ordering::Greater,
            )),
            ConstraintKind::Congruence { modulus, .. } if modulus.is_one() => {
                // Normalization reduces every coefficient modulo one, so the
                // atom is universally true even before variable assignment.
                Ok(Some(true))
            }
            ConstraintKind::Congruence {
                expression,
                modulus,
            } if expression.coefficients.is_empty() => {
                let (_, remainder) = expression.constant.div_rem_euclid(modulus, budget)?;
                Ok(Some(remainder.is_zero()))
            }
            ConstraintKind::EqZero(_)
            | ConstraintKind::LeZero(_)
            | ConstraintKind::Congruence { .. } => Ok(None),
        }
    }
}

/// One conjunction in a finite disjunctive-normal-form relation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Conjunct {
    space: PresburgerSpace,
    constraints: Vec<Constraint>,
    structurally_false: bool,
}

impl Conjunct {
    pub fn new(
        space: PresburgerSpace,
        constraints: Vec<Constraint>,
        budget: &mut ExactBudget,
    ) -> Result<Self, PresburgerError> {
        enforce_representation_limit(
            "constraints per conjunct",
            constraints.len(),
            MAX_CONJUNCT_CONSTRAINTS,
        )?;
        let mut normalized = Vec::new();
        let mut structurally_false = false;
        for constraint in constraints {
            // Charge before validation and constant folding, rather than after
            // walking an attacker-controlled constraint vector.
            charge_representation_work(budget, 1)?;
            require_same_space(space, constraint.space())?;
            if structurally_false {
                continue;
            }
            match constraint.constant_truth(budget)? {
                Some(true) => {}
                Some(false) => {
                    structurally_false = true;
                    normalized.clear();
                }
                None => {
                    charge_representation_work(budget, 1)?;
                    normalized.push(constraint);
                }
            }
        }
        if structurally_false {
            return Ok(Self::false_conjunct(space));
        }
        Ok(Self {
            space,
            constraints: normalized,
            structurally_false: false,
        })
    }

    pub fn true_conjunct(space: PresburgerSpace) -> Self {
        Self {
            space,
            constraints: Vec::new(),
            structurally_false: false,
        }
    }

    pub fn false_conjunct(space: PresburgerSpace) -> Self {
        Self {
            space,
            constraints: Vec::new(),
            structurally_false: true,
        }
    }

    pub const fn space(&self) -> PresburgerSpace {
        self.space
    }

    pub fn constraints(&self) -> &[Constraint] {
        &self.constraints
    }

    /// This only reports a contradiction found during constant folding.
    /// It is not a Presburger emptiness query.
    pub const fn is_structurally_false(&self) -> bool {
        self.structurally_false
    }

    pub fn is_true(&self) -> bool {
        !self.structurally_false && self.constraints.is_empty()
    }

    pub fn remap_locals(
        &self,
        target_space: PresburgerSpace,
        local_mapping: &[usize],
        budget: &mut ExactBudget,
    ) -> Result<Self, PresburgerError> {
        if local_mapping.len() != self.space.local_dimensions {
            return Err(PresburgerError::InvalidLocalRemapLength {
                expected: self.space.local_dimensions,
                actual: local_mapping.len(),
            });
        }
        self.remap_locals_with(target_space, LocalRemap::Explicit(local_mapping), budget)
    }

    pub fn lift_locals(
        &self,
        target_space: PresburgerSpace,
        budget: &mut ExactBudget,
    ) -> Result<Self, PresburgerError> {
        if target_space.local_dimensions < self.space.local_dimensions {
            return Err(PresburgerError::VariableOutsideSpace {
                variable: Variable::Local(self.space.local_dimensions.saturating_sub(1)),
                space: target_space,
            });
        }
        self.remap_locals_with(target_space, LocalRemap::Identity, budget)
    }

    fn shift_locals(
        &self,
        target_space: PresburgerSpace,
        offset: usize,
        budget: &mut ExactBudget,
    ) -> Result<Self, PresburgerError> {
        self.remap_locals_with(target_space, LocalRemap::Offset(offset), budget)
    }

    fn remap_locals_with(
        &self,
        target_space: PresburgerSpace,
        mapping: LocalRemap<'_>,
        budget: &mut ExactBudget,
    ) -> Result<Self, PresburgerError> {
        validate_local_remap(self.space, target_space, mapping, budget)?;
        if self.structurally_false {
            return Ok(Self::false_conjunct(target_space));
        }

        let mut constraints = Vec::new();
        for constraint in &self.constraints {
            charge_representation_work(budget, 1)?;
            let constraint = match mapping {
                LocalRemap::Identity => constraint.lift_locals(target_space, budget)?,
                LocalRemap::Offset(offset) => {
                    constraint.shift_locals(target_space, offset, budget)?
                }
                LocalRemap::Explicit(mapping) => {
                    constraint.remap_locals(target_space, mapping, budget)?
                }
            };
            constraints.push(constraint);
        }
        Ok(Self {
            space: target_space,
            constraints,
            structurally_false: false,
        })
    }

    /// Merges constraints whose existential locals already share one namespace.
    ///
    /// This is deliberately private: semantic intersection of two independent
    /// formulas must alpha-rename one side first, which `FiniteDnf::intersect`
    /// performs before calling this helper.
    fn merge_same_local_namespace(
        &self,
        rhs: &Self,
        budget: &mut ExactBudget,
    ) -> Result<Self, PresburgerError> {
        require_same_space(self.space, rhs.space)?;
        if self.structurally_false || rhs.structurally_false {
            return Ok(Self::false_conjunct(self.space));
        }
        let Some(capacity) = self.constraints.len().checked_add(rhs.constraints.len()) else {
            return Err(PresburgerError::RepresentationSizeOverflow {
                operation: "conjunction intersection",
            });
        };
        enforce_representation_limit(
            "constraints per conjunct",
            capacity,
            MAX_CONJUNCT_CONSTRAINTS,
        )?;
        let mut constraints = Vec::new();
        for constraint in self.constraints.iter().chain(&rhs.constraints) {
            charge_representation_work(budget, 1)?;
            constraints.push(constraint.lift_locals(self.space, budget)?);
        }
        Self::new(self.space, constraints, budget)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct FiniteDnf {
    space: PresburgerSpace,
    disjuncts: Vec<Conjunct>,
}

impl FiniteDnf {
    fn new(
        space: PresburgerSpace,
        disjuncts: Vec<Conjunct>,
        budget: &mut ExactBudget,
    ) -> Result<Self, PresburgerError> {
        enforce_representation_limit("DNF disjuncts", disjuncts.len(), MAX_DNF_DISJUNCTS)?;
        let mut normalized = Vec::new();
        let mut is_universe = false;
        for conjunct in disjuncts {
            charge_representation_work(budget, 1)?;
            require_same_space(space, conjunct.space)?;
            if conjunct.structurally_false || is_universe {
                continue;
            }
            if conjunct.is_true() {
                is_universe = true;
                normalized.clear();
                continue;
            }
            // Do not perform quadratic structural deduplication here. Exact
            // equality can traverse every large coefficient, so a later solver
            // must make that work explicit in its own deterministic budget.
            charge_representation_work(budget, 1)?;
            normalized.push(conjunct);
        }
        if is_universe {
            normalized.push(Conjunct::true_conjunct(space));
        }
        Ok(Self {
            space,
            disjuncts: normalized,
        })
    }

    fn structurally_empty(space: PresburgerSpace) -> Self {
        Self {
            space,
            disjuncts: Vec::new(),
        }
    }

    fn universe(space: PresburgerSpace, budget: &mut ExactBudget) -> Result<Self, PresburgerError> {
        Self::new(space, vec![Conjunct::true_conjunct(space)], budget)
    }

    fn union(&self, rhs: &Self, budget: &mut ExactBudget) -> Result<Self, PresburgerError> {
        require_compatible_visible_space(self.space, rhs.space)?;
        let local_dimensions = self.space.local_dimensions.max(rhs.space.local_dimensions);
        let output_space = self.space.with_local_dimensions(local_dimensions)?;
        let Some(capacity) = self.disjuncts.len().checked_add(rhs.disjuncts.len()) else {
            return Err(PresburgerError::RepresentationSizeOverflow {
                operation: "DNF union",
            });
        };
        enforce_representation_limit("DNF disjuncts", capacity, MAX_DNF_DISJUNCTS)?;
        let mut disjuncts = Vec::new();
        // Each DNF branch owns its existential quantifiers. Reusing local
        // indices across disjuncts is therefore a harmless lift, not variable
        // identification between the alternatives.
        for conjunct in self.disjuncts.iter().chain(&rhs.disjuncts) {
            charge_representation_work(budget, 1)?;
            disjuncts.push(conjunct.lift_locals(output_space, budget)?);
        }
        Self::new(output_space, disjuncts, budget)
    }

    fn intersect(&self, rhs: &Self, budget: &mut ExactBudget) -> Result<Self, PresburgerError> {
        require_compatible_visible_space(self.space, rhs.space)?;
        let Some(local_dimensions) = self
            .space
            .local_dimensions
            .checked_add(rhs.space.local_dimensions)
        else {
            return Err(PresburgerError::RepresentationSizeOverflow {
                operation: "intersection local alpha-renaming",
            });
        };
        let output_space = self.space.with_local_dimensions(local_dimensions)?;
        if self.disjuncts.is_empty() || rhs.disjuncts.is_empty() {
            return Ok(Self::structurally_empty(output_space));
        }

        let Some(pair_count) = self.disjuncts.len().checked_mul(rhs.disjuncts.len()) else {
            return Err(PresburgerError::RepresentationSizeOverflow {
                operation: "DNF intersection",
            });
        };
        enforce_representation_limit("DNF disjuncts", pair_count, MAX_DNF_DISJUNCTS)?;

        let mut lifted_lhs = Vec::new();
        for conjunct in &self.disjuncts {
            charge_representation_work(budget, 1)?;
            lifted_lhs.push(conjunct.lift_locals(output_space, budget)?);
        }
        let mut shifted_rhs = Vec::new();
        for conjunct in &rhs.disjuncts {
            charge_representation_work(budget, 1)?;
            shifted_rhs.push(conjunct.shift_locals(
                output_space,
                self.space.local_dimensions,
                budget,
            )?);
        }

        let mut disjuncts = Vec::new();
        for lhs in &lifted_lhs {
            for rhs in &shifted_rhs {
                // PERF: Charge each Cartesian-product node before combining
                // constraints. Solver search will have a separate node budget;
                // this charge only covers exact representation construction.
                charge_representation_work(budget, 1)?;
                let conjunction = lhs.merge_same_local_namespace(rhs, budget)?;
                if !conjunction.structurally_false {
                    charge_representation_work(budget, 1)?;
                    disjuncts.push(conjunction);
                }
            }
        }
        Self::new(output_space, disjuncts, budget)
    }
}

/// A finite DNF set over domain, symbol, and existential local dimensions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IntegerSet {
    dnf: FiniteDnf,
}

impl IntegerSet {
    pub fn new(
        space: PresburgerSpace,
        disjuncts: Vec<Conjunct>,
        budget: &mut ExactBudget,
    ) -> Result<Self, PresburgerError> {
        validate_set_space(space)?;
        Ok(Self {
            dnf: FiniteDnf::new(space, disjuncts, budget)?,
        })
    }

    pub fn structurally_empty(space: PresburgerSpace) -> Result<Self, PresburgerError> {
        validate_set_space(space)?;
        Ok(Self {
            dnf: FiniteDnf::structurally_empty(space),
        })
    }

    pub fn universe(
        space: PresburgerSpace,
        budget: &mut ExactBudget,
    ) -> Result<Self, PresburgerError> {
        validate_set_space(space)?;
        Ok(Self {
            dnf: FiniteDnf::universe(space, budget)?,
        })
    }

    pub const fn space(&self) -> PresburgerSpace {
        self.dnf.space
    }

    pub fn disjuncts(&self) -> &[Conjunct] {
        &self.dnf.disjuncts
    }

    pub fn union(&self, rhs: &Self, budget: &mut ExactBudget) -> Result<Self, PresburgerError> {
        Ok(Self {
            dnf: self.dnf.union(&rhs.dnf, budget)?,
        })
    }

    pub fn intersect(&self, rhs: &Self, budget: &mut ExactBudget) -> Result<Self, PresburgerError> {
        Ok(Self {
            dnf: self.dnf.intersect(&rhs.dnf, budget)?,
        })
    }
}

/// A finite DNF integer relation interpreted as a map from domain to range.
///
/// Composition is intentionally absent until an exact projection/elimination
/// consumer exists; returning an over-approximation here would invalidate
/// dependence legality proofs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IntegerMap {
    dnf: FiniteDnf,
}

impl IntegerMap {
    pub fn new(
        space: PresburgerSpace,
        disjuncts: Vec<Conjunct>,
        budget: &mut ExactBudget,
    ) -> Result<Self, PresburgerError> {
        Ok(Self {
            dnf: FiniteDnf::new(space, disjuncts, budget)?,
        })
    }

    pub fn structurally_empty(space: PresburgerSpace) -> Self {
        Self {
            dnf: FiniteDnf::structurally_empty(space),
        }
    }

    pub fn universe(
        space: PresburgerSpace,
        budget: &mut ExactBudget,
    ) -> Result<Self, PresburgerError> {
        Ok(Self {
            dnf: FiniteDnf::universe(space, budget)?,
        })
    }

    pub const fn space(&self) -> PresburgerSpace {
        self.dnf.space
    }

    pub fn disjuncts(&self) -> &[Conjunct] {
        &self.dnf.disjuncts
    }

    pub fn union(&self, rhs: &Self, budget: &mut ExactBudget) -> Result<Self, PresburgerError> {
        Ok(Self {
            dnf: self.dnf.union(&rhs.dnf, budget)?,
        })
    }

    pub fn intersect(&self, rhs: &Self, budget: &mut ExactBudget) -> Result<Self, PresburgerError> {
        Ok(Self {
            dnf: self.dnf.intersect(&rhs.dnf, budget)?,
        })
    }
}

fn validate_local_remap(
    source_space: PresburgerSpace,
    target_space: PresburgerSpace,
    mapping: LocalRemap<'_>,
    budget: &mut ExactBudget,
) -> Result<(), PresburgerError> {
    require_compatible_visible_space(source_space, target_space)?;
    if let LocalRemap::Explicit(explicit) = mapping {
        if explicit.len() != source_space.local_dimensions {
            return Err(PresburgerError::InvalidLocalRemapLength {
                expected: source_space.local_dimensions,
                actual: explicit.len(),
            });
        }
    }

    let mut used_targets = [false; MAX_LOCAL_DIMENSIONS];
    for source_index in 0..source_space.local_dimensions {
        charge_representation_work(budget, 1)?;
        let target_index = mapping.target(source_index)?;
        target_space.validate(Variable::Local(target_index))?;
        if used_targets[target_index] {
            return Err(PresburgerError::DuplicateLocalRemapTarget {
                target: target_index,
            });
        }
        used_targets[target_index] = true;
    }
    Ok(())
}

fn normalize_equality(
    mut expression: LinearExpr,
    budget: &mut ExactBudget,
) -> Result<LinearExpr, PresburgerError> {
    let mut divisor = ExactInt::ZERO;
    divisor = divisor.gcd(&expression.constant, budget)?;
    for coefficient in expression.coefficients.values() {
        divisor = divisor.gcd(coefficient, budget)?;
        if divisor.is_one() {
            break;
        }
    }

    if !divisor.is_zero() && !divisor.is_one() {
        expression.constant = expression.constant.div_exact(&divisor, budget)?;
        for coefficient in expression.coefficients.values_mut() {
            *coefficient = coefficient.div_exact(&divisor, budget)?;
        }
    }

    let leading_sign = expression
        .coefficients
        .values()
        .next()
        .map_or(expression.constant.sign(), ExactInt::sign);
    if leading_sign == ExactSign::Negative {
        expression = expression.scale(&ExactInt::from(-1_i32), budget)?;
    }
    Ok(expression)
}

fn normalize_congruence(
    mut expression: LinearExpr,
    mut modulus: ExactInt,
    budget: &mut ExactBudget,
) -> Result<(LinearExpr, ExactInt, bool), PresburgerError> {
    // The variable-coefficient gcd is the largest factor that can divide the
    // variable contribution and modulus. The constant must also be divisible
    // by it; otherwise no integer assignment can satisfy this atom.
    charge_exact_clone(budget, &modulus)?;
    let mut divisor = modulus.clone();
    for coefficient in expression.coefficients.values() {
        divisor = divisor.gcd(coefficient, budget)?;
        if divisor.is_one() {
            break;
        }
    }
    let (_, constant_remainder) = expression.constant.div_rem_euclid(&divisor, budget)?;
    if !constant_remainder.is_zero() {
        return Ok((expression, modulus, true));
    }
    if !divisor.is_one() {
        modulus = modulus.div_exact(&divisor, budget)?;
        expression.constant = expression.constant.div_exact(&divisor, budget)?;
        for coefficient in expression.coefficients.values_mut() {
            *coefficient = coefficient.div_exact(&divisor, budget)?;
        }
    }

    if modulus.is_one() {
        return Ok((LinearExpr::zero(expression.space), modulus, false));
    }

    let (_, constant) = expression.constant.div_rem_euclid(&modulus, budget)?;
    expression.constant = constant;
    let coefficients = std::mem::take(&mut expression.coefficients);
    for (variable, coefficient) in coefficients {
        let (_, reduced) = coefficient.div_rem_euclid(&modulus, budget)?;
        if !reduced.is_zero() {
            expression.coefficients.insert(variable, reduced);
        }
    }
    Ok((expression, modulus, false))
}

fn validate_set_space(space: PresburgerSpace) -> Result<(), PresburgerError> {
    if space.range_dimensions == 0 {
        Ok(())
    } else {
        Err(PresburgerError::SetHasRangeDimensions {
            range_dimensions: space.range_dimensions,
        })
    }
}

fn require_same_space(
    expected: PresburgerSpace,
    actual: PresburgerSpace,
) -> Result<(), PresburgerError> {
    if expected == actual {
        Ok(())
    } else {
        Err(PresburgerError::SpaceMismatch { expected, actual })
    }
}

fn require_compatible_visible_space(
    expected: PresburgerSpace,
    actual: PresburgerSpace,
) -> Result<(), PresburgerError> {
    if expected.id == actual.id
        && expected.domain_dimensions == actual.domain_dimensions
        && expected.range_dimensions == actual.range_dimensions
        && expected.symbol_dimensions == actual.symbol_dimensions
    {
        Ok(())
    } else {
        Err(PresburgerError::SpaceMismatch { expected, actual })
    }
}

fn enforce_representation_limit(
    kind: &'static str,
    requested: usize,
    limit: usize,
) -> Result<(), PresburgerError> {
    if requested <= limit {
        Ok(())
    } else {
        Err(PresburgerError::RepresentationLimitExceeded {
            kind,
            requested,
            limit,
        })
    }
}

fn checked_increment(value: usize, operation: &'static str) -> Result<usize, PresburgerError> {
    value
        .checked_add(1)
        .ok_or(PresburgerError::RepresentationSizeOverflow { operation })
}

fn charge_exact_clone(budget: &mut ExactBudget, value: &ExactInt) -> Result<(), PresburgerError> {
    charge_representation_work(budget, value.limb_len().max(1))
}

fn charge_representation_work(
    budget: &mut ExactBudget,
    amount: usize,
) -> Result<(), PresburgerError> {
    let amount =
        u64::try_from(amount).map_err(|_| PresburgerError::RepresentationSizeOverflow {
            operation: "solver work budget",
        })?;
    budget.consume(amount)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const SET_SPACE_ID: SpaceId = SpaceId::new(7);
    const MAP_SPACE_ID: SpaceId = SpaceId::new(11);

    fn budget() -> ExactBudget {
        ExactBudget::new(10_000_000)
    }

    fn set_space() -> Result<PresburgerSpace, PresburgerError> {
        PresburgerSpace::set(SET_SPACE_ID, 2, 1, 1)
    }

    #[test]
    fn spaces_validate_each_dimension_kind() -> Result<(), PresburgerError> {
        let space = PresburgerSpace::new(SET_SPACE_ID, 2, 1, 1, 1)?;
        assert_eq!(space.total_dimensions(), 5);
        assert!(space.contains(Variable::Domain(1)));
        assert!(space.contains(Variable::Range(0)));
        assert!(space.contains(Variable::Symbol(0)));
        assert!(space.contains(Variable::Local(0)));
        assert_eq!(
            space.validate(Variable::Domain(2)),
            Err(PresburgerError::VariableOutsideSpace {
                variable: Variable::Domain(2),
                space,
            })
        );

        let mut budget = budget();
        assert_eq!(
            LinearExpr::new(
                space,
                ExactInt::ZERO,
                [(Variable::Symbol(1), ExactInt::ONE)],
                &mut budget,
            ),
            Err(PresburgerError::VariableOutsideSpace {
                variable: Variable::Symbol(1),
                space,
            })
        );
        Ok(())
    }

    #[test]
    fn linear_arithmetic_eliminates_zero_terms_and_substitutes() -> Result<(), PresburgerError> {
        let space = set_space()?;
        let mut budget = budget();
        let expression = LinearExpr::new(
            space,
            ExactInt::from(7_i32),
            [
                (Variable::Domain(0), ExactInt::from(3_i32)),
                (Variable::Domain(0), ExactInt::from(-3_i32)),
                (Variable::Domain(1), ExactInt::from(2_i32)),
            ],
            &mut budget,
        )?;
        assert_eq!(expression.term_count(), 1);
        assert_eq!(expression.coefficient(Variable::Domain(0)), None);

        let replacement = LinearExpr::new(
            space,
            ExactInt::from(5_i32),
            [(Variable::Symbol(0), ExactInt::ONE)],
            &mut budget,
        )?;
        let substituted = expression.substitute(Variable::Domain(1), &replacement, &mut budget)?;
        assert_eq!(substituted.constant_term().to_i128(), Some(17));
        assert_eq!(
            substituted
                .coefficient(Variable::Symbol(0))
                .and_then(ExactInt::to_i128),
            Some(2)
        );
        assert_eq!(substituted.coefficient(Variable::Domain(1)), None);
        Ok(())
    }

    #[test]
    fn equality_is_primitive_and_has_canonical_sign() -> Result<(), PresburgerError> {
        let space = set_space()?;
        let mut budget = budget();
        let expression = LinearExpr::new(
            space,
            ExactInt::from(-3_i32),
            [
                (Variable::Domain(0), ExactInt::from(-6_i32)),
                (Variable::Domain(1), ExactInt::from(9_i32)),
            ],
            &mut budget,
        )?;
        let constraint = Constraint::eq_zero(expression, &mut budget)?;
        let NormalizedConstraintRef::EqZero(expression) = constraint.normalized() else {
            return Err(PresburgerError::RepresentationSizeOverflow {
                operation: "test equality kind",
            });
        };
        assert_eq!(expression.constant_term().to_i128(), Some(1));
        assert_eq!(
            expression
                .coefficient(Variable::Domain(0))
                .and_then(ExactInt::to_i128),
            Some(2)
        );
        assert_eq!(
            expression
                .coefficient(Variable::Domain(1))
                .and_then(ExactInt::to_i128),
            Some(-3)
        );
        Ok(())
    }

    #[test]
    fn congruence_divides_gcd_and_reduces_coefficients() -> Result<(), PresburgerError> {
        let space = set_space()?;
        let mut budget = budget();
        let expression = LinearExpr::new(
            space,
            ExactInt::from(3_i32),
            [(Variable::Domain(0), ExactInt::from(-12_i32))],
            &mut budget,
        )?;
        let constraint = Constraint::congruence(expression, ExactInt::from(9_i32), &mut budget)?;
        let NormalizedConstraintRef::Congruence {
            expression,
            modulus,
        } = constraint.normalized()
        else {
            return Err(PresburgerError::RepresentationSizeOverflow {
                operation: "test congruence kind",
            });
        };
        assert_eq!(modulus.to_i128(), Some(3));
        assert_eq!(expression.constant_term().to_i128(), Some(1));
        assert_eq!(
            expression
                .coefficient(Variable::Domain(0))
                .and_then(ExactInt::to_i128),
            Some(2)
        );

        let zero = LinearExpr::zero(space);
        assert!(matches!(
            Constraint::congruence(zero, ExactInt::ZERO, &mut budget),
            Err(PresburgerError::NonPositiveModulus { .. })
        ));

        let impossible = LinearExpr::new(
            space,
            ExactInt::ONE,
            [(Variable::Domain(0), ExactInt::from(2_i32))],
            &mut budget,
        )?;
        let impossible = Constraint::congruence(impossible, ExactInt::from(4_i32), &mut budget)?;
        assert!(matches!(
            impossible.normalized(),
            NormalizedConstraintRef::Contradiction
        ));
        assert!(Conjunct::new(space, vec![impossible], &mut budget)?.is_structurally_false());
        Ok(())
    }

    #[test]
    fn conjunct_folds_constant_truth_and_contradiction() -> Result<(), PresburgerError> {
        let space = set_space()?;
        let mut budget = budget();
        let true_atom = Constraint::le_zero(
            LinearExpr::from_constant(space, ExactInt::from(-1_i32)),
            &mut budget,
        )?;
        let true_conjunct = Conjunct::new(space, vec![true_atom], &mut budget)?;
        assert!(true_conjunct.is_true());

        let false_atom = Constraint::eq_zero(
            LinearExpr::from_constant(space, ExactInt::from(7_i32)),
            &mut budget,
        )?;
        let false_conjunct = Conjunct::new(space, vec![false_atom], &mut budget)?;
        assert!(false_conjunct.is_structurally_false());

        let set = IntegerSet::new(space, vec![false_conjunct], &mut budget)?;
        assert!(set.disjuncts().is_empty());
        Ok(())
    }

    #[test]
    fn finite_dnf_union_and_intersection_preserve_structure() -> Result<(), PresburgerError> {
        let space = set_space()?;
        let mut budget = budget();
        let lhs_expr = LinearExpr::from_variable(space, Variable::Domain(0), &mut budget)?;
        let rhs_expr = LinearExpr::from_variable(space, Variable::Domain(1), &mut budget)?;
        let lhs_atom = Constraint::le_zero(lhs_expr, &mut budget)?;
        let rhs_atom = Constraint::le_zero(rhs_expr, &mut budget)?;
        let lhs_conjunct = Conjunct::new(space, vec![lhs_atom], &mut budget)?;
        let rhs_conjunct = Conjunct::new(space, vec![rhs_atom], &mut budget)?;
        let lhs = IntegerSet::new(space, vec![lhs_conjunct], &mut budget)?;
        let rhs = IntegerSet::new(space, vec![rhs_conjunct], &mut budget)?;

        let union = lhs.union(&rhs, &mut budget)?;
        assert_eq!(union.disjuncts().len(), 2);
        let intersection = lhs.intersect(&rhs, &mut budget)?;
        assert_eq!(intersection.disjuncts().len(), 1);
        assert_eq!(intersection.disjuncts()[0].constraints().len(), 2);

        let universe = IntegerSet::universe(space, &mut budget)?;
        assert!(universe.union(&lhs, &mut budget)?.disjuncts()[0].is_true());
        Ok(())
    }

    #[test]
    fn integer_maps_validate_range_space_and_combine() -> Result<(), PresburgerError> {
        let map_space = PresburgerSpace::new(MAP_SPACE_ID, 1, 1, 0, 0)?;
        let mut budget = budget();
        let relation = LinearExpr::new(
            map_space,
            ExactInt::ZERO,
            [
                (Variable::Domain(0), ExactInt::ONE),
                (Variable::Range(0), ExactInt::from(-1_i32)),
            ],
            &mut budget,
        )?;
        let graph = Conjunct::new(
            map_space,
            vec![Constraint::eq_zero(relation, &mut budget)?],
            &mut budget,
        )?;
        let map = IntegerMap::new(map_space, vec![graph], &mut budget)?;
        assert_eq!(map.space(), map_space);
        assert_eq!(map.union(&map, &mut budget)?.disjuncts().len(), 2);
        assert_eq!(map.intersect(&map, &mut budget)?.disjuncts().len(), 1);

        assert_eq!(
            IntegerSet::universe(map_space, &mut budget),
            Err(PresburgerError::SetHasRangeDimensions {
                range_dimensions: 1,
            })
        );
        Ok(())
    }

    #[test]
    fn normalization_remains_exact_beyond_i128() -> Result<(), PresburgerError> {
        let space = set_space()?;
        let mut budget = budget();
        let beyond_i128 = ExactInt::from(i128::MAX).add(&ExactInt::ONE, &mut budget)?;
        let coefficient = beyond_i128.mul(&ExactInt::from(-6_i32), &mut budget)?;
        let constant = beyond_i128.mul(&ExactInt::from(-3_i32), &mut budget)?;
        let expression = LinearExpr::new(
            space,
            constant,
            [(Variable::Domain(0), coefficient)],
            &mut budget,
        )?;
        assert!(expression.max_bit_width() > 128);

        let constraint = Constraint::eq_zero(expression, &mut budget)?;
        let NormalizedConstraintRef::EqZero(expression) = constraint.normalized() else {
            return Err(PresburgerError::RepresentationSizeOverflow {
                operation: "test large equality kind",
            });
        };
        assert_eq!(expression.constant_term().to_i128(), Some(1));
        assert_eq!(
            expression
                .coefficient(Variable::Domain(0))
                .and_then(ExactInt::to_i128),
            Some(2)
        );
        Ok(())
    }

    #[test]
    fn arithmetic_and_representation_work_obey_budget() -> Result<(), PresburgerError> {
        let space = set_space()?;
        let lhs = LinearExpr::from_constant(space, ExactInt::ONE);
        let rhs = LinearExpr::from_constant(space, ExactInt::ONE);
        let mut exhausted = ExactBudget::new(0);
        assert!(matches!(
            lhs.add(&rhs, &mut exhausted),
            Err(PresburgerError::Exact(ExactError::BudgetExceeded { .. }))
        ));

        let mut exhausted = ExactBudget::new(0);
        assert!(matches!(
            IntegerSet::new(space, vec![Conjunct::true_conjunct(space)], &mut exhausted,),
            Err(PresburgerError::Exact(ExactError::BudgetExceeded { .. }))
        ));
        Ok(())
    }

    #[test]
    fn schema_identity_rejects_same_shape_relations() -> Result<(), PresburgerError> {
        let lhs_space = PresburgerSpace::set(SpaceId::new(101), 1, 0, 0)?;
        let rhs_space = PresburgerSpace::set(SpaceId::new(102), 1, 0, 0)?;
        let mut budget = budget();
        let lhs = LinearExpr::from_variable(lhs_space, Variable::Domain(0), &mut budget)?;
        let rhs = LinearExpr::from_variable(rhs_space, Variable::Domain(0), &mut budget)?;
        assert!(matches!(
            lhs.add(&rhs, &mut budget),
            Err(PresburgerError::SpaceMismatch { .. })
        ));

        let lhs_set = IntegerSet::structurally_empty(lhs_space)?;
        let rhs_set = IntegerSet::structurally_empty(rhs_space)?;
        assert!(matches!(
            lhs_set.union(&rhs_set, &mut budget),
            Err(PresburgerError::SpaceMismatch { .. })
        ));
        assert!(matches!(
            lhs_set.intersect(&rhs_set, &mut budget),
            Err(PresburgerError::SpaceMismatch { .. })
        ));
        Ok(())
    }

    #[test]
    fn intersection_alpha_renames_independent_existential_locals() -> Result<(), PresburgerError> {
        let space = PresburgerSpace::set(SpaceId::new(201), 0, 0, 1)?;
        let mut budget = budget();
        let lhs_expression = LinearExpr::new(
            space,
            ExactInt::ZERO,
            [(Variable::Local(0), ExactInt::ONE)],
            &mut budget,
        )?;
        let rhs_expression = LinearExpr::new(
            space,
            ExactInt::from(-1_i32),
            [(Variable::Local(0), ExactInt::ONE)],
            &mut budget,
        )?;
        let lhs_atom = Constraint::eq_zero(lhs_expression, &mut budget)?;
        let rhs_atom = Constraint::eq_zero(rhs_expression, &mut budget)?;
        let lhs_conjunct = Conjunct::new(space, vec![lhs_atom], &mut budget)?;
        let rhs_conjunct = Conjunct::new(space, vec![rhs_atom], &mut budget)?;
        let lhs = IntegerSet::new(space, vec![lhs_conjunct], &mut budget)?;
        let rhs = IntegerSet::new(space, vec![rhs_conjunct], &mut budget)?;

        let intersection = lhs.intersect(&rhs, &mut budget)?;
        assert_eq!(intersection.space().local_dimensions(), 2);
        assert_eq!(intersection.disjuncts().len(), 1);
        let conjunction = &intersection.disjuncts()[0];
        assert!(!conjunction.is_structurally_false());
        assert_eq!(conjunction.constraints().len(), 2);
        assert_eq!(
            conjunction.constraints()[0]
                .expression()
                .coefficient(Variable::Local(0))
                .and_then(ExactInt::to_i128),
            Some(1)
        );
        assert_eq!(
            conjunction.constraints()[1]
                .expression()
                .coefficient(Variable::Local(1))
                .and_then(ExactInt::to_i128),
            Some(1)
        );
        assert_eq!(
            conjunction.constraints()[1]
                .expression()
                .coefficient(Variable::Local(0)),
            None
        );
        Ok(())
    }

    #[test]
    fn union_lifts_different_local_counts_per_disjunct() -> Result<(), PresburgerError> {
        let one_local = PresburgerSpace::set(SpaceId::new(301), 0, 0, 1)?;
        let two_locals = one_local.with_local_dimensions(2)?;
        let mut budget = budget();
        let lhs_expression = LinearExpr::new(
            one_local,
            ExactInt::ZERO,
            [(Variable::Local(0), ExactInt::ONE)],
            &mut budget,
        )?;
        let rhs_expression = LinearExpr::new(
            two_locals,
            ExactInt::ZERO,
            [(Variable::Local(1), ExactInt::ONE)],
            &mut budget,
        )?;
        let lhs_atom = Constraint::eq_zero(lhs_expression, &mut budget)?;
        let rhs_atom = Constraint::eq_zero(rhs_expression, &mut budget)?;
        let lhs_conjunct = Conjunct::new(one_local, vec![lhs_atom], &mut budget)?;
        let rhs_conjunct = Conjunct::new(two_locals, vec![rhs_atom], &mut budget)?;
        let lhs = IntegerSet::new(one_local, vec![lhs_conjunct], &mut budget)?;
        let rhs = IntegerSet::new(two_locals, vec![rhs_conjunct], &mut budget)?;

        let union = lhs.union(&rhs, &mut budget)?;
        assert_eq!(union.space(), two_locals);
        assert_eq!(union.disjuncts().len(), 2);
        assert!(
            union
                .disjuncts()
                .iter()
                .all(|conjunct| conjunct.space() == two_locals)
        );
        assert_eq!(
            union.disjuncts()[0].constraints()[0]
                .expression()
                .coefficient(Variable::Local(0))
                .and_then(ExactInt::to_i128),
            Some(1)
        );
        assert_eq!(
            union.disjuncts()[1].constraints()[0]
                .expression()
                .coefficient(Variable::Local(1))
                .and_then(ExactInt::to_i128),
            Some(1)
        );
        Ok(())
    }

    #[test]
    fn term_building_charges_zero_budget_before_canonicalization() -> Result<(), PresburgerError> {
        let space = PresburgerSpace::set(SpaceId::new(401), 1, 0, 0)?;
        let mut exhausted = ExactBudget::new(0);
        assert!(matches!(
            LinearExpr::new(
                space,
                ExactInt::ZERO,
                [(Variable::Domain(0), ExactInt::ONE)],
                &mut exhausted,
            ),
            Err(PresburgerError::Exact(ExactError::BudgetExceeded { .. }))
        ));

        let mut exhausted = ExactBudget::new(0);
        assert!(matches!(
            LinearExpr::new(
                space,
                ExactInt::ZERO,
                [(Variable::Domain(0), ExactInt::ZERO)],
                &mut exhausted,
            ),
            Err(PresburgerError::Exact(ExactError::BudgetExceeded { .. }))
        ));
        Ok(())
    }

    #[test]
    fn local_remap_rejects_out_of_range_and_duplicate_targets() -> Result<(), PresburgerError> {
        let source = PresburgerSpace::set(SpaceId::new(501), 0, 0, 2)?;
        let mut budget = budget();
        let expression = LinearExpr::new(
            source,
            ExactInt::ZERO,
            [(Variable::Local(0), ExactInt::ONE)],
            &mut budget,
        )?;
        assert!(matches!(
            expression.remap_locals(source, &[0, 2], &mut budget),
            Err(PresburgerError::VariableOutsideSpace {
                variable: Variable::Local(2),
                ..
            })
        ));
        assert_eq!(
            expression.remap_locals(source, &[0, 0], &mut budget),
            Err(PresburgerError::DuplicateLocalRemapTarget { target: 0 })
        );
        assert!(matches!(
            PresburgerSpace::set(
                SpaceId::new(502),
                0,
                0,
                MAX_LOCAL_DIMENSIONS.saturating_add(1),
            ),
            Err(PresburgerError::RepresentationLimitExceeded { .. })
        ));
        Ok(())
    }

    #[test]
    fn local_permutation_restores_equality_sign_normal_form() -> Result<(), PresburgerError> {
        let space = PresburgerSpace::set(SpaceId::new(551), 0, 0, 2)?;
        let mut budget = budget();
        let expression = LinearExpr::new(
            space,
            ExactInt::ZERO,
            [
                (Variable::Local(0), ExactInt::ONE),
                (Variable::Local(1), ExactInt::from(-1_i32)),
            ],
            &mut budget,
        )?;
        let equality = Constraint::eq_zero(expression, &mut budget)?;

        let permuted = equality.remap_locals(space, &[1, 0], &mut budget)?;
        let NormalizedConstraintRef::EqZero(expression) = permuted.normalized() else {
            return Err(PresburgerError::RepresentationSizeOverflow {
                operation: "test remapped equality kind",
            });
        };
        assert_eq!(
            expression
                .coefficient(Variable::Local(0))
                .and_then(ExactInt::to_i128),
            Some(1)
        );
        assert_eq!(
            expression
                .coefficient(Variable::Local(1))
                .and_then(ExactInt::to_i128),
            Some(-1)
        );
        Ok(())
    }

    #[test]
    fn representation_hard_caps_precede_expensive_construction() -> Result<(), PresburgerError> {
        let space = PresburgerSpace::set(SpaceId::new(601), 1, 0, 0)?;
        let mut budget = budget();
        let too_many_terms =
            (0..=MAX_PRESBURGER_TERMS).map(|_| (Variable::Domain(0), ExactInt::ZERO));
        assert!(matches!(
            LinearExpr::new(space, ExactInt::ZERO, too_many_terms, &mut budget),
            Err(PresburgerError::RepresentationLimitExceeded {
                kind: "linear expression input terms",
                ..
            })
        ));

        let atom = Constraint::le_zero(LinearExpr::zero(space), &mut budget)?;
        assert!(matches!(
            Conjunct::new(
                space,
                vec![atom; MAX_CONJUNCT_CONSTRAINTS.saturating_add(1)],
                &mut budget,
            ),
            Err(PresburgerError::RepresentationLimitExceeded {
                kind: "constraints per conjunct",
                ..
            })
        ));

        let alternatives =
            vec![Conjunct::true_conjunct(space); MAX_DNF_DISJUNCTS.saturating_add(1)];
        assert!(matches!(
            IntegerSet::new(space, alternatives, &mut budget),
            Err(PresburgerError::RepresentationLimitExceeded {
                kind: "DNF disjuncts",
                ..
            })
        ));
        Ok(())
    }
}
