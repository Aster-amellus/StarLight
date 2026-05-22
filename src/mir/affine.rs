use crate::mir::LocalId;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AffineVar {
    Dim(u32),
    Symbol(LocalId),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AffineExpr {
    pub terms: Vec<(AffineVar, i64)>,
    pub constant: i64,
}

impl AffineExpr {
    pub fn zero() -> Self {
        Self {
            terms: Vec::new(),
            constant: 0,
        }
    }

    pub fn constant(value: i64) -> Self {
        Self {
            terms: Vec::new(),
            constant: value,
        }
    }

    pub fn var(var: AffineVar) -> Self {
        Self {
            terms: vec![(var, 1)],
            constant: 0,
        }
    }

    pub fn add(&self, rhs: &Self) -> Self {
        let mut out = Self {
            terms: self.terms.clone(),
            constant: self.constant + rhs.constant,
        };
        out.terms.extend(rhs.terms.iter().copied());
        out.canonicalize();
        out
    }

    pub fn sub(&self, rhs: &Self) -> Self {
        self.add(&rhs.mul_const(-1))
    }

    pub fn mul_const(&self, factor: i64) -> Self {
        if factor == 0 {
            return Self::zero();
        }
        let mut out = Self {
            terms: self
                .terms
                .iter()
                .map(|(var, coeff)| (*var, coeff * factor))
                .collect(),
            constant: self.constant * factor,
        };
        out.canonicalize();
        out
    }

    pub fn is_constant(&self) -> bool {
        self.terms.is_empty()
    }

    pub fn coefficient(&self, var: AffineVar) -> i64 {
        self.terms
            .iter()
            .find_map(|(term_var, coeff)| (*term_var == var).then_some(*coeff))
            .unwrap_or(0)
    }

    fn canonicalize(&mut self) {
        self.terms.sort_by_key(|(var, _)| affine_var_key(*var));
        let mut compact = Vec::new();
        for (var, coeff) in self.terms.drain(..) {
            if coeff == 0 {
                continue;
            }
            match compact.last_mut() {
                Some((last_var, last_coeff)) if *last_var == var => {
                    *last_coeff += coeff;
                    if *last_coeff == 0 {
                        compact.pop();
                    }
                }
                _ => compact.push((var, coeff)),
            }
        }
        self.terms = compact;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AffineConstraintKind {
    Le,
    Lt,
    Ge,
    Gt,
    Eq,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AffineConstraint {
    pub lhs: AffineExpr,
    pub kind: AffineConstraintKind,
    pub rhs: AffineExpr,
}

impl AffineConstraint {
    pub fn new(lhs: AffineExpr, kind: AffineConstraintKind, rhs: AffineExpr) -> Self {
        Self { lhs, kind, rhs }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IntegerSet {
    pub dims: Vec<AffineVar>,
    pub symbols: Vec<AffineVar>,
    pub constraints: Vec<AffineConstraint>,
}

impl IntegerSet {
    pub fn new(dims: Vec<AffineVar>, symbols: Vec<AffineVar>) -> Self {
        Self {
            dims,
            symbols,
            constraints: Vec::new(),
        }
    }

    pub fn push_constraint(&mut self, constraint: AffineConstraint) {
        self.constraints.push(constraint);
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AffineMap {
    pub inputs: Vec<AffineVar>,
    pub outputs: Vec<AffineExpr>,
}

impl AffineMap {
    pub fn new(inputs: Vec<AffineVar>, outputs: Vec<AffineExpr>) -> Self {
        Self { inputs, outputs }
    }
}

fn affine_var_key(var: AffineVar) -> (u8, u32) {
    match var {
        AffineVar::Dim(index) => (0, index),
        AffineVar::Symbol(local) => (1, local.raw()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonicalizes_like_terms() {
        let local = LocalId::from_raw(3);
        let expr = AffineExpr::var(AffineVar::Symbol(local))
            .add(&AffineExpr::constant(7))
            .add(&AffineExpr::var(AffineVar::Dim(0)).mul_const(2))
            .sub(&AffineExpr::var(AffineVar::Symbol(local)));

        assert_eq!(expr.constant, 7);
        assert_eq!(expr.coefficient(AffineVar::Dim(0)), 2);
        assert_eq!(expr.coefficient(AffineVar::Symbol(local)), 0);
        assert_eq!(expr.terms.len(), 1);
    }
}
