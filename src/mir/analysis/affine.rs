use std::collections::BTreeMap;

use crate::mir::LocalId;

/// Integer affine expression of the form `constant + Σ coeff(local) * local`.
///
/// The expression is a fact object for legality analyses, not a rewrite by
/// itself. Arithmetic overflow is therefore tracked explicitly so later loop
/// transforms can reject the candidate instead of silently trusting a wrapped
/// coefficient.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AffineExpr {
    constant: i64,
    terms: BTreeMap<LocalId, i64>,
    overflowed: bool,
}

impl AffineExpr {
    pub fn constant(value: i64) -> Self {
        Self {
            constant: value,
            terms: BTreeMap::new(),
            overflowed: false,
        }
    }

    pub fn term(local: LocalId, coeff: i64) -> Self {
        let mut out = Self::constant(0);
        out.add_term(local, coeff);
        out
    }

    pub fn zero() -> Self {
        Self::constant(0)
    }

    pub fn constant_value(&self) -> i64 {
        self.constant
    }

    pub fn coeff(&self, local: LocalId) -> i64 {
        self.terms.get(&local).copied().unwrap_or(0)
    }

    pub fn locals(&self) -> Vec<LocalId> {
        self.terms.keys().copied().collect()
    }

    pub fn is_constant(&self) -> bool {
        self.terms.is_empty()
    }

    pub fn overflowed(&self) -> bool {
        self.overflowed
    }

    pub fn add(mut self, rhs: Self) -> Self {
        self.overflowed |= rhs.overflowed;
        self.constant = match self.constant.checked_add(rhs.constant) {
            Some(value) => value,
            None => {
                self.overflowed = true;
                0
            }
        };
        for (local, coeff) in rhs.terms {
            self.add_term(local, coeff);
        }
        self
    }

    pub fn sub(self, rhs: Self) -> Self {
        self.add(rhs.scale(-1))
    }

    pub fn scale(mut self, factor: i64) -> Self {
        if factor == 0 {
            return Self::zero();
        }
        self.constant = match self.constant.checked_mul(factor) {
            Some(value) => value,
            None => {
                self.overflowed = true;
                0
            }
        };
        for coeff in self.terms.values_mut() {
            *coeff = match coeff.checked_mul(factor) {
                Some(value) => value,
                None => {
                    self.overflowed = true;
                    0
                }
            };
        }
        self.terms.retain(|_, coeff| *coeff != 0);
        self
    }

    fn add_term(&mut self, local: LocalId, coeff: i64) {
        if coeff == 0 {
            return;
        }
        let entry = self.terms.entry(local).or_insert(0);
        *entry = match entry.checked_add(coeff) {
            Some(value) => value,
            None => {
                self.overflowed = true;
                0
            }
        };
        if *entry == 0 {
            self.terms.remove(&local);
        }
    }
}
