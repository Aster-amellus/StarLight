use std::cmp::Ordering;

use super::exact_int::{ExactBudget, ExactError, ExactInt, ExactSign};

/// A canonical rational backed by bounded exact integers.
///
/// The denominator is always positive, the numerator and denominator are
/// coprime, and zero is represented uniquely as `0 / 1`. Arithmetic is
/// explicitly budgeted because these values feed compile-time Presburger
/// solving rather than runtime computation.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ExactRational {
    numerator: ExactInt,
    denominator: ExactInt,
}

impl ExactRational {
    pub fn from_integer(numerator: ExactInt) -> Self {
        Self {
            numerator,
            denominator: ExactInt::ONE,
        }
    }

    pub fn new(
        mut numerator: ExactInt,
        mut denominator: ExactInt,
        budget: &mut ExactBudget,
    ) -> Result<Self, ExactError> {
        if denominator.is_zero() {
            return Err(ExactError::DivisionByZero);
        }
        if numerator.is_zero() {
            return Ok(Self::from_integer(ExactInt::ZERO));
        }

        if denominator.sign() == ExactSign::Negative {
            numerator = numerator.neg(budget)?;
            denominator = denominator.neg(budget)?;
        }

        let divisor = numerator.gcd(&denominator, budget)?;
        if !divisor.is_one() {
            numerator = numerator.div_exact(&divisor, budget)?;
            denominator = denominator.div_exact(&divisor, budget)?;
        }

        Ok(Self {
            numerator,
            denominator,
        })
    }

    pub const fn numerator(&self) -> &ExactInt {
        &self.numerator
    }

    pub const fn denominator(&self) -> &ExactInt {
        &self.denominator
    }

    pub const fn sign(&self) -> ExactSign {
        self.numerator.sign()
    }

    pub const fn is_zero(&self) -> bool {
        self.numerator.is_zero()
    }

    pub const fn is_integer(&self) -> bool {
        self.denominator.is_one()
    }

    pub fn neg(&self, budget: &mut ExactBudget) -> Result<Self, ExactError> {
        Ok(Self {
            numerator: self.numerator.neg(budget)?,
            denominator: clone_budgeted(&self.denominator, budget)?,
        })
    }

    pub fn add(&self, rhs: &Self, budget: &mut ExactBudget) -> Result<Self, ExactError> {
        self.add_or_sub(rhs, false, budget)
    }

    pub fn sub(&self, rhs: &Self, budget: &mut ExactBudget) -> Result<Self, ExactError> {
        self.add_or_sub(rhs, true, budget)
    }

    pub fn mul(&self, rhs: &Self, budget: &mut ExactBudget) -> Result<Self, ExactError> {
        if self.is_zero() || rhs.is_zero() {
            return Ok(Self::from_integer(ExactInt::ZERO));
        }

        // PERF: Cancel both diagonals before multiplication. Besides reducing
        // limb work, this avoids rejecting a representable result because an
        // unreduced intermediate exceeded the exact-integer limb bound.
        let lhs_cancel = self.numerator.gcd(&rhs.denominator, budget)?;
        let rhs_cancel = rhs.numerator.gcd(&self.denominator, budget)?;
        let lhs_numerator = divide_if_needed(&self.numerator, &lhs_cancel, budget)?;
        let rhs_numerator = divide_if_needed(&rhs.numerator, &rhs_cancel, budget)?;
        let lhs_denominator = divide_if_needed(&self.denominator, &rhs_cancel, budget)?;
        let rhs_denominator = divide_if_needed(&rhs.denominator, &lhs_cancel, budget)?;

        Ok(Self {
            numerator: lhs_numerator.mul(&rhs_numerator, budget)?,
            denominator: lhs_denominator.mul(&rhs_denominator, budget)?,
        })
    }

    pub fn div(&self, rhs: &Self, budget: &mut ExactBudget) -> Result<Self, ExactError> {
        if rhs.is_zero() {
            return Err(ExactError::DivisionByZero);
        }
        if self.is_zero() {
            return Ok(Self::from_integer(ExactInt::ZERO));
        }

        // PERF: Divide by c/d as multiplication by d/c, cancelling before
        // either product is formed. The divisor's sign is moved to the
        // numerator so the positive-denominator invariant stays structural.
        let numerator_cancel = self.numerator.gcd(&rhs.numerator, budget)?;
        let denominator_cancel = rhs.denominator.gcd(&self.denominator, budget)?;
        let lhs_numerator = divide_if_needed(&self.numerator, &numerator_cancel, budget)?;
        let rhs_numerator = divide_if_needed(&rhs.numerator, &numerator_cancel, budget)?;
        let lhs_denominator = divide_if_needed(&self.denominator, &denominator_cancel, budget)?;
        let rhs_denominator = divide_if_needed(&rhs.denominator, &denominator_cancel, budget)?;

        let mut numerator = lhs_numerator.mul(&rhs_denominator, budget)?;
        if rhs_numerator.sign() == ExactSign::Negative {
            numerator = numerator.neg(budget)?;
        }
        let rhs_numerator = rhs_numerator.abs(budget)?;

        Ok(Self {
            numerator,
            denominator: lhs_denominator.mul(&rhs_numerator, budget)?,
        })
    }

    /// Compares canonical rationals while charging deterministic solver work.
    pub fn compare(&self, rhs: &Self, budget: &mut ExactBudget) -> Result<Ordering, ExactError> {
        // Charge even the sign-only fast path so a caller cannot bypass its
        // solver budget with a large number of trivially ordered constraints.
        budget.consume(1)?;
        let sign_order = self.sign().cmp(&rhs.sign());
        if sign_order != Ordering::Equal {
            return Ok(sign_order);
        }
        if self.is_zero() {
            return Ok(Ordering::Equal);
        }

        let lhs_numerator = self.numerator.abs(budget)?;
        let rhs_numerator = rhs.numerator.abs(budget)?;
        // Charge the owned denominator copies before entering the continued-
        // fraction loop. Otherwise an exhausted solver budget could still copy
        // two maximum-width coefficients before the first division rejects.
        let lhs_denominator = clone_budgeted(&self.denominator, budget)?;
        let rhs_denominator = clone_budgeted(&rhs.denominator, budget)?;
        let magnitude_order = compare_positive_ratios(
            lhs_numerator,
            lhs_denominator,
            rhs_numerator,
            rhs_denominator,
            budget,
        )?;
        if self.sign() == ExactSign::Negative {
            Ok(magnitude_order.reverse())
        } else {
            Ok(magnitude_order)
        }
    }

    pub fn floor(&self, budget: &mut ExactBudget) -> Result<ExactInt, ExactError> {
        let (quotient, _) = self.numerator.div_rem_euclid(&self.denominator, budget)?;
        Ok(quotient)
    }

    pub fn ceil(&self, budget: &mut ExactBudget) -> Result<ExactInt, ExactError> {
        let (quotient, remainder) = self.numerator.div_rem_euclid(&self.denominator, budget)?;
        if remainder.is_zero() {
            Ok(quotient)
        } else {
            quotient.add(&ExactInt::ONE, budget)
        }
    }

    fn add_or_sub(
        &self,
        rhs: &Self,
        subtract_rhs: bool,
        budget: &mut ExactBudget,
    ) -> Result<Self, ExactError> {
        // PERF: Let g = gcd(b, d). Form a*(d/g) +/- c*(b/g), then cancel the
        // resulting numerator against g before constructing the denominator.
        // This canonical algorithm keeps both products smaller than naive
        // cross multiplication.
        let common = self.denominator.gcd(&rhs.denominator, budget)?;
        let lhs_scale = divide_if_needed(&rhs.denominator, &common, budget)?;
        let rhs_scale = divide_if_needed(&self.denominator, &common, budget)?;
        let lhs_numerator = self.numerator.mul(&lhs_scale, budget)?;
        let rhs_numerator = rhs.numerator.mul(&rhs_scale, budget)?;
        let combined = if subtract_rhs {
            lhs_numerator.sub(&rhs_numerator, budget)?
        } else {
            lhs_numerator.add(&rhs_numerator, budget)?
        };
        if combined.is_zero() {
            return Ok(Self::from_integer(ExactInt::ZERO));
        }

        let residual_cancel = combined.gcd(&common, budget)?;
        let numerator = divide_if_needed(&combined, &residual_cancel, budget)?;
        let rhs_denominator = divide_if_needed(&rhs.denominator, &residual_cancel, budget)?;
        let denominator = rhs_scale.mul(&rhs_denominator, budget)?;
        Ok(Self {
            numerator,
            denominator,
        })
    }
}

fn divide_if_needed(
    value: &ExactInt,
    divisor: &ExactInt,
    budget: &mut ExactBudget,
) -> Result<ExactInt, ExactError> {
    if divisor.is_one() {
        clone_budgeted(value, budget)
    } else {
        value.div_exact(divisor, budget)
    }
}

/// Clones an exact integer while preserving the solver's pre-charge contract.
fn clone_budgeted(value: &ExactInt, budget: &mut ExactBudget) -> Result<ExactInt, ExactError> {
    let work_units = u64::try_from(value.limb_len().max(1)).map_or(u64::MAX, |value| value);
    // PERF: A coefficient clone is linear in its limb count. Charge before the
    // allocation/copy so a rejected system cannot perform hidden post-budget
    // work by repeatedly taking rational fast paths.
    budget.consume(work_units)?;
    Ok(value.clone())
}

/// Compares two strictly positive fractions without cross multiplication.
///
/// PERF: Repeated Euclidean division compares their continued fractions.
/// Swapping each non-zero remainder into the denominator reverses the next
/// comparison, tracked by `reverse`. No temporary can be wider than an input.
fn compare_positive_ratios(
    mut lhs_numerator: ExactInt,
    mut lhs_denominator: ExactInt,
    mut rhs_numerator: ExactInt,
    mut rhs_denominator: ExactInt,
    budget: &mut ExactBudget,
) -> Result<Ordering, ExactError> {
    let mut reverse = false;
    loop {
        let (lhs_integer, lhs_remainder) =
            lhs_numerator.div_rem_euclid(&lhs_denominator, budget)?;
        let (rhs_integer, rhs_remainder) =
            rhs_numerator.div_rem_euclid(&rhs_denominator, budget)?;
        let integer_order = lhs_integer.compare(&rhs_integer, budget)?;
        if integer_order != Ordering::Equal {
            return Ok(if reverse {
                integer_order.reverse()
            } else {
                integer_order
            });
        }

        match (lhs_remainder.is_zero(), rhs_remainder.is_zero()) {
            (true, true) => return Ok(Ordering::Equal),
            (true, false) => {
                let order = Ordering::Less;
                return Ok(if reverse { order.reverse() } else { order });
            }
            (false, true) => {
                let order = Ordering::Greater;
                return Ok(if reverse { order.reverse() } else { order });
            }
            (false, false) => {
                lhs_numerator = lhs_denominator;
                lhs_denominator = lhs_remainder;
                rhs_numerator = rhs_denominator;
                rhs_denominator = rhs_remainder;
                reverse = !reverse;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ample_budget() -> ExactBudget {
        ExactBudget::new(50_000_000)
    }

    fn rational(numerator: i128, denominator: i128) -> Result<ExactRational, ExactError> {
        ExactRational::new(
            ExactInt::from(numerator),
            ExactInt::from(denominator),
            &mut ample_budget(),
        )
    }

    fn large_denominator() -> Result<ExactInt, ExactError> {
        let mut budget = ample_budget();
        ExactInt::from_u128(u128::MAX).mul(&ExactInt::from_u128(u128::MAX), &mut budget)
    }

    fn assert_small(
        value: &ExactRational,
        numerator: i128,
        denominator: i128,
    ) -> Result<(), ExactError> {
        assert_eq!(value.numerator().to_i128(), Some(numerator));
        assert_eq!(value.denominator().to_i128(), Some(denominator));
        let mut budget = ample_budget();
        let rebuilt = ExactRational::new(
            ExactInt::from(numerator),
            ExactInt::from(denominator),
            &mut budget,
        )?;
        assert_eq!(*value, rebuilt);
        Ok(())
    }

    #[test]
    fn normalizes_sign_gcd_and_zero() -> Result<(), ExactError> {
        assert_small(&rational(18, -24)?, -3, 4)?;
        assert_small(&rational(-18, -24)?, 3, 4)?;
        assert_small(&rational(0, -27)?, 0, 1)?;
        assert_eq!(rational(-3, 4)?.sign(), ExactSign::Negative);
        assert!(rational(0, 7)?.is_zero());
        assert!(rational(42, 7)?.is_integer());
        assert!(!rational(3, 7)?.is_integer());
        Ok(())
    }

    #[test]
    fn arithmetic_stays_canonical() -> Result<(), ExactError> {
        let mut budget = ample_budget();
        let lhs = rational(7, 12)?;
        let rhs = rational(5, 18)?;
        assert_small(&lhs.add(&rhs, &mut budget)?, 31, 36)?;
        assert_small(&lhs.sub(&rhs, &mut budget)?, 11, 36)?;
        assert_small(&lhs.mul(&rhs, &mut budget)?, 35, 216)?;
        assert_small(&lhs.div(&rhs, &mut budget)?, 21, 10)?;
        assert_small(&lhs.neg(&mut budget)?, -7, 12)?;

        let cancel_lhs = rational(6, 35)?;
        let cancel_rhs = rational(14, 15)?;
        assert_small(&cancel_lhs.mul(&cancel_rhs, &mut budget)?, 4, 25)?;
        assert_small(&cancel_lhs.div(&cancel_rhs, &mut budget)?, 9, 49)?;
        assert_small(
            &cancel_lhs.div(&cancel_rhs.neg(&mut budget)?, &mut budget)?,
            -9,
            49,
        )?;
        Ok(())
    }

    #[test]
    fn reports_zero_denominators_and_zero_divisors() -> Result<(), ExactError> {
        let mut budget = ample_budget();
        assert_eq!(
            ExactRational::new(ExactInt::ONE, ExactInt::ZERO, &mut budget),
            Err(ExactError::DivisionByZero)
        );
        assert_eq!(
            rational(3, 5)?.div(&rational(0, 1)?, &mut budget),
            Err(ExactError::DivisionByZero)
        );
        Ok(())
    }

    #[test]
    fn floor_and_ceil_follow_mathematical_rounding() -> Result<(), ExactError> {
        let mut budget = ample_budget();
        for (numerator, denominator, floor, ceil) in [
            (7, 3, 2, 3),
            (-7, 3, -3, -2),
            (6, 3, 2, 2),
            (-6, 3, -2, -2),
            (1, 5, 0, 1),
            (-1, 5, -1, 0),
        ] {
            let value = rational(numerator, denominator)?;
            assert_eq!(value.floor(&mut budget)?.to_i128(), Some(floor));
            assert_eq!(value.ceil(&mut budget)?.to_i128(), Some(ceil));
        }
        Ok(())
    }

    #[test]
    fn large_values_cross_reduce_before_products() -> Result<(), ExactError> {
        let mut budget = ample_budget();
        let large = ExactInt::from(i128::MAX).add(&ExactInt::ONE, &mut budget)?;
        let lhs = ExactRational::new(large.clone(), ExactInt::from(3_i32), &mut budget)?;
        let rhs = ExactRational::new(ExactInt::from(3_i32), large.clone(), &mut budget)?;
        let product = lhs.mul(&rhs, &mut budget)?;
        assert_small(&product, 1, 1)?;

        let larger = large.mul(&ExactInt::from(5_i32), &mut budget)?;
        let three_halves = ExactRational::new(larger, large, &mut budget)?;
        assert_small(&three_halves, 5, 1)?;
        assert_eq!(lhs.compare(&rhs, &mut budget)?, Ordering::Greater);
        Ok(())
    }

    #[test]
    fn comparison_is_budgeted() -> Result<(), ExactError> {
        let lhs = rational(1, 2)?;
        let rhs = rational(2, 3)?;
        let mut empty = ExactBudget::new(0);
        assert_eq!(
            lhs.compare(&rhs, &mut empty),
            Err(ExactError::BudgetExceeded {
                requested: 1,
                remaining: 0,
            })
        );

        let mut budget = ample_budget();
        assert_eq!(lhs.compare(&rhs, &mut budget)?, Ordering::Less);
        assert_eq!(rhs.compare(&lhs, &mut budget)?, Ordering::Greater);
        assert_eq!(lhs.compare(&rational(3, 6)?, &mut budget)?, Ordering::Equal);
        assert_eq!(
            rational(-1, 2)?.compare(&rational(-2, 3)?, &mut budget)?,
            Ordering::Greater
        );
        Ok(())
    }

    #[test]
    fn neg_charges_denominator_clone_before_copy() -> Result<(), ExactError> {
        let denominator = large_denominator()?;
        let denominator_limbs = denominator.limb_len() as u64;
        let mut construction_budget = ample_budget();
        let value =
            ExactRational::new(ExactInt::ONE, denominator.clone(), &mut construction_budget)?;

        let mut insufficient = ExactBudget::new(1);
        assert_eq!(
            value.neg(&mut insufficient),
            Err(ExactError::BudgetExceeded {
                requested: denominator_limbs,
                remaining: 0,
            })
        );

        let mut sufficient = ExactBudget::new(1 + denominator_limbs);
        let negated = value.neg(&mut sufficient)?;
        assert_eq!(negated.numerator(), &ExactInt::from(-1_i32));
        assert_eq!(negated.denominator(), &denominator);
        assert_eq!(sufficient.remaining(), 0);
        Ok(())
    }

    #[test]
    fn compare_charges_both_denominator_clones_before_copy() -> Result<(), ExactError> {
        let denominator = large_denominator()?;
        let denominator_limbs = denominator.limb_len() as u64;
        let mut construction_budget = ample_budget();
        let value = ExactRational::new(ExactInt::ONE, denominator, &mut construction_budget)?;

        // One unit charges the comparison and two charge the numerator copies.
        let fixed_prefix = 3;
        let mut before_first_clone = ExactBudget::new(fixed_prefix);
        assert_eq!(
            value.compare(&value, &mut before_first_clone),
            Err(ExactError::BudgetExceeded {
                requested: denominator_limbs,
                remaining: 0,
            })
        );

        let mut before_second_clone = ExactBudget::new(fixed_prefix + denominator_limbs);
        assert_eq!(
            value.compare(&value, &mut before_second_clone),
            Err(ExactError::BudgetExceeded {
                requested: denominator_limbs,
                remaining: 0,
            })
        );

        let mut sufficient = ample_budget();
        assert_eq!(value.compare(&value, &mut sufficient)?, Ordering::Equal);
        Ok(())
    }

    #[test]
    fn unit_divisor_fast_path_charges_clone_before_copy() -> Result<(), ExactError> {
        let value = large_denominator()?;
        let value_limbs = value.limb_len() as u64;
        let mut insufficient = ExactBudget::new(0);
        assert_eq!(
            divide_if_needed(&value, &ExactInt::ONE, &mut insufficient),
            Err(ExactError::BudgetExceeded {
                requested: value_limbs,
                remaining: 0,
            })
        );

        let mut sufficient = ExactBudget::new(value_limbs);
        assert_eq!(
            divide_if_needed(&value, &ExactInt::ONE, &mut sufficient)?,
            value
        );
        assert_eq!(sufficient.remaining(), 0);
        Ok(())
    }

    #[test]
    fn small_exhaustive_arithmetic_matches_i128_cross_products() -> Result<(), ExactError> {
        let mut budget = ExactBudget::new(50_000_000);
        for lhs_numerator in -8_i128..=8 {
            for lhs_denominator in 1_i128..=8 {
                for rhs_numerator in -8_i128..=8 {
                    for rhs_denominator in 1_i128..=8 {
                        let lhs = ExactRational::new(
                            ExactInt::from(lhs_numerator),
                            ExactInt::from(lhs_denominator),
                            &mut budget,
                        )?;
                        let rhs = ExactRational::new(
                            ExactInt::from(rhs_numerator),
                            ExactInt::from(rhs_denominator),
                            &mut budget,
                        )?;
                        let order = (lhs_numerator * rhs_denominator)
                            .cmp(&(rhs_numerator * lhs_denominator));
                        assert_eq!(lhs.compare(&rhs, &mut budget)?, order);

                        let sum = lhs.add(&rhs, &mut budget)?;
                        assert_eq!(
                            sum.numerator()
                                .to_i128()
                                .map(|numerator| { numerator * lhs_denominator * rhs_denominator }),
                            sum.denominator().to_i128().map(|denominator| {
                                denominator
                                    * (lhs_numerator * rhs_denominator
                                        + rhs_numerator * lhs_denominator)
                            })
                        );
                        let difference = lhs.sub(&rhs, &mut budget)?;
                        assert_eq!(
                            difference
                                .numerator()
                                .to_i128()
                                .map(|numerator| { numerator * lhs_denominator * rhs_denominator }),
                            difference.denominator().to_i128().map(|denominator| {
                                denominator
                                    * (lhs_numerator * rhs_denominator
                                        - rhs_numerator * lhs_denominator)
                            })
                        );
                        let product = lhs.mul(&rhs, &mut budget)?;
                        assert_eq!(
                            product
                                .numerator()
                                .to_i128()
                                .map(|numerator| { numerator * lhs_denominator * rhs_denominator }),
                            product
                                .denominator()
                                .to_i128()
                                .map(|denominator| { denominator * lhs_numerator * rhs_numerator })
                        );
                        if rhs_numerator != 0 {
                            let quotient = lhs.div(&rhs, &mut budget)?;
                            assert_eq!(
                                quotient.numerator().to_i128().map(|numerator| {
                                    numerator * lhs_denominator * rhs_numerator
                                }),
                                quotient.denominator().to_i128().map(|denominator| {
                                    denominator * lhs_numerator * rhs_denominator
                                })
                            );
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
