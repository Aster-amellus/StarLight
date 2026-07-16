use std::cmp::Ordering;
use std::error::Error;
use std::fmt;

/// Hard bound for exact integers used by the polyhedral solver.
///
/// A limb stores 32 magnitude bits, so this permits coefficients up to 8192
/// bits while still bounding memory use and the worst-case cost of arithmetic.
pub const MAX_EXACT_LIMBS: usize = 256;

/// A deterministic work budget for exact arithmetic.
///
/// Work units approximate limb operations rather than elapsed time. This makes
/// solver cutoffs reproducible across hosts and prevents adversarial affine
/// systems from consuming unbounded compile time.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExactBudget {
    limit: u64,
    remaining: u64,
}

impl ExactBudget {
    pub const fn new(work_units: u64) -> Self {
        Self {
            limit: work_units,
            remaining: work_units,
        }
    }

    pub const fn limit(&self) -> u64 {
        self.limit
    }

    pub const fn remaining(&self) -> u64 {
        self.remaining
    }

    pub const fn spent(&self) -> u64 {
        self.limit - self.remaining
    }

    /// Charges deterministic solver work before it is performed.
    pub fn consume(&mut self, work_units: u64) -> Result<(), ExactError> {
        if work_units > self.remaining {
            return Err(ExactError::BudgetExceeded {
                requested: work_units,
                remaining: self.remaining,
            });
        }
        self.remaining -= work_units;
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ExactSign {
    Negative,
    Zero,
    Positive,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExactError {
    BudgetExceeded { requested: u64, remaining: u64 },
    LimbLimitExceeded { requested: usize, limit: usize },
    DivisionByZero,
    NonExactDivision,
}

impl fmt::Display for ExactError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BudgetExceeded {
                requested,
                remaining,
            } => write!(
                formatter,
                "exact-arithmetic budget exhausted: requested {requested} work units with {remaining} remaining"
            ),
            Self::LimbLimitExceeded { requested, limit } => write!(
                formatter,
                "exact integer requires {requested} limbs, exceeding the limit of {limit}"
            ),
            Self::DivisionByZero => formatter.write_str("exact integer division by zero"),
            Self::NonExactDivision => {
                formatter.write_str("exact division produced a non-zero remainder")
            }
        }
    }
}

impl Error for ExactError {}

/// A bounded arbitrary-precision signed integer.
///
/// Values fitting in `i128` use the allocation-free `Small` representation.
/// Larger values use a private, canonical sign-magnitude representation with
/// little-endian base-2^32 limbs. Every constructor normalizes zero, removes
/// high zero limbs, and demotes values back to `Small` when possible.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ExactInt {
    repr: ExactRepr,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum ExactRepr {
    Small(i128),
    Big(BigInt),
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct BigInt {
    sign: ExactSign,
    limbs: Vec<u32>,
}

impl ExactInt {
    pub const ZERO: Self = Self {
        repr: ExactRepr::Small(0),
    };

    pub const ONE: Self = Self {
        repr: ExactRepr::Small(1),
    };

    pub const fn from_i128(value: i128) -> Self {
        Self {
            repr: ExactRepr::Small(value),
        }
    }

    pub fn from_u128(value: u128) -> Self {
        if value <= i128::MAX as u128 {
            return Self::from_i128(value as i128);
        }

        let limbs = limbs_from_u128(value);
        Self {
            repr: ExactRepr::Big(BigInt {
                sign: ExactSign::Positive,
                limbs,
            }),
        }
    }

    pub const fn sign(&self) -> ExactSign {
        match &self.repr {
            ExactRepr::Small(value) => {
                if *value < 0 {
                    ExactSign::Negative
                } else if *value > 0 {
                    ExactSign::Positive
                } else {
                    ExactSign::Zero
                }
            }
            ExactRepr::Big(value) => value.sign,
        }
    }

    pub const fn is_zero(&self) -> bool {
        matches!(self.repr, ExactRepr::Small(0))
    }

    pub const fn is_one(&self) -> bool {
        matches!(self.repr, ExactRepr::Small(1))
    }

    pub const fn to_i128(&self) -> Option<i128> {
        match self.repr {
            ExactRepr::Small(value) => Some(value),
            ExactRepr::Big(_) => None,
        }
    }

    pub fn limb_len(&self) -> usize {
        match &self.repr {
            ExactRepr::Small(value) => limb_len_u128(value.unsigned_abs()),
            ExactRepr::Big(value) => value.limbs.len(),
        }
    }

    /// Returns the magnitude bit width without performing arithmetic.
    ///
    /// Presburger budgets use this to reject coefficient growth before an
    /// elimination step allocates more intermediate expressions.
    pub fn bit_len(&self) -> usize {
        match &self.repr {
            ExactRepr::Small(value) => magnitude_bit_len_inline(value.unsigned_abs()),
            ExactRepr::Big(value) => magnitude_bit_len(&value.limbs),
        }
    }

    /// Compares two values while charging the solver's deterministic budget.
    pub fn compare(&self, rhs: &Self, budget: &mut ExactBudget) -> Result<Ordering, ExactError> {
        budget.consume(work_units(self.limb_len().max(rhs.limb_len()).max(1)))?;
        Ok(self.cmp_value(rhs))
    }

    pub fn neg(&self, budget: &mut ExactBudget) -> Result<Self, ExactError> {
        budget.consume(work_units(self.limb_len().max(1)))?;
        match &self.repr {
            // PERF: Keep the overwhelmingly common affine-coefficient path
            // allocation-free; only i128::MIN needs the large representation.
            ExactRepr::Small(value) => match value.checked_neg() {
                Some(negated) => Ok(Self::from_i128(negated)),
                None => Self::from_signed_magnitude(
                    ExactSign::Positive,
                    limbs_from_u128(value.unsigned_abs()),
                ),
            },
            ExactRepr::Big(value) => {
                Self::from_signed_magnitude(opposite_sign(value.sign), value.limbs.clone())
            }
        }
    }

    pub fn abs(&self, budget: &mut ExactBudget) -> Result<Self, ExactError> {
        budget.consume(work_units(self.limb_len().max(1)))?;
        match &self.repr {
            ExactRepr::Small(value) => match value.checked_abs() {
                Some(absolute) => Ok(Self::from_i128(absolute)),
                None => Self::from_signed_magnitude(
                    ExactSign::Positive,
                    limbs_from_u128(value.unsigned_abs()),
                ),
            },
            ExactRepr::Big(value) => {
                Self::from_signed_magnitude(ExactSign::Positive, value.limbs.clone())
            }
        }
    }

    pub fn add(&self, rhs: &Self, budget: &mut ExactBudget) -> Result<Self, ExactError> {
        let limb_work = self.limb_len().max(rhs.limb_len()).max(1);
        budget.consume(work_units(limb_work))?;

        // PERF: Polyhedral coefficients normally remain machine-sized. Avoid
        // allocating magnitude vectors until native overflow proves necessary.
        if let (ExactRepr::Small(lhs), ExactRepr::Small(rhs)) = (&self.repr, &rhs.repr) {
            if let Some(sum) = lhs.checked_add(*rhs) {
                return Ok(Self::from_i128(sum));
            }
        }

        let lhs = self.magnitude();
        let rhs = rhs.magnitude();
        add_signed_magnitudes(lhs.sign, lhs.as_slice(), rhs.sign, rhs.as_slice())
    }

    pub fn sub(&self, rhs: &Self, budget: &mut ExactBudget) -> Result<Self, ExactError> {
        let limb_work = self.limb_len().max(rhs.limb_len()).max(1);
        budget.consume(work_units(limb_work))?;

        // PERF: As with addition, native checked arithmetic is the normal path.
        if let (ExactRepr::Small(lhs), ExactRepr::Small(rhs)) = (&self.repr, &rhs.repr) {
            if let Some(difference) = lhs.checked_sub(*rhs) {
                return Ok(Self::from_i128(difference));
            }
        }

        let lhs = self.magnitude();
        let rhs = rhs.magnitude();
        add_signed_magnitudes(
            lhs.sign,
            lhs.as_slice(),
            opposite_sign(rhs.sign),
            rhs.as_slice(),
        )
    }

    pub fn mul(&self, rhs: &Self, budget: &mut ExactBudget) -> Result<Self, ExactError> {
        let lhs_len = self.limb_len();
        let rhs_len = rhs.limb_len();
        let limb_work = lhs_len.max(1).saturating_mul(rhs_len.max(1));
        budget.consume(work_units(limb_work))?;

        if self.is_zero() || rhs.is_zero() {
            return Ok(Self::ZERO);
        }

        // PERF: Checked i128 multiplication avoids heap traffic for ordinary
        // coefficients while preserving exact promotion on overflow.
        if let (ExactRepr::Small(lhs), ExactRepr::Small(rhs)) = (&self.repr, &rhs.repr) {
            if let Some(product) = lhs.checked_mul(*rhs) {
                return Ok(Self::from_i128(product));
            }
        }

        // Non-zero n- and m-limb magnitudes need at least n + m - 1 limbs.
        let minimum_result_limbs = lhs_len.saturating_add(rhs_len).saturating_sub(1);
        if minimum_result_limbs > MAX_EXACT_LIMBS {
            return Err(ExactError::LimbLimitExceeded {
                requested: minimum_result_limbs,
                limit: MAX_EXACT_LIMBS,
            });
        }

        let lhs = self.magnitude();
        let rhs = rhs.magnitude();
        let limbs = mul_magnitudes(lhs.as_slice(), rhs.as_slice());
        let sign = if lhs.sign == rhs.sign {
            ExactSign::Positive
        } else {
            ExactSign::Negative
        };
        Self::from_signed_magnitude(sign, limbs)
    }

    /// Returns Euclidean `(quotient, remainder)`.
    ///
    /// The result satisfies `self = rhs * quotient + remainder` and
    /// `0 <= remainder < abs(rhs)` for every non-zero divisor.
    pub fn div_rem_euclid(
        &self,
        rhs: &Self,
        budget: &mut ExactBudget,
    ) -> Result<(Self, Self), ExactError> {
        if rhs.is_zero() {
            return Err(ExactError::DivisionByZero);
        }

        let base_work = self.limb_len().max(rhs.limb_len()).max(1);
        budget.consume(work_units(base_work))?;

        // PERF: Native Euclidean division handles the common case. Its sole
        // signed overflow (i128::MIN / -1) falls through to exact magnitudes.
        if let (ExactRepr::Small(lhs), ExactRepr::Small(rhs)) = (&self.repr, &rhs.repr) {
            if let (Some(quotient), Some(remainder)) =
                (lhs.checked_div_euclid(*rhs), lhs.checked_rem_euclid(*rhs))
            {
                return Ok((Self::from_i128(quotient), Self::from_i128(remainder)));
            }
        }

        if self.is_zero() {
            return Ok((Self::ZERO, Self::ZERO));
        }

        let dividend = self.magnitude();
        let divisor = rhs.magnitude();
        let (mut quotient, remainder) =
            div_rem_magnitudes(dividend.as_slice(), divisor.as_slice(), budget)?;

        let (quotient_sign, remainder) =
            if dividend.sign == ExactSign::Negative && !remainder.is_empty() {
                increment_magnitude(&mut quotient);
                let adjusted_remainder = sub_magnitudes(divisor.as_slice(), &remainder);
                let sign = if divisor.sign == ExactSign::Positive {
                    ExactSign::Negative
                } else {
                    ExactSign::Positive
                };
                (sign, adjusted_remainder)
            } else {
                let sign = if dividend.sign == divisor.sign {
                    ExactSign::Positive
                } else {
                    ExactSign::Negative
                };
                (sign, remainder)
            };

        let quotient = Self::from_signed_magnitude(quotient_sign, quotient)?;
        let remainder = Self::from_signed_magnitude(ExactSign::Positive, remainder)?;
        Ok((quotient, remainder))
    }

    pub fn div_exact(&self, rhs: &Self, budget: &mut ExactBudget) -> Result<Self, ExactError> {
        let (quotient, remainder) = self.div_rem_euclid(rhs, budget)?;
        if remainder.is_zero() {
            Ok(quotient)
        } else {
            Err(ExactError::NonExactDivision)
        }
    }

    pub fn gcd(&self, rhs: &Self, budget: &mut ExactBudget) -> Result<Self, ExactError> {
        let mut lhs = self.abs(budget)?;
        let mut rhs = rhs.abs(budget)?;
        while !rhs.is_zero() {
            let (_, remainder) = lhs.div_rem_euclid(&rhs, budget)?;
            lhs = rhs;
            rhs = remainder;
        }
        Ok(lhs)
    }

    fn magnitude(&self) -> Magnitude<'_> {
        match &self.repr {
            ExactRepr::Small(value) => {
                let sign = if *value < 0 {
                    ExactSign::Negative
                } else if *value > 0 {
                    ExactSign::Positive
                } else {
                    ExactSign::Zero
                };
                Magnitude::inline(sign, value.unsigned_abs())
            }
            ExactRepr::Big(value) => Magnitude {
                sign: value.sign,
                storage: MagnitudeStorage::Borrowed(&value.limbs),
            },
        }
    }

    fn from_signed_magnitude(sign: ExactSign, mut limbs: Vec<u32>) -> Result<Self, ExactError> {
        trim_magnitude(&mut limbs);
        if limbs.is_empty() || sign == ExactSign::Zero {
            return Ok(Self::ZERO);
        }
        if limbs.len() > MAX_EXACT_LIMBS {
            return Err(ExactError::LimbLimitExceeded {
                requested: limbs.len(),
                limit: MAX_EXACT_LIMBS,
            });
        }

        if limbs.len() <= 4 {
            let magnitude = magnitude_to_u128(&limbs);
            match sign {
                ExactSign::Positive if magnitude <= i128::MAX as u128 => {
                    return Ok(Self::from_i128(magnitude as i128));
                }
                ExactSign::Negative if magnitude <= (1_u128 << 127) => {
                    let value = if magnitude == (1_u128 << 127) {
                        i128::MIN
                    } else {
                        -(magnitude as i128)
                    };
                    return Ok(Self::from_i128(value));
                }
                ExactSign::Zero => return Ok(Self::ZERO),
                ExactSign::Negative | ExactSign::Positive => {}
            }
        }

        Ok(Self {
            repr: ExactRepr::Big(BigInt { sign, limbs }),
        })
    }

    fn cmp_value(&self, rhs: &Self) -> Ordering {
        let lhs_sign = self.sign();
        let rhs_sign = rhs.sign();
        match lhs_sign.cmp(&rhs_sign) {
            Ordering::Equal => {
                if lhs_sign == ExactSign::Zero {
                    return Ordering::Equal;
                }
                let lhs = self.magnitude();
                let rhs = rhs.magnitude();
                let order = cmp_magnitudes(lhs.as_slice(), rhs.as_slice());
                if lhs_sign == ExactSign::Negative {
                    order.reverse()
                } else {
                    order
                }
            }
            order => order,
        }
    }
}

impl From<i128> for ExactInt {
    fn from(value: i128) -> Self {
        Self::from_i128(value)
    }
}

impl From<i64> for ExactInt {
    fn from(value: i64) -> Self {
        Self::from_i128(i128::from(value))
    }
}

impl From<i32> for ExactInt {
    fn from(value: i32) -> Self {
        Self::from_i128(i128::from(value))
    }
}

impl From<u64> for ExactInt {
    fn from(value: u64) -> Self {
        Self::from_i128(i128::from(value))
    }
}

struct Magnitude<'a> {
    sign: ExactSign,
    storage: MagnitudeStorage<'a>,
}

enum MagnitudeStorage<'a> {
    Inline { limbs: [u32; 4], len: usize },
    Borrowed(&'a [u32]),
}

impl Magnitude<'_> {
    fn inline(sign: ExactSign, value: u128) -> Self {
        let mut limbs = [0_u32; 4];
        let mut rest = value;
        let mut len = 0;
        while rest != 0 {
            limbs[len] = rest as u32;
            rest >>= 32;
            len += 1;
        }
        Self {
            sign,
            storage: MagnitudeStorage::Inline { limbs, len },
        }
    }

    fn as_slice(&self) -> &[u32] {
        match &self.storage {
            MagnitudeStorage::Inline { limbs, len } => &limbs[..*len],
            MagnitudeStorage::Borrowed(limbs) => limbs,
        }
    }
}

fn add_signed_magnitudes(
    lhs_sign: ExactSign,
    lhs: &[u32],
    rhs_sign: ExactSign,
    rhs: &[u32],
) -> Result<ExactInt, ExactError> {
    if lhs_sign == ExactSign::Zero {
        return ExactInt::from_signed_magnitude(rhs_sign, rhs.to_vec());
    }
    if rhs_sign == ExactSign::Zero {
        return ExactInt::from_signed_magnitude(lhs_sign, lhs.to_vec());
    }

    if lhs_sign == rhs_sign {
        return ExactInt::from_signed_magnitude(lhs_sign, add_magnitudes(lhs, rhs));
    }

    match cmp_magnitudes(lhs, rhs) {
        Ordering::Greater => ExactInt::from_signed_magnitude(lhs_sign, sub_magnitudes(lhs, rhs)),
        Ordering::Less => ExactInt::from_signed_magnitude(rhs_sign, sub_magnitudes(rhs, lhs)),
        Ordering::Equal => Ok(ExactInt::ZERO),
    }
}

fn opposite_sign(sign: ExactSign) -> ExactSign {
    match sign {
        ExactSign::Negative => ExactSign::Positive,
        ExactSign::Zero => ExactSign::Zero,
        ExactSign::Positive => ExactSign::Negative,
    }
}

fn limbs_from_u128(value: u128) -> Vec<u32> {
    let mut limbs = Vec::with_capacity(4);
    let mut rest = value;
    while rest != 0 {
        limbs.push(rest as u32);
        rest >>= 32;
    }
    limbs
}

fn limb_len_u128(value: u128) -> usize {
    if value == 0 {
        0
    } else {
        ((128 - value.leading_zeros()) as usize).div_ceil(32)
    }
}

fn magnitude_bit_len_inline(value: u128) -> usize {
    (u128::BITS - value.leading_zeros()) as usize
}

fn magnitude_to_u128(limbs: &[u32]) -> u128 {
    let mut value = 0_u128;
    for (index, limb) in limbs.iter().enumerate() {
        value |= u128::from(*limb) << (index * 32);
    }
    value
}

fn trim_magnitude(limbs: &mut Vec<u32>) {
    while limbs.last().copied() == Some(0) {
        limbs.pop();
    }
}

fn cmp_magnitudes(lhs: &[u32], rhs: &[u32]) -> Ordering {
    match lhs.len().cmp(&rhs.len()) {
        Ordering::Equal => {
            for index in (0..lhs.len()).rev() {
                match lhs[index].cmp(&rhs[index]) {
                    Ordering::Equal => {}
                    order => return order,
                }
            }
            Ordering::Equal
        }
        order => order,
    }
}

fn add_magnitudes(lhs: &[u32], rhs: &[u32]) -> Vec<u32> {
    let len = lhs.len().max(rhs.len());
    let mut result = Vec::with_capacity(len.saturating_add(1));
    let mut carry = 0_u64;
    for index in 0..len {
        let lhs = lhs.get(index).copied().map_or(0, u64::from);
        let rhs = rhs.get(index).copied().map_or(0, u64::from);
        let sum = lhs + rhs + carry;
        result.push(sum as u32);
        carry = sum >> 32;
    }
    if carry != 0 {
        result.push(carry as u32);
    }
    result
}

/// Subtracts magnitudes under the proven precondition `lhs >= rhs`.
fn sub_magnitudes(lhs: &[u32], rhs: &[u32]) -> Vec<u32> {
    let mut result = Vec::with_capacity(lhs.len());
    let mut borrow = 0_u64;
    for (index, lhs_limb) in lhs.iter().copied().enumerate() {
        let rhs_limb = rhs.get(index).copied().map_or(0, u64::from);
        let subtrahend = rhs_limb + borrow;
        let lhs_limb = u64::from(lhs_limb);
        if lhs_limb >= subtrahend {
            result.push((lhs_limb - subtrahend) as u32);
            borrow = 0;
        } else {
            result.push(((1_u64 << 32) + lhs_limb - subtrahend) as u32);
            borrow = 1;
        }
    }
    trim_magnitude(&mut result);
    result
}

fn mul_magnitudes(lhs: &[u32], rhs: &[u32]) -> Vec<u32> {
    if lhs.is_empty() || rhs.is_empty() {
        return Vec::new();
    }

    let mut result = vec![0_u32; lhs.len().saturating_add(rhs.len())];
    for (lhs_index, lhs_limb) in lhs.iter().copied().enumerate() {
        let mut carry = 0_u64;
        for (rhs_index, rhs_limb) in rhs.iter().copied().enumerate() {
            let index = lhs_index + rhs_index;
            let product =
                u64::from(lhs_limb) * u64::from(rhs_limb) + u64::from(result[index]) + carry;
            result[index] = product as u32;
            carry = product >> 32;
        }
        result[lhs_index + rhs.len()] = carry as u32;
    }
    trim_magnitude(&mut result);
    result
}

fn div_rem_magnitudes(
    dividend: &[u32],
    divisor: &[u32],
    budget: &mut ExactBudget,
) -> Result<(Vec<u32>, Vec<u32>), ExactError> {
    match cmp_magnitudes(dividend, divisor) {
        Ordering::Less => return Ok((Vec::new(), dividend.to_vec())),
        Ordering::Equal => return Ok((vec![1], Vec::new())),
        Ordering::Greater => {}
    }

    if divisor.len() == 1 {
        // PERF: Constant divisors are common in affine normalization. A
        // high-to-low single-limb division is linear instead of bit-serial.
        budget.consume(work_units(dividend.len().max(1)))?;
        return Ok(div_rem_single_limb(dividend, divisor[0]));
    }

    let dividend_bits = magnitude_bit_len(dividend);
    let divisor_bits = magnitude_bit_len(divisor);
    let shift = dividend_bits - divisor_bits;
    let iterations = shift.saturating_add(1);
    let per_iteration = dividend
        .len()
        .saturating_mul(3)
        .saturating_add(divisor.len())
        .max(1);
    budget.consume(work_units(iterations.saturating_mul(per_iteration)))?;

    // Restoring division keeps a constant number of bounded magnitude
    // vectors. The limb cap makes its O(bit-width * limb-count) worst case
    // explicit, while the budget prevents expensive systems from reaching
    // that worst case repeatedly during solving.
    let mut remainder = dividend.to_vec();
    let mut shifted_divisor = shl_magnitude(divisor, shift);
    let mut quotient = vec![0_u32; dividend.len()];
    for bit in (0..=shift).rev() {
        if cmp_magnitudes(&remainder, &shifted_divisor) != Ordering::Less {
            remainder = sub_magnitudes(&remainder, &shifted_divisor);
            quotient[bit / 32] |= 1_u32 << (bit % 32);
        }
        shr_one_magnitude(&mut shifted_divisor);
    }
    trim_magnitude(&mut quotient);
    trim_magnitude(&mut remainder);
    Ok((quotient, remainder))
}

fn div_rem_single_limb(dividend: &[u32], divisor: u32) -> (Vec<u32>, Vec<u32>) {
    let mut quotient = vec![0_u32; dividend.len()];
    let mut remainder = 0_u64;
    for index in (0..dividend.len()).rev() {
        let wide = (remainder << 32) | u64::from(dividend[index]);
        quotient[index] = (wide / u64::from(divisor)) as u32;
        remainder = wide % u64::from(divisor);
    }
    trim_magnitude(&mut quotient);
    let remainder = if remainder == 0 {
        Vec::new()
    } else {
        vec![remainder as u32]
    };
    (quotient, remainder)
}

fn magnitude_bit_len(value: &[u32]) -> usize {
    if value.is_empty() {
        return 0;
    }
    let high = value[value.len() - 1];
    (value.len() - 1) * 32 + (32 - high.leading_zeros()) as usize
}

fn shl_magnitude(value: &[u32], shift: usize) -> Vec<u32> {
    let word_shift = shift / 32;
    let bit_shift = shift % 32;
    let mut result = Vec::with_capacity(value.len().saturating_add(word_shift).saturating_add(1));
    result.resize(word_shift, 0);
    let mut carry = 0_u64;
    for limb in value.iter().copied() {
        let shifted = (u64::from(limb) << bit_shift) | carry;
        result.push(shifted as u32);
        carry = shifted >> 32;
    }
    if carry != 0 {
        result.push(carry as u32);
    }
    result
}

fn shr_one_magnitude(value: &mut Vec<u32>) {
    let mut carry = 0_u32;
    for index in (0..value.len()).rev() {
        let next_carry = value[index] & 1;
        value[index] = (value[index] >> 1) | (carry << 31);
        carry = next_carry;
    }
    trim_magnitude(value);
}

fn increment_magnitude(value: &mut Vec<u32>) {
    let mut index = 0;
    loop {
        if index == value.len() {
            value.push(1);
            return;
        }
        let (limb, overflow) = value[index].overflowing_add(1);
        value[index] = limb;
        if !overflow {
            return;
        }
        index += 1;
    }
}

fn work_units(value: usize) -> u64 {
    u64::try_from(value).map_or(u64::MAX, |value| value)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ample_budget() -> ExactBudget {
        ExactBudget::new(10_000_000)
    }

    #[test]
    fn promotes_across_i128_and_demotes_after_subtraction() -> Result<(), ExactError> {
        let mut budget = ample_budget();
        let promoted = ExactInt::from(i128::MAX).add(&ExactInt::ONE, &mut budget)?;
        assert_eq!(promoted.to_i128(), None);
        assert_eq!(promoted.sign(), ExactSign::Positive);

        let demoted = promoted.sub(&ExactInt::ONE, &mut budget)?;
        assert_eq!(demoted.to_i128(), Some(i128::MAX));
        Ok(())
    }

    #[test]
    fn neg_and_abs_handle_i128_min_exactly() -> Result<(), ExactError> {
        let mut budget = ample_budget();
        let minimum = ExactInt::from(i128::MIN);
        let positive = minimum.neg(&mut budget)?;
        assert_eq!(positive, ExactInt::from_u128(1_u128 << 127));
        assert_eq!(positive.to_i128(), None);
        assert_eq!(minimum.abs(&mut budget)?, positive);
        assert_eq!(positive.neg(&mut budget)?, minimum);
        Ok(())
    }

    #[test]
    fn comparison_observes_sign_and_large_magnitude() -> Result<(), ExactError> {
        let mut budget = ample_budget();
        let large = ExactInt::from(i128::MAX).add(&ExactInt::from(2_i32), &mut budget)?;
        let negative = large.neg(&mut budget)?;
        assert_eq!(
            large.compare(&ExactInt::from(i128::MAX), &mut budget)?,
            Ordering::Greater
        );
        assert_eq!(
            negative.compare(&ExactInt::ZERO, &mut budget)?,
            Ordering::Less
        );
        assert_eq!(
            negative.compare(&ExactInt::from(i128::MIN), &mut budget)?,
            Ordering::Less
        );
        assert_eq!(large.bit_len(), 128);
        Ok(())
    }

    #[test]
    fn add_and_sub_propagate_carry_and_borrow() -> Result<(), ExactError> {
        let mut budget = ample_budget();
        let two_to_128 = ExactInt::from_u128(u128::MAX).add(&ExactInt::ONE, &mut budget)?;
        let all_ones = two_to_128.sub(&ExactInt::ONE, &mut budget)?;
        assert_eq!(all_ones, ExactInt::from_u128(u128::MAX));

        let negative = ExactInt::ONE.sub(&two_to_128, &mut budget)?;
        assert_eq!(negative.neg(&mut budget)?, all_ones);
        Ok(())
    }

    #[test]
    fn multiplication_and_exact_division_round_trip_large_values() -> Result<(), ExactError> {
        let mut budget = ample_budget();
        let lhs = ExactInt::from(i128::MAX);
        let rhs = ExactInt::from(1_000_000_007_i64);
        let product = lhs.mul(&rhs, &mut budget)?;
        assert_eq!(product.div_exact(&rhs, &mut budget)?, lhs);
        assert_eq!(product.div_exact(&lhs, &mut budget)?, rhs);
        Ok(())
    }

    #[test]
    fn multi_limb_multiplication_propagates_cross_carries() -> Result<(), ExactError> {
        let mut budget = ample_budget();
        let operand = ExactInt::from_u128(u128::from(u64::MAX));
        let product = operand.mul(&operand, &mut budget)?;
        let expected = u128::from(u64::MAX) * u128::from(u64::MAX);
        assert_eq!(product, ExactInt::from_u128(expected));
        Ok(())
    }

    #[test]
    fn euclidean_division_has_non_negative_remainders() -> Result<(), ExactError> {
        let cases = [
            (-17_i128, 5_i128, -4_i128, 3_i128),
            (17, -5, -3, 2),
            (-17, -5, 4, 3),
            (17, 5, 3, 2),
        ];
        let mut budget = ample_budget();
        for (lhs, rhs, expected_q, expected_r) in cases {
            let (quotient, remainder) =
                ExactInt::from(lhs).div_rem_euclid(&ExactInt::from(rhs), &mut budget)?;
            assert_eq!(quotient.to_i128(), Some(expected_q));
            assert_eq!(remainder.to_i128(), Some(expected_r));
        }

        let overflow_quotient =
            ExactInt::from(i128::MIN).div_exact(&ExactInt::from(-1_i128), &mut budget)?;
        assert_eq!(overflow_quotient, ExactInt::from_u128(1_u128 << 127));
        Ok(())
    }

    #[test]
    fn multi_limb_division_matches_u128() -> Result<(), ExactError> {
        let dividends = [
            u128::MAX,
            (1_u128 << 127) + (1_u128 << 65) + 19,
            (1_u128 << 112) + (1_u128 << 47) + 3,
        ];
        let divisors = [(1_u128 << 96) + 17, (1_u128 << 64) + 13, (1_u128 << 33) + 1];
        let mut budget = ample_budget();
        for dividend in dividends {
            for divisor in divisors {
                let (quotient, remainder) = ExactInt::from_u128(dividend)
                    .div_rem_euclid(&ExactInt::from_u128(divisor), &mut budget)?;
                assert_eq!(quotient, ExactInt::from_u128(dividend / divisor));
                assert_eq!(remainder, ExactInt::from_u128(dividend % divisor));
            }
        }
        Ok(())
    }

    #[test]
    fn large_negative_euclidean_division_adjusts_both_divisor_signs() -> Result<(), ExactError> {
        let magnitude = (1_u128 << 127) + 5;
        let divisor = 7_u128;
        let expected_remainder = (divisor - magnitude % divisor) % divisor;
        let expected_quotient_magnitude = magnitude.div_ceil(divisor);
        let mut budget = ample_budget();
        let dividend = ExactInt::from_u128(magnitude).neg(&mut budget)?;

        for divisor_sign in [7_i128, -7_i128] {
            let (quotient, remainder) =
                dividend.div_rem_euclid(&ExactInt::from(divisor_sign), &mut budget)?;
            let expected_quotient = if divisor_sign > 0 {
                -(expected_quotient_magnitude as i128)
            } else {
                expected_quotient_magnitude as i128
            };
            assert_eq!(quotient.to_i128(), Some(expected_quotient));
            assert_eq!(remainder.to_i128(), Some(expected_remainder as i128));

            let rebuilt = ExactInt::from(divisor_sign)
                .mul(&quotient, &mut budget)?
                .add(&remainder, &mut budget)?;
            assert_eq!(rebuilt, dividend);
        }
        Ok(())
    }

    #[test]
    fn small_signed_arithmetic_matches_i128() -> Result<(), ExactError> {
        let mut budget = ExactBudget::new(1_000_000);
        for lhs in -64_i128..=64 {
            for rhs in -64_i128..=64 {
                let lhs_exact = ExactInt::from(lhs);
                let rhs_exact = ExactInt::from(rhs);
                assert_eq!(
                    lhs_exact.add(&rhs_exact, &mut budget)?.to_i128(),
                    Some(lhs + rhs)
                );
                assert_eq!(
                    lhs_exact.sub(&rhs_exact, &mut budget)?.to_i128(),
                    Some(lhs - rhs)
                );
                assert_eq!(
                    lhs_exact.mul(&rhs_exact, &mut budget)?.to_i128(),
                    Some(lhs * rhs)
                );
                if rhs != 0 {
                    let (quotient, remainder) =
                        lhs_exact.div_rem_euclid(&rhs_exact, &mut budget)?;
                    assert_eq!(quotient.to_i128(), Some(lhs.div_euclid(rhs)));
                    assert_eq!(remainder.to_i128(), Some(lhs.rem_euclid(rhs)));
                }
            }
        }
        Ok(())
    }

    #[test]
    fn gcd_is_non_negative_and_supports_large_values() -> Result<(), ExactError> {
        let mut budget = ample_budget();
        let base = ExactInt::from(i128::MAX).add(&ExactInt::ONE, &mut budget)?;
        let lhs = base.mul(&ExactInt::from(45_i32), &mut budget)?;
        let rhs = base.mul(&ExactInt::from(-75_i32), &mut budget)?;
        let expected = base.mul(&ExactInt::from(15_i32), &mut budget)?;
        assert_eq!(lhs.gcd(&rhs, &mut budget)?, expected);
        assert_eq!(
            ExactInt::ZERO.gcd(&rhs, &mut budget)?,
            rhs.abs(&mut budget)?
        );
        Ok(())
    }

    #[test]
    fn reports_non_exact_and_zero_division() -> Result<(), ExactError> {
        let mut budget = ample_budget();
        assert_eq!(
            ExactInt::from(7_i32).div_exact(&ExactInt::from(3_i32), &mut budget),
            Err(ExactError::NonExactDivision)
        );
        assert_eq!(
            ExactInt::ONE.div_rem_euclid(&ExactInt::ZERO, &mut budget),
            Err(ExactError::DivisionByZero)
        );
        Ok(())
    }

    #[test]
    fn enforces_work_and_limb_budgets() {
        let mut empty_budget = ExactBudget::new(0);
        assert_eq!(
            ExactInt::ONE.add(&ExactInt::ONE, &mut empty_budget),
            Err(ExactError::BudgetExceeded {
                requested: 1,
                remaining: 0,
            })
        );

        let oversized =
            ExactInt::from_signed_magnitude(ExactSign::Positive, vec![1; MAX_EXACT_LIMBS + 1]);
        assert_eq!(
            oversized,
            Err(ExactError::LimbLimitExceeded {
                requested: MAX_EXACT_LIMBS + 1,
                limit: MAX_EXACT_LIMBS,
            })
        );
    }
}
