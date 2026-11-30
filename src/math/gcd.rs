use num_bigint::BigUint;
use num_traits::Zero;

/// Binary Stein GCD for `u64` using hardware trailing-zero counts (`CTZ`) without division.
#[inline]
pub fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    if a == 0 {
        return b;
    }
    if b == 0 {
        return a;
    }
    let shift = (a | b).trailing_zeros();
    a >>= a.trailing_zeros();
    loop {
        b >>= b.trailing_zeros();
        if a > b {
            core::mem::swap(&mut a, &mut b);
        }
        b -= a;
        if b == 0 {
            return a << shift;
        }
    }
}

/// Binary Stein GCD for `u128` avoiding software 128-bit division (`__udivti3`).
#[inline]
pub fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    if a == 0 {
        return b;
    }
    if b == 0 {
        return a;
    }
    let shift = (a | b).trailing_zeros();
    a >>= a.trailing_zeros();
    loop {
        b >>= b.trailing_zeros();
        if a > b {
            core::mem::swap(&mut a, &mut b);
        }
        b -= a;
        if b == 0 {
            return a << shift;
        }
    }
}

/// Arbitrary-precision Euclidean GCD for multi-limb `BigUint` values.
pub fn gcd_big(mut a: BigUint, mut b: BigUint) -> BigUint {
    while !b.is_zero() {
        let r = &a % &b;
        a = b;
        b = r;
    }
    a
}

#[inline]
pub fn abs_diff_big(a: &BigUint, b: &BigUint) -> BigUint {
    if a >= b {
        a - b
    } else {
        b - a
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binary_gcd_u64_and_u128_match_expected_divisors() {
        assert_eq!(gcd_u64(0, 0), 0);
        assert_eq!(gcd_u64(0, 35), 35);
        assert_eq!(gcd_u64(35, 0), 35);
        assert_eq!(gcd_u64(48, 18), 6);
        assert_eq!(gcd_u64(18, 48), 6);
        assert_eq!(gcd_u64(17, 31), 1);
        assert_eq!(gcd_u64(1 << 40, 3 << 35), 1 << 35);

        assert_eq!(gcd_u128(0, 0), 0);
        assert_eq!(gcd_u128(0, 99), 99);
        assert_eq!(gcd_u128(99, 0), 99);
        let shared = (1u128 << 80) + 15;
        assert_eq!(gcd_u128(shared * 101, shared * 103), shared);
        assert_eq!(gcd_u128(shared * 103, shared * 101), shared);
        assert_eq!(gcd_u128(12 << 64, 18 << 60), 6 << 60);
    }

    #[test]
    fn computes_gcd_across_zero_coprime_and_large_inputs() {
        assert_eq!(gcd_big(BigUint::ZERO, BigUint::ZERO), BigUint::ZERO);
        assert_eq!(
            gcd_big(BigUint::ZERO, BigUint::from(42u32)),
            BigUint::from(42u32)
        );
        assert_eq!(
            gcd_big(BigUint::from(42u32), BigUint::ZERO),
            BigUint::from(42u32)
        );
        assert_eq!(
            gcd_big(BigUint::from(17u32), BigUint::from(31u32)),
            BigUint::from(1u32)
        );
        assert_eq!(
            gcd_big(BigUint::from(48u32), BigUint::from(18u32)),
            BigUint::from(6u32)
        );
        assert_eq!(
            gcd_big(BigUint::from(18u32), BigUint::from(48u32)),
            BigUint::from(6u32)
        );

        let shared = (BigUint::from(1u32) << 96) + BigUint::from(15u32);
        let a = &shared * BigUint::from(101u32);
        let b = &shared * BigUint::from(103u32);
        assert_eq!(gcd_big(a, b), shared);
    }

    #[test]
    fn computes_abs_diff_for_both_orderings_and_equal_values() {
        let small = BigUint::from(19u32);
        let large = BigUint::from(100u32);
        assert_eq!(abs_diff_big(&large, &small), BigUint::from(81u32));
        assert_eq!(abs_diff_big(&small, &large), BigUint::from(81u32));
        assert_eq!(abs_diff_big(&large, &large), BigUint::ZERO);
    }
}
