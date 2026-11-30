use crate::math::fixed_montgomery::MontyU64;
use crate::math::montgomery::ModArithmetic;
use num_bigint::BigUint;
use num_traits::{One, Zero};

/// Strategy trait for testing whether a candidate divisor is prime.
pub trait PrimeFilter {
    fn is_prime(&self, n: &BigUint) -> bool;
}

const SMALL_PRIMES: [u64; 15] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47];

/// Deterministic + seeded Miller-Rabin primality filter with a zero-allocation `MontyU64` fast path.
pub struct MillerRabinFilter {
    extra_rounds: usize,
}

impl MillerRabinFilter {
    pub const fn new(extra_rounds: usize) -> Self {
        Self { extra_rounds }
    }

    #[inline]
    fn check_witness_u64(monty: &MontyU64, a: u64, d: u64, s: u32) -> bool {
        let one_m = monty.one();
        let neg_one_m = monty.modulus() - one_m;
        let mut x = monty.encode_u64(monty.pow_mod(a, d));
        if x == one_m || x == neg_one_m {
            return true;
        }
        for _ in 1..s {
            x = monty.mul_elems(&x, &x);
            if x == neg_one_m {
                return true;
            }
        }
        false
    }

    #[inline]
    fn is_prime_u64(val: u64) -> bool {
        if val < 2 {
            return false;
        }
        if val == 2 || val == 3 {
            return true;
        }
        if (val & 1) == 0 {
            return false;
        }

        for &p in &SMALL_PRIMES {
            if val == p {
                return true;
            }
            if val.is_multiple_of(p) {
                return false;
            }
        }

        let monty = MontyU64::try_new(val).expect("odd integer > 47");
        let n_minus_1 = val - 1;
        let s = n_minus_1.trailing_zeros();
        let d = n_minus_1 >> s;

        // Jim Sinclair's 7-base deterministic witness set, exact for all u64.
        const SINCLAIR_BASES: [u64; 7] = [2, 325, 9_375, 28_178, 450_775, 9_780_504, 1_795_265_022];
        for &base in &SINCLAIR_BASES {
            let a = base % val;
            if a == 0 {
                continue;
            }
            if !Self::check_witness_u64(&monty, a, d, s) {
                return false;
            }
        }
        true
    }

    #[inline]
    fn check_witness_big(
        a: &BigUint,
        d: &BigUint,
        s: u32,
        n: &BigUint,
        n_minus_1: &BigUint,
    ) -> bool {
        let one = BigUint::one();
        let mut x = a.modpow(d, n);
        if x == one || x == *n_minus_1 {
            return true;
        }
        for _ in 1..s {
            x = (&x * &x) % n;
            if x == *n_minus_1 {
                return true;
            }
        }
        false
    }

    fn is_prime_big(&self, n: &BigUint) -> bool {
        let one = BigUint::one();
        if (n & &one).is_zero() {
            return false;
        }
        for &p in &SMALL_PRIMES {
            if (n % BigUint::from(p)).is_zero() {
                return false;
            }
        }

        let n_minus_1 = n - &one;
        let mut d = n_minus_1.clone();
        let mut s: u32 = 0;
        while (&d & &one).is_zero() {
            d >>= 1;
            s += 1;
        }

        const DETERMINISTIC_BASES: [u32; 12] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
        for &base in &DETERMINISTIC_BASES {
            let a = BigUint::from(base);
            if !Self::check_witness_big(&a, &d, s, n, &n_minus_1) {
                return false;
            }
        }

        if self.extra_rounds > 0 {
            let two = BigUint::from(2u32);
            let span = n - BigUint::from(4u32);
            let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
            for i in 0..self.extra_rounds {
                seed = seed.wrapping_add((i as u64 + 1).wrapping_mul(0xbf58_476d_1ce4_e5b9));
                let a = &two + (BigUint::from(seed | 2) % &span);
                if !Self::check_witness_big(&a, &d, s, n, &n_minus_1) {
                    return false;
                }
            }
        }

        true
    }
}

impl PrimeFilter for MillerRabinFilter {
    fn is_prime(&self, n: &BigUint) -> bool {
        let digits = n.to_u64_digits();
        match digits.len() {
            0 => false,
            1 => Self::is_prime_u64(digits[0]),
            _ => self.is_prime_big(n),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_u64_and_multi_limb_candidates_across_all_branches() {
        let filter = MillerRabinFilter::new(16);
        let filter_no_extra = MillerRabinFilter::new(0);

        // Zero, one, small primes, even numbers
        assert!(!filter.is_prime(&BigUint::ZERO));
        assert!(!filter.is_prime(&BigUint::one()));
        assert!(!MillerRabinFilter::is_prime_u64(0));
        assert!(filter.is_prime(&BigUint::from(2u32)));
        assert!(filter.is_prime(&BigUint::from(3u32)));
        assert!(!filter.is_prime(&BigUint::from(4u32)));
        assert!(!filter.is_prime(&BigUint::from(100u32)));

        for p in [5u64, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47] {
            assert!(filter.is_prime(&BigUint::from(p)));
        }
        assert!(!filter.is_prime(&BigUint::from(9u32)));
        assert!(!filter.is_prime(&BigUint::from(49u32)));
        assert!(!filter.is_prime(&BigUint::from(561u32)));

        // Prime dividing one of Sinclair's bases (9_780_504 = 2^3 * 3 * 17 * 23_971 -> base % val == 0)
        assert!(filter.is_prime(&BigUint::from(23_971u64)));

        // 64-bit primes & composites requiring multi-round squaring (s > 1)
        for p in [
            53u64,
            97,
            193,
            257,
            65_537,
            4_294_967_279,
            4_294_967_291,
            u64::MAX - 58,
        ] {
            assert!(filter.is_prime(&BigUint::from(p)));
        }
        assert!(!filter.is_prime(&BigUint::from(53u64 * 53)));
        assert!(!filter.is_prime(&BigUint::from(97u64 * 193)));

        // > 64-bit even, small-prime multiple, large composite (factors > 47, s > 1), and Mersenne prime 2^89 - 1
        assert!(!filter.is_prime(&(BigUint::one() << 80)));
        assert!(
            !filter.is_prime(&(((BigUint::one() << 70) + BigUint::one()) * BigUint::from(5u32)))
        );

        let mersenne_89 = (BigUint::one() << 89) - BigUint::one();
        assert!(filter.is_prime(&mersenne_89));
        assert!(filter_no_extra.is_prime(&mersenne_89));

        // Large odd composite with s > 1 and all factors > 47: 97 * (2^64 + 13) where 2^64 + 13 is prime -> n - 1 multiple of 32
        let big_prime = (BigUint::one() << 64) + BigUint::from(13u32);
        assert!(filter.is_prime(&big_prime));
        let big_comp = &big_prime * BigUint::from(97u32);
        assert!(!filter.is_prime(&big_comp));
    }
}
