use num_bigint::BigUint;
use num_traits::{One, Zero};

/// Strategy trait for testing whether a candidate divisor is prime.
pub trait PrimeFilter {
    fn is_prime(&self, n: &BigUint) -> bool;
}

pub struct MillerRabinFilter {
    extra_rounds: usize,
}

impl MillerRabinFilter {
    pub const fn new(extra_rounds: usize) -> Self {
        Self { extra_rounds }
    }

    #[inline]
    fn check_witness(a: &BigUint, d: &BigUint, s: u32, n: &BigUint, n_minus_1: &BigUint) -> bool {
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
}

impl PrimeFilter for MillerRabinFilter {
    fn is_prime(&self, n: &BigUint) -> bool {
        let one = BigUint::one();
        let two = BigUint::from(2u32);
        let three = BigUint::from(3u32);

        if *n < two {
            return false;
        }
        if *n == two || *n == three {
            return true;
        }
        if (n % &two).is_zero() {
            return false;
        }

        const SMALL_PRIMES: [u32; 15] = [
            2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47,
        ];
        for &p in &SMALL_PRIMES {
            let bp = BigUint::from(p);
            if *n == bp {
                return true;
            }
            if (n % &bp).is_zero() {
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

        // First 12 primes are proven deterministic for all integers < 2^64 (and up to ~2^82),
        // catching small composites like 923 = 13 * 71 with zero false positives.
        const DETERMINISTIC_BASES: [u32; 12] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
        for &base in &DETERMINISTIC_BASES {
            let a = BigUint::from(base);
            if a >= *n {
                break;
            }
            if !Self::check_witness(&a, &d, s, n, &n_minus_1) {
                return false;
            }
        }

        // For inputs > 64 bits, run additional seeded Miller-Rabin rounds.
        if n.bits() > 64 && self.extra_rounds > 0 {
            let span = n - &BigUint::from(4u32);
            let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
            for i in 0..self.extra_rounds {
                seed = seed.wrapping_add((i as u64 + 1).wrapping_mul(0xbf58_476d_1ce4_e5b9));
                let a = &two + (BigUint::from(seed | 2) % &span);
                if !Self::check_witness(&a, &d, s, n, &n_minus_1) {
                    return false;
                }
            }
        }

        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_small_odd_composites() {
        let filter = MillerRabinFilter::new(16);
        assert!(!filter.is_prime(&BigUint::from(923u32))); // 13 * 71
        assert!(!filter.is_prime(&BigUint::from(561u32))); // Carmichael number
        assert!(filter.is_prime(&BigUint::from(4_294_967_291u64)));
        assert!(filter.is_prime(&BigUint::from(4_294_967_279u64)));
    }
}
