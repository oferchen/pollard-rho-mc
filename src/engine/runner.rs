use crate::cli::args::{SearchParams, StrategyKind};
use crate::engine::brent::BrentRhoWalk;
use crate::engine::simd_walk::{simd_mix_limbs_u32x4, SimdDualLaneWalk, SimdU64DualLaneWalk};
use crate::engine::state::SearchState;
use crate::math::fixed_montgomery::{MontyU128, MontyU64};
use crate::math::montgomery::{ModArithmetic, MontgomeryContext, StandardModContext};
use crate::math::prime::PrimeFilter;
use crate::math::prng::splitmix64;
use num_bigint::BigUint;
use num_traits::{One, Zero};
use rayon::prelude::*;
use std::collections::BTreeMap;

/// Multi-core coordinator managing a persistent Rayon pool, tiered zero-allocation
/// Montgomery dispatch (`u64` -> `u128` -> `u64`-limb -> `StandardModContext`),
/// dual-lane SIMD or scalar Brent walks, and recursive prime decomposition.
pub struct ParallelFactorizer<'f, F: PrimeFilter + Sync> {
    workers: usize,
    batch_size: u64,
    max_batches_per_worker: u64,
    strategy: StrategyKind,
    seed: u64,
    prime_filter: &'f F,
    pool: rayon::ThreadPool,
}

impl<'f, F: PrimeFilter + Sync> ParallelFactorizer<'f, F> {
    pub fn new(params: &SearchParams, prime_filter: &'f F) -> Result<Self, String> {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(params.workers)
            .build()
            .map_err(|e| format!("failed to create thread pool: {e}"))?;

        Ok(Self {
            workers: params.workers,
            batch_size: params.batch_size,
            max_batches_per_worker: params.max_batches_per_worker,
            strategy: params.strategy,
            seed: params.seed,
            prime_filter,
            pool,
        })
    }

    pub fn resolves_to_simd(&self, n: &BigUint) -> bool {
        match self.strategy {
            StrategyKind::Simd => true,
            StrategyKind::Scalar => false,
            StrategyKind::Auto => {
                #[cfg(target_arch = "aarch64")]
                {
                    let _ = n;
                    true
                }
                #[cfg(not(target_arch = "aarch64"))]
                {
                    n.bits() <= 256
                }
            }
        }
    }

    #[inline]
    fn worker_rng_seed(&self, wid: usize) -> u64 {
        self.seed
            .wrapping_add((wid as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
    }

    fn execute_u64_simd(&self, monty: &MontyU64, state: &SearchState) -> Option<BigUint> {
        let workers = self.workers;
        self.pool.install(|| {
            (0..workers).into_par_iter().find_map_any(|wid| {
                let mut rng = self.worker_rng_seed(wid);
                let s0 = splitmix64(&mut rng);
                let s1 = splitmix64(&mut rng);
                let mixed = simd_mix_limbs_u32x4(
                    [s0 as u32, (s0 >> 32) as u32, s1 as u32, (s1 >> 32) as u32],
                    [0x9e37_79b9, 0x7f4a_7c15, 0xbf58_476d, 0x1ce4_e5b9],
                );
                let c0 = s0 | 1;
                let c1 = ((mixed[0] as u64) | ((mixed[1] as u64) << 32)) | 1;
                let y0 = splitmix64(&mut rng) | 2;
                let y1 = splitmix64(&mut rng) | 2;

                let walk = SimdU64DualLaneWalk {
                    arith: monty,
                    batch_size: self.batch_size,
                    max_batches: self.max_batches_per_worker,
                };
                walk.execute([c0, c1], [y0, y1], state)
            })
        })
    }

    fn execute_with_arith<M: ModArithmetic>(
        &self,
        n: &BigUint,
        arith: &M,
        state: &SearchState,
    ) -> Option<BigUint> {
        let use_simd = self.resolves_to_simd(n);
        let workers = self.workers;

        self.pool.install(|| {
            (0..workers).into_par_iter().find_map_any(|wid| {
                let mut rng = self.worker_rng_seed(wid);

                if use_simd {
                    let walk = SimdDualLaneWalk {
                        arith,
                        batch_size: self.batch_size,
                        max_batches: self.max_batches_per_worker,
                    };
                    let s0 = splitmix64(&mut rng);
                    let s1 = splitmix64(&mut rng);
                    let mixed = simd_mix_limbs_u32x4(
                        [s0 as u32, (s0 >> 32) as u32, s1 as u32, (s1 >> 32) as u32],
                        [0x9e37_79b9, 0x7f4a_7c15, 0xbf58_476d, 0x1ce4_e5b9],
                    );
                    let c0 = BigUint::from(s0 | 1);
                    let c1 = BigUint::from_slice(&mixed) | BigUint::one();
                    let y0 = BigUint::from(splitmix64(&mut rng) | 2);
                    let y1 = BigUint::from(splitmix64(&mut rng) | 2);

                    walk.execute([&c0, &c1], [&y0, &y1], state)
                } else {
                    let walk = BrentRhoWalk {
                        arith,
                        batch_size: self.batch_size,
                        max_batches: self.max_batches_per_worker,
                    };
                    let c_seed = BigUint::from(splitmix64(&mut rng) | 1);
                    let y0_seed = BigUint::from(splitmix64(&mut rng) | 2);
                    walk.execute(&c_seed, &y0_seed, state)
                }
            })
        })
    }

    /// Tiered backend factory selecting the fastest modular representation for `n`.
    pub(crate) fn execute_for_modulus(&self, n: &BigUint, state: &SearchState) -> Option<BigUint> {
        let digits = n.to_u64_digits();
        match digits.len() {
            1 => {
                if let Some(monty64) = MontyU64::try_new(digits[0]) {
                    if self.resolves_to_simd(n) {
                        return self.execute_u64_simd(&monty64, state);
                    }
                    return self.execute_with_arith(n, &monty64, state);
                }
            }
            2 => {
                let val128 = (digits[0] as u128) | ((digits[1] as u128) << 64);
                if let Some(monty128) = MontyU128::try_new(val128) {
                    return self.execute_with_arith(n, &monty128, state);
                }
            }
            _ => {
                if let Some(monty_big) = MontgomeryContext::try_new(n) {
                    return self.execute_with_arith(n, &monty_big, state);
                }
            }
        }

        let std_ctx = StandardModContext::new(n.clone());
        self.execute_with_arith(n, &std_ctx, state)
    }

    pub fn find_any_divisor(&self, n: &BigUint, state: &SearchState) -> Option<BigUint> {
        if *n <= BigUint::one() {
            return None;
        }
        if (n & BigUint::one()).is_zero() {
            state.signal_found();
            return Some(BigUint::from(2u32));
        }

        self.execute_for_modulus(n, state)
    }

    pub fn collect_prime_factors(
        &self,
        mut n: BigUint,
        factors: &mut BTreeMap<BigUint, u32>,
        state: &SearchState,
    ) {
        if n <= BigUint::one() {
            return;
        }

        if let Some(tz) = n.trailing_zeros() {
            if tz > 0 {
                *factors.entry(BigUint::from(2u32)).or_insert(0) += tz as u32;
                n >>= tz;
                if n.is_one() {
                    return;
                }
            }
        }

        if self.prime_filter.is_prime(&n) {
            *factors.entry(n).or_insert(0) += 1;
            return;
        }

        state.reset_for_split();
        if let Some(d) = self.find_any_divisor(&n, state) {
            let cofactor = &n / &d;
            self.collect_prime_factors(d, factors, state);
            self.collect_prime_factors(cofactor, factors, state);
        } else {
            *factors.entry(n).or_insert(0) += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::args::OutputFormat;
    use crate::math::prime::MillerRabinFilter;

    fn make_params(strategy: StrategyKind, max_batches_per_worker: u64) -> SearchParams {
        SearchParams {
            bits: None,
            challenge: "15".to_string(),
            workers: 2,
            batch_size: 32,
            max_batches_per_worker,
            strategy,
            seed: 0x517c_c1b7_2722_0a95,
            format: OutputFormat::Text,
        }
    }

    #[test]
    fn resolves_strategy_modes_correctly() {
        let filter = MillerRabinFilter::new(4);
        let simd_f =
            ParallelFactorizer::new(&make_params(StrategyKind::Simd, 10), &filter).unwrap();
        let scalar_f =
            ParallelFactorizer::new(&make_params(StrategyKind::Scalar, 10), &filter).unwrap();
        let auto_f =
            ParallelFactorizer::new(&make_params(StrategyKind::Auto, 10), &filter).unwrap();

        let small = BigUint::from(15u32);
        let wide = (BigUint::one() << 300) + BigUint::one();

        assert!(simd_f.resolves_to_simd(&small));
        assert!(simd_f.resolves_to_simd(&wide));
        assert!(!scalar_f.resolves_to_simd(&small));
        assert!(!scalar_f.resolves_to_simd(&wide));
        assert!(auto_f.resolves_to_simd(&small));
        #[cfg(target_arch = "aarch64")]
        assert!(auto_f.resolves_to_simd(&wide));
        #[cfg(not(target_arch = "aarch64"))]
        assert!(!auto_f.resolves_to_simd(&wide));
    }

    #[test]
    fn dispatches_u64_u128_multi_limb_and_standard_backends() {
        let filter = MillerRabinFilter::new(8);

        for strat in [StrategyKind::Simd, StrategyKind::Scalar] {
            let factorizer = ParallelFactorizer::new(&make_params(strat, 10_000), &filter).unwrap();

            assert!(factorizer
                .find_any_divisor(&BigUint::ZERO, &SearchState::new())
                .is_none());
            assert!(factorizer
                .find_any_divisor(&BigUint::one(), &SearchState::new())
                .is_none());
            let even_state = SearchState::new();
            assert_eq!(
                factorizer.find_any_divisor(&BigUint::from(28u32), &even_state),
                Some(BigUint::from(2u32))
            );
            assert!(even_state.should_abort());

            // Tier 1: u64 Montgomery (odd) & u64 even fallback to StandardModContext
            let d64 = factorizer
                .execute_for_modulus(&BigUint::from(8051u32), &SearchState::new())
                .expect("u64 tier should split 8051");
            assert!([BigUint::from(83u32), BigUint::from(97u32)].contains(&d64));

            let d_even64 = factorizer
                .execute_for_modulus(&BigUint::from(140u32), &SearchState::new())
                .expect("StandardModContext should split even u64");
            assert!(&BigUint::from(140u32) % &d_even64 == BigUint::ZERO);

            // Tier 2: u128 Montgomery (65..=128 bits, odd) & u128 even fallback
            let n128_odd = ((BigUint::one() << 70) + BigUint::from(3u32)) * BigUint::from(101u32);
            let d128 = factorizer
                .execute_for_modulus(&n128_odd, &SearchState::new())
                .expect("u128 tier should split 77-bit composite");
            assert!(&n128_odd % &d128 == BigUint::ZERO);

            let n128_even = ((BigUint::one() << 70) + BigUint::from(2u32)) * BigUint::from(15u32);
            let d128_even = factorizer
                .execute_for_modulus(&n128_even, &SearchState::new())
                .expect("StandardModContext should split even u128");
            assert!(&n128_even % &d128_even == BigUint::ZERO);

            // Tier 3: >128-bit MontgomeryContext (odd) & >128-bit even fallback
            let n_big_odd = ((BigUint::one() << 135) + BigUint::from(15u32)) * BigUint::from(53u32);
            let d_big = factorizer
                .execute_for_modulus(&n_big_odd, &SearchState::new())
                .expect("multi-limb MontgomeryContext should split 141-bit composite");
            assert!(&n_big_odd % &d_big == BigUint::ZERO);

            let n_big_even = (BigUint::one() << 132) * BigUint::from(15u32);
            let d_big_even = factorizer
                .execute_for_modulus(&n_big_even, &SearchState::new())
                .expect("StandardModContext should split even multi-limb composite");
            assert!(&n_big_even % &d_big_even == BigUint::ZERO);
        }
    }

    #[test]
    fn collects_multi_prime_powers_of_two_and_unfactored_leaves() {
        let filter = MillerRabinFilter::new(8);
        let factorizer =
            ParallelFactorizer::new(&make_params(StrategyKind::Simd, 50_000), &filter).unwrap();

        let mut empty = BTreeMap::new();
        factorizer.collect_prime_factors(BigUint::one(), &mut empty, &SearchState::new());
        assert!(empty.is_empty());

        // Pure power of two (2^10 = 1024) stripped in O(1) via trailing_zeros
        let mut pow2 = BTreeMap::new();
        factorizer.collect_prime_factors(BigUint::from(1024u32), &mut pow2, &SearchState::new());
        assert_eq!(pow2.len(), 1);
        assert_eq!(pow2.get(&BigUint::from(2u32)), Some(&10));

        // Multi-factor composite: 2^4 * 53 * 59 * 83 = 4_152_992 (tests scoped split reset across >2 odd factors!)
        let mut multi = BTreeMap::new();
        let composite = BigUint::from(16u64 * 53 * 59 * 83);
        factorizer.collect_prime_factors(composite, &mut multi, &SearchState::new());
        assert_eq!(multi.get(&BigUint::from(2u32)), Some(&4));
        assert_eq!(multi.get(&BigUint::from(53u32)), Some(&1));
        assert_eq!(multi.get(&BigUint::from(59u32)), Some(&1));
        assert_eq!(multi.get(&BigUint::from(83u32)), Some(&1));

        // 64-bit balanced semiprime
        let mut factors = BTreeMap::new();
        let semiprime = BigUint::from(4_294_967_291u64) * BigUint::from(4_294_967_279u64);
        factorizer.collect_prime_factors(semiprime, &mut factors, &SearchState::new());
        assert_eq!(factors.get(&BigUint::from(4_294_967_279u64)), Some(&1));
        assert_eq!(factors.get(&BigUint::from(4_294_967_291u64)), Some(&1));

        // Zero batch budget records composite leaf as-is
        let zero_factorizer =
            ParallelFactorizer::new(&make_params(StrategyKind::Scalar, 0), &filter).unwrap();
        let mut unfactored = BTreeMap::new();
        let hard = BigUint::from(53u32 * 59);
        zero_factorizer.collect_prime_factors(hard.clone(), &mut unfactored, &SearchState::new());
        assert_eq!(unfactored.get(&hard), Some(&1));
    }
}
