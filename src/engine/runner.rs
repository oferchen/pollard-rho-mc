use crate::cli::args::{SearchParams, StrategyKind};
use crate::engine::brent::BrentRhoWalk;
use crate::engine::simd_walk::{simd_mix_limbs_u32x4, SimdDualLaneWalk};
use crate::engine::state::SearchState;
use crate::math::montgomery::{ModArithmetic, MontgomeryContext, StandardModContext};
use crate::math::prime::PrimeFilter;
use crate::math::prng::splitmix64;
use num_bigint::BigUint;
use num_traits::{One, Zero};
use rayon::prelude::*;
use std::collections::BTreeMap;

/// Multi-core coordinator managing a reusable Rayon pool, Montgomery arithmetic,
/// SIMD dual-lane or scalar Brent walks, and recursive prime decomposition.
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
            StrategyKind::Auto => cfg!(target_arch = "aarch64") || n.bits() <= 256,
        }
    }

    fn execute_with_arith<M: ModArithmetic<Elem = BigUint>>(
        &self,
        n: &BigUint,
        arith: &M,
        state: &SearchState,
    ) -> Option<BigUint> {
        let use_simd = self.resolves_to_simd(n);
        let base_seed = self.seed;
        let worker_ids: Vec<usize> = (0..self.workers).collect();

        self.pool.install(|| {
            worker_ids.into_par_iter().find_map_first(|wid| {
                let mut rng = base_seed.wrapping_add((wid as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));

                if use_simd {
                    let walk = SimdDualLaneWalk {
                        n,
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
                        n,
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

    pub fn find_any_divisor(&self, n: &BigUint, state: &SearchState) -> Option<BigUint> {
        let two = BigUint::from(2u32);
        if *n <= BigUint::one() {
            return None;
        }
        if (n % &two).is_zero() {
            state.signal_found();
            return Some(two);
        }

        if let Some(monty) = MontgomeryContext::try_new(n) {
            self.execute_with_arith(n, &monty, state)
        } else {
            let std_ctx = StandardModContext::new(n.clone());
            self.execute_with_arith(n, &std_ctx, state)
        }
    }

    pub fn collect_prime_factors(
        &self,
        n: BigUint,
        factors: &mut BTreeMap<BigUint, u32>,
        state: &SearchState,
    ) {
        if n <= BigUint::one() {
            return;
        }
        if self.prime_filter.is_prime(&n) {
            *factors.entry(n).or_insert(0) += 1;
            return;
        }

        if let Some(d) = self.find_any_divisor(&n, state) {
            let cofactor = &n / &d;
            self.collect_prime_factors(d, factors, state);
            self.collect_prime_factors(cofactor, factors, state);
        } else {
            *factors.entry(n).or_insert(0) += 1;
        }
    }
}
