use crate::engine::state::SearchState;
use crate::math::montgomery::{GcdResult, ModArithmetic};
use num_bigint::BigUint;

/// Generic Brent cycle-detection walk parameterized over any `ModArithmetic` backend
/// (`MontyU64`, `MontyU128`, `MontgomeryContext`, or `StandardModContext`).
pub struct BrentRhoWalk<'a, M: ModArithmetic> {
    pub arith: &'a M,
    pub batch_size: u64,
    pub max_batches: u64,
}

impl<'a, M: ModArithmetic> BrentRhoWalk<'a, M> {
    pub fn execute(
        &self,
        c_seed: &BigUint,
        y0_seed: &BigUint,
        state: &SearchState,
    ) -> Option<BigUint> {
        let one = self.arith.one();
        let mut c = self.arith.encode(c_seed);
        let mut y = self.arith.encode(y0_seed);

        let mut r: u64 = 1;
        let mut q = one.clone();
        let mut x: M::Elem;
        let mut ys: M::Elem;
        let mut local_batches: u64 = 0;

        loop {
            if state.should_abort() {
                state.record_batches(local_batches);
                return None;
            }

            x = y.clone();
            for _ in 0..r {
                y = self.arith.poly_step(&y, &c);
            }

            let mut k: u64 = 0;
            let mut restart_poly = false;
            while k < r {
                if local_batches >= self.max_batches || state.should_abort() {
                    state.record_batches(local_batches);
                    return None;
                }

                ys = y.clone();
                let lim = self.batch_size.min(r - k);
                for _ in 0..lim {
                    y = self.arith.poly_step(&y, &c);
                    let diff = self.arith.abs_diff_elems(&x, &y);
                    q = self.arith.mul_elems(&q, &diff);
                }

                local_batches += 1;
                k += lim;

                match self.arith.gcd_with_modulus(&q) {
                    GcdResult::One => {}
                    GcdResult::Divisor(d) => {
                        state.record_batches(local_batches);
                        state.signal_found();
                        return Some(d);
                    }
                    GcdResult::Modulus => {
                        loop {
                            ys = self.arith.poly_step(&ys, &c);
                            let diff = self.arith.abs_diff_elems(&x, &ys);
                            match self.arith.gcd_with_modulus(&diff) {
                                GcdResult::One => {}
                                GcdResult::Divisor(d) => {
                                    state.record_batches(local_batches);
                                    state.signal_found();
                                    return Some(d);
                                }
                                GcdResult::Modulus => {
                                    // Perturb degenerate polynomial trajectory onto a fresh constant c' = c^2 + 1.
                                    c = self.arith.poly_step(&c, &one);
                                    y = self.arith.poly_step(&y, &one);
                                    q = one.clone();
                                    restart_poly = true;
                                    break;
                                }
                            }
                        }
                        if restart_poly {
                            break;
                        }
                    }
                }
            }

            if restart_poly {
                r = 1;
            } else {
                r <<= 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::fixed_montgomery::MontyU64;
    use crate::math::montgomery::StandardModContext;
    use std::sync::atomic::{AtomicU64, Ordering};

    struct AbortAfterSteps<'a, M> {
        inner: &'a M,
        state: &'a SearchState,
        steps: AtomicU64,
        abort_at: u64,
    }

    impl<'a, M: ModArithmetic> ModArithmetic for AbortAfterSteps<'a, M> {
        type Elem = M::Elem;

        fn encode(&self, val: &BigUint) -> M::Elem {
            self.inner.encode(val)
        }
        fn decode(&self, elem: &M::Elem) -> BigUint {
            self.inner.decode(elem)
        }
        fn one(&self) -> M::Elem {
            self.inner.one()
        }
        fn poly_step(&self, x: &M::Elem, c: &M::Elem) -> M::Elem {
            let prev = self.steps.fetch_add(1, Ordering::Relaxed);
            if prev + 1 >= self.abort_at {
                self.state.signal_found();
            }
            self.inner.poly_step(x, c)
        }
        fn mul_elems(&self, a: &M::Elem, b: &M::Elem) -> M::Elem {
            self.inner.mul_elems(a, b)
        }
        fn abs_diff_elems(&self, a: &M::Elem, b: &M::Elem) -> M::Elem {
            self.inner.abs_diff_elems(a, b)
        }
        fn gcd_with_modulus(&self, elem: &M::Elem) -> GcdResult {
            self.inner.gcd_with_modulus(elem)
        }
    }

    #[test]
    fn finds_factor_with_single_step_and_batched_backtracking() {
        let monty = MontyU64::try_new(8051).unwrap(); // 83 * 97
        let state = SearchState::new();
        let walk = BrentRhoWalk {
            arith: &monty,
            batch_size: 1,
            max_batches: 10_000,
        };
        let d = walk
            .execute(&BigUint::from(1u32), &BigUint::from(2u32), &state)
            .expect("should factor 8051");
        assert!([BigUint::from(83u32), BigUint::from(97u32)].contains(&d));
        assert!(state.should_abort());
        assert_eq!(monty.decode(&monty.one()), BigUint::from(1u32));

        // Large batch_size forces GcdResult::Modulus overshoot on 91 = 7 * 13 and 143 = 11 * 13, recovering factor via backtracking
        for (target, p, q) in [(91u32, 7u32, 13u32), (143u32, 11u32, 13u32)] {
            let std_ctx = StandardModContext::new(BigUint::from(target));
            let walk_bt = BrentRhoWalk {
                arith: &std_ctx,
                batch_size: 128,
                max_batches: 100,
            };
            let d_bt = walk_bt
                .execute(
                    &BigUint::from(1u32),
                    &BigUint::from(2u32),
                    &SearchState::new(),
                )
                .expect("backtracking should split composite");
            assert!([BigUint::from(p), BigUint::from(q)].contains(&d_bt));
        }
    }

    #[test]
    fn handles_pre_abort_mid_walk_abort_batch_cap_and_prime_cycle() {
        let n = 4_294_967_291u64.wrapping_mul(4_294_967_279u64);
        let monty = MontyU64::try_new(n).unwrap();

        let pre_aborted = SearchState::new();
        pre_aborted.signal_found();
        let walk = BrentRhoWalk {
            arith: &monty,
            batch_size: 4,
            max_batches: 100,
        };
        assert!(walk
            .execute(&BigUint::from(1u32), &BigUint::from(2u32), &pre_aborted)
            .is_none());

        let capped_state = SearchState::new();
        let capped_walk = BrentRhoWalk {
            arith: &monty,
            batch_size: 1,
            max_batches: 1,
        };
        assert!(capped_walk
            .execute(&BigUint::from(1u32), &BigUint::from(2u32), &capped_state)
            .is_none());
        assert_eq!(capped_state.batches.load(Ordering::Relaxed), 1);

        let mid_state = SearchState::new();
        let abort_arith = AbortAfterSteps {
            inner: &monty,
            state: &mid_state,
            steps: AtomicU64::new(0),
            abort_at: 5,
        };
        assert_eq!(abort_arith.decode(&abort_arith.one()), BigUint::from(1u32));
        let mid_walk = BrentRhoWalk {
            arith: &abort_arith,
            batch_size: 1,
            max_batches: 100,
        };
        assert!(mid_walk
            .execute(&BigUint::from(1u32), &BigUint::from(2u32), &mid_state)
            .is_none());

        let prime_ctx = MontyU64::try_new(17).unwrap();
        let prime_state = SearchState::new();
        let prime_walk = BrentRhoWalk {
            arith: &prime_ctx,
            batch_size: 32,
            max_batches: 4,
        };
        assert!(prime_walk
            .execute(&BigUint::from(1u32), &BigUint::from(2u32), &prime_state)
            .is_none());
    }
}
