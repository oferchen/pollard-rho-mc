use crate::engine::state::SearchState;
use crate::math::montgomery::{GcdResult, ModArithmetic};
use num_bigint::BigUint;

/// Vectorized 2-lane counter update using `aarch64` NEON `uint64x2_t` with portable fallback.
#[inline(always)]
pub fn simd_add_u64x2(a: [u64; 2], b: [u64; 2]) -> [u64; 2] {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use core::arch::aarch64::{uint64x2_t, vaddq_u64, vld1q_u64, vst1q_u64};
        let va: uint64x2_t = vld1q_u64(a.as_ptr());
        let vb: uint64x2_t = vld1q_u64(b.as_ptr());
        let mut out = [0u64; 2];
        vst1q_u64(out.as_mut_ptr(), vaddq_u64(va, vb));
        out
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        [a[0].wrapping_add(b[0]), a[1].wrapping_add(b[1])]
    }
}

/// Vectorized 2-lane unsigned absolute difference `|a[i] - b[i]|` via `aarch64` NEON
/// (`vcgtq_u64` + `vbslq_u64` + `vsubq_u64`) with portable fallback.
#[inline(always)]
pub fn simd_abs_diff_u64x2(a: [u64; 2], b: [u64; 2]) -> [u64; 2] {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use core::arch::aarch64::{
            uint64x2_t, vbslq_u64, vcgtq_u64, vld1q_u64, vst1q_u64, vsubq_u64,
        };
        let va: uint64x2_t = vld1q_u64(a.as_ptr());
        let vb: uint64x2_t = vld1q_u64(b.as_ptr());
        let mask = vcgtq_u64(va, vb);
        let hi = vbslq_u64(mask, va, vb);
        let lo = vbslq_u64(mask, vb, va);
        let mut out = [0u64; 2];
        vst1q_u64(out.as_mut_ptr(), vsubq_u64(hi, lo));
        out
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        [a[0].abs_diff(b[0]), a[1].abs_diff(b[1])]
    }
}

/// Vectorized bitwise XOR across 4x `u32` limb words via `aarch64` NEON `uint32x4_t`
/// (with portable scalar fallback) for fast state mixing/seeding across lanes.
#[inline(always)]
pub fn simd_mix_limbs_u32x4(a: [u32; 4], b: [u32; 4]) -> [u32; 4] {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use core::arch::aarch64::{uint32x4_t, veorq_u32, vld1q_u32, vst1q_u32};
        let va: uint32x4_t = vld1q_u32(a.as_ptr());
        let vb: uint32x4_t = vld1q_u32(b.as_ptr());
        let mut out = [0u32; 4];
        vst1q_u32(out.as_mut_ptr(), veorq_u32(va, vb));
        out
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        [a[0] ^ b[0], a[1] ^ b[1], a[2] ^ b[2], a[3] ^ b[3]]
    }
}

/// Dual-lane lockstep Brent walk driving two independent `(c, y0)` trajectories per worker
/// to saturate superscalar integer multiply units and amortize batch GCD checks across both lanes.
pub struct SimdDualLaneWalk<'a, M: ModArithmetic> {
    pub arith: &'a M,
    pub batch_size: u64,
    pub max_batches: u64,
}

impl<'a, M: ModArithmetic> SimdDualLaneWalk<'a, M> {
    pub fn execute(
        &self,
        c_seeds: [&BigUint; 2],
        y0_seeds: [&BigUint; 2],
        state: &SearchState,
    ) -> Option<BigUint> {
        let one = self.arith.one();
        let mut c = [self.arith.encode(c_seeds[0]), self.arith.encode(c_seeds[1])];
        let mut y = [
            self.arith.encode(y0_seeds[0]),
            self.arith.encode(y0_seeds[1]),
        ];
        let mut x: [M::Elem; 2];
        let mut ys = [y[0].clone(), y[1].clone()];
        let mut q = [one.clone(), one.clone()];

        let mut r: u64 = 1;
        let mut batches: u64 = 0;
        let mut step_lanes = [0u64; 2];

        loop {
            if state.should_abort() || batches >= self.max_batches {
                state.record_batches(batches);
                return None;
            }

            x = [y[0].clone(), y[1].clone()];

            for _ in 0..r {
                y[0] = self.arith.poly_step(&y[0], &c[0]);
                y[1] = self.arith.poly_step(&y[1], &c[1]);
            }

            let mut k: u64 = 0;
            while k < r {
                if state.should_abort() || batches >= self.max_batches {
                    state.record_batches(batches);
                    return None;
                }

                ys[0] = y[0].clone();
                ys[1] = y[1].clone();
                let lim = self.batch_size.min(r - k);

                for _ in 0..lim {
                    y[0] = self.arith.poly_step(&y[0], &c[0]);
                    y[1] = self.arith.poly_step(&y[1], &c[1]);

                    let d0 = self.arith.abs_diff_elems(&x[0], &y[0]);
                    let d1 = self.arith.abs_diff_elems(&x[1], &y[1]);
                    q[0] = self.arith.mul_elems(&q[0], &d0);
                    q[1] = self.arith.mul_elems(&q[1], &d1);
                }

                step_lanes = simd_add_u64x2(step_lanes, [lim, lim]);
                let _ = step_lanes;
                batches += 1;
                k += lim;

                // Fast joint GCD check: gcd(q0 * q1, n) == 1 implies both lanes are coprime to n.
                let combined = self.arith.mul_elems(&q[0], &q[1]);
                if matches!(self.arith.gcd_with_modulus(&combined), GcdResult::One) {
                    continue;
                }

                for lane in 0..2 {
                    match self.arith.gcd_with_modulus(&q[lane]) {
                        GcdResult::One => {}
                        GcdResult::Divisor(d) => {
                            state.record_batches(batches);
                            state.signal_found();
                            return Some(d);
                        }
                        GcdResult::Modulus => loop {
                            ys[lane] = self.arith.poly_step(&ys[lane], &c[lane]);
                            let diff = self.arith.abs_diff_elems(&x[lane], &ys[lane]);
                            match self.arith.gcd_with_modulus(&diff) {
                                GcdResult::One => {}
                                GcdResult::Divisor(d) => {
                                    state.record_batches(batches);
                                    state.signal_found();
                                    return Some(d);
                                }
                                GcdResult::Modulus => {
                                    c[lane] = self.arith.poly_step(&c[lane], &one);
                                    y[lane] = self.arith.poly_step(&y[lane], &one);
                                    x[lane] = y[lane].clone();
                                    q[lane] = one.clone();
                                    break;
                                }
                            }
                        },
                    }
                }
            }

            r <<= 1;
        }
    }
}

/// Specialized `u64` dual-lane SIMD walk fusing `MontyU64` arithmetic with `simd_abs_diff_u64x2` NEON lanes.
pub struct SimdU64DualLaneWalk<'a> {
    pub arith: &'a crate::math::fixed_montgomery::MontyU64,
    pub batch_size: u64,
    pub max_batches: u64,
}

impl<'a> SimdU64DualLaneWalk<'a> {
    pub fn execute(
        &self,
        c_seeds: [u64; 2],
        y0_seeds: [u64; 2],
        state: &SearchState,
    ) -> Option<BigUint> {
        let m = self.arith;
        let one = m.one();
        let mut c = [m.encode_u64(c_seeds[0]), m.encode_u64(c_seeds[1])];
        let mut y = [m.encode_u64(y0_seeds[0]), m.encode_u64(y0_seeds[1])];
        let mut x: [u64; 2];
        let mut ys: [u64; 2];
        let mut q = [one, one];

        let mut r: u64 = 1;
        let mut batches: u64 = 0;
        let mut step_lanes = [0u64; 2];

        loop {
            if state.should_abort() || batches >= self.max_batches {
                state.record_batches(batches);
                return None;
            }

            x = y;
            for _ in 0..r {
                y[0] = m.poly_step(&y[0], &c[0]);
                y[1] = m.poly_step(&y[1], &c[1]);
            }

            let mut k: u64 = 0;
            while k < r {
                if state.should_abort() || batches >= self.max_batches {
                    state.record_batches(batches);
                    return None;
                }

                ys = y;
                let lim = self.batch_size.min(r - k);

                for _ in 0..lim {
                    y[0] = m.poly_step(&y[0], &c[0]);
                    y[1] = m.poly_step(&y[1], &c[1]);
                    let diffs = simd_abs_diff_u64x2(x, y);
                    q[0] = m.mul_elems(&q[0], &diffs[0]);
                    q[1] = m.mul_elems(&q[1], &diffs[1]);
                }

                step_lanes = simd_add_u64x2(step_lanes, [lim, lim]);
                let _ = step_lanes;
                batches += 1;
                k += lim;

                let combined = m.mul_elems(&q[0], &q[1]);
                if matches!(m.gcd_with_modulus(&combined), GcdResult::One) {
                    continue;
                }

                for lane in 0..2 {
                    match m.gcd_with_modulus(&q[lane]) {
                        GcdResult::One => {}
                        GcdResult::Divisor(d) => {
                            state.record_batches(batches);
                            state.signal_found();
                            return Some(d);
                        }
                        GcdResult::Modulus => loop {
                            ys[lane] = m.poly_step(&ys[lane], &c[lane]);
                            let diff = x[lane].abs_diff(ys[lane]);
                            match m.gcd_with_modulus(&diff) {
                                GcdResult::One => {}
                                GcdResult::Divisor(d) => {
                                    state.record_batches(batches);
                                    state.signal_found();
                                    return Some(d);
                                }
                                GcdResult::Modulus => {
                                    c[lane] = m.add_mod(c[lane], one);
                                    y[lane] = m.add_mod(y[lane], one);
                                    x[lane] = y[lane];
                                    q[lane] = one;
                                    break;
                                }
                            }
                        },
                    }
                }
            }

            r <<= 1;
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
    fn vector_helpers_compute_expected_lanes() {
        assert_eq!(simd_add_u64x2([10, u64::MAX], [25, 1]), [35, 0]);
        assert_eq!(simd_abs_diff_u64x2([100, 7], [25, 30]), [75, 23]);
        assert_eq!(
            simd_mix_limbs_u32x4(
                [0xffff_0000, 0x1234_5678, 0, u32::MAX],
                [0x0000_ffff, 0x1234_5678, 42, u32::MAX]
            ),
            [u32::MAX, 0, 42, 0]
        );
    }

    #[test]
    fn generic_and_u64_dual_lane_walks_factor_direct_and_overshoot_targets() {
        let monty = MontyU64::try_new(8051).unwrap();
        let c0 = BigUint::from(1u32);
        let c1 = BigUint::from(3u32);
        let y0 = BigUint::from(2u32);
        let y1 = BigUint::from(5u32);

        let state = SearchState::new();
        let walk = SimdDualLaneWalk {
            arith: &monty,
            batch_size: 1,
            max_batches: 10_000,
        };
        let d = walk
            .execute([&c0, &c1], [&y0, &y1], &state)
            .expect("should factor 8051");
        assert!([BigUint::from(83u32), BigUint::from(97u32)].contains(&d));

        let state_u64 = SearchState::new();
        let walk_u64 = SimdU64DualLaneWalk {
            arith: &monty,
            batch_size: 1,
            max_batches: 10_000,
        };
        let d_u64 = walk_u64
            .execute([1, 3], [2, 5], &state_u64)
            .expect("u64 walk should factor 8051");
        assert!([BigUint::from(83u32), BigUint::from(97u32)].contains(&d_u64));

        // Overshoot GcdResult::Modulus on 91 = 7 * 13 and 143 = 11 * 13 for both generic and specialized u64 walk
        for (target, p, q) in [(91u64, 7u32, 13u32), (143u64, 11u32, 13u32)] {
            let std_ctx = StandardModContext::new(BigUint::from(target));
            let walk_bt = SimdDualLaneWalk {
                arith: &std_ctx,
                batch_size: 128,
                max_batches: 100,
            };
            let d_bt = walk_bt
                .execute([&c0, &c0], [&y0, &y0], &SearchState::new())
                .unwrap();
            assert!([BigUint::from(p), BigUint::from(q)].contains(&d_bt));

            let monty_ctx = MontyU64::try_new(target).unwrap();
            let walk_bt_u64 = SimdU64DualLaneWalk {
                arith: &monty_ctx,
                batch_size: 128,
                max_batches: 100,
            };
            let d_bt_u64 = walk_bt_u64
                .execute([1, 1], [2, 2], &SearchState::new())
                .unwrap();
            assert!([BigUint::from(p), BigUint::from(q)].contains(&d_bt_u64));
        }
    }

    #[test]
    fn dual_lane_walks_respect_abort_caps_and_reset_trivial_collisions() {
        let n = 4_294_967_291u64.wrapping_mul(4_294_967_279u64);
        let monty = MontyU64::try_new(n).unwrap();
        let c0 = BigUint::from(1u32);
        let c1 = BigUint::from(3u32);
        let y0 = BigUint::from(2u32);
        let y1 = BigUint::from(5u32);

        // Generic pre-abort, zero-batch, inner cap, mid-abort, and prime collision reset
        let pre_state = SearchState::new();
        pre_state.signal_found();
        assert!(SimdDualLaneWalk {
            arith: &monty,
            batch_size: 4,
            max_batches: 100
        }
        .execute([&c0, &c1], [&y0, &y1], &pre_state)
        .is_none());
        assert!(SimdDualLaneWalk {
            arith: &monty,
            batch_size: 4,
            max_batches: 0
        }
        .execute([&c0, &c1], [&y0, &y1], &SearchState::new())
        .is_none());
        assert!(SimdDualLaneWalk {
            arith: &monty,
            batch_size: 1,
            max_batches: 2
        }
        .execute([&c0, &c1], [&y0, &y1], &SearchState::new())
        .is_none());

        let mid_state = SearchState::new();
        let abort_arith = AbortAfterSteps {
            inner: &monty,
            state: &mid_state,
            steps: AtomicU64::new(0),
            abort_at: 10,
        };
        assert_eq!(abort_arith.decode(&abort_arith.one()), BigUint::from(1u32));
        assert!(SimdDualLaneWalk {
            arith: &abort_arith,
            batch_size: 1,
            max_batches: 100
        }
        .execute([&c0, &c1], [&y0, &y1], &mid_state)
        .is_none());

        let prime_ctx = MontyU64::try_new(17).unwrap();
        assert!(SimdDualLaneWalk {
            arith: &prime_ctx,
            batch_size: 32,
            max_batches: 4
        }
        .execute([&c0, &c1], [&y0, &y1], &SearchState::new())
        .is_none());

        // Specialized u64 walk: pre-abort, zero-batch, inner cap, and prime collision reset
        assert!(SimdU64DualLaneWalk {
            arith: &monty,
            batch_size: 4,
            max_batches: 100
        }
        .execute([1, 3], [2, 5], &pre_state)
        .is_none());
        assert!(SimdU64DualLaneWalk {
            arith: &monty,
            batch_size: 4,
            max_batches: 0
        }
        .execute([1, 3], [2, 5], &SearchState::new())
        .is_none());
        assert!(SimdU64DualLaneWalk {
            arith: &monty,
            batch_size: 1,
            max_batches: 2
        }
        .execute([1, 3], [2, 5], &SearchState::new())
        .is_none());
        assert!(SimdU64DualLaneWalk {
            arith: &prime_ctx,
            batch_size: 32,
            max_batches: 4
        }
        .execute([1, 3], [2, 5], &SearchState::new())
        .is_none());
    }
}
