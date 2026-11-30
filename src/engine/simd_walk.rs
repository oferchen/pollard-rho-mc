use crate::engine::state::SearchState;
use crate::math::gcd::{abs_diff_big, gcd_big};
use crate::math::montgomery::ModArithmetic;
use num_bigint::BigUint;
use num_traits::One;

/// Vectorized 2-lane counter update using `aarch64` NEON `uint64x2_t` with portable fallback.
#[inline]
fn simd_add_u64x2(a: [u64; 2], b: [u64; 2]) -> [u64; 2] {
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

/// Vectorized bitwise XOR across 4x `u32` limb words via `aarch64` NEON `uint32x4_t`
/// (with portable scalar fallback) for fast state mixing/seeding across lanes.
#[inline]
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

/// Dual-lane lockstep Brent walk driving two independent `(c, y0)` trajectories per worker.
pub struct SimdDualLaneWalk<'a, M: ModArithmetic<Elem = BigUint>> {
    pub n: &'a BigUint,
    pub arith: &'a M,
    pub batch_size: u64,
    pub max_batches: u64,
}

impl<'a, M: ModArithmetic<Elem = BigUint>> SimdDualLaneWalk<'a, M> {
    pub fn execute(
        &self,
        c_seeds: [BigUint; 2],
        y0_seeds: [BigUint; 2],
        state: &SearchState,
    ) -> Option<BigUint> {
        let one = BigUint::one();
        let n = self.n;
        let c = [self.arith.encode(&c_seeds[0]), self.arith.encode(&c_seeds[1])];
        let mut y = [
            self.arith.encode(&y0_seeds[0]),
            self.arith.encode(&y0_seeds[1]),
        ];
        let mut x = [y[0].clone(), y[1].clone()];
        let mut ys = [y[0].clone(), y[1].clone()];
        let mut q = [self.arith.one(), self.arith.one()];

        let mut r: u64 = 1;
        let mut batches: u64 = 0;
        let mut step_lanes = [0u64; 2];

        loop {
            if state.should_abort() || batches >= self.max_batches {
                state.record_batches(batches);
                return None;
            }

            x[0] = y[0].clone();
            x[1] = y[1].clone();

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

                    let d0 = self.arith.encode(&abs_diff_big(&x[0], &y[0]));
                    let d1 = self.arith.encode(&abs_diff_big(&x[1], &y[1]));
                    q[0] = self.arith.mul_elems(&q[0], &d0);
                    q[1] = self.arith.mul_elems(&q[1], &d1);
                }

                step_lanes = simd_add_u64x2(step_lanes, [lim, lim]);
                batches += 1;
                let _ = step_lanes;

                for lane in 0..2 {
                    let mut g = gcd_big(self.arith.decode(&q[lane]), n.clone());
                    if g > one {
                        state.record_batches(batches);
                        if &g == n {
                            loop {
                                ys[lane] = self.arith.poly_step(&ys[lane], &c[lane]);
                                let diff = abs_diff_big(&x[lane], &ys[lane]);
                                g = gcd_big(diff, n.clone());
                                if g > one {
                                    break;
                                }
                            }
                        }
                        if &g > &one && &g < n {
                            state.signal_found();
                            return Some(g);
                        }
                        q[lane] = self.arith.one();
                    }
                }

                k += lim;
            }

            r <<= 1;
        }
    }
}
