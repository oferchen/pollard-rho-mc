use crate::engine::state::SearchState;
use crate::math::gcd::{abs_diff_big, gcd_big};
use crate::math::montgomery::ModArithmetic;
use num_bigint::BigUint;
use num_traits::One;

/// Brent's cycle-detection walk parameterized over `ModArithmetic` (Montgomery or Standard).
pub struct BrentRhoWalk<'a, M: ModArithmetic<Elem = BigUint>> {
    pub n: &'a BigUint,
    pub arith: &'a M,
    pub batch_size: u64,
    pub max_batches: u64,
}

impl<'a, M: ModArithmetic<Elem = BigUint>> BrentRhoWalk<'a, M> {
    pub fn execute(&self, c_seed: &BigUint, y0_seed: &BigUint, state: &SearchState) -> Option<BigUint> {
        let one = BigUint::one();
        let n = self.n;
        let c = self.arith.encode(c_seed);
        let mut y = self.arith.encode(y0_seed);

        let mut g = BigUint::one();
        let mut r: u64 = 1;
        let mut q = self.arith.one();
        let mut x = y.clone();
        let mut ys = y.clone();
        let mut local_batches: u64 = 0;

        while g == one {
            if state.should_abort() {
                state.record_batches(local_batches);
                return None;
            }

            x = y.clone();
            for _ in 0..r {
                y = self.arith.poly_step(&y, &c);
            }

            let mut k: u64 = 0;
            while k < r && g == one {
                if local_batches >= self.max_batches || state.should_abort() {
                    state.record_batches(local_batches);
                    return None;
                }

                ys = y.clone();
                let lim = self.batch_size.min(r - k);
                for _ in 0..lim {
                    y = self.arith.poly_step(&y, &c);
                    let diff = abs_diff_big(&x, &y);
                    let diff_enc = self.arith.encode(&diff);
                    q = self.arith.mul_elems(&q, &diff_enc);
                }

                g = gcd_big(self.arith.decode(&q), n.clone());
                k += lim;
                local_batches += 1;
            }

            r <<= 1;
        }

        state.record_batches(local_batches);

        if &g == n {
            loop {
                ys = self.arith.poly_step(&ys, &c);
                let diff = abs_diff_big(&x, &ys);
                g = gcd_big(diff, n.clone());
                if g > one {
                    break;
                }
            }
        }

        if &g > &one && &g < n {
            state.signal_found();
            Some(g)
        } else {
            None
        }
    }
}
