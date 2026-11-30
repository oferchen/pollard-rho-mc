use crate::math::gcd::{gcd_u128, gcd_u64};
use crate::math::montgomery::{GcdResult, ModArithmetic};
use num_bigint::BigUint;

/// Zero-allocation radix-`2^64` Montgomery arithmetic context for odd moduli `1 < n < 2^64`.
#[derive(Debug, Clone, Copy)]
pub struct MontyU64 {
    modulus: u64,
    r_mod_n: u64,
    r2_mod_n: u64,
    n_prime: u64,
}

impl MontyU64 {
    pub fn try_new(n: u64) -> Option<Self> {
        if n <= 1 || (n & 1) == 0 {
            return None;
        }

        // Newton-Raphson inverse mod 2^64: odd n satisfies n * n == 1 (mod 8), doubling precision 5x -> 96 bits.
        let mut inv = n;
        for _ in 0..5 {
            inv = inv.wrapping_mul(2u64.wrapping_sub(n.wrapping_mul(inv)));
        }
        let n_prime = inv.wrapping_neg();

        // R = 2^64 == (2^64 - n) (mod n) = n.wrapping_neg() (mod n).
        let r_mod_n = (n.wrapping_neg() % n) as u128;
        let r2_mod_n = ((r_mod_n * r_mod_n) % (n as u128)) as u64;

        Some(Self {
            modulus: n,
            r_mod_n: r_mod_n as u64,
            r2_mod_n,
            n_prime,
        })
    }

    #[inline(always)]
    pub const fn modulus(&self) -> u64 {
        self.modulus
    }

    #[inline(always)]
    pub fn redc(&self, t: u128) -> u64 {
        let m = (t as u64).wrapping_mul(self.n_prime);
        let mn = (m as u128) * (self.modulus as u128);
        let (sum, carry) = t.overflowing_add(mn);
        let u = (sum >> 64) as u64;
        if carry || u >= self.modulus {
            u.wrapping_sub(self.modulus)
        } else {
            u
        }
    }

    #[inline(always)]
    pub fn add_mod(&self, a: u64, b: u64) -> u64 {
        let (sum, carry) = a.overflowing_add(b);
        if carry || sum >= self.modulus {
            sum.wrapping_sub(self.modulus)
        } else {
            sum
        }
    }

    #[inline]
    pub fn encode_u64(&self, val: u64) -> u64 {
        let v = val % self.modulus;
        self.redc((v as u128) * (self.r2_mod_n as u128))
    }

    #[inline]
    pub fn pow_mod(&self, base: u64, mut exp: u64) -> u64 {
        let mut acc = self.r_mod_n;
        let mut b = self.encode_u64(base);
        while exp > 0 {
            if (exp & 1) != 0 {
                acc = self.redc((acc as u128) * (b as u128));
            }
            b = self.redc((b as u128) * (b as u128));
            exp >>= 1;
        }
        self.redc(acc as u128)
    }
}

impl ModArithmetic for MontyU64 {
    type Elem = u64;

    #[inline]
    fn encode(&self, val: &BigUint) -> u64 {
        let rem = val % BigUint::from(self.modulus);
        let v = rem.to_u64_digits().first().copied().unwrap_or(0);
        self.encode_u64(v)
    }

    #[inline]
    fn decode(&self, elem: &u64) -> BigUint {
        BigUint::from(self.redc(*elem as u128))
    }

    #[inline(always)]
    fn one(&self) -> u64 {
        self.r_mod_n
    }

    #[inline(always)]
    fn poly_step(&self, x: &u64, c: &u64) -> u64 {
        let sq = self.redc((*x as u128) * (*x as u128));
        self.add_mod(sq, *c)
    }

    #[inline(always)]
    fn mul_elems(&self, a: &u64, b: &u64) -> u64 {
        self.redc((*a as u128) * (*b as u128))
    }

    #[inline(always)]
    fn abs_diff_elems(&self, a: &u64, b: &u64) -> u64 {
        a.abs_diff(*b)
    }

    #[inline]
    fn gcd_with_modulus(&self, elem: &u64) -> GcdResult {
        let g = gcd_u64(*elem, self.modulus);
        if g == 1 {
            GcdResult::One
        } else if g == self.modulus {
            GcdResult::Modulus
        } else {
            GcdResult::Divisor(BigUint::from(g))
        }
    }
}

/// Full 128x128 -> 256-bit unsigned multiplication returning `(lo, hi)`.
#[inline(always)]
pub fn widening_mul_u128(a: u128, b: u128) -> (u128, u128) {
    let a_lo = a as u64 as u128;
    let a_hi = a >> 64;
    let b_lo = b as u64 as u128;
    let b_hi = b >> 64;

    let p0 = a_lo * b_lo;
    let p1 = a_lo * b_hi;
    let p2 = a_hi * b_lo;
    let p3 = a_hi * b_hi;

    let mid = (p0 >> 64) + (p1 as u64 as u128) + (p2 as u64 as u128);
    let lo = (p0 as u64 as u128) | (mid << 64);
    let hi = p3 + (p1 >> 64) + (p2 >> 64) + (mid >> 64);
    (lo, hi)
}

/// Zero-allocation radix-`2^128` Montgomery arithmetic context for odd moduli `1 < n < 2^128`.
#[derive(Debug, Clone, Copy)]
pub struct MontyU128 {
    modulus: u128,
    r_mod_n: u128,
    r2_mod_n: u128,
    n_prime: u128,
}

impl MontyU128 {
    pub fn try_new(n: u128) -> Option<Self> {
        if n <= 1 || (n & 1) == 0 {
            return None;
        }

        // 6 Newton-Raphson doublings from 3-bit seed `inv = n` -> 192 bits >= 128 bits.
        let mut inv = n;
        for _ in 0..6 {
            inv = inv.wrapping_mul(2u128.wrapping_sub(n.wrapping_mul(inv)));
        }
        let n_prime = inv.wrapping_neg();

        let r_mod_n = n.wrapping_neg() % n;
        let mut r2_mod_n = r_mod_n;
        for _ in 0..128 {
            let (sum, carry) = r2_mod_n.overflowing_add(r2_mod_n);
            r2_mod_n = if carry || sum >= n {
                sum.wrapping_sub(n)
            } else {
                sum
            };
        }

        Some(Self {
            modulus: n,
            r_mod_n,
            r2_mod_n,
            n_prime,
        })
    }

    #[inline(always)]
    pub fn redc(&self, lo: u128, hi: u128) -> u128 {
        let m = lo.wrapping_mul(self.n_prime);
        let (mn_lo, mn_hi) = widening_mul_u128(m, self.modulus);
        let (_, c0) = lo.overflowing_add(mn_lo);
        let (sum1, c1) = hi.overflowing_add(mn_hi);
        let (u, c2) = sum1.overflowing_add(u128::from(c0));
        if c1 || c2 || u >= self.modulus {
            u.wrapping_sub(self.modulus)
        } else {
            u
        }
    }

    #[inline(always)]
    pub fn add_mod(&self, a: u128, b: u128) -> u128 {
        let (sum, carry) = a.overflowing_add(b);
        if carry || sum >= self.modulus {
            sum.wrapping_sub(self.modulus)
        } else {
            sum
        }
    }

    #[inline]
    pub fn encode_u128(&self, val: u128) -> u128 {
        let v = val % self.modulus;
        let (lo, hi) = widening_mul_u128(v, self.r2_mod_n);
        self.redc(lo, hi)
    }
}

impl ModArithmetic for MontyU128 {
    type Elem = u128;

    #[inline]
    fn encode(&self, val: &BigUint) -> u128 {
        let rem = val % BigUint::from(self.modulus);
        let digits = rem.to_u64_digits();
        let lo = digits.first().copied().unwrap_or(0) as u128;
        let hi = digits.get(1).copied().unwrap_or(0) as u128;
        self.encode_u128(lo | (hi << 64))
    }

    #[inline]
    fn decode(&self, elem: &u128) -> BigUint {
        BigUint::from(self.redc(*elem, 0))
    }

    #[inline(always)]
    fn one(&self) -> u128 {
        self.r_mod_n
    }

    #[inline(always)]
    fn poly_step(&self, x: &u128, c: &u128) -> u128 {
        let (lo, hi) = widening_mul_u128(*x, *x);
        let sq = self.redc(lo, hi);
        self.add_mod(sq, *c)
    }

    #[inline(always)]
    fn mul_elems(&self, a: &u128, b: &u128) -> u128 {
        let (lo, hi) = widening_mul_u128(*a, *b);
        self.redc(lo, hi)
    }

    #[inline(always)]
    fn abs_diff_elems(&self, a: &u128, b: &u128) -> u128 {
        a.abs_diff(*b)
    }

    #[inline]
    fn gcd_with_modulus(&self, elem: &u128) -> GcdResult {
        let g = gcd_u128(*elem, self.modulus);
        if g == 1 {
            GcdResult::One
        } else if g == self.modulus {
            GcdResult::Modulus
        } else {
            GcdResult::Divisor(BigUint::from(g))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::montgomery::StandardModContext;

    #[test]
    fn monty_u64_handles_small_and_near_max_moduli() {
        assert!(MontyU64::try_new(0).is_none());
        assert!(MontyU64::try_new(1).is_none());
        assert!(MontyU64::try_new(2).is_none());
        assert!(MontyU64::try_new(100).is_none());

        // Small odd composite n = 15: verify all ModArithmetic operations + GCD classifications
        let m15 = MontyU64::try_new(15).unwrap();
        assert_eq!(m15.modulus(), 15);
        assert_eq!(m15.decode(&m15.one()), BigUint::from(1u32));
        assert_eq!(m15.gcd_with_modulus(&m15.one()), GcdResult::One);
        assert_eq!(m15.gcd_with_modulus(&0), GcdResult::Modulus);
        assert_eq!(
            m15.gcd_with_modulus(&m15.encode(&BigUint::from(6u32))),
            GcdResult::Divisor(BigUint::from(3u32))
        );
        assert_eq!(m15.pow_mod(2, 4), 1);
        assert_eq!(m15.pow_mod(7, 3), (7 * 7 * 7) % 15);

        // Full 64-bit modulus > 2^63 exercising carry branches in redc and add_mod
        let n_hi = u64::MAX - 58; // odd 64-bit prime
        let m_hi = MontyU64::try_new(n_hi).unwrap();
        let std_hi = StandardModContext::new(BigUint::from(n_hi));

        for &x_raw in &[0u64, 1, 2, n_hi - 2, n_hi - 1] {
            let xb = BigUint::from(x_raw);
            let xm = m_hi.encode(&xb);
            let xs = std_hi.encode(&xb);
            assert_eq!(m_hi.decode(&xm), std_hi.decode(&xs));

            let cb = BigUint::from(n_hi - 1);
            let cm = m_hi.encode(&cb);
            let cs = std_hi.encode(&cb);
            assert_eq!(
                m_hi.decode(&m_hi.poly_step(&xm, &cm)),
                std_hi.decode(&std_hi.poly_step(&xs, &cs))
            );
            assert_eq!(
                m_hi.decode(&m_hi.mul_elems(&xm, &cm)),
                std_hi.decode(&std_hi.mul_elems(&xs, &cs))
            );
            assert_eq!(m_hi.abs_diff_elems(&xm, &cm), cm.abs_diff(xm));
        }
    }

    #[test]
    fn monty_u128_handles_small_and_near_max_moduli() {
        assert!(MontyU128::try_new(0).is_none());
        assert!(MontyU128::try_new(1).is_none());
        assert!(MontyU128::try_new(4).is_none());

        let m21 = MontyU128::try_new(21).unwrap();
        assert_eq!(m21.decode(&m21.one()), BigUint::from(1u32));
        assert_eq!(m21.gcd_with_modulus(&m21.one()), GcdResult::One);
        assert_eq!(m21.gcd_with_modulus(&0), GcdResult::Modulus);
        assert_eq!(
            m21.gcd_with_modulus(&m21.encode(&BigUint::from(14u32))),
            GcdResult::Divisor(BigUint::from(7u32))
        );

        // Full 128-bit odd modulus > 2^127 exercising carry branches in widening_mul_u128, redc, and add_mod
        let n_hi = u128::MAX - 158;
        let m_hi = MontyU128::try_new(n_hi).unwrap();
        let std_hi = StandardModContext::new(BigUint::from(n_hi));

        for &x_raw in &[0u128, 1, (1u128 << 96) + 7, n_hi - 2, n_hi - 1] {
            let xb = BigUint::from(x_raw);
            let xm = m_hi.encode(&xb);
            let xs = std_hi.encode(&xb);
            assert_eq!(m_hi.decode(&xm), std_hi.decode(&xs));

            let cb = BigUint::from(n_hi - 1);
            let cm = m_hi.encode(&cb);
            let cs = std_hi.encode(&cb);
            assert_eq!(
                m_hi.decode(&m_hi.poly_step(&xm, &cm)),
                std_hi.decode(&std_hi.poly_step(&xs, &cs))
            );
            assert_eq!(
                m_hi.decode(&m_hi.mul_elems(&xm, &cm)),
                std_hi.decode(&std_hi.mul_elems(&xs, &cs))
            );
            assert_eq!(m_hi.abs_diff_elems(&xm, &cm), cm.abs_diff(xm));
        }
    }
}
