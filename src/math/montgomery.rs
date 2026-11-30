use crate::math::gcd::{abs_diff_big, gcd_big};
use num_bigint::BigUint;
use num_traits::{One, Zero};

/// Outcome of `gcd(candidate, modulus)` evaluated at batch boundaries or during backtracking.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GcdResult {
    One,
    Modulus,
    Divisor(BigUint),
}

/// Strategy trait decoupling modular representation (fixed-width registers, `u64`-limb Montgomery,
/// or standard `BigUint`) from cycle-detection control flow.
pub trait ModArithmetic: Sync {
    type Elem: Clone + PartialEq + Send + Sync;

    fn encode(&self, val: &BigUint) -> Self::Elem;
    fn decode(&self, elem: &Self::Elem) -> BigUint;
    fn one(&self) -> Self::Elem;
    fn poly_step(&self, x: &Self::Elem, c: &Self::Elem) -> Self::Elem;
    fn mul_elems(&self, a: &Self::Elem, b: &Self::Elem) -> Self::Elem;
    fn abs_diff_elems(&self, a: &Self::Elem, b: &Self::Elem) -> Self::Elem;
    fn gcd_with_modulus(&self, elem: &Self::Elem) -> GcdResult;
}

#[inline]
fn big_to_limbs(val: &BigUint, k: usize) -> Vec<u64> {
    let mut limbs = val.to_u64_digits();
    limbs.resize(k, 0);
    limbs
}

#[inline]
fn limbs_to_big(limbs: &[u64]) -> BigUint {
    let mut u32_digits = Vec::with_capacity(limbs.len() * 2);
    for &w in limbs {
        u32_digits.push(w as u32);
        u32_digits.push((w >> 32) as u32);
    }
    BigUint::from_slice(&u32_digits)
}

#[inline]
fn cmp_ge(a: &[u64], b: &[u64]) -> bool {
    for i in (0..a.len()).rev() {
        if a[i] != b[i] {
            return a[i] > b[i];
        }
    }
    true
}

#[inline]
fn sub_assign_limbs(a: &mut [u64], b: &[u64]) {
    let mut borrow: u64 = 0;
    for i in 0..a.len() {
        let (d1, c1) = a[i].overflowing_sub(b[i]);
        let (d2, c2) = d1.overflowing_sub(borrow);
        a[i] = d2;
        borrow = u64::from(c1 || c2);
    }
}

/// Multi-precision radix-`2^(64k)` Montgomery multiplication context for odd arbitrary-width moduli `n`.
pub struct MontgomeryContext {
    modulus: BigUint,
    modulus_limbs: Vec<u64>,
    one_limbs: Vec<u64>,
    r2_limbs: Vec<u64>,
    n_prime_0: u64,
}

impl MontgomeryContext {
    pub fn try_new(n: &BigUint) -> Option<Self> {
        let one = BigUint::one();
        if *n <= one || (n & &one).is_zero() {
            return None;
        }

        let modulus_limbs = n.to_u64_digits();
        let k = modulus_limbs.len();
        let r_bits = k * 64;
        let r = BigUint::one() << r_bits;

        let n0 = modulus_limbs[0];
        let mut inv = n0;
        for _ in 0..5 {
            inv = inv.wrapping_mul(2u64.wrapping_sub(n0.wrapping_mul(inv)));
        }
        let n_prime_0 = inv.wrapping_neg();

        let r_mod_n = &r % n;
        let r2_mod_n = (&r_mod_n * &r_mod_n) % n;

        Some(Self {
            modulus: n.clone(),
            one_limbs: big_to_limbs(&r_mod_n, k),
            r2_limbs: big_to_limbs(&r2_mod_n, k),
            modulus_limbs,
            n_prime_0,
        })
    }

    #[inline]
    fn redc_buf(&self, buf: &mut [u64]) -> Vec<u64> {
        let k = self.modulus_limbs.len();
        for i in 0..k {
            let m = buf[i].wrapping_mul(self.n_prime_0) as u128;
            let mut carry: u128 = 0;
            for j in 0..k {
                let prod = m * (self.modulus_limbs[j] as u128) + (buf[i + j] as u128) + carry;
                buf[i + j] = prod as u64;
                carry = prod >> 64;
            }
            let mut idx = i + k;
            while carry > 0 {
                let sum = (buf[idx] as u128) + carry;
                buf[idx] = sum as u64;
                carry = sum >> 64;
                idx += 1;
            }
        }

        let mut res = buf[k..2 * k].to_vec();
        if buf[2 * k] > 0 || cmp_ge(&res, &self.modulus_limbs) {
            sub_assign_limbs(&mut res, &self.modulus_limbs);
        }
        res
    }

    #[inline]
    fn mul_limbs(&self, a: &[u64], b: &[u64]) -> Vec<u64> {
        let k = self.modulus_limbs.len();
        let mut buf = vec![0u64; 2 * k + 1];
        for i in 0..k {
            let mut carry: u128 = 0;
            let ai = a[i] as u128;
            for j in 0..k {
                let prod = ai * (b[j] as u128) + (buf[i + j] as u128) + carry;
                buf[i + j] = prod as u64;
                carry = prod >> 64;
            }
            buf[i + k] = carry as u64;
        }
        self.redc_buf(&mut buf)
    }
}

impl ModArithmetic for MontgomeryContext {
    type Elem = Vec<u64>;

    #[inline]
    fn encode(&self, val: &BigUint) -> Self::Elem {
        let k = self.modulus_limbs.len();
        let v = big_to_limbs(&(val % &self.modulus), k);
        self.mul_limbs(&v, &self.r2_limbs)
    }

    #[inline]
    fn decode(&self, elem: &Self::Elem) -> BigUint {
        let k = self.modulus_limbs.len();
        let mut buf = vec![0u64; 2 * k + 1];
        buf[..k].copy_from_slice(&elem[..k]);
        limbs_to_big(&self.redc_buf(&mut buf))
    }

    #[inline]
    fn one(&self) -> Self::Elem {
        self.one_limbs.clone()
    }

    #[inline]
    fn poly_step(&self, x: &Self::Elem, c: &Self::Elem) -> Self::Elem {
        let mut sq = self.mul_limbs(x, x);
        let mut carry: u64 = 0;
        for i in 0..sq.len() {
            let (s1, c1) = sq[i].overflowing_add(c[i]);
            let (s2, c2) = s1.overflowing_add(carry);
            sq[i] = s2;
            carry = u64::from(c1 || c2);
        }
        if carry > 0 || cmp_ge(&sq, &self.modulus_limbs) {
            sub_assign_limbs(&mut sq, &self.modulus_limbs);
        }
        sq
    }

    #[inline]
    fn mul_elems(&self, a: &Self::Elem, b: &Self::Elem) -> Self::Elem {
        self.mul_limbs(a, b)
    }

    #[inline]
    fn abs_diff_elems(&self, a: &Self::Elem, b: &Self::Elem) -> Self::Elem {
        if cmp_ge(a, b) {
            let mut out = a.clone();
            sub_assign_limbs(&mut out, b);
            out
        } else {
            let mut out = b.clone();
            sub_assign_limbs(&mut out, a);
            out
        }
    }

    #[inline]
    fn gcd_with_modulus(&self, elem: &Self::Elem) -> GcdResult {
        let g = gcd_big(self.decode(elem), self.modulus.clone());
        if g.is_one() {
            GcdResult::One
        } else if g == self.modulus {
            GcdResult::Modulus
        } else {
            GcdResult::Divisor(g)
        }
    }
}

/// Fallback modular arithmetic using standard `BigUint` remainder reduction (supports even moduli).
pub struct StandardModContext {
    modulus: BigUint,
}

impl StandardModContext {
    pub fn new(modulus: BigUint) -> Self {
        Self { modulus }
    }
}

impl ModArithmetic for StandardModContext {
    type Elem = BigUint;

    #[inline]
    fn encode(&self, val: &BigUint) -> Self::Elem {
        val % &self.modulus
    }

    #[inline]
    fn decode(&self, elem: &Self::Elem) -> BigUint {
        elem.clone()
    }

    #[inline]
    fn one(&self) -> Self::Elem {
        BigUint::one()
    }

    #[inline]
    fn poly_step(&self, x: &Self::Elem, c: &Self::Elem) -> Self::Elem {
        ((x * x) + c) % &self.modulus
    }

    #[inline]
    fn mul_elems(&self, a: &Self::Elem, b: &Self::Elem) -> Self::Elem {
        (a * b) % &self.modulus
    }

    #[inline]
    fn abs_diff_elems(&self, a: &Self::Elem, b: &Self::Elem) -> Self::Elem {
        abs_diff_big(a, b)
    }

    #[inline]
    fn gcd_with_modulus(&self, elem: &Self::Elem) -> GcdResult {
        let g = gcd_big(self.decode(elem), self.modulus.clone());
        if g.is_one() {
            GcdResult::One
        } else if g == self.modulus {
            GcdResult::Modulus
        } else {
            GcdResult::Divisor(g)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn montgomery_rejects_invalid_and_even_moduli() {
        assert!(MontgomeryContext::try_new(&BigUint::ZERO).is_none());
        assert!(MontgomeryContext::try_new(&BigUint::one()).is_none());
        assert!(MontgomeryContext::try_new(&BigUint::from(2u32)).is_none());
        assert!(MontgomeryContext::try_new(&BigUint::from(100u32)).is_none());
        assert!(MontgomeryContext::try_new(&(BigUint::one() << 100)).is_none());
    }

    #[test]
    fn montgomery_matches_standard_across_all_residues_and_gcd_outcomes() {
        let n_small = BigUint::from(15u32);
        let monty = MontgomeryContext::try_new(&n_small).expect("15 is odd > 1");
        let std_ctx = StandardModContext::new(n_small.clone());

        assert_eq!(monty.decode(&monty.one()), BigUint::one());
        assert_eq!(std_ctx.decode(&std_ctx.one()), BigUint::one());
        assert_eq!(monty.gcd_with_modulus(&monty.one()), GcdResult::One);
        assert_eq!(std_ctx.gcd_with_modulus(&std_ctx.one()), GcdResult::One);
        assert_eq!(
            monty.gcd_with_modulus(&monty.encode(&BigUint::ZERO)),
            GcdResult::Modulus
        );
        assert_eq!(std_ctx.gcd_with_modulus(&BigUint::ZERO), GcdResult::Modulus);
        assert_eq!(
            monty.gcd_with_modulus(&monty.encode(&BigUint::from(6u32))),
            GcdResult::Divisor(BigUint::from(3u32))
        );
        assert_eq!(
            std_ctx.gcd_with_modulus(&BigUint::from(10u32)),
            GcdResult::Divisor(BigUint::from(5u32))
        );

        for xv in 0u32..18 {
            let x_big = BigUint::from(xv);
            let xm = monty.encode(&x_big);
            let xs = std_ctx.encode(&x_big);
            assert_eq!(monty.decode(&xm), std_ctx.decode(&xs));

            for cv in 0u32..15 {
                let c_big = BigUint::from(cv);
                let cm = monty.encode(&c_big);
                let cs = std_ctx.encode(&c_big);

                assert_eq!(
                    monty.decode(&monty.poly_step(&xm, &cm)),
                    std_ctx.decode(&std_ctx.poly_step(&xs, &cs))
                );
                assert_eq!(
                    monty.decode(&monty.mul_elems(&xm, &cm)),
                    std_ctx.decode(&std_ctx.mul_elems(&xs, &cs))
                );

                let diff_m = monty.abs_diff_elems(&xm, &cm);
                let diff_rev = monty.abs_diff_elems(&cm, &xm);
                assert_eq!(diff_m, diff_rev);
            }
        }
        assert_eq!(
            std_ctx.abs_diff_elems(&BigUint::from(3u32), &BigUint::from(9u32)),
            BigUint::from(6u32)
        );
        assert_eq!(
            std_ctx.abs_diff_elems(&BigUint::from(9u32), &BigUint::from(3u32)),
            BigUint::from(6u32)
        );
    }

    #[test]
    fn montgomery_supports_multi_limb_and_high_bit_carry_moduli() {
        // 3-limb modulus with top bit set in top limb to exercise top-limb carry propagation in redc_buf and poly_step
        let n = (BigUint::from(u64::MAX - 58) << 128)
            + (BigUint::from(u64::MAX) << 64)
            + BigUint::from(u64::MAX);
        let monty = MontgomeryContext::try_new(&n).expect("odd 192-bit modulus");
        let std_ctx = StandardModContext::new(n.clone());

        let a = &n - BigUint::from(1u32);
        let b = &n - BigUint::from(2u32);
        let c = &n - BigUint::from(1u32);

        let am = monty.encode(&a);
        let bm = monty.encode(&b);
        let cm = monty.encode(&c);

        let as_ = std_ctx.encode(&a);
        let bs = std_ctx.encode(&b);
        let cs = std_ctx.encode(&c);

        assert_eq!(
            monty.decode(&monty.mul_elems(&am, &bm)),
            std_ctx.decode(&std_ctx.mul_elems(&as_, &bs))
        );
        assert_eq!(
            monty.decode(&monty.poly_step(&am, &cm)),
            std_ctx.decode(&std_ctx.poly_step(&as_, &cs))
        );
        assert_eq!(
            monty.abs_diff_elems(&am, &bm),
            monty.abs_diff_elems(&bm, &am)
        );
    }
}
