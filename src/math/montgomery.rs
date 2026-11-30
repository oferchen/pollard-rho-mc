use num_bigint::BigUint;
use num_traits::{One, Zero};

/// Strategy trait decoupling modular arithmetic from cycle-detection control flow.
pub trait ModArithmetic: Sync {
    type Elem: Clone + PartialEq + Send;

    fn encode(&self, val: &BigUint) -> Self::Elem;
    fn decode(&self, elem: &Self::Elem) -> BigUint;
    fn one(&self) -> Self::Elem;
    fn poly_step(&self, x: &Self::Elem, c: &Self::Elem) -> Self::Elem;
    fn mul_elems(&self, a: &Self::Elem, b: &Self::Elem) -> Self::Elem;
}

/// Montgomery multiplication context for odd arbitrary-precision moduli `n`.
pub struct MontgomeryContext {
    modulus: BigUint,
    r_bits: usize,
    r_mask: BigUint,
    r2_mod_n: BigUint,
    n_prime_0: u32,
}

impl MontgomeryContext {
    pub fn try_new(n: &BigUint) -> Option<Self> {
        let one = BigUint::one();
        if *n <= one || (n & &one).is_zero() {
            return None;
        }

        let limbs = n.to_u32_digits();
        let k = limbs.len();
        let r_bits = k * 32;
        let r = BigUint::one() << r_bits;
        let r_mask = &r - &one;

        let n0 = limbs[0];
        let mut inv: u32 = 1;
        for _ in 0..5 {
            inv = inv.wrapping_mul(2u32.wrapping_sub(n0.wrapping_mul(inv)));
        }
        let n_prime_0 = inv.wrapping_neg();

        let r_mod_n = &r % n;
        let r2_mod_n = (&r_mod_n * &r_mod_n) % n;

        Some(Self {
            modulus: n.clone(),
            r_bits,
            r_mask,
            r2_mod_n,
            n_prime_0,
        })
    }

    #[inline]
    fn redc(&self, t: &BigUint) -> BigUint {
        let k = self.r_bits / 32;
        let mut acc = t.clone();

        for i in 0..k {
            let acc_digits = acc.to_u32_digits();
            let ai = acc_digits.get(i).copied().unwrap_or(0);
            let m = ai.wrapping_mul(self.n_prime_0);
            let term = (&self.modulus * m) << (i * 32);
            acc += term;
        }

        let mut res = acc >> self.r_bits;
        if res >= self.modulus {
            res -= &self.modulus;
        }
        res
    }
}

impl ModArithmetic for MontgomeryContext {
    type Elem = BigUint;

    #[inline]
    fn encode(&self, val: &BigUint) -> Self::Elem {
        let v = val % &self.modulus;
        self.redc(&(v * &self.r2_mod_n))
    }

    #[inline]
    fn decode(&self, elem: &Self::Elem) -> BigUint {
        self.redc(elem)
    }

    #[inline]
    fn one(&self) -> Self::Elem {
        let _ = &self.r_mask;
        self.redc(&self.r2_mod_n)
    }

    #[inline]
    fn poly_step(&self, x: &Self::Elem, c: &Self::Elem) -> Self::Elem {
        let mut sq = self.redc(&(x * x)) + c;
        if sq >= self.modulus {
            sq -= &self.modulus;
        }
        sq
    }

    #[inline]
    fn mul_elems(&self, a: &Self::Elem, b: &Self::Elem) -> Self::Elem {
        self.redc(&(a * b))
    }
}

/// Fallback modular arithmetic using standard `BigUint` remainder reduction.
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
}
