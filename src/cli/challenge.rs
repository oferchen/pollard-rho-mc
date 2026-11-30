use crate::cli::args::SearchParams;
use num_bigint::BigUint;
use num_traits::{Num, One};

/// Variable bit-width target constructed from a challenge string and optional bit cap.
#[derive(Debug, Clone)]
pub struct ChallengeInput {
    pub target: BigUint,
    pub bit_len: u64,
    pub capped_bits: Option<usize>,
}

impl ChallengeInput {
    pub fn from_params(params: &SearchParams) -> Self {
        let mut n = Self::decode_string(&params.challenge);

        if let Some(limit) = params.bits {
            if n.bits() > limit as u64 {
                let mask = (BigUint::one() << limit) - BigUint::one();
                n &= mask;
            }
        }

        let bit_len = n.bits();
        Self {
            target: n,
            bit_len,
            capped_bits: params.bits,
        }
    }

    fn decode_string(raw: &str) -> BigUint {
        if let Some(hex) = raw.strip_prefix("0x").or_else(|| raw.strip_prefix("0X")) {
            if !hex.is_empty() && hex.chars().all(|c| c.is_ascii_hexdigit()) {
                if let Some(v) = BigUint::from_str_radix(hex, 16).ok() {
                    return v;
                }
            }
        }

        if raw.chars().all(|c| c.is_ascii_digit()) {
            if let Some(v) = BigUint::parse_bytes(raw.as_bytes(), 10) {
                return v;
            }
        }

        BigUint::from_bytes_be(raw.as_bytes())
    }
}
