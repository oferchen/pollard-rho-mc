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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::args::{OutputFormat, StrategyKind};

    fn params_with(challenge: &str, bits: Option<usize>) -> SearchParams {
        SearchParams {
            bits,
            challenge: challenge.to_string(),
            workers: 1,
            batch_size: 64,
            max_batches_per_worker: 10,
            strategy: StrategyKind::Auto,
            seed: 1,
            format: OutputFormat::Text,
        }
    }

    #[test]
    fn decodes_decimal_hex_utf8_and_applies_bit_masking() {
        // Decimal without cap
        let dec = ChallengeInput::from_params(&params_with("255", None));
        assert_eq!(dec.target, BigUint::from(255u32));
        assert_eq!(dec.bit_len, 8);
        assert_eq!(dec.capped_bits, None);

        // Lowercase and uppercase 0x hex
        let hex_low = ChallengeInput::from_params(&params_with("0x1ff", None));
        assert_eq!(hex_low.target, BigUint::from(0x1ffu32));

        let hex_up = ChallengeInput::from_params(&params_with("0X1FF", Some(8)));
        assert_eq!(hex_up.target, BigUint::from(0xffu32));
        assert_eq!(hex_up.bit_len, 8);
        assert_eq!(hex_up.capped_bits, Some(8));

        // Cap wider than target leaves target unchanged
        let unmasked = ChallengeInput::from_params(&params_with("15", Some(64)));
        assert_eq!(unmasked.target, BigUint::from(15u32));
        assert_eq!(unmasked.bit_len, 4);

        // Malformed hex prefixes and arbitrary UTF-8 fall back to big-endian bytes
        let empty_hex = ChallengeInput::from_params(&params_with("0x", None));
        assert_eq!(empty_hex.target, BigUint::from_bytes_be(b"0x"));

        let bad_hex = ChallengeInput::from_params(&params_with("0xGHIJ", None));
        assert_eq!(bad_hex.target, BigUint::from_bytes_be(b"0xGHIJ"));

        let utf8 = ChallengeInput::from_params(&params_with("rsa-seed", None));
        assert_eq!(utf8.target, BigUint::from_bytes_be(b"rsa-seed"));

        // Empty string hits empty decimal fallback to from_bytes_be
        let empty = ChallengeInput::from_params(&params_with("", None));
        assert_eq!(empty.target, BigUint::ZERO);
    }
}
