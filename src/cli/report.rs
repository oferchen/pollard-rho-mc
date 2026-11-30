use crate::cli::args::{OutputFormat, SearchParams};
use crate::cli::challenge::ChallengeInput;
use crate::math::prime::PrimeFilter;
use num_bigint::BigUint;
use std::collections::BTreeMap;
use std::fmt::Write;
use std::time::Duration;

/// Immutable telemetry and factorization summary produced by a completed search run.
pub struct SearchReport<'a> {
    pub input: &'a ChallengeInput,
    pub params: &'a SearchParams,
    pub factors: &'a BTreeMap<BigUint, u32>,
    pub total_batches: u64,
    pub approx_steps: u128,
    pub steps_per_sec: f64,
    pub elapsed_ms: u128,
}

impl<'a> SearchReport<'a> {
    pub fn new(
        input: &'a ChallengeInput,
        params: &'a SearchParams,
        factors: &'a BTreeMap<BigUint, u32>,
        total_batches: u64,
        used_simd: bool,
        elapsed: Duration,
    ) -> Self {
        let lanes_per_batch: u128 = if used_simd { 2 } else { 1 };
        let approx_steps = (total_batches as u128) * (params.batch_size as u128) * lanes_per_batch;
        let secs = elapsed.as_secs_f64();
        let steps_per_sec = if secs > 0.0 {
            (approx_steps as f64) / secs
        } else {
            0.0
        };

        Self {
            input,
            params,
            factors,
            total_batches,
            approx_steps,
            steps_per_sec,
            elapsed_ms: elapsed.as_millis(),
        }
    }

    pub fn render<F: PrimeFilter>(&self, prime_filter: &F) -> String {
        let mut out = String::with_capacity(256);
        match self.params.format {
            OutputFormat::Text => {
                let _ = writeln!(
                    out,
                    "Bits: {} (cap: {:?}) | Strategy: {} | Workers: {} | Batches: {} | Steps: ~{} | Throughput: {:.2} steps/s | Elapsed: {} ms",
                    self.input.bit_len,
                    self.input.capped_bits,
                    self.params.strategy.as_str(),
                    self.params.workers,
                    self.total_batches,
                    self.approx_steps,
                    self.steps_per_sec,
                    self.elapsed_ms
                );

                for (factor, power) in self.factors {
                    let label = if prime_filter.is_prime(factor) {
                        "prime"
                    } else {
                        "unfactored-composite"
                    };
                    let _ = writeln!(out, "  [{label}] {factor} ^ {power}");
                }
            }
            OutputFormat::Csv => {
                let _ = writeln!(
                    out,
                    "bits,strategy,workers,batch_size,batches,approx_steps,steps_per_sec,elapsed_ms,factors"
                );
                let formatted_factors: Vec<String> = self
                    .factors
                    .iter()
                    .map(|(f, p)| format!("{f}^{p}"))
                    .collect();
                let _ = writeln!(
                    out,
                    "{},{},{},{},{},{},{:.2},{},\"{}\"",
                    self.input.bit_len,
                    self.params.strategy.as_str(),
                    self.params.workers,
                    self.params.batch_size,
                    self.total_batches,
                    self.approx_steps,
                    self.steps_per_sec,
                    self.elapsed_ms,
                    formatted_factors.join(";")
                );
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::args::StrategyKind;
    use crate::math::prime::MillerRabinFilter;

    #[test]
    fn renders_text_and_csv_including_zero_duration_edge_case() {
        let params_text = SearchParams {
            bits: Some(64),
            challenge: "15".to_string(),
            workers: 2,
            batch_size: 128,
            max_batches_per_worker: 100,
            strategy: StrategyKind::Simd,
            seed: 1,
            format: OutputFormat::Text,
        };
        let input = ChallengeInput::from_params(&params_text);
        let mut factors = BTreeMap::new();
        factors.insert(BigUint::from(3u32), 1);
        factors.insert(BigUint::from(3127u32), 1);

        let filter = MillerRabinFilter::new(4);
        let zero_report =
            SearchReport::new(&input, &params_text, &factors, 5, true, Duration::ZERO);
        assert_eq!(zero_report.approx_steps, 1280);
        assert_eq!(zero_report.steps_per_sec, 0.0);
        let text = zero_report.render(&filter);
        assert!(text.contains("[prime] 3 ^ 1"));
        assert!(text.contains("[unfactored-composite] 3127 ^ 1"));

        let mut params_csv = params_text;
        params_csv.format = OutputFormat::Csv;
        params_csv.strategy = StrategyKind::Scalar;
        let csv_report = SearchReport::new(
            &input,
            &params_csv,
            &factors,
            5,
            false,
            Duration::from_millis(250),
        );
        assert_eq!(csv_report.approx_steps, 640);
        assert!(csv_report.steps_per_sec > 0.0);
        let csv = csv_report.render(&filter);
        assert!(csv.contains("\"3^1;3127^1\""));
    }
}
