mod cli;
mod engine;
mod math;

use cli::{
    args::{OutputFormat, SearchParams},
    challenge::ChallengeInput,
};
use engine::{runner::ParallelFactorizer, state::SearchState};
use math::prime::{MillerRabinFilter, PrimeFilter};
use std::collections::BTreeMap;
use std::env;
use std::process;
use std::sync::atomic::Ordering;
use std::time::Instant;

fn main() {
    let params = match SearchParams::parse(env::args()) {
        Ok(p) => p,
        Err(msg) => {
            eprintln!("{msg}");
            process::exit(1);
        }
    };

    let input = ChallengeInput::from_params(&params);
    let prime_filter = MillerRabinFilter::new(16);
    let factorizer = match ParallelFactorizer::new(&params, &prime_filter) {
        Ok(f) => f,
        Err(msg) => {
            eprintln!("{msg}");
            process::exit(1);
        }
    };

    let state = SearchState::new();
    let mut primes = BTreeMap::new();
    let started = Instant::now();

    factorizer.collect_prime_factors(input.target.clone(), &mut primes, &state);
    let elapsed = started.elapsed();
    let elapsed_ms = elapsed.as_millis();
    let total_batches = state.batches.load(Ordering::Relaxed);

    let lanes_per_batch: u128 = if factorizer.resolves_to_simd(&input.target) {
        2
    } else {
        1
    };
    let approx_steps = (total_batches as u128) * (params.batch_size as u128) * lanes_per_batch;
    let secs = elapsed.as_secs_f64();
    let steps_per_sec = if secs > 0.0 {
        (approx_steps as f64) / secs
    } else {
        0.0
    };

    match params.format {
        OutputFormat::Text => {
            println!(
                "Bits: {} (cap: {:?}) | Strategy: {} | Workers: {} | Batches: {} | Steps: ~{} | Throughput: {:.2} steps/s | Elapsed: {} ms",
                input.bit_len,
                input.capped_bits,
                params.strategy.as_str(),
                params.workers,
                total_batches,
                approx_steps,
                steps_per_sec,
                elapsed_ms
            );

            for (factor, power) in &primes {
                let label = if prime_filter.is_prime(factor) {
                    "prime"
                } else {
                    "unfactored-composite"
                };
                println!("  [{label}] {factor} ^ {power}");
            }
        }
        OutputFormat::Csv => {
            println!("bits,strategy,workers,batch_size,batches,approx_steps,steps_per_sec,elapsed_ms,factors");
            let formatted_factors: Vec<String> = primes
                .iter()
                .map(|(f, p)| format!("{f}^{p}"))
                .collect();
            println!(
                "{},{},{},{},{},{},{:.2},{},\"{}\"",
                input.bit_len,
                params.strategy.as_str(),
                params.workers,
                params.batch_size,
                total_batches,
                approx_steps,
                steps_per_sec,
                elapsed_ms,
                formatted_factors.join(";")
            );
        }
    }
}
