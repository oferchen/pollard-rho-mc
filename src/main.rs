mod cli;
mod engine;
mod math;

use cli::{args::SearchParams, challenge::ChallengeInput, report::SearchReport};
use engine::{runner::ParallelFactorizer, state::SearchState};
use math::prime::MillerRabinFilter;
use std::collections::BTreeMap;
use std::env;
use std::io::{self, Write};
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
    let mut factors = BTreeMap::new();
    let used_simd = factorizer.resolves_to_simd(&input.target);
    let started = Instant::now();

    factorizer.collect_prime_factors(input.target.clone(), &mut factors, &state);
    let elapsed = started.elapsed();
    let total_batches = state.batches.load(Ordering::Relaxed);

    let report = SearchReport::new(&input, &params, &factors, total_batches, used_simd, elapsed);
    let rendered = report.render(&prime_filter);
    let _ = io::stdout().write_all(rendered.as_bytes());
}
