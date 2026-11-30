use num_bigint::BigUint;
use num_traits::{Num, One, Zero};
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::env;
use std::process;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;
use std::time::Instant;

/// Validated runtime configuration parsed from CLI arguments.
#[derive(Debug, Clone)]
struct SearchParams {
    bits: Option<usize>,
    challenge: String,
    workers: usize,
    batch_size: u64,
    max_batches_per_worker: u64,
}

impl SearchParams {
    fn parse<I: IntoIterator<Item = String>>(args: I) -> Result<Self, String> {
        let mut iter = args.into_iter().skip(1);
        let mut bits: Option<usize> = None;
        let mut challenge: Option<String> = None;
        let mut workers = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let mut batch_size: u64 = 128;
        let mut max_batches_per_worker: u64 = 250_000;

        while let Some(arg) = iter.next() {
            match arg.as_str() {
                "--bits" => {
                    let v = iter.next().ok_or("--bits requires an integer")?;
                    let parsed = v
                        .parse::<usize>()
                        .map_err(|_| format!("invalid --bits: '{v}'"))?;
                    if parsed == 0 {
                        return Err("--bits must be >= 1".to_string());
                    }
                    bits = Some(parsed);
                }
                "--challenge" => {
                    let v = iter.next().ok_or("--challenge requires a non-empty value")?;
                    if v.is_empty() {
                        return Err("--challenge cannot be empty".to_string());
                    }
                    challenge = Some(v);
                }
                "--workers" => {
                    let v = iter.next().ok_or("--workers requires an integer")?;
                    let parsed = v
                        .parse::<usize>()
                        .map_err(|_| format!("invalid --workers: '{v}'"))?;
                    if parsed == 0 {
                        return Err("--workers must be >= 1".to_string());
                    }
                    workers = parsed;
                }
                "--batch-size" => {
                    let v = iter.next().ok_or("--batch-size requires an integer")?;
                    let parsed = v
                        .parse::<u64>()
                        .map_err(|_| format!("invalid --batch-size: '{v}'"))?;
                    if parsed == 0 {
                        return Err("--batch-size must be >= 1".to_string());
                    }
                    batch_size = parsed;
                }
                "--max-batches" => {
                    let v = iter.next().ok_or("--max-batches requires an integer")?;
                    max_batches_per_worker = v
                        .parse::<u64>()
                        .map_err(|_| format!("invalid --max-batches: '{v}'"))?;
                }
                "--help" | "-h" => return Err(Self::usage()),
                other => return Err(format!("unknown flag '{other}'\n\n{}", Self::usage())),
            }
        }

        let challenge =
            challenge.ok_or_else(|| format!("missing required --challenge\n\n{}", Self::usage()))?;

        Ok(Self {
            bits,
            challenge,
            workers,
            batch_size,
            max_batches_per_worker,
        })
    }

    fn usage() -> String {
        "\
Usage:
  cargo run --release -- --challenge <INPUT> [--bits <N>] [--workers <N>] [--batch-size <N>] [--max-batches <N>]

Flags:
  --challenge <INPUT>   Decimal integer, 0x-hex string, or variable-length UTF-8 challenge string
  --bits <N>            Target bit width; masks input to lowest N bits if wider than N
  --workers <N>         Worker threads (default: available CPU cores)
  --batch-size <N>      Polynomial steps per batched GCD check (default: 128)
  --max-batches <N>     Per-worker batch cap (default: 250000)"
            .to_string()
    }
}

/// Variable bit-width target constructed from a challenge string and optional bit cap.
#[derive(Debug, Clone)]
struct ChallengeInput {
    target: BigUint,
    bit_len: u64,
    capped_bits: Option<usize>,
}

impl ChallengeInput {
    fn from_params(params: &SearchParams) -> Self {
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

/// Strategy trait for testing whether a candidate divisor is prime.
trait PrimeFilter {
    fn is_prime(&self, n: &BigUint) -> bool;
}

struct MillerRabinFilter {
    rounds: usize,
}

impl MillerRabinFilter {
    const fn new(rounds: usize) -> Self {
        Self { rounds }
    }
}

impl PrimeFilter for MillerRabinFilter {
    fn is_prime(&self, n: &BigUint) -> bool {
        let zero = BigUint::zero();
        let one = BigUint::one();
        let two = BigUint::from(2u32);
        let three = BigUint::from(3u32);

        if *n < two {
            return false;
        }
        if *n == two || *n == three {
            return true;
        }
        if (n % &two).is_zero() {
            return false;
        }

        const SMALL_PRIMES: [u32; 12] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
        for &p in &SMALL_PRIMES {
            let bp = BigUint::from(p);
            if *n == bp {
                return true;
            }
            if (n % &bp).is_zero() {
                return false;
            }
        }

        // Decompose n - 1 = d * 2^s with d odd.
        let n_minus_1 = n - &one;
        let mut d = n_minus_1.clone();
        let mut s: u32 = 0;
        while (&d & &one).is_zero() {
            d >>= 1;
            s += 1;
        }

        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        'witness: for i in 0..self.rounds {
            seed = seed.wrapping_add((i as u64 + 1).wrapping_mul(0xbf58_476d_1ce4_e5b9));
            let base_raw = BigUint::from(seed | 2);
            let a = &two + (&base_raw % (n - &BigUint::from(4u32)));

            let mut x = a.modpow(&d, n);
            if x == one || x == n_minus_1 {
                continue 'witness;
            }

            for _ in 1..s {
                x = (&x * &x) % n;
                if x == n_minus_1 {
                    continue 'witness;
                }
            }
            return false;
        }

        true
    }
}

/// Shared atomic coordination state for multi-core walks.
struct SearchState {
    stop: AtomicBool,
    batches: AtomicU64,
}

impl SearchState {
    fn new() -> Self {
        Self {
            stop: AtomicBool::new(false),
            batches: AtomicU64::new(0),
        }
    }

    #[inline]
    fn should_abort(&self) -> bool {
        self.stop.load(Ordering::Relaxed)
    }

    #[inline]
    fn signal_found(&self) {
        self.stop.store(true, Ordering::Release);
    }

    #[inline]
    fn record_batches(&self, count: u64) {
        if count > 0 {
            self.batches.fetch_add(count, Ordering::Relaxed);
        }
    }
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn gcd_big(mut a: BigUint, mut b: BigUint) -> BigUint {
    while !b.is_zero() {
        let r = &a % &b;
        a = b;
        b = r;
    }
    a
}

#[inline]
fn abs_diff_big(a: &BigUint, b: &BigUint) -> BigUint {
    if a >= b { a - b } else { b - a }
}

/// Brent's cycle-detection walk with batched product accumulation and step-back recovery.
struct BrentRhoWalk<'a> {
    n: &'a BigUint,
    batch_size: u64,
    max_batches: u64,
}

impl<'a> BrentRhoWalk<'a> {
    #[inline]
    fn step(&self, x: &BigUint, c: &BigUint) -> BigUint {
        ((x * x) + c) % self.n
    }

    fn execute(&self, c_seed: BigUint, y0_seed: BigUint, state: &SearchState) -> Option<BigUint> {
        let one = BigUint::one();
        let n = self.n;
        let c = c_seed % n;
        let mut y = y0_seed % n;

        let mut g = BigUint::one();
        let mut r: u64 = 1;
        let mut q = BigUint::one();
        let mut x;
        let mut ys = y.clone();
        let mut local_batches: u64 = 0;

        while g == one {
            if state.should_abort() {
                state.record_batches(local_batches);
                return None;
            }

            x = y.clone();
            for _ in 0..r {
                y = self.step(&y, &c);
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
                    y = self.step(&y, &c);
                    let diff = abs_diff_big(&x, &y);
                    q = (&q * &diff) % n;
                }

                g = gcd_big(q.clone(), n.clone());
                k += lim;
                local_batches += 1;
            }

            r <<= 1;
        }

        state.record_batches(local_batches);

        if &g == n {
            loop {
                ys = self.step(&ys, &c);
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

/// Multi-core coordinator managing a reusable Rayon pool and recursive prime decomposition.
struct ParallelFactorizer<'f, F: PrimeFilter + Sync> {
    workers: usize,
    batch_size: u64,
    max_batches_per_worker: u64,
    prime_filter: &'f F,
    pool: rayon::ThreadPool,
}

impl<'f, F: PrimeFilter + Sync> ParallelFactorizer<'f, F> {
    fn new(params: &SearchParams, prime_filter: &'f F) -> Result<Self, String> {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(params.workers)
            .build()
            .map_err(|e| format!("failed to create thread pool: {e}"))?;

        Ok(Self {
            workers: params.workers,
            batch_size: params.batch_size,
            max_batches_per_worker: params.max_batches_per_worker,
            prime_filter,
            pool,
        })
    }

    fn find_any_divisor(&self, n: &BigUint, state: &SearchState) -> Option<BigUint> {
        let two = BigUint::from(2u32);
        if *n <= BigUint::one() {
            return None;
        }
        if (n % &two).is_zero() {
            state.signal_found();
            return Some(two);
        }

        let walk = BrentRhoWalk {
            n,
            batch_size: self.batch_size,
            max_batches: self.max_batches_per_worker,
        };

        let worker_ids: Vec<usize> = (0..self.workers).collect();
        self.pool.install(|| {
            worker_ids.into_par_iter().find_map_first(|wid| {
                let mut rng = 0x517c_c1b7_2722_0a95_u64
                    .wrapping_add((wid as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
                let c_seed = BigUint::from(splitmix64(&mut rng) | 1);
                let y0_seed = BigUint::from(splitmix64(&mut rng) | 2);
                walk.execute(c_seed, y0_seed, state)
            })
        })
    }

    fn collect_prime_factors(
        &self,
        n: BigUint,
        factors: &mut BTreeMap<BigUint, u32>,
        state: &SearchState,
    ) {
        if n <= BigUint::one() {
            return;
        }
        if self.prime_filter.is_prime(&n) {
            *factors.entry(n).or_insert(0) += 1;
            return;
        }

        if let Some(d) = self.find_any_divisor(&n, state) {
            let cofactor = &n / &d;
            self.collect_prime_factors(d, factors, state);
            self.collect_prime_factors(cofactor, factors, state);
        } else {
            // Unfactored composite remainder within current batch budget.
            *factors.entry(n).or_insert(0) += 1;
        }
    }
}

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
    let elapsed_ms = started.elapsed().as_millis();
    let total_batches = state.batches.load(Ordering::Relaxed);

    println!(
        "Bits: {} (cap: {:?}) | Workers: {} | Batches: {} | Elapsed: {} ms",
        input.bit_len, input.capped_bits, params.workers, total_batches, elapsed_ms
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
