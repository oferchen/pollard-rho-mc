# pollard-rho-mc

A multi-core, SIMD-accelerated Pollard's rho integer factorization engine in Rust. Designed for clean modular architecture and high-throughput cycle detection across arbitrary-precision inputs, `pollard-rho-mc` combines Brent's cycle-finding algorithm, Montgomery modular arithmetic, deterministic Miller-Rabin primality filtering, lock-free multi-core Rayon orchestration, and `aarch64` NEON dual-lane SIMD execution.

---

## Features

- **Brent's Cycle-Detection Algorithm**: Replaces Floyd's tortoise-and-hare walk with Brent's power-of-two step doubling and batched product accumulation (`q = prod |x - y| mod n`), amortizing expensive multi-precision `gcd` calls across configurable batch sizes.
- **Montgomery Modular Arithmetic (`ModArithmetic`)**: Eliminates full multi-precision division (`% n`) inside inner squaring and accumulation loops for odd moduli via radix-$2^{32k}$ Montgomery `REDC` reduction, falling back seamlessly to `StandardModContext` for even inputs.
- **SIMD Dual-Lane Execution (`SimdDualLaneWalk`)**: Drives two independent `(c, y_0)` trajectories in lockstep per worker thread using `aarch64` NEON vector intrinsics (`uint64x2_t` via `vaddq_u64` and `uint32x4_t` via `veorq_u32`), with a zero-overhead portable scalar fallback on non-ARM targets.
- **Zero-Contention Multi-Core Scaling**: Uses a persistent `rayon::ThreadPool` where each worker runs an independent deterministic PRNG stream (`splitmix64`) and checks a shared `AtomicBool` abort flag only at batch boundaries.
- **Deterministic Primality Filtering**: Combines small-prime trial division, deterministic Miller-Rabin witness bases (`2..=37`, proven exact for all integers $< 2^{64}$ and up to $\approx 2^{82}$), and seeded witness rounds for larger bit widths.
- **Reproducible Benchmarking & Telemetry**: Supports deterministic `--seed` initialization, text and CSV output formats (`--format text|csv`), approximate step counters, and multi-repeat `Makefile` benchmark suites (`make bench`, `make csv-bench`).

---

## Architecture & Design Patterns

```text
pollard-rho-mc/
├── Cargo.toml                  # Release LTO profile (opt-level = 3, thin LTO, single codegen unit)
├── Makefile                    # Build, unit test, text sweep, and multi-repeat CSV benchmark targets
└── src/
    ├── main.rs                 # Entry point, telemetry aggregation, text/CSV output formatting
    ├── cli/
    │   ├── args.rs             # Validated CLI parser (--challenge, --bits, --strategy, --seed, --format)
    │   └── challenge.rs        # Decimal, 0x-hex, and arbitrary UTF-8 string decoding + bit masking
    ├── math/
    │   ├── montgomery.rs       # ModArithmetic trait, MontgomeryContext (REDC), StandardModContext
    │   ├── prime.rs            # PrimeFilter trait & deterministic/seeded MillerRabinFilter
    │   ├── gcd.rs              # Iterative Euclidean GCD and absolute difference helpers
    │   └── prng.rs             # Fast SplitMix64 PRNG for deterministic per-worker seeding
    └── engine/
        ├── runner.rs           # ParallelFactorizer coordinating Rayon workers & recursive splitting
        ├── brent.rs            # Scalar BrentRhoWalk parameterized over ModArithmetic
        ├── simd_walk.rs        # Dual-lane NEON/portable SimdDualLaneWalk
        └── state.rs            # Lock-free AtomicBool & AtomicU64 coordination state
```

### Applied Design Patterns
1. **Strategy Pattern (`ModArithmetic`, `StrategyKind`, `PrimeFilter`, `OutputFormat`)**:
   - **Arithmetic Strategy**: `BrentRhoWalk` and `SimdDualLaneWalk` are generic over `M: ModArithmetic`, decoupling cycle-finding control flow from Montgomery vs. standard remainder arithmetic.
   - **Execution Strategy**: `--strategy <auto|scalar|simd>` selects between single-lane scalar walks and dual-lane SIMD walks without duplicating orchestration logic in `ParallelFactorizer`.
   - **Primality Strategy**: `PrimeFilter` isolates primality verification from divisor extraction so recursive factorization cleanly classifies prime vs. unfactored-composite leaves.
2. **Builder / Validated Configuration (`SearchParams`)**:
   - Parses and validates all CLI invariants (`--bits >= 1`, `--workers >= 1`, `--batch-size >= 1`, hex/decimal `--seed`) before allocating worker pools or math contexts.
3. **Lock-Free Coordination (`SearchState`)**:
   - Workers run completely independently with zero mutexes; early termination uses `Ordering::Release` / `Ordering::Relaxed` atomic loads checked once per batch.

---

## Building & Testing

If your environment uses `rustup` proxies, `Makefile` defaults to `CARGO ?= rustup run stable cargo` (override with `CARGO=cargo` if `cargo` is directly on your `PATH`).

```bash
# Build optimized release binary
make release

# Run unit tests (including deterministic Miller-Rabin edge cases)
make test
```

---

## CLI Reference

```bash
./target/release/pollard-rho-mc \
  --challenge <INPUT> \
  [--bits <N>] \
  [--workers <N>] \
  [--batch-size <N>] \
  [--max-batches <N>] \
  [--strategy <auto|scalar|simd>] \
  [--seed <U64>] \
  [--format <text|csv>]
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--challenge <INPUT>` | *(required)* | Decimal integer, `0x`-prefixed hex string, or arbitrary UTF-8 string (decoded big-endian). |
| `--bits <N>` | `None` | Optional bit-width cap; masks the decoded input to its lowest `N` bits if wider. |
| `--workers <N>` | CPU core count | Number of Rayon worker threads in the search pool. |
| `--batch-size <N>` | `128` | Number of polynomial steps $f(x) = x^2 + c \pmod n$ accumulated per `gcd` check. |
| `--max-batches <N>` | `250000` | Maximum batches executed per worker before halting on hard composites. |
| `--strategy <MODE>` | `auto` | Walk mode: `scalar`, `simd` (2-lane lockstep), or `auto` (`simd` on `aarch64` or $\le 256$ bits). |
| `--seed <U64>` | `0x517cc1b727220a95` | Base PRNG seed (decimal or `0x`-hex) for reproducible multi-worker walks. |
| `--format <MODE>` | `text` | Output format: human-readable `text` or machine-parseable `csv`. |

---

## Usage Examples

### Factor a 64-bit Semiprime (Text Output)
```bash
./target/release/pollard-rho-mc \
  --challenge "18446744026572825289" \
  --bits 64 \
  --workers 10 \
  --batch-size 256 \
  --strategy simd \
  --seed 0x517cc1b727220a95
```

### Reproducible Single-Line CSV Output
```bash
./target/release/pollard-rho-mc \
  --challenge "18446744026572825289" \
  --bits 64 \
  --batch-size 256 \
  --strategy simd \
  --seed 0x517cc1b727220a95 \
  --format csv
```

### Decode & Factor a Hex or UTF-8 Challenge Masked to 64 Bits
```bash
./target/release/pollard-rho-mc --challenge "0xdeadbeefcafebabe12345678" --bits 64
./target/release/pollard-rho-mc --challenge "rsa-challenge-seed" --bits 64
```

---

## Benchmarking

The `Makefile` provides two automated benchmark targets:

1. **`make bench`**: Sweeps `scalar` and `simd` across batch sizes `64, 128, 256, 512, 1024, 2048` in human-readable text format.
2. **`make csv-bench`**: Executes `REPEATS` deterministic trials (incrementing `--seed` per trial) for every `(strategy, batch_size)` pair, writing raw trials to `bench.csv` and averaged metrics (`avg_batches`, `avg_approx_steps`, `avg_steps_per_sec`, `avg_elapsed_ms`) to `bench_summary.csv`.

```bash
# Run 5 repeated trials per configuration across 10 workers
make csv-bench WORKERS=10 REPEATS=5

# Override target composite and output paths
make csv-bench \
  CHALLENGE=18446744026572825289 \
  BITS=64 \
  REPEATS=10 \
  CSV_OUT=raw_results.csv \
  SUMMARY_OUT=summary_results.csv
```

---

## Algorithmic Complexity & Practical Bounds

- **Time Complexity**: Pollard's rho finds a prime factor $p$ of $n$ in expected $O(\sqrt{p})$ polynomial evaluations, accelerated linearly by $W$ worker threads and $L$ SIMD lanes up to the birthday-paradox collision bound.
- **Practical Scale**: Sub-millisecond to millisecond runtimes for factors up to ~40–50 bits; larger balanced RSA-scale moduli (e.g., 2048-bit integers with 1024-bit prime factors) remain bounded by $O(\sqrt{p}) \approx 2^{512}$ and are safely governed by `--max-batches`.