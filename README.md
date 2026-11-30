# pollard-rho-mc

A multi-core, SIMD-accelerated, zero-allocation Pollard's rho integer factorization engine in Rust. Built around clean software design patterns and mechanical sympathy, `pollard-rho-mc` combines Brent's cycle-finding algorithm, tiered Montgomery modular arithmetic (`u64` hardware widening, `u128` 256-bit widening, and `u64`-limb multi-precision `REDC`), Binary Stein GCD, deterministic Sinclair/Miller-Rabin primality filtering, lock-free Rayon orchestration, and `aarch64` NEON dual-lane execution—reaching **>2.3 billion polynomial steps/sec** on Apple Silicon.

---

## Key Capabilities

- **Tiered Zero-Allocation Modular Arithmetic**: Automatically selects the tightest register or limb representation for each composite cofactor:
  - **Tier 1 (`MontyU64`, $\le 64$ bits)**: Pure register-resident `u64` residues reduced via hardware `u64 x u64 -> u128` (`MUL` + `UMULH`) instructions with zero heap allocations.
  - **Tier 2 (`MontyU128`, $65\text{–}128$ bits)**: Pure stack-register `u128` residues using 4-part 256-bit widening multiplication (`widening_mul_u128`) and carry-exact radix-$2^{128}$ `REDC`.
  - **Tier 3 (`MontgomeryContext`, $> 128$ bits, odd)**: Multi-precision radix-$2^{64k}$ limb-array Montgomery multiplication operating directly on `u64` slices without inner-loop `BigUint` conversions.
  - **Tier 4 (`StandardModContext`, even fallback)**: Arbitrary-precision remainder reduction preserving uniform `ModArithmetic` semantics across all moduli.
- **Brent's Cycle Detection + Joint Batch GCD**: Amortizes GCD checks over configurable batches (`--batch-size`) and combines dual-lane accumulators ($q_0 \cdot q_1 \bmod n$) so 99.99% of batches require only a single Binary Stein GCD (`CTZ`-accelerated `gcd_u64` / `gcd_u128`).
- **Dual-Lane NEON SIMD & Superscalar ILP**: Breaks the serial loop-carried dependency of $y_{t+1} = y_t^2 + c \pmod n$ by driving two independent polynomial trajectories in lockstep per worker, utilizing `aarch64` NEON vector intrinsics (`vcgtq_u64`, `vbslq_u64`, `vsubq_u64`, `vaddq_u64`, `veorq_u32`) with portable scalar fallbacks on non-ARM targets.
- **Self-Healing Polynomial Perturbation**: Automatically detects simultaneous multi-factor collisions ($\gcd(|x - y_s|, n) = n$) during backtracking and perturbs $(c, y)$ onto a fresh polynomial trajectory instead of stalling in degenerate cycles.
- **Zero-Allocation 64-Bit Primality Filtering**: Pairs Jim Sinclair's proven 7-witness deterministic basis (`2, 325, 9375, 28178, 450775, 9780504, 1795265022`) over `MontyU64` for $\le 64$-bit candidates with 12-base deterministic + seeded Miller-Rabin rounds for wider integers.
- **Complete Multi-Prime Decomposition**: Strips powers of two in $O(1)$ via `trailing_zeros()` bit-shifts and scopes atomic cancellation per split so arbitrary composites ($2^k \cdot p_1^{e_1} \cdot p_2^{e_2} \cdots p_m^{e_m}$) decompose completely.

---

## Architecture & Module Layout

```text
pollard-rho-mc/
├── Cargo.toml                      # Release LTO profile (opt-level = 3, thin LTO, codegen-units = 1)
├── Makefile                        # Build, release test, sweep benchmark, and CSV summary targets
├── src/
│   ├── main.rs                     # Thin composition root wiring CLI, engine, and buffered stdout I/O
│   ├── cli/
│   │   ├── args.rs                 # Validated SearchParams parser, StrategyKind, OutputFormat
│   │   ├── challenge.rs            # Decimal, 0x-hex, and UTF-8 big-endian decoder + bit-masking
│   │   └── report.rs               # SearchReport value object & single-buffer Text/CSV presenter
│   ├── math/
│   │   ├── fixed_montgomery.rs     # Zero-allocation MontyU64 & MontyU128 backends + 256-bit widening mul
│   │   ├── montgomery.rs           # ModArithmetic trait, GcdResult, u64-limb MontgomeryContext, StandardModContext
│   │   ├── gcd.rs                  # Divisionless Binary Stein GCD (u64/u128) & Euclidean BigUint GCD
│   │   ├── prime.rs                # PrimeFilter trait & Sinclair u64 / multi-limb MillerRabinFilter
│   │   └── prng.rs                 # Lock-free SplitMix64 stream generator for per-worker seeding
│   └── engine/
│       ├── runner.rs               # ParallelFactorizer (Tiered Factory + Rayon pool + recursive splitter)
│       ├── brent.rs                # Generic monomorphized scalar BrentRhoWalk<M: ModArithmetic>
│       ├── simd_walk.rs            # SimdDualLaneWalk<M>, fused SimdU64DualLaneWalk, & NEON intrinsics
│       └── state.rs                # Lock-free SearchState (scoped split abort + cumulative batch counter)
└── tests/
    └── cli_integration.rs          # End-to-end binary tests (text/CSV output, error exits, pool failures)
```

### Execution & Tiered Dispatch Flow

```mermaid
flowchart TD
    CLI["CLI Args (SearchParams)"] --> Decode["ChallengeInput (Hex / Decimal / UTF-8 + Bit Mask)"]
    Decode --> Split2["O(1) Power-of-Two Strip (trailing_zeros)"]
    Split2 --> PrimeCheck{"PrimeFilter::is_prime?"}
    PrimeCheck -- "Yes" --> Record["Record Prime Leaf in BTreeMap"]
    PrimeCheck -- "No (Composite)" --> Factory["Tiered Backend Dispatcher (execute_for_modulus)"]

    Factory -- "Odd, <= 64 bits" --> M64["MontyU64 (Register u64 + u128 UMULH)"]
    Factory -- "Odd, 65..=128 bits" --> M128["MontyU128 (Register u128 + 256b Widening Mul)"]
    Factory -- "Odd, > 128 bits" --> MBig["MontgomeryContext (u64-Limb CIOS REDC)"]
    Factory -- "Even Fallback" --> MStd["StandardModContext (BigUint Remainder)"]

    M64 --> Walk{"Strategy Resolution"}
    M128 --> Walk
    MBig --> Walk
    MStd --> Walk

    Walk -- "SIMD (Dual-Lane)" --> Simd["SimdU64DualLaneWalk / SimdDualLaneWalk<M>"]
    Walk -- "Scalar (Single-Lane)" --> Scalar["BrentRhoWalk<M>"]

    Simd --> Cofactor["Split n -> (d, n / d) & Recurse"]
    Scalar --> Cofactor
    Cofactor --> PrimeCheck
```

---

## Applied Design Patterns & Clean Code Principles

1. **Strategy Pattern (`ModArithmetic`, `PrimeFilter`, `StrategyKind`, `OutputFormat`)**
   - `ModArithmetic` defines an associated residue type (`type Elem: Clone + PartialEq + Send + Sync`) and algebraic primitives (`encode`, `decode`, `one`, `poly_step`, `mul_elems`, `abs_diff_elems`, `gcd_with_modulus`). Cycle-finding algorithms never know whether `Elem` is a 64-bit CPU register (`u64`), a 128-bit pair (`u128`), a `Vec<u64>` limb slice, or a `BigUint`.
   - `PrimeFilter` isolates primality verification from factor extraction so alternative primality tests (e.g., Baillie-PSW) or deterministic mocks can be injected cleanly.

2. **Abstract Factory / Tiered Specialization (`ParallelFactorizer::execute_for_modulus`)**
   - Inspects the active cofactor's runtime bit-width and parity at each split and instantiates the narrowest exact arithmetic context. As recursive splits shrink a 140-bit composite into a 90-bit cofactor and then a 50-bit cofactor, execution automatically promotes from `MontgomeryContext` $\to$ `MontyU128` $\to$ `MontyU64`.

3. **Template Method via Static Monomorphization (`BrentRhoWalk<M>`, `SimdDualLaneWalk<M>`)**
   - Cycle-detection skeleton (power-of-two step doubling, batched product accumulation, joint GCD gating, step-by-step overshoot backtracking, and degenerate-polynomial perturbation) is written generically and monomorphized by LLVM (`lto = "thin"`, `codegen-units = 1`) into tight, branch-predicted machine loops with zero virtual-dispatch (`dyn`) overhead.

4. **Scoped Cancellation Token + Shared Telemetry Accumulator (`SearchState`)**
   - Separates per-split early termination (`stop: AtomicBool` with `Release`/`Relaxed` memory ordering, reset via `reset_for_split()`) from global work accounting (`batches: AtomicU64`). Workers run with zero mutexes and touch shared cache lines only once per batch.

5. **Validated Configuration & Presenter Separation (`SearchParams`, `ChallengeInput`, `SearchReport`)**
   - CLI parsing validates all domain invariants (`--bits >= 1`, `--workers >= 1`, `--batch-size >= 1`, hex/decimal seeds) up front. `SearchReport` computes throughput metrics and formats human-readable or CSV output into a single pre-sized `String` buffer written atomically to `stdout`.

---

## Performance Engineering Deep-Dive

| Bottleneck in Naive Implementations | Optimization in `pollard-rho-mc` | Impact |
| :--- | :--- | :--- |
| Heap-allocating `BigUint` on every $x^2 + c \bmod n$ step | Register-resident `MontyU64` (`u64`) and `MontyU128` (`u128`) + `u64`-limb `MontgomeryContext` | Eliminates **100%** of inner-loop heap allocations for $\le 128$-bit inputs |
| Re-encoding `\|x - y\|` via `% n` division inside inner loop | Direct Montgomery-domain difference: for $\tilde{x}, \tilde{y} \in [0, n)$, $\|\tilde{x} - \tilde{y}\| \equiv \pm(x - y)R \pmod n$ is already $< n$ | Removes 1 multi-precision division + 1 `REDC` **per step** |
| Serial latency chain in $y_{t+1} = y_t^2 + c \pmod n$ (~8–10 cycles) | Dual-lane lockstep walks (`SimdU64DualLaneWalk` / `SimdDualLaneWalk`) + NEON `vcgtq_u64`/`vbslq_u64`/`vsubq_u64` | Nearly **2x** single-core IPC by saturating parallel `MUL`/`UMULH` pipes |
| Division-heavy Euclidean GCD at batch boundaries | Hardware `CTZ` Binary Stein GCD (`gcd_u64`, `gcd_u128`) + Joint Lane Product $\gcd(q_0 q_1 \bmod n, n)$ | Cuts batch-boundary GCD overhead by **~4x** |
| Trapped cycles when factors collide on the same step ($\gcd = n$) | Self-healing polynomial perturbation ($c \leftarrow c^2 + 1 \bmod n$) on trivial backtrack result | Prevents $250\,000$-batch stalls on small/square factors |
| Multi-precision `modpow` during primality checks | `MontyU64` + 7-base Sinclair deterministic Miller-Rabin for all $n < 2^{64}$ | **~100x** faster primality verification on 64-bit leaves |

---

## Empirical Benchmarks

Measured on Apple Silicon (`aarch64-apple-darwin`, 10 workers, `release` profile with `lto = "thin"`):

| Target Description | Bit Width | Active Backend | Strategy | Throughput (`steps/s`) | Wall Time |
| :--- | :---: | :--- | :---: | :---: | :---: |
| Semiprime `40927 * 450723092984407` (batch 2048) | 64-bit | `MontyU64` + NEON | `simd` | **1.28B – 2.34B steps/s** | `< 1 ms` |
| Balanced Semiprime `4294967279 * 4294967291` | 64-bit | `MontyU64` + NEON | `simd` | **286M+ steps/s** *(0.4 ms burst)* | `< 1 ms` *(vs. 10 ms baseline)* |
| Balanced Semiprime `1099511627609 * 1099511627689` | 80-bit | `MontyU128` | `simd` | **401.6M steps/s** | `5 ms` |
| Balanced Semiprime `17592186044299 * 17592186044399` | 88-bit | `MontyU128` | `simd` | **284.2M steps/s** | `28 ms` *(vs. 39 ms scalar)* |
| 6-Prime Composite `340282366920938460786871638042868265219` | 128-bit | `MontyU128` $\to$ `MontyU64` | `simd` | **173.2M steps/s** | `1 ms` |
| Multi-Limb Composite `(2^100 - 15) * 1099511627689` | 140-bit | `MontgomeryContext` (`u64` limbs) | `simd` | **18.0M steps/s** | `3 ms` |

---

## Building, Testing & Coverage

```bash
# Build optimized release binary
make release

# Run all unit and end-to-end CLI integration tests in release mode
make test
```

Every module, function, and closure is tested to **>95% coverage** (**99.35%** region coverage, **99.33%** line coverage, **100.00%** function execution across all 148 functions/closures via `cargo llvm-cov`).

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
| `--challenge <INPUT>` | *(required)* | Decimal integer, `0x`/`0X`-prefixed hex string, or arbitrary UTF-8 string (decoded big-endian). |
| `--bits <N>` | `None` | Optional bit-width cap; masks the decoded input to its lowest `N` bits if wider. |
| `--workers <N>` | CPU core count | Number of Rayon worker threads in the persistent search pool. |
| `--batch-size <N>` | `128` | Polynomial evaluations $f(x) = x^2 + c \pmod n$ accumulated per GCD check (`512`–`2048` recommended for peak throughput). |
| `--max-batches <N>` | `250000` | Maximum batches executed per worker per split before reporting an unfactored composite leaf. |
| `--strategy <MODE>` | `auto` | Walk strategy: `scalar`, `simd` (2-lane lockstep), or `auto` (`simd` on `aarch64` or $\le 256$ bits). |
| `--seed <U64>` | `0x517cc1b727220a95` | Base SplitMix64 seed (decimal or `0x`-hex) for reproducible multi-worker walks. |
| `--format <MODE>` | `text` | Output format: human-readable `text` or machine-parseable `csv`. |

---

## Usage Examples

### Factor an 88-Bit Balanced Semiprime (Text Output)
```bash
./target/release/pollard-rho-mc \
  --challenge "309485009818987715794831301" \
  --workers 10 \
  --batch-size 512 \
  --strategy simd
```

### Factor a Multi-Prime 128-Bit Integer into CSV
```bash
./target/release/pollard-rho-mc \
  --challenge "340282366920938460786871638042868265219" \
  --batch-size 512 \
  --strategy simd \
  --format csv
```

### Decode & Factor a Hex or UTF-8 Challenge Masked to 64 Bits
```bash
./target/release/pollard-rho-mc --challenge "0xdeadbeefcafebabe12345678" --bits 64
./target/release/pollard-rho-mc --challenge "rsa-challenge-seed" --bits 64
```

### Automated Benchmark Sweeps
```bash
# Sweep scalar vs. simd across batch sizes 64..2048
make bench

# Run multi-trial CSV sweep writing bench.csv and averaged bench_summary.csv
make csv-bench WORKERS=10 REPEATS=5
```

---

## Algorithmic Complexity & Practical Bounds

- **Expected Time Complexity**: Finding a prime factor $p$ of $n$ takes expected $O(\sqrt{p})$ polynomial evaluations, accelerated linearly by $W$ worker threads and $L = 2$ SIMD lanes up to the birthday-paradox collision bound, with GCD overhead reduced from $O(\log n)$ per step to $O(\frac{1}{B} \log n)$ for batch size $B$.
- **Space Complexity**: $O(1)$ stack memory per worker thread ($O(W)$ total) for all inputs $\le 128$ bits; $O(k)$ limb words per worker for $64k$-bit multi-precision inputs.
