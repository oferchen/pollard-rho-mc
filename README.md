# pollard-rho-mc

Multi-core Brent-accelerated Pollard's rho prime factorizer in Rust supporting variable bit-width inputs, Montgomery arithmetic for odd moduli, and SIMD multi-lane walk execution.

## Architecture & Patterns

- **Strategy Pattern (`ModArithmetic`, `WalkStrategy`, `PrimeFilter`)**:
  - `MontgomeryContext` eliminates division (`% n`) in inner-loop squaring/multiplication for odd moduli, falling back cleanly to `BigUint` modulo reduction when needed.
  - `WalkStrategy` selects between `ScalarBrentWalk` and `SimdDualLaneWalk` (`aarch64` NEON `uint64x2_t` dual-lane lockstep stepping with scalar fallback).
  - `MillerRabinFilter` runs deterministic witness bases (`2..=37`, covering all 64-bit integers deterministically) followed by additional seeded rounds for larger bit widths.
- **Zero-Contention Multi-Core (`ParallelFactorizer`)**:
  - Uses a persistent Rayon thread pool with per-worker deterministic seeds and lock-free `AtomicBool` early cancellation checked only at batch boundaries.

## Usage

```bash
make release
./target/release/pollard-rho-mc \
  --challenge "18446744026572825289" \
  --bits 64 \
  --batch-size 128 \
  --strategy auto
```
