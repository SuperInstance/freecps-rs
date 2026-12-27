# freecps-rs

*A research workbench for **free-probabilistic control**: the numerical
theory of free Fisher information as a Lyapunov-type quantity for
non-commutative (large-scale, decentralized) feedback loops — in Rust,
with **zero dependencies**.*

![The decentralization gap: Delta(w) with its 1/w floor and the w*Delta -> 1 limit](figures/gap_curve.svg)

Current version: **v1.0.5** · Rust stable (edition 2024) · zero
dependencies · MIT

## What this is

The Rust edition of the freecps workbench — same numerics, same
machine-exact anchors, same numbers as the Python edition
([SuperInstance/freecps](https://github.com/SuperInstance/freecps)),
built as two crates with an empty `[dependencies]` section (the CLI's
only dependency is the core crate, by path). Everything numpy, LAPACK
and matplotlib provide in the Python edition is hand-rolled here:

- **Numerics** — free cumulants, free additive/multiplicative
  convolution, Φ\* (free Fisher information) and conjugate variables by
  Chebyshev–Gram–Schmidt, exact word-basis moments of free pairs.
- **Simulation** — finite-N Monte-Carlo cross-validation of every
  boxplus prediction, on a hand-rolled random-matrix stack: xoshiro256++
  PRNG, Box–Muller normals, complex Ginibre ensembles, Haar unitaries
  by modified Gram–Schmidt QR, and a Jacobi eigensolver for Hermitian
  matrices.
- **Control experiments** — the observation channel `Y = X + √w·S`
  (Theorem B: Φ\*(X,Y) = Φ\*(X) + 2/w), the decentralization gap
  (Δ = 2/w − Φ\*(X ⊞ S_w) ≥ 1/w), the dissipation corridor, cascade
  margins by S-transform products, and the k-sensor coordination-budget
  explorer for open problem S1.
- **Figures** — the four flagship figures rendered as deterministic SVG
  by the crate's own plot module (byte-stable output; no font files, no
  system dependencies).
- **Guardrails** — `freecps selftest` (machine-exact anchors) and
  `freecps check`, the aggregate gate.
- **Invariant suite** — 16 tests that state the mathematical claim they
  check and derive their own tolerance (rounding analysis or the
  Monte-Carlo standard error) instead of fitting it to a recorded
  number. One of them recomputes the free-Wick expansion by brute force
  over non-crossing partitions, so it is an independent check of the
  library's recursion rather than a replay of it.

The research-state engine (claims registry, open-problem catalog,
iteration reports, charter linter) stays in the Python edition; the
`iterate`, `lint`, `claims` and `catalog` commands answer with a
pointer there.
This edition is the computational core: everything that must be
reproducible, auditable and dependency-free.

## Installation

```bash
git clone https://github.com/SuperInstance/freecps-rs.git
cd freecps-rs
cargo build --release        # binary: target/release/freecps
```

The build needs no network access: the workspace has no external
dependencies, so no registry is ever contacted. Two crates:
`freecps-core` (library) and `freecps-cli` (the `freecps` binary).

## Quick start

```bash
freecps selftest                        # machine-exact anchor checks
freecps check                           # aggregate gate (anchors + MC + figures)
freecps phi --law semicircle --v 0.5    # Phi* of a law (exact anchor: 2)
freecps phi --law two_point_soft --v 0.2
freecps gap --w 0.5 1.0 2.0             # decentralization gap table
freecps theoremb --w 0.6                # observation-theorem verifier
freecps cascade                         # 3-stage loop-gain prediction
freecps simulate --N 512 --trials 10    # Monte-Carlo cross-validation
freecps corridor --w 0.5 2.0 8.0        # dissipation corridor
freecps consensus                       # loop-gain margins + Cantelli
freecps ksensors --k 2                  # S1 CONJECTURE explorer
freecps plot --figure all --out figures # render the flagship figures (SVG)
freecps --version
```

Rust API:

```rust
use freecps_core::freeprob as fp;
use freecps_core::freepair as fpp;

// Phi* of a semicircle of variance 0.5 must be exactly 2
let r = fp::semicircle_cumulants(0.5, 50);
let m = fp::moments_from_cumulants(&r, 50);
let phi_star = fp::chebyshev_phi_star(&m, 2.0 * 0.5_f64.sqrt(), 24)
    .partial
    .last()
    .copied()
    .unwrap();
assert!((phi_star - 2.0).abs() < 1e-15);

// word-basis verification of the observation-channel theorem
let out = fpp::verify_observation_theorem_default(
    &[0.0, 0.0, 0.5],           // semicircle cumulants, order-indexed (r[2] = v)
    2.0 * 0.5_f64.sqrt(),       // halfwidth
    0.6,                        // noise w
    6,                          // max word degree
);
assert!((out.phi_pair_direct - out.phi_pair_formula).abs() < 1e-12);
```

## Architecture

```
core/                     freecps-core — the computational core (zero deps)
  src/freeprob.rs         one-variable free-probability numerics
  src/freepair.rs         free-pair word machinery (Theorem B)
  src/rng.rs              xoshiro256++ PRNG + Box-Muller normals
  src/complex.rs          complex arithmetic (Smith division, principal sqrt)
  src/linalg.rs           modified Gram-Schmidt QR (Haar) + Jacobi eigensolver
  src/simulate.rs         finite-N Monte-Carlo cross-validation (E10)
  src/control.rs          control experiments: corridor, consensus, S1, cascade
  src/plot.rs             deterministic SVG renderer
  tests/invariants.rs     16 mathematical invariant tests (claim-named)
cli/                      freecps-cli — the `freecps` binary (no clap)
  src/main.rs             argparse-compatible parser, 11 commands
docs/                     research dossier, GPU experiment design, measured results
gpu/probe/                CUDA probes behind the measured GPU feasibility record
gpu/harness/              three-arm driver (Jacobi / CPU trace / CUDA trace)
gpu/results/              raw measurement records
figures/                  flagship figures (generated by `freecps plot`)
.github/workflows/ci.yml  CI: build, test, clippy, fmt, release validation
```

## Status and honest boundaries

Same research program, same charter, same anchors as the Python
edition. What is machine-checked here (109 tests + 1 doctest; 103 of
them in `freecps-core` — 87 unit tests plus the 16-test mathematical
invariant suite — including three release-gated Monte-Carlo
validations):

| Anchor | Expected | Route |
|---|---|---|
| Φ\*(S(0.5)) | 2.000000000000 (exact, err 4e-16) | Chebyshev GS |
| τ(xsxs) for free (X,S) | 0 (free Wick) | word recursion |
| S-transform of mean-1 MP(0.5) | 1/(1+0.5z) exactly | series reversion |
| Theorem B residuals (semicircle) | < 1e-12 | word identities |
| Cascade mean (E8 stages) | 2.45 exact | S-product |
| Gap bound Δ ≥ 1/w | holds on grid | Blachman ceiling |
| Boxplus moments, N=512 MC | m₂-level rel err ≈ 5e-4; kmax=6 spans ~2–4e-3 over seeds | Haar freeness |

Honest boundaries — known limits, stated rather than smoothed away:

- **Parity with the Python edition is byte-level where deterministic.**
  17 of 22 CLI comparisons produce byte-identical output. The
  differences: `theoremb` (3 of 14 lines differ — Gram–Schmidt tail
  conditioning at ~1e-12 relative, except the tail-mass `dropped`
  value at 7e-9 relative, all far below the 1e-8 threshold),
  Monte-Carlo sample values (statistical: a different PRNG stream, so
  both editions satisfy the same error bounds rather than produce the
  same draws), and figure paths (.svg vs .png).
- The E10 anchor row above is stated as a **distribution**, not a
  single number: the Python docstring's "≈ 5e-4 at N=512" is its
  seed-0 measurement. Across seeds both editions span roughly 2–4e-3
  at kmax=6 — exactly the noise floor set by N — and the tests assert
  those honest bounds.
- The Blachman ceiling 1/w (the free Stam analog) is an **external
  conditional dependency** of the program; the Python edition's
  bibliography carries it as an explicit `[UNVERIFIED]` entry.
- The k-sensor tuple formula in `freecps ksensors` is a **conjecture**
  (open problem S1). The explorer computes budgets under the
  conjecture and labels every output accordingly.
- `verified` means *two independent computational routes agree* (exact
  series + Monte Carlo) — it is not a formal proof. Machine-exact
  anchors are 1e-16-class; anything beyond 1e-9 is treated as a broken
  invariant, not noise.

All of the above is enforced mechanically: the test suite plus the
`freecps check` gate, and CI runs the full ladder — `cargo build
--all-targets`, `cargo test`, `cargo clippy -- -D warnings`,
`cargo fmt --check`, and the release-mode numerical validation
(`cargo test --release -- --include-ignored`).

## Documentation

- This README plus `cargo doc --open` for the crate API (every public
  item is documented).
- [`docs/free-probability-dossier.md`](docs/free-probability-dossier.md) —
  the programme's research dossier: claims table with registry status
  labels, evidence map, open-problem catalogue, and the recorded dead
  ends. Linted by the Python edition's own charter linter.
- [`docs/gpu-experiment-design.md`](docs/gpu-experiment-design.md) — the
  GPU finite-N Monte-Carlo experiment: design, the three-arm comparison
  that keeps an algorithmic win from being credited to the GPU, and the
  rejected routes with the evidence that rejected them.
- [`docs/gpu-probe-results.md`](docs/gpu-probe-results.md) — the
  feasibility record for that experiment on this machine (RTX 4050 Laptop
  under WSL2). **It carries a correction**: its 53.66 GFLOP/s "FP64
  ceiling" was a property of one kernel, not of the GPU.
- [`docs/e10-gpu-results.md`](docs/e10-gpu-results.md) — the **measured**
  three-arm experiment: the published Jacobi reference against a CPU
  trace-of-powers and a CUDA trace-of-powers on the same matrix
  (159.5 GFLOP/s effective FP64, 6.55× against the 2-thread CPU running
  the same algorithm, 6.3e-14 agreement between the two trace
  implementations). The raw record is in
  [`gpu/results/`](gpu/results/).
- [SuperInstance/freecps](https://github.com/SuperInstance/freecps) —
  the Python edition: the full user guide, the research engine, the
  charter, and the iteration reports whose results this crate
  reproduces.
- `CHANGELOG.md` — version history, including the known library issues
  the invariant suite surfaced.

## License

MIT — see [LICENSE](LICENSE).
