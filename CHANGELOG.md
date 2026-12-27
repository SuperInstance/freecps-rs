# Changelog

All notable changes to the freecps-rs workbench. Dates are ISO 8601.
Versioning: MAJOR.MINOR.PATCH, kept in lockstep-major with the Python
edition (this crate reproduces that edition's numbers).

## [Unreleased]

Documentation and experiment only — **the published crates are unchanged**
(`freecps-core` and `freecps-cli` stay at 1.0.4; the material below lives
in the repository, not in the crate packages).

### Added
- `docs/e10-gpu-results.md` — the **measured** E10 GPU experiment: the
  published Jacobi reference, a two-thread CPU trace-of-powers and a CUDA
  trace-of-powers, all three on the same matrix. Results at N=512,
  kmax=6, five trials: **159.5 GFLOP/s effective FP64** on the CUDA arm,
  **6.55×** against the two-thread CPU running the same algorithm,
  **105.6×** against the published Jacobi reference, and **6.3e-14**
  worst-case agreement between the two independent trace
  implementations.
- `gpu/probe/e10.cu` — the CUDA arm: a hand-written tiled complex128 GEMM
  (this host has no cuBLAS and no cuSOLVER), with a device-side trace
  reduction and CUDA-event timing.
- `gpu/probe/fma4.cu` — the FMA probe with four independent chains, used
  to show that the dependent-chain kernel measures latency rather than
  throughput.
- `gpu/harness/` — the three-arm driver (its own workspace; it does not
  touch the published crates). It generates the instance with
  `freecps-core`'s own RNG and Haar/GUE routines, writes it once, and
  feeds the identical bytes to all three arms.
- `gpu/results/e10-three-arm-n512-kmax6.txt` — the raw measurement
  record the results document quotes.

### Corrected
- `docs/gpu-probe-results.md` claimed that 53.66 GFLOP/s was this part's
  compute-bound FP64 ceiling and that the design's ~190 GFLOP/s estimate
  was "not achievable". **Both claims are withdrawn.** 53.66 GFLOP/s was
  the rate of a kernel that chains every FMA on the previous one, so it
  measured dependent-chain latency; a tiled FP64 GEMM on the same GPU
  reaches 159.5 GFLOP/s on the real workload, and the design's estimate
  was within reach. The document now carries the correction at the top and
  annotations on the affected passages.
- `docs/gpu-experiment-design.md` — the status banner now points at the
  measurements, records which of its estimates survived, and states that
  the ≥8× threshold against a two-thread CPU arm is **not demonstrated**
  (6.55× against an untuned baseline).

### Notes
- The three-arm design earned its place: the first CUDA GEMM transposed
  two entries of the shared-memory A-tile load, and the two Rust arms
  agreeing with each other while the CUDA arm diverged by 51% located the
  fault in minutes. A GPU-only experiment would have reported those
  numbers as a result.
- The GPU-side Haar QR (modified Gram-Schmidt or Householder) is still
  unwritten and unmeasured; the instance is generated on the CPU in this
  experiment, so the CUDA arm's timing covers the trace-of-powers only.
  That remains the largest untested risk in the design.

## [1.0.4] — 2026-12-26

Documentation patch. **No numerical change** to the library.

### Fixed
- The docs.rs build of `freecps-cli` 1.0.3 failed with "no library
  targets found": docs.rs runs `cargo rustdoc --lib` and the crate
  was bin-only. `freecps-cli` now has a library target documenting
  the CLI, exposing `VERSION` (used by the binary) and re-exporting
  `freecps-core` as `core`.

### Changed
- Workspace version 1.0.4.
- `freecps-cli` now requires `freecps-core` `1.0.4` (was `1.0.3`).
- Tags `freecps-core-v1.0.4` and `freecps-cli-v1.0.4` alongside `v1.0.4`.

## [1.0.3] — 2026-12-26

Documentation patch. **No numerical change** to the library — the source is
identical to 1.0.2.

### Fixed
- The per-crate READMEs shipped by 1.0.2 still pinned the *previous*
  version (`freecps-core = "1.0.1"`, `cargo install freecps-cli --version
  1.0.1`), so the crates.io pages for 1.0.2 advertised an older release.
  Both now advertise the current one.
- `core/README.md` gained a "Tests" section describing the 16-test
  mathematical invariant suite that ships inside the crate, and a
  "Documentation" section with absolute links to the research dossier, the
  GPU experiment design and its measured feasibility record. (Relative
  links would not resolve on the crates.io page.)
- `cli/README.md` gained a "See also" section pointing at the same
  material.

### Changed
- Workspace version 1.0.3.
- `freecps-cli` now requires `freecps-core` `1.0.3` (was `1.0.2`).
- Tags `freecps-core-v1.0.3` and `freecps-cli-v1.0.3` alongside `v1.0.3`.

## [1.0.2] — 2026-12-26

Research release: the mathematical invariant suite, the free-probability
dossier, and the measured GPU feasibility record. **No numerical change
to the library** — every anchor, figure and gate output is identical to
1.0.1. The new material is tests, documents and CUDA probes.

### Added
- `core/tests/invariants.rs` — 16 mathematical invariant tests. Each test
  is named after the claim it checks, states that claim in its doc
  comment, and asserts it with a tolerance *derived* (rounding analysis
  or the Monte-Carlo standard error) rather than fitted to a recorded
  number. The suite contains an **independent** brute-force
  non-crossing-partition Wick expansion, so the free-Wick test does not
  merely re-run the library's own recursion. No `#[ignore]`, no
  `#[should_panic]`, no tautological assertion; every test can fail.
- `docs/free-probability-dossier.md` — the programme's research dossier:
  the claims table with registry status labels, the evidence map, the
  open-problem catalogue, and the recorded dead ends. Linted by the
  Python edition's own charter linter (`freecps lint`, `freecps check`).
- `docs/gpu-experiment-design.md` — the design for the GPU
  finite-N Monte-Carlo experiment, including the three-arm comparison
  (published Jacobi reference / CPU trace / CUDA trace) that keeps an
  algorithmic win from being credited to the GPU, and the rejection of
  the Φ\* Chebyshev–Gram–Schmidt route with evidence.
- `docs/gpu-probe-results.md` — the **measured** Gate -1 feasibility
  record from this machine (RTX 4050 Laptop, WSL2): FP64 19.5–20.2
  GFLOP/s memory-bound, 53.66 GFLOP/s compute-bound, GPU/CPU agreement
  1.15e-09 on a 64M-element reduction, no cuBLAS/cuSOLVER on the Linux
  side. It also corrects the design's own throughput estimate (~190
  GFLOP/s peak and a 58× speedup are not achievable).
- `gpu/probe/probe.cu`, `gpu/probe/fma.cu` — the two CUDA probes the
  results document is measured from, with the exact build and run
  commands.

### Changed
- Workspace version 1.0.2.
- `freecps-cli` now requires `freecps-core` `1.0.2` (was `1.0.1`).
- Tags `freecps-core-v1.0.2` and `freecps-cli-v1.0.2` alongside `v1.0.2`.

### Known issues (surfaced by the invariant suite, not fixed in this release)
These are recorded rather than hidden; each is documented in the doc
comment of the test that meets it.

- `freeprob::s_from_moments` fills `ψ` from `m[1..min(d+2, m.len())]`,
  so passing exactly `d+1` moments truncates `ψ` one order early and
  corrupts the last `S` coefficient. Callers need `d+2` moments.
- `freeprob::biane_compose` does not always converge near the real axis
  inside the support (residual up to 5.6e-5).
- The crate exposes two Marchenko–Pastur helpers that both read as
  "MP" and describe different laws: `mp_cumulants_default(lam, d)`
  (`r_n = lam`) and `mp_cumulants(1.0, d, lam)` (`r_n = lam^{n-1}`).
- A doc defect at `core/src/freeprob.rs:512`.

## [1.0.1] — 2026-12-26

Packaging and metadata release. **No numerical change**: every anchor,
every figure and every gate output is identical to 1.0.0.

### Added
- Per-crate READMEs (`core/README.md`, `cli/README.md`) and
  `readme = "README.md"` in both manifests, so the crates.io pages now
  render documentation instead of the bare `readme = false` normalisation.
- `keywords`, `categories` and `documentation` metadata on both crates
  (`science`, `mathematics`, `simulation` for the core;
  `command-line-utilities`, `science`, `mathematics` for the CLI).
- Tags `freecps-core-v1.0.1` and `freecps-cli-v1.0.1` alongside `v1.0.1`.

### Changed
- `freecps-cli` now requires `freecps-core` `1.0.1` (was `1.0.0`).
- Workspace version 1.0.1.

## [1.0.0] — 2026-12-26

First stable release of the Rust edition: the computational core of
the freecps workbench ported from Python with machine-checked parity,
with **zero external dependencies**.

### Added
- Workspace `freecps-core` + `freecps-cli` (binary `freecps`),
  edition 2024, `[dependencies]` empty in core; the CLI depends only on
  the core crate by path. `rust-toolchain.toml` pins stable.
- `core/src/freeprob.rs` — one-variable free-probability numerics:
  power series (multiply/compose/revert), moments ↔ cumulants, Φ\* by
  Chebyshev–Gram–Schmidt, S-transforms, Cauchy transforms and Biane
  subordination densities. Ported line-for-line from the Python
  `freeprob.py`; golden-vector tests pin the outputs (most series
  operations bitwise-identical).
- `core/src/freepair.rs` — word-basis free-pair machinery and the
  observation-theorem verifier (Theorem B residuals < 1e-12).
- `core/src/rng.rs`, `complex.rs`, `linalg.rs` — the hand-rolled
  infrastructure that replaces numpy/LAPACK: xoshiro256++ PRNG with
  splitmix64 seeding, Box–Muller normals, Smith-division complex
  arithmetic, modified Gram–Schmidt QR producing Haar unitaries
  (positive-real R diagonal, the same unique factorization numpy's QR
  yields), and a cyclic Jacobi eigensolver for Hermitian matrices.
- `core/src/simulate.rs` — finite-N Monte-Carlo cross-validation
  (E10): boxplus and Marchenko–Pastur experiments with the exact
  theory moments injected by the caller. Honest statistics: the tests
  assert the measured error distributions (m₂-level ≈ 5e-4 at N=512;
  kmax=6 spans ~2–4e-3 over seeds, the noise floor set by N), not the
  Python docstring's seed-0 lucky draw.
- `core/src/control.rs` — dissipation corridor, consensus margins
  (Cantelli), k-sensor coordination budgets (open problem S1, labeled
  as conjecture), gap table, law dispatch, and the E8 cascade
  prediction (mean 2.45 exact) extracted from the Python CLI.
- `core/src/plot.rs` — deterministic SVG renderer (nice ticks,
  external legend, dashed reference curves; byte-stable output using
  only total IEEE-754 operations).
- `cli/src/main.rs` — the `freecps` binary: 11 commands plus
  `--version`, hand-rolled argparse-compatible parser (nargs lists,
  `--flag=value`, negative-number values, argparse-style error text,
  exit 2), Python-compatible float formatting (`fmt_py`), and
  parity-verified output formatting.
- `.github/workflows/ci.yml` — Actions CI on push/PR to `main`:
  checkout, dtolnay/rust-toolchain@stable (clippy, rustfmt),
  Swatinem/rust-cache, then `cargo build --all-targets`, `cargo test`,
  `cargo clippy -- -D warnings`, `cargo fmt --check`, and a
  release-mode numerical validation pass
  (`cargo test --release -- --include-ignored`).
- `figures/` — the four flagship figures rendered as SVG by
  `freecps plot` (the gap curve has two panels = two files).
- `README.md`, `CONTRIBUTING.md`, MIT `LICENSE` (SuperInstance
  conventions).

### Parity with the Python edition
- 17 of 22 CLI comparisons byte-identical, including all rounded-table
  commands (gap, corridor, consensus, ksensors, cascade, selftest)
  and full-precision `phi` output.
- `theoremb`: 3 of 14 lines differ — Gram–Schmidt tail ulp drift at
  ~1e-12 relative, except the tail-mass `dropped` value at 7e-9
  relative (all far below the 1e-8 CLI threshold).
- Monte-Carlo: different PRNG stream (xoshiro256++ vs PCG64), so
  parity is statistical — both editions satisfy the same error bounds
  for the same (N, trials).
- Figures are SVG (no matplotlib); one printed limit value differs by
  1.7e-13 and one edge value by 1 ulp (2.2e-16).

### Scope
- The research-state engine (claims registry, catalog, iteration
  reports, charter linter) intentionally stays in the Python edition;
  `iterate`/`lint`/`report` answer with a pointer to it.
