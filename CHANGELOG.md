# Changelog

All notable changes to the freecps-rs workbench. Dates are ISO 8601.
Versioning: MAJOR.MINOR.PATCH, kept in lockstep-major with the Python
edition (this crate reproduces that edition's numbers).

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
