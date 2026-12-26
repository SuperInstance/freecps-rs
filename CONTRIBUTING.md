# Contributing to freecps-rs

## Setup

A stable Rust toolchain is required (the repo pins it in
`rust-toolchain.toml`).

```bash
git clone https://github.com/SuperInstance/freecps-rs.git
cd freecps-rs
cargo build --all-targets
```

The build is fully offline: the workspace has no external
dependencies, so no registry is ever contacted.

## Before you push

CI (`ci.yml`) runs the ladder below on every push and pull request to
`main`; run it locally first:

```bash
cargo build --all-targets          # everything compiles (incl. tests)
cargo test                         # fast suite
cargo clippy --all-targets -- -D warnings
cargo fmt --check
cargo test --release -- --include-ignored   # release numerical validation (~2 min)
```

All five must pass. The anchors are machine-exact (1e-16-class
residuals); a regression beyond 1e-9 means a broken invariant, not
numerical noise — investigate rather than widen a tolerance. The
three `#[ignore]`d Monte-Carlo validations only run in the release
pass (debug-mode Jacobi at N=512 is too slow to gate every push).

## The zero-dependency rule

This crate's identity is an empty `[dependencies]` section in
`freecps-core`. Do not add external crates — not even "tiny" or
"standard" ones. If something is missing, port it by hand next to the
existing hand-rolled infrastructure (rng, complex, linalg, plot) and
test it there. The CLI may depend only on `freecps-core`, by path.

## Parity discipline

The Python edition is the specification. If you change a numerical
result, a CLI flag, a default, or an output format:

- Deterministic outputs must stay byte-identical to the Python CLI.
  The CLI unit tests embed captured Python goldens (the `parity_*`
  tests in `cli/src/main.rs`), and the `fmt_py`/`fmt_e`/`fmt_g`
  helpers exist to make byte-parity possible.
- Monte-Carlo results are statistical: a change is correct if the
  error bounds still hold for the same (N, trials), not if the sample
  values move.
- If the Python edition changes, port the change here and record it
  in `CHANGELOG.md` under both editions.

## Conventions

- Branch from `main`; keep the default branch releasable at all
  times.
- Edition 2024 idioms are fine (let-chains are used); `unsafe` is
  forbidden; every public item carries a doc comment; `cargo fmt`
  owns the formatting.
- Numbers quoted to 4+ significant digits must carry a source (test
  name, experiment id, or `exact`) — same charter rule as the Python
  edition.
- The research state (claims, catalog, iteration reports) lives in
  the Python edition; changes to it belong there, not here.
- Do not merge your own pull request.

## Reporting issues

Include the output of `freecps selftest` and `freecps check`, the
exact command that failed, and `cargo --version` / `rustc --version`.
