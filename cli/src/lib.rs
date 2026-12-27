//! # freecps-cli
//!
//! Command-line interface to the freecps workbench (computational
//! edition): a single `freecps` binary with **no external
//! dependencies** — no clap, no numpy, no BLAS, no plotting library.
//! It drives [`freecps_core`], the zero-dependency free-probability
//! numerics library, which is re-exported here as [`core`].
//!
//! This library target exists so docs.rs can document the crate
//! (docs.rs builds `cargo rustdoc --lib`; the bin-only 1.0.3 failed
//! with "no library targets found") and so embedders can read the
//! CLI's [`VERSION`] and reach the core numerics through one crate.
//!
//! ## Install the binary
//!
//! ```bash
//! cargo install freecps-cli
//! freecps --help
//! ```
//!
//! ## Commands
//!
//! `phi`, `gap`, `theoremb`, `cascade`, `simulate`, `corridor`,
//! `consensus`, `ksensors`, `plot`, `check`, `selftest`
//! (+ `--version`). Every command accepts `--help`; `freecps check`
//! is the aggregate gate (anchors, cascade, gap, Monte-Carlo smoke,
//! figure rendering, help rendering) and `freecps selftest` runs
//! the machine-exact anchors.

/// The version of this crate, as printed by `freecps --version`.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// The numerics library this binary drives, re-exported.
pub use freecps_core as core;
