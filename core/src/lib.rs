//! freecps-core: the computational core of the freecps workbench, in
//! Rust, with zero dependencies.
//!
//! freecps operationalizes the research program *Dynamical Algebra ×
//! Free Fisher Information × Cyber-Physical Control Loops*.  This crate
//! is the Rust edition of the workbench's computational layers; the
//! Python edition (same anchors, same numbers) lives at
//! <https://github.com/SuperInstance/freecps>.
//!
//! # Layout
//!
//! * [`freeprob`] — one-variable free-probability numerics: power
//!   series, moments ↔ cumulants, Φ\* by Chebyshev–Gram–Schmidt,
//!   S-transforms, Cauchy transforms and densities.
//! * [`freepair`] — word-basis free-pair machinery and the
//!   observation-channel theorem verifier (Theorem B:
//!   Φ\*(X,Y) = Φ\*(X) + 2/w for Y = X + √w·S).
//! * [`rng`], [`complex`], [`linalg`] — hand-rolled numerical
//!   infrastructure (xoshiro256++ PRNG, complex arithmetic, QR and a
//!   Jacobi eigensolver) replacing numpy/LAPACK, because the crate has
//!   no dependencies.
//! * [`simulate`] — finite-N Monte-Carlo cross-validation of the exact
//!   free-probability predictions (experiment E10).
//! * [`control`] — control experiments: dissipation corridor, consensus
//!   margins (Cantelli), k-sensor coordination budgets (open problem
//!   S1), cascade prediction.
//! * [`plot`] — a small deterministic SVG renderer for the flagship
//!   figures.
//!
//! # Machine anchors
//!
//! The same anchors as the Python edition, asserted in tests:
//! Φ\*(S(0.5)) = 2 (error ≈ 4e-16), τ(xsxs) = 0 by free Wick, the
//! S-transform of MP(0.5) is exactly 1/(1+0.5z), Theorem-B residuals
//! below 1e-12, and Monte-Carlo cross-validation agreeing with the
//! exact boxplus moments at the noise floor set by N (E10).
//!
//! # Parity, honestly stated
//!
//! Deterministic computations reproduce the Python edition's values
//! (most series operations bit-for-bit; the ported golden-vector tests
//! pin this).  Monte-Carlo runs use a different PRNG stream, so parity
//! there is statistical: both editions satisfy the same error bounds
//! for the same (N, trials).

#![forbid(unsafe_code)]
pub mod complex;
pub mod control;
pub mod freepair;
pub mod freeprob;
pub mod linalg;
pub mod plot;
pub mod rng;
pub mod simulate;
