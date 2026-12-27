# freecps-core

The computational core of the [freecps](https://github.com/SuperInstance/freecps)
workbench, ported to Rust with **zero external dependencies**.

Free-probability numerics, finite-$N$ Monte-Carlo cross-validation and the
control experiments of the workbench, in a library crate that contacts no
registry and links no BLAS.

```toml
[dependencies]
freecps-core = "1.0.5"
```

## What is inside

| module | contents |
|---|---|
| `freeprob` | one-variable free probability: power series, cumulants, free cumulants, S-transforms, Cauchy transforms, Biane subordination densities, `Phi_star` (free Fisher information) by Chebyshev–Gram–Schmidt |
| `freepair` | word-basis free-pair machinery and the Theorem-B residual verifier |
| `simulate` | Monte-Carlo ensembles (GUE, Marchenko–Pastur), the `boxplus` experiment (E10) |
| `control` | observation channel (Theorem B), the decentralization gap, the dissipation corridor, cascade margins, the k-sensor coordination budget (open problem S1, labelled a conjecture) |
| `plot` | a deterministic SVG renderer (byte-stable output, no font files) |
| `rng`, `complex`, `linalg` | xoshiro256++ PRNG, Box–Muller normals, Smith-division complex arithmetic, modified Gram–Schmidt QR, a cyclic Jacobi eigensolver |

## Example

```rust
use freecps_core::freeprob;

let xs = vec![0.0, 0.0, 0.5];            // semicircle cumulants
let s = freeprob::s_transform(&xs, 1.0)?; // S-transform at z = 1
assert!((s[0] - 1.0).abs() < 1e-15);
# Ok::<(), freecrob_core::Error>(())
```

## Machine-exact anchors

The library is pinned to machine-exact values, not to rounded ones:

- `Phi_star(S(0.5)) = 2.0` (error `4.44e-16`)
- `tau(xsxs) = 0.0` exactly (free Wick)
- `S_MP`: `S0 = 1.0`, `S1 = -0.5` exactly
- Theorem-B residuals `< 1e-12` over 22 words
- E8 cascade mean `= 2.45` exactly

Run `freecps check` (from `freecps-cli`) to see all nine gates pass.

## Tests

The crate ships `tests/invariants.rs` — 16 mathematical invariant tests.
Each is named after the claim it checks, states that claim in its doc
comment, and asserts it with a tolerance derived from a rounding analysis
or the Monte-Carlo standard error rather than fitted to a recorded number.
One of them recomputes the free-Wick expansion by brute force over
non-crossing partitions, so it checks the library's recursion instead of
replaying it. No `#[ignore]`, no `#[should_panic]`, no tautological
assertion: every test can fail.

## Documentation

- [Research dossier](https://github.com/SuperInstance/freecps-rs/blob/main/docs/free-probability-dossier.md) — the programme's claims table with registry status labels, evidence map and recorded dead ends.
- [GPU experiment design](https://github.com/SuperInstance/freecps-rs/blob/main/docs/gpu-experiment-design.md) and its [measured feasibility record](https://github.com/SuperInstance/freecps-rs/blob/main/docs/gpu-probe-results.md).
- [Changelog](https://github.com/SuperInstance/freecps-rs/blob/main/CHANGELOG.md), including the known library issues the invariant suite surfaced.

## Licence

MIT. See the [repository](https://github.com/SuperInstance/freecps-rs) for the
full documentation, the flagship figures and the changelog.

## Limitations

One-variable free probability and the named control experiments only;
series are truncated at the order you request, so results carry the
usual truncation error and the anchors in the test suite are the
accuracy evidence. Monte-Carlo arms are finite-N cross-checks, not
proofs. The ksensors budget (S1) is a labelled conjecture.

Smallest runnable use: `cargo run --example basic -p freecps-core`.
Companion crate: [freecps-cli](https://crates.io/crates/freecps-cli).
