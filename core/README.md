# freecps-core

The computational core of the [freecps](https://github.com/SuperInstance/freecps)
workbench, ported to Rust with **zero external dependencies**.

Free-probability numerics, finite-$N$ Monte-Carlo cross-validation and the
control experiments of the workbench, in a library crate that contacts no
registry and links no BLAS.

```toml
[dependencies]
freecps-core = "1.0.1"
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

## Licence

MIT. See the [repository](https://github.com/SuperInstance/freecps-rs) for the
full documentation, the flagship figures and the changelog.
