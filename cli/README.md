# freecps-cli

The command-line interface to the [freecps](https://github.com/SuperInstance/freecps)
workbench: a single `freecps` binary with **no external dependencies** — no
clap, no numpy, no BLAS, no plotting library.

```bash
cargo install freecps-cli --version 1.0.5
freecps --help
```

## Commands

| command | what it does |
|---|---|
| `selftest` | the machine-exact anchors (Phi-star, free Wick, S-transform of the Marchenko–Pastur law) |
| `check` | the aggregate gate: anchors, cascade, gap, Monte-Carlo smoke, figure rendering, help rendering — **9/9** |
| `gap` | the decentralization gap `Delta(w)` and its `1/w` floor |
| `theoremb` | the observation theorem (Theorem B) residuals over a word basis |
| `simulate` | finite-$N$ Monte-Carlo cross-validation of the `boxplus` predictions |
| `ksensors` | the k-sensor coordination budget (open problem S1 — a conjecture, labelled as such) |
| `plot` | renders the flagship figures as deterministic SVG |
| `freeprob`, `freepair`, `laws` | the numerics and the law library |
| `version` | the version string |

## Example

```bash
$ freecps selftest
[PASS] anchor_phi: Phi*(S(0.5)) = 2.000000000000, exact 2.0, error 4.44e-16 (< 1e-15)
...
SELFTEST: PASS

$ freecps check
...
CHECK: PASS
```

Every command accepts `--help`, and `freecps check` renders the help of all
eleven commands as one of its gates.

## See also

The library this binary drives, `freecps-core`, ships a 16-test mathematical
invariant suite in which every test is named after the claim it checks and
carries a derived tolerance. The [repository](https://github.com/SuperInstance/freecps-rs)
holds the research dossier, the GPU experiment design with its measured
feasibility record, and the changelog.

## Licence

MIT. See the [repository](https://github.com/SuperInstance/freecps-rs).

## Limitations

A computational-edition CLI over `freecps-core`: no plotting library
(SVG is rendered directly), no BLAS, and Monte-Carlo commands are
finite-N cross-checks whose cost grows with ensemble size. Series
truncation and the S1 conjecture caveat from the core crate apply.

Smallest runnable use: `cargo run --example basic -p freecps-cli`, or
`freecps selftest` after `cargo install freecps-cli`.
Companion crate: [freecps-core](https://crates.io/crates/freecps-core).
