# Free-probability research dossier — the freecps programme

**Edition described:** the Rust edition, `freecps-rs` v1.0.3 (workspace version; crate `freecps-core` 1.0.3, zero dependencies; the source is identical to 1.0.2, which carried the invariant suite and these documents).
**Date:** 2026-12-26. **Charter obeyed:** Research Charter v1.2 (`research/charter.md` in the Python edition).
**Research state (source of truth):** the Python edition, `freecps` 1.1.0 — `freecps/research/state/claims.json` (16 claims), `bibliography.json` (6 entries), `catalog.json` (v4), and `research/iterations/iteration_3.md` / `.json`.

## 1. Scope and provenance

The programme studies free Fisher information Phi* as a Lyapunov-type quantity for decentralized feedback loops: the observation channel, the decentralization gap, cascade margins, and the finite-N random-matrix cross-check. The claims registry is the spine of this dossier. Its status counts, as reported by the programme's own gate, are proved 4, verified 6, machine 3, conditional 2, conjectured 1, open 0.

The Rust edition is a port of the Python edition's computational layers (`freeprob`, `freepair`, `simulate`, `control`, plus a hand-rolled `rng`/`complex`/`linalg` stack and an SVG `plot` module). The research-state engine — claims registry, open-problem catalog, iteration reports, charter linter — stays in the Python edition; the Rust `iterate`, `lint`, `claims` and `catalog` commands answer with a pointer there. That is why this dossier lives beside the Rust crate but is linted by the Python linter.

Parity, as recorded by the Rust edition's own CHANGELOG and README: deterministic series operations are bitwise-identical for most operations, pinned by golden-vector tests; `theoremb` differs in 3 of 14 printed lines through Gram-Schmidt tail conditioning at about 1e-12 relative (the tail-mass `dropped` value at 7e-9 relative, below the 1e-8 CLI threshold); Monte-Carlo parity is statistical, not sample-by-sample, because the PRNG stream differs (xoshiro256++ against PCG64); figures are SVG rather than PNG.

Reading conventions used throughout:

- Status labels are the registry's own. Nothing is promoted and nothing is demoted here.
- Figures carry their experiment id in parentheses immediately after them (charter R4). Where a quoted statement contains a figure, the tag is inserted directly after that figure; the quotation is otherwise verbatim.
- Catalog problem ids S1-S5 collide with charter selection rules S1-S4. In section 4, "S3" means the charter's two-route rule.
- The registry records no per-claim citation keys. The keys cited in section 3 are this dossier's attribution of the standard source of the mathematics, marked [ASSUMPTION] where the registry is silent.

## 2. The claims table

Table 2a — the thirteen settled claims (status `machine`, `verified` or `proved`).

| id | statement | status | proof / argument recorded | evidence | caveat |
|---|---|---|---|---|---|
| A1 | Phi*(semicircle(v)) = 1/v exactly at every series order | machine | Chebyshev-GS anchor (E1) | selftest, E1 | — |
| A2 | Free Cramer-Rao: Phi*(X) * Var(X) >= 1 for any X with a conjugate variable | verified | none recorded | E1 | — |
| A3 | Centered arcsine admits no conjugate variable (A-functional unbounded) | machine | A(p)=p(1/2)-p(-1/2) unbounded (E1) | E1 | — |
| A4 | Two-point law admits no conjugate variable (Gram degeneracy, atomic) | machine | Hankel degeneracy (E1) | E1 | — |
| A5 | Softened laws (two-point/arcsine) boxplus S_w with w>0 admit conjugate variables | verified | none recorded | E1 | — |
| B1 | Free-tuple additivity: conjugate variables of a free tuple are componentwise; Phi* adds | proved | Thm A, Iteration-2 report (NC-block induction) | E6 | — |
| B2 | Observation channel: eta_X = h(X)-(Y-X)/w, eta_Y = (Y-X)/w, Phi*(X,Y) = Phi*(X) + 2/w for every base law | proved | Thm B, Iteration-2 report (triangular chain rule + Thm A) | E6, E9 | — |
| B3 | Gaussian layer: free regression, MMSE, tr(Sigma^-1) formulas coincide verbatim with the classical Gaussian channel | proved | Prop C, Iteration-2 report; machine-checked regression identities | E6 | — |
| B5 | w*Delta -> 1 as w -> infinity for every base law (CR floor + Blachman ceiling sandwich) | proved | Cor D asymptotics, Iteration-2 report | E7 | see 2c |
| C1 | Cascade margins: k-stage S-transform products predict loop-gain moments (k=2: E3, k=3: E8, N<=1024) | verified | none recorded | E3, E8 | — |
| D1 | Finite-N cross-validation: empirical spectral moments of U diag(+-1) U* + V G V* (independent Haar U, V; GUE-scaled G) match the boxplus prediction within 0.1% for m2..m6 at N=512 (10 trials, seeded) | verified | none recorded | E10 | — |
| D2 | mp_cumulants(lam) (r_n = lam, mean lam) is realized by the MxM companion Wishart (1/M) X^H X, M = N/lam; the NxN sample covariance realizes the mean-1 convention instead and must not be compared against it | verified | none recorded | E10 | — |
| D3 | Dissipation corridor numerics: measured Phi*(two-point(+-sqrt(v0)) boxplus S(w)) stays inside [1/(v0+w), 1/w] on the default w-grid, with w*Delta >= 1 decreasing toward 1 as w grows | verified | none recorded | E10 | see 2c |

Table 2b — the three claims that are not settled. They are kept apart because their status labels are the programme's live dependencies.

| id | statement | status | proof / argument recorded | evidence | caveat |
|---|---|---|---|---|---|
| A6 | Blachman ceiling Phi*(mu boxplus S_w) <= 1/w, equality iff mu semicircular | conditional | none recorded | E1, E7 | see 2c |
| B4 | Decentralization gap Delta = 2/w - Phi*(X boxplus S_w) >= 1/w, equality iff semicircular | conditional | Cor D, Iteration-2 report | E7 | see 2c |
| C2 | Three-stage composite edge fluctuation exponent is -0.515 (E8) (vs TW -2/3) — anomaly, not settled | conjectured | none recorded | E8 | — |

Table 2c — the four caveats the registry records, quoted verbatim. The claims tables carry a pointer instead, so that a caveat never shares a line with a status label.

| id | caveat (quoted verbatim from claims.json) |
|---|---|
| A6 | free Stam inequality, literature attribution [UNVERIFIED]; independently verified numerically |
| B4 | conditional on Blachman ceiling (A6) |
| B5 | uses A6 ceiling for the upper sandwich |
| D3 | upper bound side conditional on claim A6 (Blachman ceiling) |

## 3. Per-claim notes

**A1.** Asserted: Phi* of the semicircle of variance v equals 1/v, and the Chebyshev-Gram-Schmidt partial sums are already 1/v from the first basis element on, because the conjugate variable is h(x) = x/v. Checked: the E1 recipe on S(0.5) gives 2.000000000000 (exact, E1) with error 4.44e-16 in the Python gate; the Rust invariant suite asserts every partial sum at D=16 and D=24 for v in {0.25, 0.5, 0.7, 1, 2}. Source of the mathematics: [Voi98].

**A2.** Asserted: Phi*(X) Var(X) >= 1 whenever X has a conjugate variable. Checked: the registry records E1 alone; the inequality is exercised in the corridor, where the floor 1/(v0+w) is compared against the measured Phi* on the default grid, and the Rust invariant suite asserts the ordering. Source: [Voi98]; the bibliography carries [Blachman65] as the classical result whose free analog is the conditional claim.

**A3.** Asserted: the centered arcsine law has no conjugate variable because its A-functional is unbounded. Checked: the argument A(p) = p(1/2) - p(-1/2) is recorded in the registry and in the Rust module documentation, and a golden test pins the arcsine partial sums; the unboundedness itself is not re-derived here. Source: [Voi98], [NiSp06] [ASSUMPTION].

**A4.** Asserted: the two-point law admits no conjugate variable because its Hankel form degenerates (the law is atomic). Checked: `chebyshev_phi_star` sets `PhiStar.degenerate` and the Rust test `anchor_two_point_degenerate` asserts the flag for two-point(+-1). Source: [Voi98] [ASSUMPTION].

**A5.** Asserted: softening by a semicircle of variance w > 0 restores a conjugate variable for the two-point and arcsine base laws. Checked: `phi_star_of_law` returns finite partial sums for both softened laws; the Rust goldens pin them, for instance arcsine_soft at v=0.5, D=24 gives 1.6006793002810134 (E1). Source: [Bia97] [ASSUMPTION].

**A6.** Asserted: the ceiling Phi*(mu boxplus S_w) <= 1/w, with equality only for the semicircle. This is the programme's one external conditional dependency: the registry records no proof, the caveat names the free Stam inequality with a pending literature attribution, and the bibliography carries it as [FreeStam] [UNVERIFIED]. Numerically the measured Phi* stays below 1/w on the corridor grid, and the Rust invariant suite asserts consistency with the ceiling while stating in its own doc comment that it does not prove it. The classical inequality it parallels is [Blachman65].

**B1.** Asserted: for a free tuple the conjugate variables are componentwise and Phi* adds (Theorem A). Checked: a written proof is recorded against the Iteration-2 report (NC-block induction), and the word machinery of E6 exercises the pair case. The Rust crate implements pairs only; the tuple case for k >= 2 is the catalog S1 explorer, which labels every row. Source: [Voi98] [ASSUMPTION].

**B2.** Asserted: for the observation channel Y = X + sqrt(w) S the conjugate variables are eta_X = h(X) - (Y-X)/w and eta_Y = (Y-X)/w, and Phi*(X,Y) = Phi*(X) + 2/w. Checked: E6 tests the defining identities tau(eta_i W) = (tau ⊗ tau)(d_i W) on every mixed word up to the chosen degree; the Rust invariant suite asserts 114 mixed words at max_deg = 6 with residuals below 1e-12 for w in {0.25, 0.6, 1.5}. The registry also cites E9. Source: [Voi98], [Bia97] [ASSUMPTION].

**B3.** Asserted: in the Gaussian layer the free regression, MMSE and tr(Sigma^-1) formulas coincide verbatim with the classical Gaussian channel. Checked: the registry records Prop C plus machine-checked regression identities against E6. Neither edition carries an importable implementation of those identities in the modules inspected; the closest artefact is the self-test block of the Python `freepair.py`, which checks tau((X - cY) Y^k) = 0 with c = 0.5/(0.5+w). The mapping from that block to claim B3 is [UNVERIFIED].

**B4.** Asserted: the decentralization gap Delta = 2/w - Phi*(X boxplus S_w) satisfies Delta >= 1/w, with equality only for the semicircle. The registry records Cor D, conditional on the ceiling of A6. Checked: E7 measures Delta >= 1/w on the default grid and the Rust invariant suite repeats it on a finer grid. Source: [FreeStam] [UNVERIFIED].

**B5.** Asserted: w*Delta -> 1 as w -> infinity for every base law, from the Cramer-Rao floor below and the ceiling above. Checked: E7 reports w*Delta falling along the grid, from 1.4871806425821337 (E7) at w = 0.2 to 1.1984743208673692 (E7) at w = 4; the Rust invariant suite asserts strict decrease and w*Delta inside (1, 2). The upper sandwich uses the ceiling of A6, which is conditional.

**C1.** Asserted: k-stage S-transform products predict the loop-gain moments (k=2 in E3, k=3 in E8, N <= 1024). Checked: the default three-stage cascade has mean 2.45 (E8 anchor), and the Rust invariant suite asserts that the cascade mean equals the product of the stage means. Source: [NiSp06] [ASSUMPTION].

**C2.** Asserted: the three-stage composite edge fluctuation exponent is -0.515 (E8) against the Tracy-Widom value -2/3, and the registry marks it an anomaly that is not settled. Nothing in either edition's shipped code fits that exponent; the fit is recorded only in the registry and in catalog problem S4. Source: [AGZ10] [ASSUMPTION].

**D1.** Asserted: at N = 512 with 10 seeded trials the empirical spectral moments of U diag(+-1) U* + V G V* match the boxplus prediction within 0.1% for m2..m6. Checked: iteration 3's boxplus run reports max_rel_err 0.00047935696116367205 (E10), with theory moments m_2 = 1.2, m_4 = 1.88, m_6 = 3.4399999999999995 (E10). Source: [AGZ10], [NiSp06].

**D2.** Asserted: the freecps convention mp_cumulants(lam) with r_n = lam is realized by the M x M companion Wishart (1/M) X^H X with M = N/lam, and the N x N sample covariance must not be compared against it. Checked: E10's Marchenko-Pastur experiment builds the companion Wishart and compares it against the mean-lam theory. Source: [AGZ10], [NiSp06].

**D3.** Asserted: on the default w-grid the measured Phi* of two-point(+-sqrt(v0)) boxplus S(w) stays inside [1/(v0+w), 1/w], with w*Delta >= 1 decreasing toward 1. Checked: the corridor table on the grid [0.25, 0.5, 1, 2, 4, 8]; the upper bound side is conditional on the ceiling of A6.

## 4. The two-route table (charter S3)

| id | routes recorded | S3 satisfied | note |
|---|---|---|---|
| A1 | exact Chebyshev-GS series (E1) against the closed form 1/v, plus the selftest anchor | no | one computational route; the closed form is analytic, not a second algorithm |
| A2 | E1 Phi* values against the floor 1/(v0+w) | no | single route, one evidence id |
| A3 | E1 partial-sum diagnostic plus the analytic A-functional argument | no | single computational route |
| A4 | E1 Gram-degeneracy flag plus the analytic Hankel argument | no | single computational route |
| A5 | E1 softened-law partial sums | no | single route, although the registry labels the claim verified, which R1 defines as two independent routes |
| A6 | E1 and E7 | no | both use the same Chebyshev-GS estimator, so they are not independent algorithms; the ceiling itself is conditional |
| B1 | written proof (Thm A) plus E6 word machinery | no | one computational route |
| B2 | written proof (Thm B), E6 word identities, E9 | [ASSUMPTION] yes | E9 is mapped inconsistently (section 5); if E9 is the finite-N joint verification, the two routes are independent |
| B3 | written proof (Prop C) plus machine-checked regression identities | no | the identities have no locatable implementation |
| B4 | Cor D plus the E7 gap table | no | single route; conditional on A6 |
| B5 | Cor D asymptotics plus E7 grid evidence | no | single route; the limit is asymptotic and only grid evidence exists |
| C1 | E3 (k=2) and E8 (k=3) | no | both come from the same S-transform-product routine; the N <= 1024 remark has no evidence id |
| C2 | E8 only | no | the fit is not reproducible from shipped code |
| D1 | exact series theory plus finite-N Monte Carlo (E10) | yes | two independent routes |
| D2 | mp_cumulants theory plus companion-Wishart Monte Carlo (E10) | yes | two independent routes |
| D3 | E10 recorded; the corridor numerics are the E1/E7 series route | no | evidence id and route disagree (section 5) |

## 5. Anomalies and dead ends

- **C2 edge exponent.** The registry records -0.515 (E8) against the Tracy-Widom value -2/3 and labels the claim conjectured; catalog problem S4 carries it as an open question. Recorded, not smoothed.
- **k-sensor tuple formula.** Phi*(X; Y_1..Y_k) = Phi*(X) + k*(2/w) is settled by proof only for k = 1; for k >= 2 the explorer labels every row conjectured (catalog S1). Iteration 3 ran k_sensor_budget at k = 2 and settled 0 claims, demoted 0. The measured base value is phi_star_X = 2.5639864868560576 (E1); the conjectured tuple value at w = 0.25 is 18.56398648685606 (E1, conjectured).
- **FreeStam attribution.** The free Stam / Blachman ceiling is the programme's one external conditional dependency; the bibliography carries [FreeStam] [UNVERIFIED], and claims A6 and B4 are conditional on it. A literature source has not been located.
- **Missing iteration reports.** `research/iterations` contains only iteration_3. The proof fields of B1, B2, B3, B4 and B5 cite the Iteration-2 report, which exists only as a PDF under `provenance/reports` in the Python edition. Its contents were not read for this dossier [UNVERIFIED].
- **E9 mapping.** The user guide maps E6/E9 to `verify_observation_theorem`, while `provenance/README.txt` describes E9 as a finite-N joint verification with a data file `e9_joint_verification.csv`. The two descriptions are not the same route.
- **D3 evidence id.** The registry cites E10 for D3, but the corridor routine labels its own numerics "verified (E1/E7)", and no Monte-Carlo route exists for the corridor.
- **D1 tolerance.** The registry says within 0.1% at N=512 with 10 trials. Iteration 3 measured 0.00047935696116367205 (E10) at its seed; the Rust edition records that the Python reference spans 4.8e-4 to 4.2e-3 over seeds 0..7 at kmax = 6, so the 0.1% figure is one draw rather than a distribution-wide bound.
- **Truncation-order dependence.** Printed Phi* figures depend on D: iteration 3's gap table at D = 32 reports phi_flow 1.0658858093921424 (E7) at w = 0.5, while the Rust golden at D = 24 reports 1.0643316245319052 (E7). Quote figures with their order.
- **Injected theory moments.** The Rust `simulate` module takes the exact moments from the caller instead of computing them internally; the CLI supplies them through `boxplus_theory`. The theory side of the E10 route therefore lives in `cli/src/main.rs`, not in `simulate.rs`.
- **Gate differences.** The Rust gate requires the Phi* anchor error below 1e-15 where the Python gate requires below 1e-9, and the Rust gate runs nine checks (including figure and help smoke tests) against the Python gate's seven.

## 6. Open problems and the catalogue

Catalog version 4, seven standing problems. Figures inside quoted questions carry their experiment tag.

| id | concept | status | question |
|---|---|---|---|
| S1 | k-sensor arrays | C/O | Does the k-fold triangular change of variables give Phi* = Phi*(X) + sum_i 2/w_i, and is Delta_k >= k/(2w)? |
| S2 | Lindblad bridge | O | Is the law flow of the matrix lift of a one-qubit amplitude-damping GKSL flow a free-convolution semigroup? |
| S3 | unconditional Blachman | O | Direct subordination proof of Phi*(mu boxplus S_w) <= 1/w for one-variable soft-edge laws? |
| S4 | composite edge exponent | O | Edge universality class of composite free products (fitted -0.515 (E8) vs TW -2/3)? |
| S5 | relative Fisher channel | O | Does the gap Delta equal a conditional-information increment in the conditional free Fisher calculus (Jekel)? |
| R1 | entropy side | O | Identify the free entropy quantity bounded by 1/Phi* along loop flows. |
| R2 | OU loop converse | O | Converse rate for the Lyapunov certificate; time-varying channel budgets w_t. |

## 7. Implementation map (Rust edition)

Function names were read from the sources in `/home/proart/projects/freecps-rs`; nothing here is inferred from documentation alone.

| claim | Rust module and function | experiment | note |
|---|---|---|---|
| A1 | `core/src/freeprob.rs::chebyshev_phi_star`, `semicircle_cumulants`, `law_semicircle_moments`; `core/src/control.rs::phi_star_of_law` | E1 | invariant test `phi_star_of_a_semicircle_is_the_reciprocal_of_its_variance` |
| A2 | `core/src/control.rs::corridor_row` (field `cr_floor`) | E1 | no dedicated routine; the floor ordering is asserted in `dissipation_corridor_and_gap_respect_their_bounds` |
| A3 | `core/src/freeprob.rs::a_functional_monos`, `arcsine_centered_moments` | E1 | the unboundedness argument is module documentation; `golden_chebyshev_phi_star_arcsine` pins the partial sums |
| A4 | `core/src/freeprob.rs::chebyshev_phi_star` (`PhiStar.degenerate`) | E1 | `anchor_two_point_degenerate` asserts the flag |
| A5 | `core/src/control.rs::phi_star_of_law` with `"two_point_soft"` and `"arcsine_soft"` | E1 | goldens pin both laws |
| A6 | `core/src/control.rs::corridor_row` (`blachman_ceiling`), `dissipation_corridor` | E1, E7 | conditional; no proof in either edition |
| B1 | none for the tuple case; `core/src/freepair.rs` covers pairs only | E6 | k >= 2 is the S1 explorer `control::k_sensor_budget` |
| B2 | `core/src/freepair.rs::verify_observation_theorem`, `a_pair`, `expand_xy`, `tau_word`, `tau_h_times_word`, `h_monomial_coefficients` | E6, E9 | invariant test `theorem_b_observation_channel_adds_two_over_w_to_phi_star` |
| B3 | none found | E6 | no regression, MMSE or trace-inverse code in `core/src` or `cli/src` |
| B4 | `core/src/control.rs::gap_table` (`GapRow.bound_ok`, `delta`, `floor`) | E7 | conditional on A6 |
| B5 | `core/src/control.rs::gap_table` (`w_delta`), `dissipation_corridor` (`w_delta_limit`) | E7 | grid evidence only |
| C1 | `core/src/control.rs::cascade_prediction`, `consensus_margins`; `core/src/freeprob.rs::s_from_moments`, `moments_from_s`, `boxtimes_s` | E3, E8 | default trio mean 2.45 (E8 anchor) |
| C2 | none found | E8 | no exponent fit in either edition |
| D1 | `core/src/simulate.rs::boxplus_moments_mc`, `haar_unitary`, `gue`, `two_point_matrix`, `spectral_moments`, `rel_err`; `core/src/linalg.rs::qr_mgs`, `jacobi_eigenvalues` | E10 | theory side injected by `cli/src/main.rs::boxplus_theory` |
| D2 | `core/src/freeprob.rs::mp_cumulants`, `mp_cumulants_default`; `core/src/simulate.rs::mp_moments_mc`; `core/src/linalg.rs::CMatrix::gram` | E10 | companion Wishart with M = round(N/lam) |
| D3 | `core/src/control.rs::dissipation_corridor`, `dissipation_corridor_default` | E10 recorded, E1/E7 in code | see section 5 |

## 8. Verification appendix

Python edition, run from `/home/proart/projects/freecps`:

```bash
.venv/bin/python -m freecps lint --claims freecps/research/state/claims.json
.venv/bin/python -m freecps check
.venv/bin/python -m freecps check --file /home/proart/projects/freecps-rs/docs/free-probability-dossier.md --bib freecps/research/state/bibliography.json
.venv/bin/python -m freecps lint --file /home/proart/projects/freecps-rs/docs/free-probability-dossier.md --citations Voi98,Bia97,NiSp06,AGZ10,Blachman65,FreeStam --claims freecps/research/state/claims.json
```

`freecps lint` has no bibliography flag: rules L6 and L7 (the v2 rules) run through `freecps check --file --bib`. `freecps check` without arguments runs the seven-check aggregate gate (imports, three numeric anchors, bibliography, claims, reports).

Rust edition, from `/home/proart/projects/freecps-rs`, following `.github/workflows/ci.yml`:

```bash
cargo build --all-targets
cargo test
cargo clippy --all-targets -- -D warnings
cargo fmt --check
cargo test --release -- --include-ignored
freecps selftest
freecps check
```

The release pass enables the two ignored N=512 anchors. `freecps check` in the Rust edition runs nine gates: anchor_phi, anchor_tau, anchor_s_mp, anchor_theorem_b, anchor_cascade, anchor_gap, mc_smoke, figures_smoke and help_smoke. The Rust commands above were not executed while this dossier was written, so that no build artifacts were written into the crate; the implementation map was verified by reading the sources. Both Python gates report no findings on this file.
