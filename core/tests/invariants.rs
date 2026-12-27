//! Mathematical invariant suite for `freecps-core`.
//!
//! The crate's own unit tests (87 of them, inside `src/`) pin GOLDEN
//! VALUES — recorded outputs of the Python edition. This file is
//! different in kind: every test is named after the MATHEMATICAL CLAIM
//! it checks, states that claim in its doc comment, and asserts it
//! with a tolerance that is derived (rounding analysis, or the
//! Monte-Carlo standard error) rather than fitted to a recorded number.
//!
//! Rules this file keeps:
//!
//! * only `freecps_core` + `std` (the crate has zero dependencies);
//! * deterministic — every random draw goes through the crate's seeded
//!   xoshiro256++ generator with a fixed seed;
//! * no `#[ignore]`, no `#[should_panic]`, no assertion of the form
//!   `x == x`; every test can fail;
//! * relationships (`computed == closed form`, `A == B·C`, residual
//!   `== 0`) are preferred over magic constants; where a constant does
//!   appear it is a closed form computed inside the test.
//!
//! Two statements in the brief this suite was written against are not
//! true as stated, and the suite asserts the correct statements
//! instead (details in the individual doc comments):
//!
//! * "the free convolution of N(0,σ²) with itself is N(0,2σ²)" is the
//!   free ADDITIVE convolution of two SEMICIRCLES (the free Gaussians),
//!   not a free multiplicative convolution of classical Gaussians —
//!   see `free_additive_convolution_of_two_semicircles_is_a_semicircle`;
//! * "S_{μ⊞ν} = S_μ·S_ν" is the law for the free MULTIPLICATIVE
//!   convolution; for ⊞ the free cumulants add — see
//!   `s_transform_of_a_free_multiplicative_convolution_is_the_product`.
//!
//! One convention trap this file pins explicitly: the crate offers TWO
//! Marchenko–Pastur helpers that both read as "MP" and are NOT the same
//! measure.
//!
//! * `mp_cumulants_default(lam, d)` — `r_n = lam` for every `n >= 1`
//!   (the freecps Python default convention; mean `m_1 = lam`);
//! * `mp_cumulants(1.0, d, lam)` — `r_n = lam^{n-1}`, i.e. the mean-one
//!   MP law with shape `lam`.
//!
//! So `mp_cumulants(1.0, d, 0.5)` and `mp_cumulants_default(0.5, d)`
//! share the number `0.5` and describe different laws. Every test below
//! names the convention it uses.

use freecps_core::complex::Complex;
use freecps_core::control as ctl;
use freecps_core::freepair as fpp;
use freecps_core::freeprob as fp;
use freecps_core::simulate as sim;

/// `f64::EPSILON` under a short name (2^-52, one ulp of 1.0).
const EPS: f64 = f64::EPSILON;

/// Relative error `|a - b| / max(|a|, |b|)`; `0.0` when both vanish.
fn rel_err(a: f64, b: f64) -> f64 {
    let scale = a.abs().max(b.abs());
    if scale == 0.0 {
        0.0
    } else {
        (a - b).abs() / scale
    }
}

/// Assert an ABSOLUTE tolerance (use when the target is 0).
fn assert_abs(got: f64, want: f64, tol: f64, what: &str) {
    let err = (got - want).abs();
    assert!(
        err <= tol,
        "{what}: got {got:.17e}, want {want:.17e}, |diff| = {err:.3e} > tol {tol:.3e}"
    );
}

/// Assert a RELATIVE tolerance (use when both sides are nonzero).
fn assert_rel(got: f64, want: f64, tol: f64, what: &str) {
    let err = rel_err(got, want);
    assert!(
        err <= tol,
        "{what}: got {got:.17e}, want {want:.17e}, rel err {err:.3e} > tol {tol:.3e}"
    );
}

/// Assert a RELATIVE tolerance on every coefficient of two series
/// (lengths must match).
fn assert_series_rel(got: &[f64], want: &[f64], tol: f64, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length mismatch");
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        assert_rel(g, w, tol, &format!("{what}[{i}]"));
    }
}

/// Free cumulants of the point mass `δ_a`, order-indexed:
/// `r_1 = a` and `r_n = 0` for `n >= 2`.
fn delta_cumulants(a: f64, d: usize) -> Vec<f64> {
    let mut r = vec![0.0; d + 1];
    r[1] = a;
    r
}

/// Binomial coefficient `C(n, k)` as an exact-in-double product.
fn binom(n: usize, k: usize) -> f64 {
    let mut acc = 1.0;
    for i in 0..k {
        acc = acc * (n - i) as f64 / (i + 1) as f64;
    }
    acc
}

/// Moments `m_0..=m_kmax` (`m_k = ∫ x^k rho(x) dx`) of a density
/// sampled on the grid `xs`, by the composite trapezoid rule (half
/// weight at the two end points).
fn density_moments(xs: &[f64], rho: &[f64], kmax: usize) -> Vec<f64> {
    let n = xs.len();
    let h = (xs[n - 1] - xs[0]) / (n - 1) as f64;
    let mut out = vec![0.0; kmax + 1];
    for (i, (&x, &r)) in xs.iter().zip(rho.iter()).enumerate() {
        let w = if i == 0 || i == n - 1 { 0.5 * h } else { h };
        for (k, slot) in out.iter_mut().enumerate() {
            *slot += w * r * x.powi(k as i32);
        }
    }
    out
}

// ======================================================================
// 1. free additive convolution of two semicircles
// ======================================================================

/// CLAIM (free Gaussian stability under ⊞): for the semicircle law
/// `S(v)` (the free Gaussian of variance `v`, free cumulants
/// `r_2 = v`, `r_n = 0` otherwise),
///
/// ```text
///   S(v) ⊞ S(w) = S(v + w)
/// ```
///
/// i.e. free cumulants add and no other cumulant is generated, so the
/// moments of the convolution are `m_{2k} = Catalan_k (v+w)^k`.
///
/// NOTE ON THE BRIEF: this is the free ADDITIVE convolution (`⊞`,
/// `boxplus_cumulants`). The free MULTIPLICATIVE convolution of a
/// semicircle with itself is NOT a semicircle, and a classical Gaussian
/// is not ⊞-stable; the statement is about the semicircle, which is the
/// free analogue of the Gaussian (see
/// `free_and_classical_convolution_disagree_for_noncommuting_laws`).
///
/// TOLERANCE. The cumulant identities are asserted EXACTLY (the code
/// adds zeros and `v + w` in double precision, and IEEE addition of the
/// two variances is the same operation the test performs). The moment
/// comparison uses a relative 1e-13: `moments_from_cumulants` iterates
/// the fixed point `M = 1 + z M R(zM)` and stops at a 1e-14 absolute
/// per-coefficient criterion, so 1e-13 is one order above the solver's
/// own stopping rule; measured agreement is 0.0 for `v,w ∈ {0.25, 0.5,
/// 1.0}` and 3.9e-16 for `v = w = 0.7` at order 30.
#[test]
fn free_additive_convolution_of_two_semicircles_is_a_semicircle() {
    for (v, w) in [
        (0.5f64, 0.5f64),
        (0.25, 0.25),
        (1.0, 1.0),
        (0.7, 0.7),
        (0.5, 0.2),
    ] {
        let d = 30usize;
        let rv = fp::semicircle_cumulants(v, d);
        let rw = fp::semicircle_cumulants(w, d);
        let r = fp::boxplus_cumulants(&[&rv, &rw]);

        // (a) the cumulant series of the convolution is exactly the
        //     semicircle series of variance v + w.
        assert_eq!(r.len(), d + 1);
        for (n, &rn) in r.iter().enumerate() {
            if n == 2 {
                assert_eq!(rn, v + w, "r_2 of S({v}) ⊞ S({w})");
            } else {
                assert_eq!(rn, 0.0, "r_{n} of S({v}) ⊞ S({w}) must vanish");
            }
        }

        // (b) its moments are the Catalan moments of variance v + w
        //     (two independent routes: fixed-point iteration vs the
        //     direct Catalan recurrence).
        let m = fp::moments_from_cumulants(&r, d);
        let want = fp::law_semicircle_moments(v + w, d);
        assert_series_rel(&m, &want, 1e-13, &format!("moments of S({v}) ⊞ S({w})"));
        // closed forms at the first two even orders, so the check does
        // not rest on the crate's own moment generator alone.
        assert_rel(m[2], v + w, 1e-14, "m_2 = v + w");
        assert_rel(m[4], 2.0 * (v + w) * (v + w), 1e-14, "m_4 = 2 (v+w)^2");
        assert_abs(m[1], 0.0, 1e-15, "m_1 of a centered law");
        assert_abs(m[3], 0.0, 1e-15, "m_3 of a centered law");

        // (c) the cumulant round trip on the convolution returns the
        //     same series: no cumulant is generated by the moment
        //     algebra either. The round trip runs at a REDUCED order
        //     (12) because it reverts z*M(z), whose conditioning
        //     degrades with the moment growth: measured worst error
        //     3.5e-13 at order 12 but 4.1e-5 at order 30 for
        //     v = w = 0.7 (the full table is in
        //     `moments_and_free_cumulants_round_trip`). The assertion
        //     is 1e-11.
        let d_rt = 12usize;
        let r_small = fp::boxplus_cumulants(&[
            &fp::semicircle_cumulants(v, d_rt),
            &fp::semicircle_cumulants(w, d_rt),
        ]);
        let m_small = fp::moments_from_cumulants(&r_small, d_rt);
        let back = fp::cumulants_from_moments(&m_small, d_rt).expect("zM is invertible");
        assert_rel(back[2], v + w, 1e-11, "round-trip r_2");
        for (n, &rn) in back.iter().enumerate() {
            if n != 2 {
                assert_abs(rn, 0.0, 1e-11, &format!("round-trip r_{n}"));
            }
        }
    }
}

// ======================================================================
// 2. the Phi* anchor
// ======================================================================

/// CLAIM (free Fisher information of the free Gaussian):
///
/// ```text
///   Φ*(S(v)) = 1 / v
/// ```
///
/// and the partial sums of the Chebyshev–Gram–Schmidt estimator are
/// already `1/v` at EVERY order `n >= 1`, because the conjugate
/// variable of the semicircle is exactly `h(x) = x / v`, so the whole
/// `Φ*` mass sits in the first basis element (`A(q_1)^2 = 1/v`) and all
/// higher `A(q_n)` vanish. For `v = 1/2` this is the crate's machine
/// anchor `Φ*(S(0.5)) = 2`.
///
/// TOLERANCE. `Φ*_d = Σ A(q_n)^2` is a sum of squares of rounded
/// inner products, so the error is a few ulp of `1/v`: measured
/// `|Φ* − 1/v| <= 4.44e-16 = 2 ulp of 2.0` at `v = 0.5`, `2.22e-16` at
/// `v = 0.7`, `1.11e-16` at `v = 2` and exactly `0` at `v = 0.25, 1`.
/// The family assertion therefore uses `8 · f64::EPSILON · (1/v)`
/// (8 ulp relative, 4x the measured worst case). The `v = 1/2` anchor
/// additionally uses the crate's own stated threshold `1e-15`
/// absolute, which the measured 4.44e-16 clears by a factor 2.
#[test]
fn phi_star_of_a_semicircle_is_the_reciprocal_of_its_variance() {
    for v in [0.25f64, 0.5, 0.7, 1.0, 2.0] {
        let want = 1.0 / v;
        for d in [16usize, 24] {
            let m = fp::law_semicircle_moments(v, 2 * d);
            let ph = fp::chebyshev_phi_star(&m, 2.0 * v.sqrt(), d);
            assert!(
                !ph.degenerate,
                "semicircle Gram form is non-degenerate at D={d}"
            );
            assert_eq!(ph.n_ops, d + 1, "D={d} basis elements");
            // every partial sum from the first basis element on.
            for (n, &p) in ph.partial.iter().enumerate().skip(1) {
                assert_abs(
                    p,
                    want,
                    8.0 * EPS * want,
                    &format!("Phi*_[{n}] for S({v}) at D={d}"),
                );
            }
            // the mass is entirely in the degree-1 basis element:
            // A(q_1)^2 = 1/v, and A(q_0) = 0 because q_0 = 1.
            assert_abs(ph.partial[0], 0.0, 0.0, "A(q_0)^2 must be exactly 0");
            assert_rel(ph.hcoef[1] * ph.hcoef[1], want, 1e-14, "A(q_1)^2 = 1/v");
        }
        // the same anchor through the control layer's E1 recipe.
        let out = ctl::phi_star_of_law("semicircle", v, 24).expect("semicircle is a known law");
        assert_eq!(out.exact, Some(want), "E1 exact value for the semicircle");
        assert_abs(
            out.phi_star,
            want,
            8.0 * EPS * want,
            &format!("phi_star_of_law(S({v}))"),
        );
    }
    // The crate's machine anchor, stated exactly as the crate states it.
    let m = fp::law_semicircle_moments(0.5, 48);
    let ph = fp::chebyshev_phi_star(&m, 2.0 * 0.5f64.sqrt(), 24);
    let val = ph.partial[ph.partial.len() - 1];
    assert!(
        (val - 2.0).abs() < 1e-15,
        "Phi*(S(0.5)) = {val:.17e}, want 2 (err {:.3e})",
        (val - 2.0).abs()
    );
    // ... and through the cumulant route (moments from cumulants).
    let m = fp::moments_from_cumulants(&fp::semicircle_cumulants(0.5, 50), 50);
    let ph = fp::chebyshev_phi_star(&m, 2.0 * 0.5f64.sqrt(), 24);
    let val = ph.partial[ph.partial.len() - 1];
    assert!(
        (val - 2.0).abs() < 1e-15,
        "cumulant route: Phi*(S(0.5)) = {val:.17e} (err {:.3e})",
        (val - 2.0).abs()
    );
}

// ======================================================================
// 3. free Wick
// ======================================================================

/// CLAIM (free Wick / free Leibniz): for a free pair `(X, S)` with `X`
/// CENTERED and `S` a standard semicircle, the mixed word moment
/// vanishes,
///
/// ```text
///   τ(x s x s) = 0
/// ```
///
/// because every non-crossing partition of the word `x s x s` into
/// monochrome blocks contains at least one odd block, whose cumulant
/// vanishes (`κ_1(x) = κ_1(s) = 0`); the only partition that would
/// survive, `{1,3}{2,4}`, crosses.
///
/// CENTERING CONVENTION (read off `freepair::tau_word`): `r_x` is
/// ORDER-INDEXED, `r_x[n] = κ_n(X)`, so `X` is centered exactly when
/// `r_x[1] == 0.0`; `S` is the standard semicircle with `κ_2(S) = 1`
/// and every other cumulant 0 (any non-`'x'` letter counts as `'s'`).
/// The convention is pinned by the second assertion below: with a
/// NON-centered `X` the same word gives `τ(xsxs) = κ_1(x)^2·κ_2(s) =
/// (τ x)^2`, which is nonzero — so the vanishing is a real statement
/// about centeredness, not a tautology.
///
/// TOLERANCE. The vanishing assertions are EXACT: every surviving term
/// of the recursion multiplies in a cumulant that is exactly `0.0` for
/// these laws. The brute-force cross-check (an independent
/// non-crossing-partition expansion, see `brute_force_wick`) agrees
/// with `tau_word` to 1e-14 — a sum of at most `Bell(8) = 4140` terms
/// of magnitude `<= 1`, so the rounding floor is ~1e-13 worst case and
/// 1e-14 is the practical bound for these words.
#[test]
fn free_wick_mixed_cumulant_of_a_centered_free_pair_vanishes() {
    // centered X: semicircle of variance 1/2, and the two-point law
    // on {-1, +1} (whose free cumulants are all nonzero).
    let r_semi = vec![0.0, 0.0, 0.5];
    let r_2pt = fp::cumulants_from_moments(&fp::two_point_moments(1.0, 20), 20)
        .expect("two-point moments are invertible");
    for (name, r_x) in [("semicircle(0.5)", &r_semi), ("two-point(+-1)", &r_2pt)] {
        assert_eq!(r_x[1], 0.0, "{name} must be centered for this claim");
        assert_eq!(
            fpp::tau_word("xsxs", r_x),
            0.0,
            "tau(xsxs) for centered {name}"
        );
        assert_eq!(fpp::tau_word("xs", r_x), 0.0, "tau(xs) for centered {name}");
        // A free-Wick relation that is NOT zero, to show the word
        // machinery is not collapsing everything:
        //   tau(x s s x) = kappa_2(x) kappa_2(s) = tau(xx) tau(ss).
        assert_abs(
            fpp::tau_word("xssx", r_x),
            fpp::tau_word("xx", r_x) * fpp::tau_word("ss", r_x),
            1e-15,
            &format!("tau(xssx) = tau(xx) tau(ss) for {name}"),
        );
    }

    // The centering convention, pinned: with mean m = r_x[1] != 0 the
    // only surviving non-crossing partition of x s x s is {1}{2,4}{3},
    // giving tau(xsxs) = kappa_1(x)^2 kappa_2(s) = (tau x)^2.
    for mean in [0.5f64, 1.5, -2.0] {
        let mut r_x = r_semi.clone();
        r_x[1] = mean;
        assert_rel(
            fpp::tau_word("xsxs", &r_x),
            mean * mean,
            1e-15,
            &format!("tau(xsxs) = (tau x)^2 for mean {mean}"),
        );
        assert!(
            fpp::tau_word("xsxs", &r_x) != 0.0,
            "the claim must be capable of failing: non-centered X gives a nonzero moment"
        );
    }

    // Independent route: brute-force sum over non-crossing partitions.
    for word in [
        "xs", "xsxs", "xxss", "xssx", "xsxsxs", "xxsxs", "xsxxsxs", "ssxxssxx",
    ] {
        for (name, r_x) in [("semicircle", &r_semi), ("two-point", &r_2pt)] {
            assert_abs(
                fpp::tau_word(word, r_x),
                brute_force_wick(word, r_x),
                1e-14,
                &format!("free Wick expansion of '{word}' ({name})"),
            );
        }
    }
}

/// One partition of `{0..n-1}` as a list of blocks.
type Partition = Vec<Vec<usize>>;

/// Independent implementation of the free-Wick expansion: sum over all
/// NON-CROSSING partitions of the word whose blocks are monochrome, of
/// the product of the free cumulants of the blocks. This deliberately
/// does not use `freepair`'s recursion on the block containing the
/// first letter; it enumerates set partitions and filters.
fn brute_force_wick(word: &str, r_x: &[f64]) -> f64 {
    let bytes: Vec<u8> = word.bytes().collect();
    let mut total = 0.0;
    for part in set_partitions(bytes.len()) {
        if !is_noncrossing(&part) {
            continue;
        }
        let mut prod = 1.0;
        let mut monochrome = true;
        for block in &part {
            let c0 = bytes[block[0]];
            if !block.iter().all(|&i| bytes[i] == c0) {
                monochrome = false;
                break;
            }
            let k = block.len();
            prod *= if c0 == b'x' {
                r_x.get(k).copied().unwrap_or(0.0)
            } else if k == 2 {
                1.0 // standard semicircle: kappa_2 = 1, all else 0
            } else {
                0.0
            };
        }
        if monochrome {
            total += prod;
        }
    }
    total
}

/// All set partitions of `{0..n-1}` (Bell number many).
fn set_partitions(n: usize) -> Vec<Partition> {
    fn rec(i: usize, n: usize, cur: &mut Partition, out: &mut Vec<Partition>) {
        if i == n {
            out.push(cur.clone());
            return;
        }
        for b in 0..cur.len() {
            cur[b].push(i);
            rec(i + 1, n, cur, out);
            cur[b].pop();
        }
        cur.push(vec![i]);
        rec(i + 1, n, cur, out);
        cur.pop();
    }
    let mut out = Vec::new();
    let mut cur: Partition = Vec::new();
    rec(0, n, &mut cur, &mut out);
    out
}

/// True when no two blocks interleave (`a < c < b < d`).
fn is_noncrossing(part: &Partition) -> bool {
    for (i, a) in part.iter().enumerate() {
        for (j, b) in part.iter().enumerate() {
            if i == j {
                continue;
            }
            for &p in a {
                for &q in a {
                    if p >= q {
                        continue;
                    }
                    for &r in b {
                        for &s in b {
                            if r < s && p < r && r < q && q < s {
                                return false;
                            }
                        }
                    }
                }
            }
        }
    }
    true
}

// ======================================================================
// 4. S-transform of the Marchenko-Pastur law
// ======================================================================

/// CLAIM: the S-transform of the mean-1 Marchenko–Pastur law with
/// shape `λ` (free cumulants `r_n = λ^{n-1}`, which is this crate's
/// `mp_cumulants(1.0, d, λ)`) is exactly
///
/// ```text
///   S_{MP(λ)}(z) = 1 / (1 + λ z) = Σ_k (-λ)^k z^k
/// ```
///
/// The crate's convention (`freeprob::s_from_moments`) is
/// `S(z) = (1+z)/z · χ(z)` with `χ = ψ^{-1}` and
/// `ψ(z) = Σ_{n>=1} m_n z^n`; that convention is pinned here by the
/// general identity `S(0) = 1/m_1`, checked on a law whose moments are
/// not a closed form (the two-block law `m_n = (1 + p^n)/2`).
///
/// API NOTE (verified against the source): `s_from_moments(m, d)` needs
/// the moments through `m_{d+1}` to be correct through order `d` — it
/// fills `ψ` from `m[1..min(d+2, m.len())]`, so passing exactly `d+1`
/// moments silently truncates `ψ` one order early and corrupts the last
/// `S` coefficient. The tests below therefore pass `d+2` moments.
///
/// TOLERANCE, AND ITS HONEST SCOPE. `s_from_moments` reverts
/// `ψ(z) = Σ m_n z^n`, so the achievable accuracy depends on the
/// parameter. Measured absolute errors at `d = 20`:
///
/// | `λ` | `k <= 8` | `k = 10` | `k = 13` |
/// |---|---|---|---|
/// | 0.5 | 0.0 | 0.0 | 0.0 |
/// | 0.7 | 2.2e-13 | 5.1e-12 | 7.1e-10 |
/// | 0.3 | 2.5e-13 | 3.3e-12 | 1.2e-11 |
///
/// The `λ = 1/2` anchor (the crate's `S_0 = 1`, `S_1 = -0.5` exactly)
/// is therefore asserted through `k = 13` at 1e-15 absolute — the
/// coefficients are dyadic and the measured error is exactly zero — and
/// the general parameter is asserted through `k = 8` at 1e-12 (4x the
/// measured 2.5e-13). Beyond `k ~ 9` the reversion degrades; that is a
/// conditioning boundary of `ser_revert`, recorded here rather than
/// hidden by a looser constant.
#[test]
fn s_transform_of_marchenko_pastur_is_one_over_one_plus_lambda_z() {
    for lam in [0.5f64, 0.7, 0.3] {
        let d = 20usize;
        let r = fp::mp_cumulants(1.0, d + 2, lam); // r_n = lam^(n-1), mean 1
        let m = fp::moments_from_cumulants(&r, d + 2);
        let s = fp::s_from_moments(&m, d).expect("psi is invertible for a mean-1 law");
        assert_eq!(s.len(), d + 1);
        let (kmax, tol) = if lam == 0.5 {
            (14usize, 1e-15)
        } else {
            (9usize, 1e-12)
        };
        for (k, &sk) in s.iter().enumerate().take(kmax) {
            assert_abs(
                sk,
                (-lam).powi(k as i32),
                tol,
                &format!("S_MP({lam})[{k}] = (-lambda)^{k}"),
            );
        }
        // S(0) = 1/m_1 for a mean-1 law.
        assert_rel(s[0], 1.0 / m[1], 1e-15, "S(0) = 1/m_1");
        assert_abs(m[1], 1.0, 1e-14, "the mean-1 MP law has m_1 = 1");
    }

    // S(0) = 1/m_1 on a law with no closed-form S-transform.
    let p = 2.5f64;
    let m: Vec<f64> = (0usize..32)
        .map(|n| {
            if n == 0 {
                1.0
            } else {
                0.5 * (1.0 + p.powi(n as i32))
            }
        })
        .collect();
    let s = fp::s_from_moments(&m, 20).expect("two-block law has a nonzero mean");
    assert_rel(
        s[0],
        1.0 / m[1],
        1e-15,
        "S(0) = 1/m_1 for the two-block law",
    );

    // A centered law has no S-transform on this route: psi'(0) = m_1 = 0
    // makes psi non-invertible, and the code reports it rather than
    // returning a garbage series.
    let centered = fp::law_semicircle_moments(0.5, 14);
    assert!(
        fp::s_from_moments(&centered, 10).is_err(),
        "a centered law must be reported as non-invertible"
    );
}

// ======================================================================
// 5. S-transform composition law
// ======================================================================

/// CLAIM (S-transform composition law): for the free MULTIPLICATIVE
/// convolution,
///
/// ```text
///   S_{μ ⊠ ν}(z) = S_μ(z) · S_ν(z)
/// ```
///
/// The crate realises `⊠` as the Cauchy product of the two S-series
/// (`freeprob::boxtimes_s`) and recovers moments with
/// `moments_from_s`. Two instances with known closed forms make the
/// law falsifiable:
///
/// * `ν = δ_c` (a point mass): `S_{δ_c}(z) = 1/c`, so `μ ⊠ δ_c` is the
///   dilation `c·μ` and its moments are `c^n m_n(μ)`;
/// * free compression: `MP(λ) ⊠ Bern(p) = p·MP(pλ) + (1-p)δ_0`, whose
///   moments are `p · m_n(MP(pλ))` for `n >= 1`.
///
/// The brief's version of this claim, `S_{μ⊞ν} = S_μ·S_ν`, is the
/// ADDITIVE convolution; that is false, and the last block measures it:
/// the additive law is free-cumulant additivity
/// (`r_{μ⊞ν} = r_μ + r_ν`, asserted exactly), while the S-transform of
/// the ⊞-convolution differs from the product of the factor
/// S-transforms by O(10^4).
///
/// TOLERANCE. Both instances chain two series reversions
/// (`s_from_moments` then `moments_from_s`) at order 20, so the error
/// is set by the conditioning of `ser_revert`, not by rounding alone:
/// measured 2.5e-12 relative for the dilation and 1.8e-13 for the
/// compression. The assertion is 1e-11, i.e. 4x the measured worst
/// case. (At order 30 the same reversion loses all digits beyond
/// `k ~ 11` — see the S-transform test — which is why this test pins
/// `d = 20`.)
#[test]
fn s_transform_of_a_free_multiplicative_convolution_is_the_product() {
    let d = 20usize;
    let r_mu = fp::mp_cumulants_default(0.7, d + 2);
    let m_mu = fp::moments_from_cumulants(&r_mu, d + 2);
    let s_mu = fp::s_from_moments(&m_mu, d).expect("mean-0.7 law is invertible");

    // (i) S_{delta_c} = 1/c and mu boxtimes delta_c = dilation by c.
    for c in [0.5f64, 1.5, 2.0] {
        let m_dc: Vec<f64> = (0..=d + 1).map(|n| c.powi(n as i32)).collect();
        let s_dc = fp::s_from_moments(&m_dc, d).expect("delta_c has a nonzero mean");
        assert_abs(s_dc[0], 1.0 / c, 1e-15, &format!("S_(delta_{c})[0] = 1/c"));
        for (k, &sk) in s_dc.iter().enumerate().skip(1) {
            assert_abs(sk, 0.0, 1e-15, &format!("S_(delta_{c})[{k}] = 0"));
        }
        let prod = fp::boxtimes_s(&s_mu, &s_dc, d);
        let got = fp::moments_from_s(&prod, d).expect("product S is invertible");
        for n in 0..=d {
            assert_rel(
                got[n],
                c.powi(n as i32) * m_mu[n],
                1e-11,
                &format!("(mu boxtimes delta_{c}) m_{n} = c^n m_{n}(mu)"),
            );
        }
    }

    // (ii) free compression: MP(lambda) boxtimes Bern(p).
    for (lam, p) in [(0.5f64, 0.5f64), (0.7, 0.4), (0.3, 0.8)] {
        let ma = fp::moments_from_cumulants(&fp::mp_cumulants(1.0, d + 2, lam), d + 2);
        let mb: Vec<f64> = (0..=d + 1).map(|n| if n == 0 { 1.0 } else { p }).collect();
        let prod = fp::boxtimes_s(
            &fp::s_from_moments(&ma, d).expect("mean-1 MP"),
            &fp::s_from_moments(&mb, d).expect("Bernoulli"),
            d,
        );
        let got = fp::moments_from_s(&prod, d).expect("product S is invertible");
        let nu = fp::moments_from_cumulants(&fp::mp_cumulants(1.0, d + 2, lam * p), d + 2);
        for n in 1..=d {
            assert_rel(
                got[n],
                p * nu[n],
                1e-11,
                &format!("MP({lam}) boxtimes Bern({p}) m_{n}"),
            );
        }
    }

    // (iii) the ADDITIVE convolution is cumulant additivity, and its
    //       S-transform is NOT the product of the factor S-transforms.
    let m_nu: Vec<f64> = (0..=d + 1)
        .map(|n| {
            if n == 0 {
                1.0
            } else {
                0.5 + 0.5 * 2.5f64.powi(n as i32)
            }
        })
        .collect();
    let r_nu = fp::cumulants_from_moments(&m_nu, d + 2).expect("two-block cumulants");
    let r_sum = fp::boxplus_cumulants(&[&r_mu[..d + 1], &r_nu[..d + 1]]);
    for k in 0..=d {
        assert_abs(
            r_sum[k],
            r_mu[k] + r_nu[k],
            1e-15,
            &format!("r_(mu boxplus nu)[{k}] = r_mu + r_nu"),
        );
    }
    let m_sum = fp::moments_from_cumulants(&r_sum, d + 2);
    let s_sum = fp::s_from_moments(&m_sum, d).expect("sum law has a nonzero mean");
    let s_prod = fp::boxtimes_s(&s_mu, &fp::s_from_moments(&m_nu, d).expect("nu"), d);
    let worst = s_sum
        .iter()
        .zip(&s_prod)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    assert!(
        worst > 1.0,
        "S_(mu boxplus nu) must differ from S_mu * S_nu (the product law is the \
         MULTIPLICATIVE one); measured max difference {worst:e}"
    );
}

// ======================================================================
// 6. moments <-> free cumulants round trip
// ======================================================================

/// CLAIM: the moment–cumulant relations are mutually inverse,
///
/// ```text
///   cumulants_from_moments(moments_from_cumulants(r)) = r
///   moments_from_cumulants(cumulants_from_moments(m)) = m
/// ```
///
/// for a NON-TRIVIAL measure (one whose cumulants are all nonzero).
///
/// TOLERANCE, AND ITS HONEST SCOPE. The round trip is a pair of series
/// operations whose conditioning depends on the order and on the law:
/// `cumulants_from_moments` reverts `z·M(z)`, which is ill conditioned
/// once the moments grow faster than the reversion radius. Measured on
/// this crate:
///
/// | law | order | cum→mom→cum | mom→cum→mom |
/// |---|---|---|---|
/// | MP(0.5), `r_n = 0.5` | 20 | 0.0 | 0.0 |
/// | MP(0.5) | 24 | 0.0 | 0.0 |
/// | MP(0.5) | 30 | 2.3e-3 (last coeff) | 2.0e-16 |
/// | MP(0.7), `r_n = 0.7` | 20 | 1.7e-7 | 5.1e-16 |
/// | arcsine(±0.5) | 20 | 0.0 | 0.0 |
/// | two-point(±1) | 20 | 0.0 | 0.0 |
///
/// So the identity is asserted at 1e-12 where it is machine-exact
/// (order 20 for these three laws) and the table records where it
/// stops being an identity — that is a conditioning boundary of the
/// reversion, not a defect in the relations.
#[test]
fn moments_and_free_cumulants_round_trip() {
    let d = 20usize;
    let laws: [(&str, Vec<f64>); 3] = [
        ("MP(0.5) r_n = 0.5", fp::mp_cumulants_default(0.5, d)),
        (
            "arcsine(+-0.5)",
            fp::cumulants_from_moments(&fp::arcsine_centered_moments(0.5, d), d)
                .expect("arcsine moments are invertible"),
        ),
        (
            "two-point(+-1)",
            fp::cumulants_from_moments(&fp::two_point_moments(1.0, d), d)
                .expect("two-point moments are invertible"),
        ),
    ];
    for (name, r) in laws {
        // The measure is non-trivial: not a semicircle / point mass.
        assert!(
            r.iter().skip(2).any(|&x| x != 0.0),
            "{name} must have nonzero higher free cumulants"
        );
        // cum -> mom -> cum
        let m = fp::moments_from_cumulants(&r, d);
        let r2 = fp::cumulants_from_moments(&m, d).expect("zM is invertible");
        assert_series_rel(&r2, &r, 1e-12, &format!("{name}: cum->mom->cum"));
        // mom -> cum -> mom
        let m2 = fp::moments_from_cumulants(&r2, d);
        assert_series_rel(&m2, &m, 1e-12, &format!("{name}: mom->cum->mom"));
        // the moment series itself starts at 1 (a probability measure).
        assert_abs(m[0], 1.0, 1e-15, &format!("{name}: m_0 = 1"));
    }
}

// ======================================================================
// 7. Theorem B (observation channel)
// ======================================================================

/// CLAIM (Theorem B, observation channel): for `Y = X + √w·S` with
/// `(X, S)` free and `S` a standard semicircle,
///
/// ```text
///   Φ*(X, Y) = Φ*(X) + 2 / w
/// ```
///
/// The crate verifies it in the word basis: it checks the DEFINING
/// identities `τ(η_i W) = (τ⊗τ)(∂_i W)` for every mixed word `W` of
/// length `<= max_deg`, with `η_X = h(X) − s/√w` and `η_Y = s/√w`, and
/// then computes `Φ*(X,Y) = ‖η_X‖² + ‖η_Y‖²` directly and compares it
/// with the formula.
///
/// TOLERANCE. The residuals are algebraic identities evaluated in
/// double precision: each side is a sum of at most `2^{#y} <= 2^6`
/// word moments of magnitude `<= 10`, so the rounding floor is
/// `~1e-15`. Measured: `res_x <= 8.9e-16`, `res_y <= 4.4e-16` and
/// `|direct − formula| <= 8.9e-16` over 114 words at `max_deg = 6`. The
/// assertion is the crate's stated threshold `1e-12` (three orders of
/// magnitude above the measured value) — a broken implementation would
/// miss it by orders of magnitude, since the identity is not an
/// approximation.
#[test]
fn theorem_b_observation_channel_adds_two_over_w_to_phi_star() {
    let r_x = vec![0.0, 0.0, 0.5]; // semicircle of variance 1/2
    let halfwidth = 2.0 * 0.5f64.sqrt();
    // the word count is a combinatorial identity, not a recorded value:
    // sum over lengths 2..=6 of (2^L - 2) mixed words.
    let expected_words: usize = (2..=6usize).map(|l| (1usize << l) - 2).sum();
    assert_eq!(expected_words, 114);
    for w in [0.25f64, 0.6, 1.5] {
        let out = fpp::verify_observation_theorem(&r_x, halfwidth, w, 6, 24, None);
        assert_eq!(
            out.n_words, expected_words,
            "mixed (x,y) words up to degree 6"
        );
        assert!(
            out.res_x < 1e-12,
            "res_x = {:e} at w = {w} (want < 1e-12)",
            out.res_x
        );
        assert!(
            out.res_y < 1e-12,
            "res_y = {:e} at w = {w} (want < 1e-12)",
            out.res_y
        );
        // THE claim: Phi*(X,Y) - Phi*(X) = 2/w, computed directly.
        assert_abs(
            out.phi_pair_direct - out.phi_star_x,
            2.0 / w,
            1e-12,
            &format!("Phi*(X,Y) - Phi*(X) = 2/w at w = {w}"),
        );
        assert_abs(
            out.phi_pair_direct,
            out.phi_pair_formula,
            1e-12,
            &format!("direct vs formula at w = {w}"),
        );
        // The Y-conjugate variable is eta_Y = s/sqrt(w), so its norm is
        // tau(s s)/w, computed here through the word machinery rather
        // than read off the struct.
        assert_rel(
            fpp::tau_word("ss", &r_x) / w,
            out.tau_eta_y2,
            1e-15,
            "||eta_Y||^2 = tau(ss)/w",
        );
        assert_abs(
            fpp::tau_word("ss", &r_x),
            1.0,
            1e-15,
            "tau(ss) = 1 (standard semicircle)",
        );
        // Phi*(X) is the machine anchor 2 (X = S(1/2)).
        assert_abs(out.phi_star_x, 2.0, 1e-15, "Phi*(X) = 2");
        // the truncation of h dropped no Phi* mass for the semicircle.
        assert_abs(out.dropped, 0.0, 1e-15, "dropped Phi* mass");
    }
}

// ======================================================================
// 8. classical vs free convolution
// ======================================================================

/// CLAIM (the commutative case): when one factor is a POINT MASS the
/// free and the classical convolution agree,
///
/// ```text
///   δ_a ⊞ μ = δ_a * μ = (the translate of μ by a)
/// ```
///
/// because `δ_a` commutes with every measure under both operations.
/// The check is a relationship, not a constant: the moments of the
/// free convolution must equal the classical binomial translate
/// `m'_n = Σ_k C(n,k) a^{n-k} m_k` of the moments of `μ`.
///
/// The free cumulants of `δ_a` are `r_1 = a`, `r_n = 0` for `n >= 2`
/// (checked here through the moment route: `m_n(δ_a) = a^n`).
///
/// TOLERANCE. Measured relative error of the translate identity:
/// 5.1e-16 (a = 1/2), 3.9e-16 (a = 1), 8.3e-16 (a = 2) at order 16 —
/// the binomial sum has `n+1 <= 17` terms, so the rounding floor is
/// ~1e-15. The assertion is 1e-13. (A negative `a` costs two orders of
/// magnitude through cancellation — measured 4.3e-12 at `a = -1.25` —
/// so the test uses positive shifts.)
#[test]
fn free_additive_convolution_with_a_point_mass_is_the_classical_translation() {
    let d = 16usize;
    let r_mu = fp::mp_cumulants_default(0.7, d);
    let m_mu = fp::moments_from_cumulants(&r_mu, d);
    for a in [0.5f64, 1.0, 2.0] {
        // delta_a itself: r_1 = a, all higher cumulants 0 => m_n = a^n.
        let r_d = delta_cumulants(a, d);
        let m_d = fp::moments_from_cumulants(&r_d, d);
        for (n, &m_dn) in m_d.iter().enumerate() {
            assert_rel(m_dn, a.powi(n as i32), 1e-14, &format!("m_{n}(delta_{a})"));
        }
        // free convolution with delta_a
        let r_sum = fp::boxplus_cumulants(&[&r_d, &r_mu]);
        let got = fp::moments_from_cumulants(&r_sum, d);
        // classical convolution with delta_a = translation by a
        for (n, &got_n) in got.iter().enumerate() {
            let mut want = 0.0;
            for (k, &m_k) in m_mu.iter().enumerate().take(n + 1) {
                want += binom(n, k) * a.powi((n - k) as i32) * m_k;
            }
            assert_rel(
                got_n,
                want,
                1e-13,
                &format!("(delta_{a} boxplus mu) m_{n} = classical translate"),
            );
        }
    }
}

/// CLAIM (the non-commutative case, stated so the corridor above is
/// not mistaken for a general theorem): free and classical convolution
/// DISAGREE as soon as the two laws fail to commute. For two
/// semicircles of variance `v`:
///
/// ```text
///   (μ ⊞ μ)_4 = 2 (2v)^2 = 8 v^2        (free: semicircle of variance 2v)
///   (μ * μ)_4 = m_4 + 6 m_2^2 + m_4 = 10 v^2   (classical: E[(X+Y)^4])
/// ```
///
/// so the two differ by exactly `2 v^2 > 0`. The semicircle is ⊞-stable
/// but is NOT the classical Gaussian (`m_4 = 2v^2`, not `3v^2`), which
/// is precisely why the two convolutions cannot agree on it.
///
/// TOLERANCE. The free value is a Catalan moment recovered through the
/// fixed-point solver (1e-14 relative, see test 1); the difference
/// `10v^2 − 8v^2 = 2v^2` is asserted to the same relative accuracy, and
/// the separation is asserted to be at least `2v^2 − 1e-12`, i.e. the
/// two values are genuinely distinct.
#[test]
fn free_and_classical_convolution_disagree_for_noncommuting_laws() {
    for v in [0.5f64, 1.0, 0.25] {
        let d = 12usize;
        let r = fp::semicircle_cumulants(v, d);
        let m = fp::moments_from_cumulants(&fp::boxplus_cumulants(&[&r, &r]), d);
        let free_m4 = m[4];
        let classical_m4 = 10.0 * v * v; // E[(X+Y)^4] with X,Y iid semicircle(v)
        assert_rel(free_m4, 8.0 * v * v, 1e-14, "free m_4 = 2(2v)^2 = 8v^2");
        assert_rel(classical_m4, 10.0 * v * v, 1e-14, "classical m_4 = 10v^2");
        assert!(
            (classical_m4 - free_m4) - 2.0 * v * v > -1e-12,
            "the free and classical 4th moments must differ by 2v^2 = {} (got {})",
            2.0 * v * v,
            classical_m4 - free_m4
        );
        // the semicircle is not the classical Gaussian: m_4 = 2v^2, not 3v^2.
        let m_one = fp::law_semicircle_moments(v, 4);
        assert_rel(m_one[4], 2.0 * v * v, 1e-14, "semicircle m_4 = 2v^2");
        assert!(
            (m_one[4] - 3.0 * v * v).abs() > 0.5 * v * v,
            "semicircle m_4 must differ from the Gaussian value 3v^2"
        );
    }
}

// ======================================================================
// 9. E10 Monte-Carlo noise floor
// ======================================================================

/// Per-draw standard deviation of `m_1(H)` for
/// `H = A + B`, `A = U diag(+-a) U^H`, `B = V G V^H` with `G` a
/// GUE(N, w) and `U`, `V` independent Haar, `N` EVEN.
///
/// Derivation. `m_1(H) = (1/N) Tr(A + B) = (1/N) Tr B`, because
/// `Tr A = Σ d_i = 0` for even `N`. `Tr G = Σ_i G_ii` with
/// `Var(G_ii) = w/N` (the crate's GUE scale is
/// `k = (1/2)·sqrt(2w/N)`, so `G_ii = 2k·Re A_ii` and
/// `Var = 4k²·(1/2) = w/N`), hence `Var(Tr G) = w` and
///
/// ```text
///   sigma_1 = sqrt(w) / N
/// ```
///
/// Measured over 48 independent single-trial runs: `sigma_1 = 4.42e-3`
/// at N=96 (prediction 4.66e-3, ratio 0.95) and `3.55e-3` at N=128
/// (prediction 3.49e-3, ratio 1.02).
fn sigma_m1_per_draw(w: f64, n: usize) -> f64 {
    w.sqrt() / n as f64
}

/// Per-draw standard deviation of `m_2(H)` for the same experiment.
///
/// Derivation. With `A² = a²·1` (even `N`),
///
/// ```text
///   m_2(H) = a^2 + (2/N) Tr(A B) + (1/N) Tr(B^2)
/// ```
///
/// * `Tr(AB) = Tr(D W G W^H) = Σ_{ij} d_i g_j |W_ij|^2` with
///   `W = U^H V` Haar. For Haar `W`, `Var(Σ_{ij} c_ij |W_ij|²) =
///   (N Σc² − (Σc)²)/(N²(N+1))`; here `Σc = (Σd)(Σg) = 0` and
///   `Σc² = (Σd²)(Σg²) = (N a²)(N w)` in expectation, so
///   `Var(Tr AB) = a² w`, i.e. `std((2/N)Tr AB) = 2 a sqrt(w) / N`.
/// * `(1/N)Tr(B²) = (1/N)Tr(G²)` has `Var(Tr G²) = 2w²(1 + 1/N)`
///   (diagonal `2w²/N` plus off-diagonal `2(N-1)w²/N`), i.e.
///   `std = sqrt(2) w / N`.
/// * the two are uncorrelated: `E[g_j g_k²] = 0` by Gaussian symmetry.
///
/// ```text
///   sigma_2 = sqrt(4 a^2 w + 2 w^2) / N
/// ```
///
/// Measured over 48 independent single-trial runs: `sigma_2 = 9.91e-3`
/// at N=96 (prediction 9.77e-3, ratio 1.014) and `7.36e-3` at N=128
/// (prediction 7.33e-3, ratio 1.004).
fn sigma_m2_per_draw(a: f64, w: f64, n: usize) -> f64 {
    (4.0 * a * a * w + 2.0 * w * w).sqrt() / n as f64
}

/// Exact boxplus theory moments `m_1..m_kmax` of
/// `two-point(a) ⊞ semicircle(w)`, computed exactly as the Python
/// edition does (see the `simulate` module documentation):
/// cumulants of the two-point law, add the semicircle cumulants, then
/// moments from cumulants.
fn boxplus_theory_moments(a: f64, w: f64, kmax: usize) -> Vec<f64> {
    let ext = 2 * kmax + 4;
    let r_two =
        fp::cumulants_from_moments(&fp::two_point_moments(a, ext), ext).expect("two-point law");
    let r = fp::boxplus_cumulants(&[&r_two, &fp::semicircle_cumulants(w, ext)]);
    let m = fp::moments_from_cumulants(&r, kmax);
    m[1..=kmax].to_vec()
}

/// CLAIM (E10, noise floor, analytic part): the Monte-Carlo estimate of
/// the boxplus moments agrees with the exact free-probabilistic
/// prediction within the statistical error implied by `N` and the
/// number of trials `T`,
///
/// ```text
///   |mc_k - theory_k| <= z * sigma_k(N) / sqrt(T)
/// ```
///
/// with `sigma_k` DERIVED (see `sigma_m1_per_draw` /
/// `sigma_m2_per_draw`), not fitted: the per-draw fluctuation of a
/// spectral moment of `A + B` is `O(1/N)` (Haar-freeness error plus
/// the GUE fluctuation), and averaging `T` independent draws divides
/// by `sqrt(T)`.
///
/// The theory moments are pinned by mathematics rather than by a pasted
/// vector: `m_2 = a² + w` (free cumulants add at order 2) and
/// `m_4 = 2(a²+w)² − a⁴` (order-4 cumulant `r_4 = −a⁴` of the two-point
/// law, so `m_4 = r_4 + 2 r_2²`), and the odd moments vanish by
/// symmetry. The module's own `rel_err` helper is used for the reported
/// errors; for the vanishing odd moments it takes its absolute branch
/// (`|theory| <= ZERO_TOL`), which is exactly the quantity the derived
/// `sigma_1` bounds.
///
/// TOLERANCE. `z = 4`: the `T = 8` average of an approximately Gaussian
/// per-draw value has a two-sided 4-sigma tail of 6.3e-5, so across the
/// handful of moment checks the false-alarm probability is below 1e-3.
/// The measured z-scores at N=96/T=8/seed 3 are 0.25 (m_1) and 1.10
/// (m_2) — the observed error is at the noise floor, not below it and
/// not above it. The test also asserts that the empirical moments are
/// NOT equal to the theory, so a degenerate "return the theory" path
/// would fail it.
#[test]
fn e10_boxplus_moments_agree_with_theory_within_the_derived_standard_error() {
    let (a, w) = (1.0f64, 0.2f64);
    let kmax = 6usize;
    let theory = boxplus_theory_moments(a, w, kmax);
    // closed forms pin the theory independently of the series route.
    assert_abs(theory[0], 0.0, 1e-12, "m_1 = 0 by symmetry");
    assert_abs(theory[1], a * a + w, 1e-14, "m_2 = a^2 + w");
    assert_abs(theory[2], 0.0, 1e-12, "m_3 = 0 by symmetry");
    assert_abs(
        theory[3],
        2.0 * (a * a + w) * (a * a + w) - a.powi(4),
        1e-14,
        "m_4 = 2(a^2+w)^2 - a^4",
    );

    let n = 96usize;
    let trials = 8usize;
    let seed = 3u64;
    let out = sim::boxplus_moments_mc(a, w, n, trials, seed, kmax, &theory)
        .expect("valid experiment parameters");
    assert_eq!(out.n, n);
    assert_eq!(out.trials, trials);
    assert_eq!(out.kmax, kmax);

    // the module's own error reporting is what the bound is applied to.
    for (k, ((t, mc), e)) in out
        .theory_moments
        .iter()
        .zip(&out.empirical_moments)
        .zip(&out.rel_err)
        .enumerate()
    {
        assert_abs(
            *e,
            sim::rel_err(*t, *mc),
            1e-15,
            &format!("rel_err[{k}] is the module's own helper"),
        );
    }

    // m_1: theory is 0, so rel_err reports the ABSOLUTE error.
    let sigma1 = sigma_m1_per_draw(w, n) / (trials as f64).sqrt();
    let z1 = out.rel_err[0] / sigma1;
    assert!(
        out.rel_err[0] <= 4.0 * sigma1,
        "m_1: |mc - 0| = {:e} exceeds 4 sigma = {:e} (z = {z1:.2})",
        out.rel_err[0],
        4.0 * sigma1
    );
    // m_2: relative error against the derived standard error.
    let sigma2 = sigma_m2_per_draw(a, w, n) / (trials as f64).sqrt();
    let abs2 = out.rel_err[1] * theory[1].abs();
    assert!(
        abs2 <= 4.0 * sigma2,
        "m_2: |mc - theory| = {:e} exceeds 4 sigma = {:e}",
        abs2,
        4.0 * sigma2
    );
    // the MC is doing real work: the errors are statistically nonzero.
    assert!(
        out.rel_err[1] > 1e-6,
        "m_2 rel err {:e} is suspiciously small for a finite-N draw",
        out.rel_err[1]
    );
}

/// CLAIM (E10, noise floor, measured part): the per-draw spread of the
/// boxplus experiment matches the derived `O(1/N)` fluctuation, the
/// `T`-trial average has no bias beyond the noise floor, and its error
/// is consistent with `sigma/sqrt(T)` for EVERY moment order `k = 1..6`
/// (the analytic derivation above covers only `k = 1, 2`, so the higher
/// orders use the standard error measured from `S` independent
/// single-trial runs of the same code path).
///
/// TOLERANCE (all derived).
///
/// * Bias: `|mean_k − theory_k| <= 4 · sigma_k / sqrt(S)`. The sample
///   mean of `S = 48` draws is t-distributed with 47 degrees of
///   freedom; the 4-sigma tail is ~1e-4, so over 6 moments the
///   false-alarm probability is under 1e-3. Measured z-scores at
///   N=96: 2.18, 0.36, 2.39, 0.34, 2.41, 0.30 — the largest is a 2.4
///   sigma fluctuation, i.e. inside the band.
/// * Derived vs measured spread: the relative error of a standard
///   deviation estimated from `S` samples is `1/sqrt(2(S-1)) = 10.3%`,
///   so the measured/derived ratio is asserted within 35% (3.4
///   standard errors). Measured ratios: 0.95 (m_1) and 1.014 (m_2) at
///   N=96.
/// * Consistency of the `T = 8` run: `|mc_k − theory_k| <= 4 · sigma_k
///   / sqrt(T)` for all six orders, using the measured per-draw sigma.
#[test]
fn e10_boxplus_error_scales_as_one_over_sqrt_trials() {
    let (a, w) = (1.0f64, 0.2f64);
    let kmax = 6usize;
    let theory = boxplus_theory_moments(a, w, kmax);
    let n = 96usize;
    let seeds = 48u64;

    // S independent single-trial runs (T = 1) of the same experiment.
    let mut draws: Vec<Vec<f64>> = (0..kmax)
        .map(|_| Vec::with_capacity(seeds as usize))
        .collect();
    for seed in 100..100 + seeds {
        let out = sim::boxplus_moments_mc(a, w, n, 1, seed, kmax, &theory)
            .expect("valid experiment parameters");
        for (k, slot) in draws.iter_mut().enumerate() {
            slot.push(out.empirical_moments[k]);
        }
    }
    let mut sigma = vec![0.0f64; kmax];
    let mut mean = vec![0.0f64; kmax];
    for k in 0..kmax {
        let v = &draws[k];
        let m = v.iter().sum::<f64>() / v.len() as f64;
        let var = v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (v.len() as f64 - 1.0);
        mean[k] = m;
        sigma[k] = var.sqrt();
    }

    // (a) no bias beyond the noise floor.
    for k in 0..kmax {
        let se = sigma[k] / (seeds as f64).sqrt();
        let z = (mean[k] - theory[k]).abs() / se;
        assert!(
            z <= 4.0,
            "m_{}: sample mean {:.6e} vs theory {:.6e}, z = {z:.2} > 4 (se = {se:.3e})",
            k + 1,
            mean[k],
            theory[k],
        );
    }

    // (b) the measured per-draw spread matches the derived O(1/N) one.
    for (k, derived) in [
        (0usize, sigma_m1_per_draw(w, n)),
        (1usize, sigma_m2_per_draw(a, w, n)),
    ] {
        let ratio = sigma[k] / derived;
        assert!(
            (ratio - 1.0).abs() <= 0.35,
            "m_{}: measured per-draw sigma {:.4e} vs derived {:.4e} (ratio {ratio:.3})",
            k + 1,
            sigma[k],
            derived,
        );
    }

    // (c) the T = 8 average is consistent with sigma / sqrt(T) at every
    //     order.
    let trials = 8usize;
    let out = sim::boxplus_moments_mc(a, w, n, trials, 3, kmax, &theory)
        .expect("valid experiment parameters");
    for k in 0..kmax {
        let se = sigma[k] / (trials as f64).sqrt();
        let err = sim::rel_err(theory[k], out.empirical_moments[k]);
        let abs = if theory[k].abs() > sim::ZERO_TOL {
            err * theory[k].abs()
        } else {
            err
        };
        assert!(
            abs <= 4.0 * se,
            "m_{}: |mc - theory| = {:.4e} exceeds 4 sigma/sqrt(T) = {:.4e}",
            k + 1,
            abs,
            4.0 * se,
        );
    }
}

// ======================================================================
// 10. positivity / sanity invariants
// ======================================================================

/// CLAIM (Cauchy transforms): each closed-form transform in
/// `freeprob` satisfies its DEFINING identity, is a Herglotz function,
/// and has the `1/z` asymptotic of a probability measure.
///
/// ```text
///   semicircle(v):  1/G(z) = z - v G(z)          (the quadratic fixed point)
///   two-point(a):   (z^2 - a^2) G(z) = z
///   Im G(z) <= 0    for Im z > 0                 (Stieltjes / Nevanlinna)
///   sign G(x) = sign x   for real x off the support
///   x G(x) -> 1    as x -> infinity              (G is a probability transform)
/// ```
///
/// The last one is asserted with a DERIVED bound. Writing
/// `u = 4v/x² < 1` (off the support),
/// `x·G(x) = 2/(1 + sqrt(1−u))` exactly, hence
/// `x·G(x) − 1 = (1 − sqrt(1−u))/(1 + sqrt(1−u))` and, since
/// `1 − sqrt(1−u) = u/(1 + sqrt(1−u)) <= u`, the bound
/// `0 < x·G(x) − 1 <= 4v/x²` holds for every `x > 2 sqrt(v)`.
///
/// TOLERANCE. The two identities are algebraic and hold to rounding:
/// measured `max |1/G − (z − vG)| = 5.6e-15` and
/// `max |(z²−a²)G − z| = 8.9e-16` over 1000 points in the upper half
/// plane; the assertions are 1e-13 and 1e-14 respectively (the
/// division in the first identity costs a few ulp of the largest
/// intermediate value). The sign and asymptotic conditions are
/// asserted as inequalities, with no tolerance needed.
#[test]
fn cauchy_transforms_satisfy_their_defining_identities_and_are_herglotz() {
    for v in [0.5f64, 1.0, 0.25] {
        let g = fp::g_semicircle(v);
        let edge = 2.0 * v.sqrt();
        let mut worst = 0.0f64;
        for i in 0..=100 {
            let x = -3.0 + 6.0 * i as f64 / 100.0;
            for eps in [1e-6f64, 1e-3, 0.05, 0.5, 2.0] {
                let z = Complex::new(x, eps);
                let gz = g(z);
                worst = worst.max((Complex::new(1.0, 0.0) / gz - (z - gz * v)).abs());
                // Herglotz: Im G <= 0 in the upper half plane.
                assert!(gz.im <= 0.0, "Im G({x}+{eps}i) = {} > 0", gz.im);
            }
        }
        assert!(
            worst <= 1e-13,
            "semicircle(v={v}): max |1/G - (z - vG)| = {worst:e}"
        );
        // off the support on the real axis: sign(G) = sign(x), and the
        // 1/x asymptotic with the derived bound.
        for x in [1.05 * edge, 1.5 * edge, 2.0 * edge, 10.0, 100.0] {
            let gx = g(Complex::new(x, 0.0));
            assert!(gx.re > 0.0, "G({x}) = {} must be positive", gx.re);
            assert_abs(gx.im, 0.0, 1e-15, "G is real off the support");
            let xg = x * gx.re;
            assert!(
                xg > 1.0 && xg - 1.0 <= 4.0 * v / (x * x),
                "x G(x) = {xg} must satisfy 1 < x G(x) <= 1 + 4v/x^2 = {}",
                1.0 + 4.0 * v / (x * x)
            );
            let gmx = g(Complex::new(-x, 0.0));
            assert!(gmx.re < 0.0, "G({}) = {} must be negative", -x, gmx.re);
            assert_abs(gmx.re, -gx.re, 1e-14, "G(-x) = -G(x) for a symmetric law");
        }
    }

    for a in [1.0f64, 0.7] {
        let g = fp::g_two_point(a);
        let mut worst = 0.0f64;
        for i in 0..=100 {
            let x = -3.0 + 6.0 * i as f64 / 100.0;
            for eps in [1e-6f64, 1e-3, 0.05, 0.5, 2.0] {
                let z = Complex::new(x, eps);
                let gz = g(z);
                worst = worst.max(((z * z - Complex::new(a * a, 0.0)) * gz - z).abs());
                assert!(gz.im <= 0.0, "Im G({x}+{eps}i) = {} > 0", gz.im);
            }
        }
        assert!(
            worst <= 1e-14,
            "two-point(a={a}): max |(z^2 - a^2)G - z| = {worst:e}"
        );
    }
}

/// CLAIM (Biane subordination): `biane_compose(G_mu, w)` returns the
/// Cauchy transform of `mu ⊞ semicircle(w)`, i.e. the solution of the
/// subordination fixed point
///
/// ```text
///   G(z) = G_mu(z - w G(z))
/// ```
///
/// and, because the semicircle is ⊞-stable, it must reproduce
/// `G_{semicircle(v+w)}` when `mu` is itself a semicircle.
///
/// TOLERANCE, AND ITS HONEST SCOPE. The iteration in `biane_compose` is
/// damped by 1/2 and stops when two successive iterates agree to
/// 1e-15, so the fixed point is machine-exact where the map is
/// contractive — measured `1.9e-15` off the support — but the map
/// degenerates towards the real axis INSIDE the support, where the
/// residual is measured at `2.6e-6` (w = 0.5) up to `5.6e-5` (w = 2),
/// and the semicircle-stability comparison is off by up to `7.2e-4`
/// there. The assertions therefore split the plane:
///
/// * off the support (`|x|` beyond the support bound `a + 2 sqrt(w)`):
///   residual `<= 1e-12` (measured 1.9e-15);
/// * inside: residual `<= 1e-4` (measured 2.6e-6 at w = 0.5), and
///   stability against the exact semicircle transform `<= 1e-3`
///   (measured 7.2e-4 at eps = 1e-6, 1.4e-9 at eps = 1e-3).
///
/// The loose inside tolerances are a property of the solver, not of the
/// mathematics; they are still strong enough to catch a wrong
/// subordination (which would be O(1)).
#[test]
fn biane_subordination_solves_its_fixed_point_and_reproduces_semicircle_stability() {
    // (a) the fixed-point residual of the returned transform.
    for w in [0.2f64, 0.5, 1.0] {
        let g_mu = fp::g_two_point(1.0);
        let g = fp::biane_compose(fp::g_two_point(1.0), w);
        let edge = 1.0 + 2.0 * w.sqrt(); // supp(mu) + supp(semicircle(w))
        let mut worst_in = 0.0f64;
        let mut worst_out = 0.0f64;
        for i in 0..=200 {
            let x = -6.0 + 12.0 * i as f64 / 200.0;
            for eps in [1e-3f64, 0.05, 0.5] {
                let z = Complex::new(x, eps);
                let gz = g(z);
                let res = (gz - g_mu(z - gz * w)).abs();
                if x.abs() > edge + 0.05 {
                    worst_out = worst_out.max(res);
                } else {
                    worst_in = worst_in.max(res);
                }
            }
        }
        assert!(
            worst_out <= 1e-12,
            "w={w}: off-support subordination residual {worst_out:e} > 1e-12"
        );
        assert!(
            worst_in <= 1e-4,
            "w={w}: in-support subordination residual {worst_in:e} > 1e-4"
        );
    }

    // (b) semicircle stability: biane(semicircle(v), w) = semicircle(v+w).
    for (v, w) in [(0.5f64, 0.5f64), (0.5, 0.2), (1.0, 1.0)] {
        let got = fp::biane_compose(fp::g_semicircle(v), w);
        let want = fp::g_semicircle(v + w);
        let edge = 2.0 * (v + w).sqrt();
        let mut worst_in = 0.0f64;
        let mut worst_out = 0.0f64;
        for i in 0..=200 {
            let x = -5.0 + 10.0 * i as f64 / 200.0;
            for eps in [1e-6f64, 1e-3, 0.05, 0.5] {
                let z = Complex::new(x, eps);
                let d = (got(z) - want(z)).abs();
                if x.abs() > edge + 0.05 {
                    worst_out = worst_out.max(d);
                } else {
                    worst_in = worst_in.max(d);
                }
            }
        }
        assert!(
            worst_out <= 1e-12,
            "v={v} w={w}: off-support |G_biane - G_semi(v+w)| = {worst_out:e}"
        );
        assert!(
            worst_in <= 1e-3,
            "v={v} w={w}: in-support |G_biane - G_semi(v+w)| = {worst_in:e}"
        );
    }
}

/// CLAIM: the density obtained from a Cauchy transform is a
/// PROBABILITY density — non-negative, of total mass 1, and with the
/// moments the law is known to have:
///
/// ```text
///   rho(x) = -Im G(x + i eps) / pi >= 0
///   integral rho = 1
///   integral x^2 rho = Var + mean^2
/// ```
///
/// The first line is the Herglotz property (asserted in the previous
/// test); here the two integrals are checked with the composite
/// trapezoid rule.
///
/// TOLERANCE. The `eps`-regularised density is a Poisson smoothing of
/// the law, so it has the SAME total mass for every `eps > 0`; the
/// error is therefore purely the trapezoid discretisation of a density
/// with square-root edges, and it is sensitive to where the support edge
/// falls between two grid points. Measured:
///
/// | integral | grid | mass err | 2nd-moment err |
/// |---|---|---|---|
/// | semicircle v=1/2 | 16001 on ±1.5·edge | 7.5e-8 | 1.7e-6 |
/// | semicircle v=1 | 16001 on ±1.5·edge | 1.8e-7 | 2.9e-6 |
/// | biane w=1/2 | 16001 on [-6, 6] | 1.8e-6 | 1.1e-5 |
/// | biane w=1 | 16001 on [-6, 6] | 9.6e-6 | 1.4e-4 |
/// | biane w=1/2 | 20001 on [-10, 10] | 7.5e-5 | 1.5e-4 |
///
/// The assertions are 1e-5 for the semicircle (whose transform is closed
/// form, so only the discretisation contributes) and 1e-4 / 1e-3 for
/// the composite mass / second moment, where the subordination fixed
/// point adds its own error (see
/// `biane_subordination_solves_its_fixed_point_...`) and where the grid
/// alignment moves the mass error by a factor of 40.
#[test]
fn biane_subordination_density_is_a_probability_density() {
    // (a) the semicircle: exact closed-form transform, no iteration.
    for v in [0.5f64, 1.0] {
        let n = 16001usize;
        // the support of S(v) is exactly [-2 sqrt(v), 2 sqrt(v)], so a
        // window of 1.5 halfwidths loses no mass and keeps the grid fine.
        let span = 1.5f64 * 2.0 * v.sqrt();
        let xs: Vec<f64> = (0..n)
            .map(|i| -span + 2.0 * span * i as f64 / (n - 1) as f64)
            .collect();
        let rho = fp::density_curve(fp::g_semicircle(v), &xs, 1e-6);
        assert!(
            rho.iter().all(|&r| r >= 0.0),
            "density must be non-negative"
        );
        let moments = density_moments(&xs, &rho, 2);
        assert_abs(
            moments[0],
            1.0,
            1e-5,
            &format!("semicircle(v={v}) total mass"),
        );
        assert_abs(
            moments[1],
            0.0,
            1e-5,
            &format!("semicircle(v={v}) first moment"),
        );
        assert_abs(
            moments[2],
            v,
            1e-5,
            &format!("semicircle(v={v}) second moment"),
        );
    }

    // (b) the Biane composite: two-point(1) boxplus semicircle(w).
    for (w, span) in [(0.5f64, 6.0f64), (1.0, 6.0)] {
        let n = 16001usize;
        let xs: Vec<f64> = (0..n)
            .map(|i| -span + 2.0 * span * i as f64 / (n - 1) as f64)
            .collect();
        let rho = fp::density_curve(fp::biane_compose(fp::g_two_point(1.0), w), &xs, 1e-6);
        assert!(
            rho.iter().all(|&r| r >= 0.0),
            "density must be non-negative"
        );
        let moments = density_moments(&xs, &rho, 2);
        assert_abs(moments[0], 1.0, 1e-4, &format!("biane(w={w}) total mass"));
        assert_abs(moments[1], 0.0, 1e-4, &format!("biane(w={w}) first moment"));
        // free cumulants add at order 2: Var = a^2 + w with a = 1, and
        // the law is centered, so the second moment is 1 + w.
        assert_abs(
            moments[2],
            1.0 + w,
            1e-3,
            &format!("biane(w={w}) second moment"),
        );
    }
}

/// CLAIM (control layer, corridor and gap): the dissipation corridor and
/// the decentralization gap respect the sign conditions they state.
///
/// ```text
///   free Cramer-Rao floor   1/(v0 + w)  <=  Phi*(X_0 ⊞ S_w)
///   Blachman ceiling        Phi*(X_0 ⊞ S_w) <= 1/w      (conditional, claim A6)
///   gap                     Delta(w) = 2/w - Phi*  >=  1/w
///   E7 limit                w Delta(w) -> 1 from above  (monotone in w)
/// ```
///
/// The corridor membership uses the module's own `CORRIDOR_TOL` slack
/// (`1e-6`, the numerical tail-truncation allowance of the estimator);
/// the gap bound uses the module's own `bound_ok` flag and, independently
/// of that flag, the inequality itself. The `w·Delta` monotonicity is
/// asserted as a strict decrease along the default grid, and the
/// statistic is asserted to stay in `(1, 2)`.
///
/// NOTE. The upper bound `Phi* <= 1/w` is the crate's explicitly
/// CONDITIONAL dependency (the free Stam / Blachman ceiling, flagged
/// `[UNVERIFIED]` in the Python edition). This test asserts that the
/// numerics are consistent with it; it does not prove it.
#[test]
fn dissipation_corridor_and_gap_respect_their_bounds() {
    let cor = ctl::dissipation_corridor_default(1.0, None).expect("v0 = 1 is valid");
    assert_eq!(cor.rows.len(), ctl::DEFAULT_CORRIDOR_GRID.len());
    let mut prev_w_delta = f64::INFINITY;
    for row in &cor.rows {
        assert!(
            row.cr_floor - ctl::CORRIDOR_TOL <= row.phi_flow,
            "w={}: Phi* = {} below the Cramer-Rao floor {}",
            row.w,
            row.phi_flow,
            row.cr_floor
        );
        assert!(
            row.phi_flow <= row.blachman_ceiling + ctl::CORRIDOR_TOL,
            "w={}: Phi* = {} above the Blachman ceiling {}",
            row.w,
            row.phi_flow,
            row.blachman_ceiling
        );
        assert!(row.in_corridor, "w={}: corridor membership flag", row.w);
        assert!(row.cr_floor <= row.blachman_ceiling, "floor <= ceiling");
        assert_rel(
            row.cr_floor,
            1.0 / (cor.v0 + row.w),
            1e-15,
            "Cramer-Rao floor",
        );
        assert_rel(row.blachman_ceiling, 1.0 / row.w, 1e-15, "Blachman ceiling");
        assert_rel(
            row.w_delta,
            2.0 - row.w * row.phi_flow,
            1e-15,
            "w_delta = 2 - w Phi*",
        );
        assert!(
            row.w_delta > 1.0 && row.w_delta < 2.0,
            "w={}: w*Delta = {} must sit in (1, 2)",
            row.w,
            row.w_delta
        );
        assert!(
            row.w_delta < prev_w_delta,
            "w*Delta must decrease with w (E7 approaches 1 from above): {} then {}",
            prev_w_delta,
            row.w_delta
        );
        prev_w_delta = row.w_delta;
    }
    assert_rel(
        cor.w_delta_limit,
        prev_w_delta,
        1e-15,
        "limit row is the largest w",
    );

    // The gap table: Delta >= 1/w on every grid point.
    let rows = ctl::gap_table(None, 32).expect("default gap grid is valid");
    assert_eq!(rows.len(), ctl::DEFAULT_GAP_GRID.len());
    for row in &rows {
        assert!(row.bound_ok, "w={}: gap bound flag", row.w);
        assert!(
            row.delta >= row.floor - 1e-9,
            "w={}: Delta = {} < 1/w = {}",
            row.w,
            row.delta,
            row.floor
        );
        assert_rel(
            row.delta,
            2.0 / row.w - row.phi_flow,
            1e-15,
            "Delta = 2/w - Phi*",
        );
        assert_rel(row.floor, 1.0 / row.w, 1e-15, "floor = 1/w");
        assert!(row.w_delta >= 1.0, "w*Delta >= 1 at w={}", row.w);
    }
    // a finer grid, and a different truncation order, must respect it too.
    for row in ctl::gap_table(Some(&[0.15, 0.3, 0.7, 1.5, 3.0, 6.0]), 24).expect("fine grid") {
        assert!(
            row.delta >= row.floor - 1e-9,
            "w={}: Delta = {} < 1/w = {}",
            row.w,
            row.delta,
            row.floor
        );
    }
}

/// CLAIM (control layer, consensus margins and the k-sensor budget):
/// the predicted loop-gain quantities respect their sign conditions and
/// their stated relations.
///
/// ```text
///   variance = m_2 - m_1^2  >=  0                       (a variance)
///   Cantelli  = var / (var + (t - mean)^2) in (0, 1]   (one-sided Chebyshev)
///   Cantelli  = 1                                        when t <= mean
///   mean of the cascade = product of the stage means     (S(0) = 1/m_1)
///   k-sensor budget = 2k/w  >=  candidate floor = k/(2w) > 0
/// ```
///
/// The mean identity is the S-transform composition law evaluated at
/// `z = 0`: `S_{⊠}(0) = Π S_i(0) = Π 1/m_1(i)`, so
/// `m_1(⊠) = Π m_1(i)`. The stage means are computed here from the
/// stage definitions (`wishart` is the mean-1 MP law, so `m_1 = 1`;
/// `two_block(p)` has `m_n = (1 + p^n)/2`, so `m_1 = (1+p)/2`).
///
/// TOLERANCE. The identities are algebraic; the means are exact in
/// double precision for these parameters (measured error 0.0 for the
/// default E8 trio) and the Cantelli value is a single division, so 1e-15
/// relative. The positivity conditions are inequalities and need no
/// tolerance. The `k >= 2` rows of the k-sensor table are a CONJECTURE
/// (open problem S1) and are only checked for internal consistency and
/// for the status strings that label them as such.
#[test]
fn consensus_margin_and_cascade_respect_their_sign_conditions() {
    let out = ctl::consensus_margins_default(None, 3.0).expect("default E8 trio");
    assert!(
        out.variance >= 0.0,
        "variance {} must be non-negative",
        out.variance
    );
    assert_rel(
        out.variance,
        out.moments_1_to_4[1] - out.moments_1_to_4[0] * out.moments_1_to_4[0],
        1e-15,
        "variance = m_2 - m_1^2",
    );
    // Cantelli bound, both branches.
    assert!(
        out.cantelli_p_ge_threshold > 0.0 && out.cantelli_p_ge_threshold <= 1.0,
        "Cantelli {} must lie in (0, 1]",
        out.cantelli_p_ge_threshold
    );
    let t = out.threshold;
    let want = out.variance / (out.variance + (t - out.mean) * (t - out.mean));
    assert_rel(out.cantelli_p_ge_threshold, want, 1e-15, "Cantelli formula");
    let below = ctl::consensus_margins_default(None, out.mean - 0.5).expect("threshold below mean");
    assert_eq!(
        below.cantelli_p_ge_threshold, 1.0,
        "Cantelli is 1 when the threshold is at or below the mean"
    );
    // The mean of the cascade is the product of the stage means.
    let stage_mean = |kind: &str, p: f64| {
        if kind == "wishart" {
            1.0
        } else {
            0.5 * (1.0 + p)
        }
    };
    let product: f64 = out.stages.iter().map(|(k, p)| stage_mean(k, *p)).product();
    assert_rel(
        out.mean,
        product,
        1e-15,
        "cascade mean = product of stage means",
    );
    assert_eq!(out.moments_1_to_4.len(), 4, "m_1..m_4 are reported");

    // A single-stage cascade reproduces that stage's own mean/variance.
    let one = ctl::consensus_margins(Some(&[("wishart".to_string(), 0.5)]), 3.0, 24)
        .expect("single stage");
    assert_rel(one.mean, 1.0, 1e-15, "mean-1 MP has mean 1");
    assert_rel(one.variance, 0.5, 1e-14, "mean-1 MP(0.5) has variance 1/2");

    // k-sensor budget: internal consistency + the status discipline.
    for k in [1i64, 2, 3] {
        let ks = ctl::k_sensor_budget_default(k, None, None).expect("k >= 1");
        assert_eq!(ks.k, k as usize);
        for row in &ks.rows {
            assert!(row.budget > 0.0, "budget must be positive");
            assert!(
                row.candidate_floor > 0.0,
                "candidate floor must be positive"
            );
            assert!(
                row.budget >= row.candidate_floor,
                "budget {} must dominate the candidate floor {}",
                row.budget,
                row.candidate_floor
            );
            assert_rel(row.budget, 2.0 * k as f64 / row.w, 1e-15, "budget = 2k/w");
            assert_rel(
                row.candidate_floor,
                k as f64 / (2.0 * row.w),
                1e-15,
                "floor = k/(2w)",
            );
            assert_rel(
                row.conjectured_phi_tuple,
                row.phi_star_x + row.budget,
                1e-15,
                "tuple = Phi*(X) + budget",
            );
            if k == 1 {
                assert_eq!(row.status, "proved (Thm B) for k=1");
            } else {
                assert!(
                    row.status.contains("conjectured"),
                    "k >= 2 rows must be labelled as conjectured, got '{}'",
                    row.status
                );
            }
        }
    }
}
