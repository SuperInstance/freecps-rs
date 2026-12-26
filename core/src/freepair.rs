//! Word-basis machinery for FREE PAIRS and the observation channel —
//! Rust port of `freecps.freepair` (Iteration 2).
//!
//! Computes, exactly (up to series precision), mixed moments
//! `tau(word in X, S)` for `(X, S)` FREE, `X` with free cumulants
//! `r_x[n]`, `S` a standard semicircle (`r2 = 1`), via the
//! non-crossing partition recursion with vanishing mixed cumulants:
//!
//! ```text
//! tau(w[i..j]) = sum over monochrome blocks B = {i = b1 < ... < bk}
//!                kappa^color(b1)_k * prod_t tau(w[b_t+1 .. b_{t+1}-1])
//!                             * tau(w[b_k+1 .. j])
//! ```
//!
//! Words in the OBSERVATION pair `(X, Y = X + sqrt(w) S)` are expanded
//! by `y -> x + sqrt(w) * s` (`2^#y` terms).
//!
//! Conjugate-variable candidates for the pair (Theorem B of
//! Iteration 2): `eta_X = h(X) - (Y - X)/w = h(X) - s/sqrt(w)` and
//! `eta_Y = (Y - X)/w = s/sqrt(w)`, where
//! `h(X) = sum_n A(q_n) q_n(X)` is the one-variable conjugate
//! variable. The verifier checks the DEFINING identities
//! `tau(eta_i * W(X,Y)) == (tau (x) tau)(d_i W)` for all words `W`,
//! where `(tau (x) tau)(d_i W) = sum_{k: W[k]=i} tau(W[..k-1]) *
//! tau(rev(W[k+1..]))`.
//!
//! # API-port notes (Python -> Rust)
//!
//! * Words are `&str` over the ASCII letters `'x'`, `'s'`, `'y'`
//!   (Python passes tuples of single characters). Inside
//!   [`tau_word`], any letter other than `'x'` is treated as `'s'`,
//!   exactly as the Python code does (`c == 'x'` is the only test).
//! * The cumulants `rX` are accepted in Python either as a dict
//!   `{n: r_n}` or an order-indexed array; in Rust pass the
//!   order-indexed series `r_x` (`r_x[n] = r_n`; `r_x[0]` is
//!   ignored, missing high orders are zero).
//! * `tau_word`'s Python parameter `max_deg` is unused in the
//!   original implementation and is not ported.
//! * `h_monomial_coefficients`'s Python tuple return
//!   `(H, phi_star_value, var, ph, dropped)` becomes the
//!   [`HMonomialCoefficients`] struct; `verify_observation_theorem`'s
//!   dict becomes [`ObservationTheoremResult`] (snake_case fields:
//!   `resX -> res_x`, `phi_star_X -> phi_star_x`,
//!   `tau_etaX2 -> tau_eta_x2`, ...).
//! * Python default arguments become explicit parameters;
//!   [`mp_cumulants_default`][crate::freeprob::mp_cumulants_default]
//!   style `_default` variants are provided where the Python default
//!   is the common call (see [`verify_observation_theorem_default`]).

use crate::freeprob::{PhiStar, chebyshev_phi_star, moments_from_cumulants};
use std::collections::HashMap;

// ======================================================================
// free-pair word moments
// ======================================================================

/// `tau(word)` for a word over `'x'`/`'s'`: `(X, S)` free, `S`
/// standard (variance 1), `X` with free cumulants `r_x[n]`; mixed
/// cumulants vanish. Recursion on the non-crossing block containing
/// the first element.
///
/// Fast paths: pure-`'x'` / pure-`'s'` segments use precomputed
/// one-variable moments (exponential subset enumeration only occurs
/// on MIXED segments, whose length is bounded in all intended uses).
///
/// Any letter other than `'x'` counts as `'s'` (Python semantics).
pub fn tau_word(word: &str, r_x: &[f64]) -> f64 {
    let word = word.as_bytes();
    let m = word.len();
    if m == 0 {
        return 1.0;
    }
    // One-variable moments for pure runs, up to the full word length.
    let d1 = m + 2;
    let arr = dict_to_arr(r_x, d1);
    let mx = moments_from_cumulants(&arr, d1);
    let ms = semicircle_moments(d1);
    let mut memo = HashMap::new();
    tau_seg(word, &mx, &ms, r_x, 0, m - 1, &mut memo)
}

/// One step of the non-crossing-block recursion on the segment
/// `word[i..=j]` (`j < i` means the empty word).
fn tau_seg(
    word: &[u8],
    mx: &[f64],
    ms: &[f64],
    r_x: &[f64],
    i: usize,
    j: usize,
    memo: &mut HashMap<(usize, usize), f64>,
) -> f64 {
    if j < i {
        return 1.0;
    }
    if let Some(&v) = memo.get(&(i, j)) {
        return v;
    }
    let c0 = word[i];
    // Fast path: pure segment.
    if word[i..=j].iter().all(|&c| c == c0) {
        let res = if c0 == b'x' {
            mx[j - i + 1]
        } else {
            ms[j - i + 1]
        };
        memo.insert((i, j), res);
        return res;
    }
    // Blocks containing position i, monochrome in c = word[i]:
    // choose any subset of the later same-color positions.
    let same: Vec<usize> = (i + 1..=j).filter(|&p| word[p] == c0).collect();
    // Cumulant lookup: X-cumulants from r_x, S-cumulants are the
    // standard semicircle R_S = {2: 1.0} (any non-'x' letter).
    let kap = |k: usize| -> f64 {
        if c0 == b'x' {
            r_x.get(k).copied().unwrap_or(0.0)
        } else if k == 2 {
            1.0
        } else {
            0.0
        }
    };
    let mut total = 0.0;
    let nsub = 1usize << same.len();
    for mask in 0..nsub {
        let mut block = vec![i];
        for (t, &p) in same.iter().enumerate() {
            if (mask >> t) & 1 == 1 {
                block.push(p);
            }
        }
        let k = block.len();
        let kappa = kap(k);
        if kappa == 0.0 {
            continue;
        }
        let mut prod = kappa;
        for t in 0..k - 1 {
            prod *= tau_seg(word, mx, ms, r_x, block[t] + 1, block[t + 1] - 1, memo);
        }
        prod *= tau_seg(word, mx, ms, r_x, block[k - 1] + 1, j, memo);
        total += prod;
    }
    memo.insert((i, j), total);
    total
}

/// Moments of the standard semicircle (variance 1): `m_{2k}` =
/// Catalan_k, odd moments 0 (Python `_semicircle_moments`).
fn semicircle_moments(d: usize) -> Vec<f64> {
    let mut m = vec![0.0; d + 1];
    m[0] = 1.0;
    let mut c = 1.0;
    for k in 1..=(d / 2) {
        c = c * (4.0 * k as f64 - 2.0) / (k as f64 + 1.0);
        m[2 * k] = c;
    }
    m
}

/// Python `_dict_to_arr`: the cumulant series padded with zeros to
/// length `d + 1` (entries above order `d` are dropped).
fn dict_to_arr(r: &[f64], d: usize) -> Vec<f64> {
    let mut arr = vec![0.0; d + 1];
    let ncopy = r.len().min(d + 1);
    arr[..ncopy].copy_from_slice(&r[..ncopy]);
    arr
}

// ======================================================================
// observation-pair words: letters 'x', 'y' with Y = X + sqrt(w) S
// ======================================================================

/// All `2^{#y}` expansions of the `'y'` letters of `word` into
/// `'x'`/`'s'`, as `(coefficient, xs-word)` pairs in the same order as
/// Python's generator (mask-ascending; each `'s'` contributes a factor
/// `sqrt(w)`).
pub fn expand_xy(word: &str, w: f64) -> Vec<(f64, String)> {
    let chars = word.as_bytes();
    let n_y = chars.iter().filter(|&&c| c == b'y').count();
    if n_y == 0 {
        return vec![(1.0, word.to_string())];
    }
    let idx: Vec<usize> = chars
        .iter()
        .enumerate()
        .filter_map(|(k, &c)| if c == b'y' { Some(k) } else { None })
        .collect();
    let mut out = Vec::with_capacity(1 << n_y);
    for mask in 0..(1usize << n_y) {
        let mut coeff = 1.0;
        let mut word_out = chars.to_vec();
        for (t, &k) in idx.iter().enumerate() {
            if (mask >> t) & 1 == 1 {
                word_out[k] = b's';
                coeff *= w.sqrt();
            } else {
                word_out[k] = b'x';
            }
        }
        // Words are ASCII letters, so from_utf8 cannot fail.
        out.push((coeff, String::from_utf8(word_out).expect("ASCII word")));
    }
    out
}

/// `tau` of a word in `(X, Y = X + sqrt(w) S)`: expands the `'y'`
/// letters and sums over the expansions.
pub fn tau_word_xy(word_xy: &str, w: f64, r_x: &[f64]) -> f64 {
    let mut total = 0.0;
    for (c, ws) in expand_xy(word_xy, w) {
        total += c * tau_word(&ws, r_x);
    }
    total
}

// ======================================================================
// one-variable conjugate variable h(X) as monomial coefficients
// ======================================================================

/// Result of [`h_monomial_coefficients`] (Python returns the tuple
/// `(H, phi_star_value, var, ph, dropped)`).
#[derive(Debug, Clone)]
pub struct HMonomialCoefficients {
    /// Monomial coefficients `H[j]` of `h(x) = sum_j H[j] x^j`.
    pub h: Vec<f64>,
    /// Phi* value at order `DVAL` (or the last partial sum).
    pub phi_star_value: f64,
    /// `Var(X) = m[2] - m[1]^2`.
    pub var: f64,
    /// The full Phi* machinery output.
    pub ph: PhiStar,
    /// Phi* mass projected out by the `h_deg` truncation.
    pub dropped: f64,
}

/// `h(x) = sum_j H[j] x^j` from the one-variable Phi* machinery.
///
/// If `h_deg` is `Some(deg)`, `H` is truncated to that polynomial
/// degree; the dropped Phi* mass `||h - h_trunc||^2` is returned as
/// `dropped`. A Fisher-relative filter also drops basis elements
/// whose squared contribution to Phi* is below `1e-14` of the total
/// (removing numerical noise that would otherwise leave spurious
/// high-degree terms in `h` and blow up the word-moment recursion).
///
/// Python defaults `D = 24`, `DVAL = 20`, `h_deg = None` are explicit
/// parameters here.
pub fn h_monomial_coefficients(
    r_x: &[f64],
    halfwidth: f64,
    d: usize,
    dval: usize,
    h_deg: Option<usize>,
) -> HMonomialCoefficients {
    // m = moments_from_cumulants(dict_to_arr(rX, 2D+2), 2D+2)
    let arr = dict_to_arr(r_x, 2 * d + 2);
    let m = moments_from_cumulants(&arr, 2 * d + 2);
    let ph = chebyshev_phi_star(&m, halfwidth, d);
    let total_phi = ph.partial.last().copied().unwrap_or(1.0);

    let mut h = vec![0.0; d + 1];
    let mut dropped = 0.0;
    for (n, q) in ph.q.iter().enumerate() {
        let aq = ph.hcoef[n];
        if aq == 0.0 || aq * aq < 1e-14 * total_phi {
            continue;
        }
        if let Some(deg) = h_deg
            && last_nonzero(q) > deg
        {
            dropped += aq * aq; // true tail mass, projected out
            continue;
        }
        for j in 0..q.len() {
            h[j] += aq * q[j];
        }
    }
    for v in h.iter_mut() {
        if v.abs() < 1e-12 {
            *v = 0.0;
        }
    }
    let val = if ph.partial.len() > dval {
        ph.partial[dval]
    } else {
        ph.partial[ph.partial.len() - 1]
    };
    // Python computes m[1] ** 2 through libm pow; powf matches it.
    let var = m[2] - m[1].powf(2.0);
    HMonomialCoefficients {
        h,
        phi_star_value: val,
        var,
        ph,
        dropped,
    }
}

/// Degree of `q` = last index with a nonzero coefficient (Python
/// `_deg`).
fn last_nonzero(q: &[f64]) -> usize {
    q.iter().rposition(|&x| x != 0.0).unwrap_or(0)
}

/// `tau(h(X) * word)` with `h(X) = sum_j H[j] x^j` and `word` over
/// `{x, s}`.
pub fn tau_h_times_word(h: &[f64], word_xs: &str, r_x: &[f64]) -> f64 {
    let mut total = 0.0;
    for (j, &hj) in h.iter().enumerate() {
        if hj != 0.0 {
            let mut w = String::with_capacity(j + word_xs.len());
            for _ in 0..j {
                w.push('x');
            }
            w.push_str(word_xs);
            total += hj * tau_word(&w, r_x);
        }
    }
    total
}

// ======================================================================
// the (tau (x) tau)(d_i W) functional on (x,y)-words
// ======================================================================

/// `(tau (x) tau)(d_letter W)` for `W` a word in `(x, y)`:
/// `d_i W = sum_{k: W[k]=i} W[..k-1] (x) reverse(W[k+1..])`, so the
/// value is `sum_k tau(W[..k-1]) * tau(reversed(W[k+1..]))` where the
/// taus are `(X,Y)`-moments.
pub fn a_pair(word_xy: &str, w: f64, r_x: &[f64], letter: char) -> f64 {
    let chars: Vec<char> = word_xy.chars().collect();
    let m = chars.len();
    let mut total = 0.0;
    for k in 0..m {
        if chars[k] != letter {
            continue;
        }
        let left: String = chars[..k].iter().collect();
        let right: String = chars[k + 1..].iter().rev().collect();
        total += tau_word_xy(&left, w, r_x) * tau_word_xy(&right, w, r_x);
    }
    total
}

// ======================================================================
// Theorem B verifier
// ======================================================================

/// Result of [`verify_observation_theorem`] (Python returns a dict
/// with these keys; here a struct with snake_case fields).
#[derive(Debug, Clone)]
pub struct ObservationTheoremResult {
    /// Max residual of `tau(eta_X * W) == A_pair(W, 'x')`.
    pub res_x: f64,
    /// Max residual of `tau(eta_Y * W) == A_pair(W, 'y')`.
    pub res_y: f64,
    /// The word achieving the current max residual and its `(dX, dY)`
    /// (Python `None` becomes `Option::None`).
    pub worst: Option<(String, f64, f64)>,
    /// Number of mixed `(x, y)` words checked.
    pub n_words: usize,
    /// One-variable `Phi*(X)` of the base law.
    pub phi_star_x: f64,
    /// `Var(X)`.
    pub var: f64,
    /// Phi* mass dropped by the `h_deg` truncation.
    pub dropped: f64,
    /// `tau(h(X) s)`.
    pub tau_hs: f64,
    /// `||eta_X||^2 = tau(h^2) - 2 tau(hs)/sqrt(w) + 1/w`.
    pub tau_eta_x2: f64,
    /// `||eta_Y||^2 = 1/w`.
    pub tau_eta_y2: f64,
    /// `Phi*(X, Y) = ||eta_X||^2 + ||eta_Y||^2` computed directly.
    pub phi_pair_direct: f64,
    /// `Phi*(X) + 2/w` (Theorem B prediction).
    pub phi_pair_formula: f64,
}

/// Check for all words `W` in `(x, y)` with
/// `1 <= #x, #y, |W| <= max_deg`:
///
/// ```text
/// tau(eta_X * W) == A_pair(W, 'x')
/// tau(eta_Y * W) == A_pair(W, 'y')
/// ```
///
/// with `eta_X = h(X) - s/sqrt(w)` and `eta_Y = s/sqrt(w)`.
///
/// `h_deg` truncates the polynomial `h` (`None` = full degree `d`);
/// the dropped Phi* mass is reported in `dropped`, and pair residuals
/// are then expected at the level of the one-variable truncation.
/// Python defaults `max_deg = 6`, `D = 24`, `h_deg = None` are
/// explicit parameters here.
pub fn verify_observation_theorem(
    r_x: &[f64],
    halfwidth: f64,
    w: f64,
    max_deg: usize,
    d: usize,
    h_deg: Option<usize>,
) -> ObservationTheoremResult {
    let hmc = h_monomial_coefficients(r_x, halfwidth, d, 20, h_deg);
    let h = &hmc.h;
    let sw = w.sqrt();
    // All mixed (x, y) words of length 2..=max_deg, in the Python
    // enumeration order (length, then bit patterns with bit t at
    // position t; 'x' for a set bit).
    let mut words: Vec<Vec<char>> = Vec::new();
    for mlen in 2..=max_deg {
        for bits in 0..(1usize << mlen) {
            let word: Vec<char> = (0..mlen)
                .map(|t| if (bits >> t) & 1 == 1 { 'x' } else { 'y' })
                .collect();
            if word.contains(&'x') && word.contains(&'y') {
                words.push(word);
            }
        }
    }
    let mut res_x: f64 = 0.0;
    let mut res_y: f64 = 0.0;
    let mut worst: Option<(String, f64, f64)> = None;
    for word in &words {
        let word_s: String = word.iter().collect();
        let mut lhs_x = 0.0;
        let mut lhs_y = 0.0;
        for (c, ws) in expand_xy(&word_s, w) {
            let s_ws = format!("s{ws}");
            // lhsX: c * (tau(h * ws) - tau(s ws)/sqrt(w))
            lhs_x += c * (tau_h_times_word(h, &ws, r_x) - tau_word(&s_ws, r_x) / sw);
            // lhsY: (c * tau(s ws)) / sqrt(w)
            lhs_y += c * tau_word(&s_ws, r_x) / sw;
        }
        let rhs_x = a_pair(&word_s, w, r_x, 'x');
        let rhs_y = a_pair(&word_s, w, r_x, 'y');
        let dx = (lhs_x - rhs_x).abs();
        let dy = (lhs_y - rhs_y).abs();
        if dx.max(dy) > res_x.max(res_y) {
            worst = Some((word_s.clone(), dx, dy));
        }
        res_x = res_x.max(dx);
        res_y = res_y.max(dy);
    }

    // Phi* of the pair: ||eta_X||^2 + ||eta_Y||^2.
    let mut tau_h2 = 0.0;
    for i in 0..h.len() {
        if h[i] == 0.0 {
            continue;
        }
        for j in 0..h.len() {
            if h[j] == 0.0 {
                continue;
            }
            let word = "x".repeat(i + j);
            tau_h2 += h[i] * h[j] * tau_word(&word, r_x);
        }
    }
    let tau_hs = tau_h_times_word(h, "s", r_x);
    let tau_eta_x2 = tau_h2 - 2.0 * tau_hs / sw + 1.0 / w;
    let tau_eta_y2 = 1.0 / w;
    let phi_pair_formula = hmc.phi_star_value + 2.0 / w;
    ObservationTheoremResult {
        res_x,
        res_y,
        worst,
        n_words: words.len(),
        phi_star_x: hmc.phi_star_value,
        var: hmc.var,
        dropped: hmc.dropped,
        tau_hs,
        tau_eta_x2,
        tau_eta_y2,
        phi_pair_direct: tau_eta_x2 + tau_eta_y2,
        phi_pair_formula,
    }
}

/// [`verify_observation_theorem`] with the Python defaults
/// `D = 24`, `h_deg = None` (the common quickstart/CLI call, which
/// always passes `max_deg` explicitly).
pub fn verify_observation_theorem_default(
    r_x: &[f64],
    halfwidth: f64,
    w: f64,
    max_deg: usize,
) -> ObservationTheoremResult {
    verify_observation_theorem(r_x, halfwidth, w, max_deg, 24, None)
}

// ==== TESTS: everything below is generated by scripts/gen_rust_goldens.py ====

#[cfg(test)]
mod tests {
    use super::*;

    fn rel_err(got: f64, want: f64) -> f64 {
        let scale = got.abs().max(want.abs());
        if scale == 0.0 {
            0.0
        } else {
            (got - want).abs() / scale
        }
    }

    fn assert_rel(got: f64, want: f64, what: &str) {
        let err = rel_err(got, want);
        assert!(
            err <= 1e-12,
            "{what}: got {got:.17e}, want {want:.17e}, rel err {err:.3e} > 1e-12"
        );
    }

    fn assert_series(got: &[f64], want: &[f64], what: &str) {
        assert_eq!(got.len(), want.len(), "{what}: length mismatch");
        for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            assert!(
                rel_err(g, w) <= 1e-12,
                "{what}: coeff {i}: got {g:.17e}, want {w:.17e}, rel err {:.3e} > 1e-12",
                rel_err(g, w)
            );
        }
    }

    fn assert_rel_tol(got: f64, want: f64, tol: f64, what: &str) {
        let err = rel_err(got, want);
        assert!(
            err <= tol,
            "{what}: got {got:.17e}, want {want:.17e}, rel err {err:.3e} > {tol:e}"
        );
    }

    fn assert_series_tol(got: &[f64], want: &[f64], tol: f64, what: &str) {
        assert_eq!(got.len(), want.len(), "{what}: length mismatch");
        for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            assert!(
                rel_err(g, w) <= tol,
                "{what}: coeff {i}: got {g:.17e}, want {w:.17e}, rel err {:.3e} > {tol:e}",
                rel_err(g, w)
            );
        }
    }

    /// rX of the semicircle v=0.5 (Python dict {2: 0.5}).
    fn r_semi() -> Vec<f64> {
        vec![0.0, 0.0, 0.5]
    }

    /// two_point(+-1) boxplus S(0.2) cumulants (the research E6 law).
    fn r_soft_law() -> Vec<f64> {
        vec![
            0.0,
            0.0,
            1.2,
            0.0,
            -1.0,
            0.0,
            2.0,
            0.0,
            -5.0,
            0.0,
            14.0,
            0.0,
            -42.0,
            0.0,
            132.0,
            0.0,
            -429.0,
            0.0,
            1430.0,
            0.0,
            -4862.0,
            0.0,
            16796.0,
            0.0,
            -58786.0,
            0.0,
            208012.0,
            0.0,
            -742900.0,
            0.0,
            2674440.0,
            0.0,
            -9694845.0,
            0.0,
            35357670.0,
            0.0,
            -129644790.0,
            0.0,
            477638700.0,
            0.0,
            -1767263190.0,
            0.0,
            6564120420.0,
            0.0,
            -24466267020.0,
            0.0,
            91482563640.0,
            0.0,
            -343059613650.0,
            0.0,
            1289904147324.0,
            0.0,
            -4861946401452.0,
            0.0,
            18367353072152.0,
            0.0,
            -69533550916004.0,
            0.0,
            263747951750360.0,
            0.0,
            -1002242216651368.0,
            0.0,
            3814986502092304.0,
            0.0,
            -1.454463603922692e+16,
            0.0,
            5.553406487704873e+16,
            0.0,
            -2.123361304122557e+17,
            0.0,
            8.129440421499188e+17,
            0.0,
            -3.116285494909068e+18,
            0.0,
            1.1959798385865939e+19,
            0.0,
            -4.595080432446359e+19,
            0.0,
            1.767338627830449e+20,
            0.0,
            -6.804253716716818e+20,
        ]
    }
    const HW_SOFT: f64 = 1.8944271909999157;

    // Machine anchors -------------------------------------------------

    /// Free Wick: tau(xsxs) = 0 EXACTLY for the free pair (machine anchor).
    #[test]
    fn anchor_tau_xsxs_exact_zero() {
        assert_eq!(tau_word("xsxs", &r_semi()), 0.0);
        assert_eq!(tau_word("xs", &r_semi()), 0.0);
    }

    /// Theorem B for X = S(0.5), w = 0.6: Phi*(X,Y) direct == Phi*(X)+2/w.
    #[test]
    fn anchor_theorem_b_semicircle() {
        let out = verify_observation_theorem(&r_semi(), 2.0 * 0.5_f64.sqrt(), 0.6, 6, 24, None);
        assert!(
            (out.phi_pair_direct - out.phi_pair_formula).abs() < 1e-12,
            "Phi* pair direct {} vs formula {}",
            out.phi_pair_direct,
            out.phi_pair_formula
        );
        // Phi*(S(0.5)) itself is the machine anchor 2.0.
        assert!((out.phi_star_x - 2.0).abs() < 1e-15);
        assert!(out.res_x.max(out.res_y) < 1e-12);
    }

    // Golden vectors (generated from the Python reference) ------------
    #[test]
    fn golden_tau_word_semicircle() {
        assert_rel(tau_word("xx", &r_semi()), 0.5, "tau(xx)");
        assert_rel(tau_word("ss", &r_semi()), 1.0, "tau(ss)");
        assert_rel(tau_word("xs", &r_semi()), 0.0, "tau(xs)");
        assert_rel(tau_word("xsxs", &r_semi()), 0.0, "tau(xsxs)");
        assert_rel(tau_word("xxss", &r_semi()), 0.5, "tau(xxss)");
        assert_rel(tau_word("sxxs", &r_semi()), 0.5, "tau(sxxs)");
        assert_rel(tau_word("xssx", &r_semi()), 0.5, "tau(xssx)");
        assert_rel(tau_word("xxsxs", &r_semi()), 0.0, "tau(xxsxs)");
        assert_rel(tau_word("sxxsxs", &r_semi()), 0.0, "tau(sxxsxs)");
        assert_rel(tau_word("xxxsss", &r_semi()), 0.0, "tau(xxxsss)");
        assert_rel(tau_word("ssxxssxx", &r_semi()), 0.75, "tau(ssxxssxx)");
        assert_rel(tau_word("x", &r_semi()), 0.0, "tau(x)");
    }

    #[test]
    fn golden_tau_word_soft_law() {
        assert_rel(tau_word("xx", &r_soft_law()), 1.2, "tau_soft(xx)");
        assert_rel(tau_word("ss", &r_soft_law()), 1.0, "tau_soft(ss)");
        assert_rel(tau_word("xs", &r_soft_law()), 0.0, "tau_soft(xs)");
        assert_rel(tau_word("xsxs", &r_soft_law()), 0.0, "tau_soft(xsxs)");
        assert_rel(tau_word("xxss", &r_soft_law()), 1.2, "tau_soft(xxss)");
        assert_rel(tau_word("sxxs", &r_soft_law()), 1.2, "tau_soft(sxxs)");
        assert_rel(tau_word("xssx", &r_soft_law()), 1.2, "tau_soft(xssx)");
        assert_rel(tau_word("xxsxs", &r_soft_law()), 0.0, "tau_soft(xxsxs)");
        assert_rel(tau_word("sxxsxs", &r_soft_law()), 0.0, "tau_soft(sxxsxs)");
        assert_rel(tau_word("xxxsss", &r_soft_law()), 0.0, "tau_soft(xxxsss)");
        assert_rel(
            tau_word("ssxxssxx", &r_soft_law()),
            3.32,
            "tau_soft(ssxxssxx)",
        );
        assert_rel(tau_word("x", &r_soft_law()), 0.0, "tau_soft(x)");
    }

    #[test]
    fn golden_expand_xy() {
        let got = expand_xy("xxyx", 0.6);
        assert_eq!(got.len(), 2);
        assert_eq!(got[0].1, "xxxx");
        assert_rel(got[0].0, 1.0, "coeff 0");
        assert_eq!(got[1].1, "xxsx");
        assert_rel(got[1].0, 0.7745966692414834, "coeff 1");
        let got = expand_xy("xs", 0.6);
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].1, "xs");
        assert_rel(got[0].0, 1.0, "coeff 0");
        let got = expand_xy("yyy", 0.25);
        assert_eq!(got.len(), 8);
        assert_eq!(got[0].1, "xxx");
        assert_rel(got[0].0, 1.0, "coeff 0");
        assert_eq!(got[1].1, "sxx");
        assert_rel(got[1].0, 0.5, "coeff 1");
        assert_eq!(got[2].1, "xsx");
        assert_rel(got[2].0, 0.5, "coeff 2");
        assert_eq!(got[3].1, "ssx");
        assert_rel(got[3].0, 0.25, "coeff 3");
        assert_eq!(got[4].1, "xxs");
        assert_rel(got[4].0, 0.5, "coeff 4");
        assert_eq!(got[5].1, "sxs");
        assert_rel(got[5].0, 0.25, "coeff 5");
        assert_eq!(got[6].1, "xss");
        assert_rel(got[6].0, 0.25, "coeff 6");
        assert_eq!(got[7].1, "sss");
        assert_rel(got[7].0, 0.125, "coeff 7");
    }

    #[test]
    fn golden_tau_word_xy() {
        assert_rel(tau_word_xy("yy", 0.6, &r_semi()), 1.1, "tau_xy(yy)");
        assert_rel(tau_word_xy("xy", 0.6, &r_semi()), 0.5, "tau_xy(xy)");
        assert_rel(tau_word_xy("xyy", 0.6, &r_semi()), 0.0, "tau_xy(xyy)");
        assert_rel(tau_word_xy("yxy", 0.6, &r_semi()), 0.0, "tau_xy(yxy)");
        assert_rel(tau_word_xy("yxxyy", 0.6, &r_semi()), 0.0, "tau_xy(yxxyy)");
        assert_rel(
            tau_word_xy("yyyy", 0.6, &r_semi()),
            2.4200000000000004,
            "tau_xy(yyyy)",
        );
        assert_rel(
            tau_word_xy("xy", 0.6, &r_soft_law()),
            1.2,
            "tau_xy_soft(xy)",
        );
        assert_rel(
            tau_word_xy("yyx", 0.6, &r_soft_law()),
            0.0,
            "tau_xy_soft(yyx)",
        );
        assert_rel(
            tau_word_xy("yxxy", 0.6, &r_soft_law()),
            2.6,
            "tau_xy_soft(yxxy)",
        );
    }

    #[test]
    fn golden_h_monomial_coefficients() {
        let out = h_monomial_coefficients(&r_semi(), 2.0 * 0.5_f64.sqrt(), 24, 20, None);
        assert_series(
            &out.h,
            &[
                0.0,
                2.0000000000000004,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ],
            "H semicircle",
        );
        assert_rel(out.phi_star_value, 2.0000000000000004, "phi_star_value");
        assert_rel(out.var, 0.5, "var");
        assert_rel(out.dropped, 0.0, "dropped");
        // truncating h to degree 0 drops the entire Phi* mass
        let out = h_monomial_coefficients(&r_semi(), 2.0 * 0.5_f64.sqrt(), 24, 20, Some(0));
        assert_rel(out.dropped, 2.0000000000000004, "dropped h_deg=0");
        assert_rel(
            out.phi_star_value,
            2.0000000000000004,
            "phi_star_value h_deg=0",
        );
        assert!(out.h.iter().all(|&x| x == 0.0));
        // soft law with h_deg = 8 (the research E6 setting)
        let out = h_monomial_coefficients(&r_soft_law(), HW_SOFT, 20, 20, Some(8));
        // numpy's np.dot sums vectorized; the sequential port matches it to
        // ~1 ulp, which the Gram-Schmidt amplifies to ~1e-12 rel here.
        assert_series_tol(
            &out.h,
            &[
                0.0,
                -5.718658016262539,
                0.0,
                9.902497565612622,
                0.0,
                -4.724240230554863,
                0.0,
                0.7954793628837764,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ],
            1e-11,
            "H soft law",
        );
        assert_rel_tol(
            out.phi_star_value,
            2.5641311427943605,
            1e-11,
            "phi_star_value soft",
        );
        assert_rel(out.var, 1.2, "var soft");
        // dropped = tail Phi* mass from the high-order basis elements,
        // where the np.dot ulp noise is amplified most: 1e-9 tolerance.
        assert_rel_tol(out.dropped, 0.020743298499913864, 1e-9, "dropped soft");
    }

    #[test]
    fn golden_tau_h_times_word() {
        let h = vec![
            0.0,
            2.0000000000000004,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ]; // semicircle h(x) = 2.0000000000000004 * x
        assert_rel(tau_h_times_word(&h, "s", &r_semi()), 0.0, "tau(h*s)");
        assert_rel(tau_h_times_word(&h, "sxs", &r_semi()), 0.0, "tau(h*sxs)");
        assert_rel(
            tau_h_times_word(&h, "xss", &r_semi()),
            1.0000000000000002,
            "tau(h*xss)",
        );
        assert_rel(tau_h_times_word(&h, "ss", &r_semi()), 0.0, "tau(h*ss)");
        let hsyn = vec![0.0, 0.5, -1.25, 0.75, 0.0, 0.1, 0.0, 0.0, -0.05];
        assert_rel(
            tau_h_times_word(&hsyn, "s", &r_soft_law()),
            0.0,
            "tau_syn(s)",
        );
        assert_rel(
            tau_h_times_word(&hsyn, "xss", &r_soft_law()),
            2.3539999999999996,
            "tau_syn(xss)",
        );
    }

    #[test]
    fn golden_a_pair() {
        assert_rel(a_pair("xy", 0.6, &r_semi(), 'x'), 0.0, "A_pair(xy, x)");
        assert_rel(a_pair("xy", 0.6, &r_semi(), 'y'), 0.0, "A_pair(xy, y)");
        assert_rel(a_pair("yy", 0.6, &r_semi(), 'x'), 0.0, "A_pair(yy, x)");
        assert_rel(a_pair("yy", 0.6, &r_semi(), 'y'), 0.0, "A_pair(yy, y)");
        assert_rel(a_pair("xyxy", 0.6, &r_semi(), 'x'), 0.0, "A_pair(xyxy, x)");
        assert_rel(a_pair("xyxy", 0.6, &r_semi(), 'y'), 0.0, "A_pair(xyxy, y)");
        assert_rel(a_pair("yxxy", 0.6, &r_semi(), 'x'), 0.0, "A_pair(yxxy, x)");
        assert_rel(a_pair("yxxy", 0.6, &r_semi(), 'y'), 0.0, "A_pair(yxxy, y)");
        assert_rel(
            a_pair("yxyxy", 0.6, &r_semi(), 'x'),
            0.0,
            "A_pair(yxyxy, x)",
        );
        assert_rel(
            a_pair("yxyxy", 0.6, &r_semi(), 'y'),
            1.25,
            "A_pair(yxyxy, y)",
        );
    }

    #[test]
    fn golden_verify_observation_theorem() {
        // w = 0.25
        let out = verify_observation_theorem(&r_semi(), 2.0 * 0.5_f64.sqrt(), 0.25, 4, 24, None);
        assert_eq!(out.n_words, 22);
        assert_rel(out.res_x, 2.220446049250313e-16, "res_x");
        assert_rel(out.res_y, 0.0, "res_y");
        assert_rel(out.phi_star_x, 2.0000000000000004, "phi_star_x");
        assert_rel(out.var, 0.5, "var");
        assert_rel(out.dropped, 0.0, "dropped");
        assert_rel(out.tau_hs, 0.0, "tau_hs");
        assert_rel(out.tau_eta_x2, 6.000000000000001, "tau_eta_x2");
        assert_rel(out.tau_eta_y2, 4.0, "tau_eta_y2");
        assert_rel(out.phi_pair_direct, 10.0, "phi_pair_direct");
        assert_rel(out.phi_pair_formula, 10.0, "phi_pair_formula");
        let (ref word, dx, dy) = out.worst.unwrap();
        assert_eq!(word.as_str(), "xyy");
        assert_rel(dx, 2.220446049250313e-16, "worst dX");
        assert_rel(dy, 0.0, "worst dY");
        assert!(
            (out.phi_pair_direct - out.phi_pair_formula).abs() < 1e-12,
            "w=0.25: direct {} vs formula {}",
            out.phi_pair_direct,
            out.phi_pair_formula
        );
        // w = 0.6
        let out = verify_observation_theorem(&r_semi(), 2.0 * 0.5_f64.sqrt(), 0.6, 4, 24, None);
        assert_eq!(out.n_words, 22);
        assert_rel(out.res_x, 4.440892098500626e-16, "res_x");
        assert_rel(out.res_y, 0.0, "res_y");
        assert_rel(out.phi_star_x, 2.0000000000000004, "phi_star_x");
        assert_rel(out.var, 0.5, "var");
        assert_rel(out.dropped, 0.0, "dropped");
        assert_rel(out.tau_hs, 0.0, "tau_hs");
        assert_rel(out.tau_eta_x2, 3.666666666666668, "tau_eta_x2");
        assert_rel(out.tau_eta_y2, 1.6666666666666667, "tau_eta_y2");
        assert_rel(out.phi_pair_direct, 5.333333333333335, "phi_pair_direct");
        assert_rel(out.phi_pair_formula, 5.333333333333334, "phi_pair_formula");
        let (ref word, dx, dy) = out.worst.unwrap();
        assert_eq!(word.as_str(), "xyy");
        assert_rel(dx, 4.440892098500626e-16, "worst dX");
        assert_rel(dy, 0.0, "worst dY");
        assert!(
            (out.phi_pair_direct - out.phi_pair_formula).abs() < 1e-12,
            "w=0.6: direct {} vs formula {}",
            out.phi_pair_direct,
            out.phi_pair_formula
        );
        // w = 1.5
        let out = verify_observation_theorem(&r_semi(), 2.0 * 0.5_f64.sqrt(), 1.5, 4, 24, None);
        assert_eq!(out.n_words, 22);
        assert_rel(out.res_x, 2.220446049250313e-16, "res_x");
        assert_rel(out.res_y, 0.0, "res_y");
        assert_rel(out.phi_star_x, 2.0000000000000004, "phi_star_x");
        assert_rel(out.var, 0.5, "var");
        assert_rel(out.dropped, 0.0, "dropped");
        assert_rel(out.tau_hs, 0.0, "tau_hs");
        assert_rel(out.tau_eta_x2, 2.6666666666666674, "tau_eta_x2");
        assert_rel(out.tau_eta_y2, 0.6666666666666666, "tau_eta_y2");
        assert_rel(out.phi_pair_direct, 3.333333333333334, "phi_pair_direct");
        assert_rel(out.phi_pair_formula, 3.333333333333334, "phi_pair_formula");
        let (ref word, dx, dy) = out.worst.unwrap();
        assert_eq!(word.as_str(), "xyy");
        assert_rel(dx, 2.220446049250313e-16, "worst dX");
        assert_rel(dy, 0.0, "worst dY");
        assert!(
            (out.phi_pair_direct - out.phi_pair_formula).abs() < 1e-12,
            "w=1.5: direct {} vs formula {}",
            out.phi_pair_direct,
            out.phi_pair_formula
        );
    }

    #[test]
    fn golden_verify_observation_theorem_soft_law() {
        let out = verify_observation_theorem(&r_soft_law(), HW_SOFT, 0.6, 3, 20, Some(8));
        assert_eq!(out.n_words, 8);
        // res_x/res_y are truncation-noise-level values; the Python
        // test suite only bounds them (max(resX, resY) < 1e-8).
        assert!(out.res_x < 1e-8);
        assert!(out.res_y < 1e-8);
        assert_rel_tol(out.phi_star_x, 2.5641311427943605, 1e-11, "phi_star_x soft");
        assert_rel(out.var, 1.2, "var soft");
        assert_rel_tol(out.dropped, 0.020743298499913864, 1e-9, "dropped soft");
        assert_rel(out.tau_hs, 0.0, "tau_hs soft");
        assert_rel_tol(out.tau_eta_x2, 4.210054510961103, 1e-11, "tau_eta_x2 soft");
        assert_rel_tol(
            out.phi_pair_direct,
            5.87672117762777,
            1e-11,
            "phi_pair_direct soft",
        );
        assert_rel_tol(
            out.phi_pair_formula,
            5.897464476127694,
            1e-11,
            "phi_pair_formula soft",
        );
    }

    #[test]
    fn golden_verify_observation_theorem_default_variant() {
        let out = verify_observation_theorem_default(&r_semi(), 2.0 * 0.5_f64.sqrt(), 0.6, 4);
        assert_rel(out.res_x, 4.440892098500626e-16, "res_x default");
        assert_rel(out.res_y, 0.0, "res_y default");
        assert_rel(out.phi_pair_direct, 5.333333333333335, "direct default");
        assert_eq!(out.n_words, 22);
    }
}
