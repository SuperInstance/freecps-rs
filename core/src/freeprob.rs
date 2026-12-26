//! Free-probability numerics — Rust port of `freecps.freeprob`
//! (Iterations 1-2).
//!
//! ROUTE C (cumulants / power series) — exact moment algebra:
//! `M(z) = 1 + z M(z) R(z M(z))` with `R(w) = sum r_n w^{n-1}`; free
//! additive convolution: cumulants add. S-transforms:
//! `S(z) = (1+z)/z * chi(z)`, `chi = psi^{-1}`; product laws have
//! `S_A * S_B`.
//!
//! Phi* estimator for SYMMETRIC laws (support `[-h, h]`, mean 0):
//! moments from cumulants (no cancellation), A-functional
//! `A_j = sum_{k=0}^{j-1} m_k m_{j-1-k}`, Chebyshev starting basis
//! `T_n(x/h)` -> Gram-Schmidt -> orthonormal `q_n`, and
//! `Phi*(X) = sum_n A(q_n)^2` (partial sums reveal (non)existence).
//!
//! Known anchors reproduced by the tests:
//! * `Phi*(semicircle(v)) = 1/v` (exactly, at every order)
//! * arcsine-centered: `A(p) = p(1/2) - p(-1/2)` is unbounded -> no c.v.
//! * two-point(+-1): Gram degenerates (atomic) -> no c.v.
//! * `S(Bernoulli(p)) = 1/p`; `Bern(p) (x) Bern(q) = Bern(pq)`
//! * `S(MP(lambda)) = 1/(1 + lambda z)`
//!
//! # API-port notes (Python -> Rust)
//!
//! * `S_from_moments` / `moments_from_S` / `boxtimes_S` /
//!   `A_functional_monos` / `G_semicircle` / `G_two_point` are renamed
//!   `s_from_moments` / `moments_from_s` / `boxtimes_s` /
//!   `a_functional_monos` / `g_semicircle` / `g_two_point` (Rust
//!   snake_case; the capital letters are part of the math names).
//! * Series are `&[f64]` slices of ascending coefficients.
//! * `ser_revert` raises `ValueError` in Python; here it (and the
//!   functions built on it) return [`Result<_, FreeProbError>`].
//! * The Python dict returned by `chebyshev_phi_star` becomes the
//!   [`PhiStar`] struct (same keys, snake_case fields: `partial`,
//!   `hcoef`, `Q -> q`, `degenerate`, `D -> d`, `n_ops`).
//! * Python's closure factories `G_semicircle(v)` / `G_two_point(a)`
//!   / `biane_compose(G_mu, w)` return `impl Fn(Complex) -> Complex`
//!   here (same shape as Python); `density_curve` evaluates any
//!   such `G` on a real grid.

use std::fmt;

pub use crate::complex::Complex;

// ======================================================================
// power-series machinery
// ======================================================================

/// Error type for the series operations that can fail.
///
/// Python raises `ValueError` from `ser_revert` when the constant term
/// is nonzero or the linear coefficient vanishes; Rust returns this
/// error instead (and a too-short series is reported as an error rather
/// than Python's `IndexError`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FreeProbError {
    /// The series has fewer than 2 coefficients (`b[0]`, `b[1]` needed).
    SeriesTooShort {
        /// Length of the offending series.
        len: usize,
    },
    /// `b[0]` is not ~0 or `b[1]` is ~0, so the series is not
    /// invertible (S-transforms require a nonzero first moment).
    SeriesNotInvertible {
        /// The offending constant term `b[0]`.
        b0: f64,
        /// The offending linear term `b[1]`.
        b1: f64,
    },
}

impl fmt::Display for FreeProbError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SeriesTooShort { len } => {
                write!(f, "ser_revert: needs >= 2 coefficients, got {len}")
            }
            Self::SeriesNotInvertible { b0, b1 } => write!(
                f,
                "ser_revert: needs b[0]=0 and b[1]!=0 (S-transforms \
                 require a nonzero first moment); got b[0]={b0}, b[1]={b1}"
            ),
        }
    }
}

impl std::error::Error for FreeProbError {}

/// Cauchy product of two power series truncated at order `d`
/// (`out[n] = sum_{i+j=n} a[i] b[j]`, `n <= d`).
///
/// Mirrors Python `ser_mul(a, b, D)` including the iteration order, so
/// results match bitwise.
pub fn ser_mul(a: &[f64], b: &[f64], d: usize) -> Vec<f64> {
    let mut out = vec![0.0; d + 1];
    for i in 0..a.len().min(d + 1) {
        let hi = b.len().min(d + 1 - i);
        if hi == 0 {
            break;
        }
        // out[i..i+hi] += a[i] * b[..hi]
        for t in 0..hi {
            out[i + t] += a[i] * b[t];
        }
    }
    out
}

/// Composition `a(b(z))` with `b[0] = 0`, by Horner's scheme,
/// truncated at order `d`.
///
/// `a` must be non-empty (Python IndexErrors on `a[-1]` for an empty
/// series; here the slice access panics with the same effect).
pub fn ser_compose(a: &[f64], b: &[f64], d: usize) -> Vec<f64> {
    // K = min(len(a) - 1, D); the loop runs k = K-1 .. 0.
    let k_len = a.len() - 1; // empty `a` underflows and panics, as in Python
    let kk = k_len.min(d);
    let mut acc = vec![0.0; d + 1];
    acc[0] = a[kk];
    let mut k = kk;
    while k > 0 {
        k -= 1;
        acc = ser_mul(b, &acc, d);
        acc[0] += a[k];
    }
    acc
}

/// Reversion (compositional inverse) of a power series `b` with
/// `b[0] = 0` and `b[1] != 0`, truncated at order `d`: `chi = b^{-1}`.
///
/// Fails with [`FreeProbError::SeriesNotInvertible`] when
/// `|b[0]| > 1e-14` or `|b[1]| < 1e-14` (the Python `ValueError`).
pub fn ser_revert(b: &[f64], d: usize) -> Result<Vec<f64>, FreeProbError> {
    if b.len() < 2 {
        return Err(FreeProbError::SeriesTooShort { len: b.len() });
    }
    if b[0].abs() > 1e-14 || b[1].abs() < 1e-14 {
        return Err(FreeProbError::SeriesNotInvertible { b0: b[0], b1: b[1] });
    }
    let mut chi = vec![0.0; d + 1];
    chi[1] = 1.0 / b[1];
    for n in 2..=d {
        let comp = ser_compose(&chi, b, d);
        // Python computes b[1] ** n through libm pow; powf matches that.
        chi[n] = -comp[n] / b[1].powf(n as f64);
    }
    Ok(chi)
}

/// Moments from free cumulants via the fixed point of
/// `M(z) = 1 + z M(z) R(z M(z))`, where `r` is ORDER-indexed
/// (`r[n] = r_n`, `r[0]` ignored).
///
/// Iterates at most `4*D + 10` times and stops when the update is
/// within `1e-14` absolute per coefficient (the Python `allclose`
/// criterion with `rtol=0`).
pub fn moments_from_cumulants(r: &[f64], d: usize) -> Vec<f64> {
    // R[n-1] = r[n] for n in 1..min(len(r), D+2) (so R[0] = r[1], ...).
    let mut r_ser = vec![0.0; d + 1];
    let nmax = r.len().min(d + 2);
    if nmax >= 1 {
        r_ser[..nmax - 1].copy_from_slice(&r[1..nmax]);
    }
    let mut m = vec![1.0; d + 1];
    let mut zser = vec![0.0; d + 1];
    zser[1] = 1.0;
    for _ in 0..(4 * d + 10) {
        let zm = ser_mul(&zser, &m, d);
        let mr = ser_compose(&r_ser, &zm, d);
        let prod = ser_mul(&m, &mr, d);
        let mut new_m = vec![1.0; d + 1];
        new_m[1..].copy_from_slice(&prod[..d]);
        // np.allclose(newM, M, atol=1e-14, rtol=0)
        if new_m.iter().zip(&m).all(|(&a, &b)| (a - b).abs() <= 1e-14) {
            return new_m;
        }
        m = new_m;
    }
    m
}

/// Free cumulants from moments by inverting the moment recursion:
/// `R(zM(z)) = (M-1)/(zM)`, then revert `w = zM(z)`.
///
/// `r` is ORDER-indexed (`r[n] = r_n`, `r[0] = 0`).
/// Fails exactly when the reversion of `zM` fails (see [`ser_revert`]).
pub fn cumulants_from_moments(m: &[f64], d: usize) -> Result<Vec<f64>, FreeProbError> {
    // M padded/truncated to D+2 coefficients.
    let mut big_m = vec![0.0; d + 2];
    let ncopy = m.len().min(d + 2);
    big_m[..ncopy].copy_from_slice(&m[..ncopy]);
    // num = (M - 1)/z coefficients: num[i] = M[i+1].
    let mut num = vec![0.0; d + 1];
    num.copy_from_slice(&big_m[1..d + 2]);
    // F = (M-1)/(zM): F[i] = num[i] - sum_{j=1..i} M[j] F[i-j].
    let mut f = vec![0.0; d + 1];
    for i in 0..=d {
        let mut acc = num[i];
        for j in 1..=i {
            acc -= big_m[j] * f[i - j];
        }
        f[i] = acc;
    }
    let mut zser = vec![0.0; d + 1];
    zser[1] = 1.0;
    let zm = ser_mul(&zser, &big_m[..d + 1], d);
    let chi = ser_revert(&zm, d)?;
    let r_comp = ser_compose(&f, &chi, d);
    let mut r = vec![0.0; d + 1];
    r[1..].copy_from_slice(&r_comp[..d]);
    Ok(r)
}

/// A-functional on monomials:
/// `A_j = sum_{k=0}^{j-1} m_k m_{j-1-k}` (`A_0 = 0`), for `j <= d`.
///
/// `m` must have at least `d` entries (numpy's `dot` raises on shorter
/// input; here the slice access panics).
pub fn a_functional_monos(m: &[f64], d: usize) -> Vec<f64> {
    let mut a = vec![0.0; d + 1];
    for j in 1..=d {
        // A[j] = dot(m[:j], m[j-1::-1])
        let mut s = 0.0;
        for k in 0..j {
            s += m[k] * m[j - 1 - k];
        }
        a[j] = s;
    }
    a
}

// ======================================================================
// Phi* estimator for symmetric laws
// ======================================================================

/// Result of [`chebyshev_phi_star`] (the Python function returns a dict
/// with these keys; `Q` becomes `q` and `D` becomes `d` in Rust).
#[derive(Debug, Clone)]
pub struct PhiStar {
    /// Phi* partial sums: `partial[n] = sum_{k<=n} A(q_k)^2`.
    pub partial: Vec<f64>,
    /// A-functional on the orthonormal basis: `hcoef[n] = A(q_n)`.
    pub hcoef: Vec<f64>,
    /// Orthonormalized basis vectors (ascending monomial coefficients).
    pub q: Vec<Vec<f64>>,
    /// True when Gram-Schmidt hit a degenerate Hankel form (atomic
    /// law, e.g. two-point at +-1).
    pub degenerate: bool,
    /// Series order used.
    pub d: usize,
    /// Number of orthonormal basis elements produced (`= q.len()`).
    pub n_ops: usize,
}

/// `z * p(z)`, i.e. the series shifted right by one (Python
/// `_shift_mul`).
fn shift_mul(a: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; a.len() + 1];
    out[1..].copy_from_slice(a);
    out
}

/// Hankel-form inner product `<p, q>_m = sum_{i,j} p_i q_j m_{i+j}`
/// (Python `_inner`; its unused `D` parameter is dropped, and terms
/// below `1e-300` in magnitude are skipped as in Python).
fn inner(p: &[f64], q: &[f64], ms: &[f64]) -> f64 {
    let mut s = 0.0;
    for i in 0..p.len() {
        if p[i].abs() < 1e-300 {
            continue;
        }
        for j in 0..q.len() {
            if q[j].abs() < 1e-300 {
                continue;
            }
            s += p[i] * q[j] * ms[i + j];
        }
    }
    s
}

/// Phi* partial sums for a symmetric law with moments `m` (`m[0] = 1`).
///
/// Basis: Chebyshev polynomials `T_n(x/halfwidth)` (well conditioned on
/// the support window), two Gram-Schmidt sweeps against the current
/// basis w.r.t. the Hankel form, then
/// `Phi*_d = sum_{n<=d} A(q_n)^2`.
///
/// `ms` (the moment vector) must be long enough for `m_{i+j}` up to
/// `2d` (as in Python, where the caller passes moments of order `2D`).
///
/// The Python parameter `n_init` is unused in the original
/// implementation and is therefore not ported.
pub fn chebyshev_phi_star(m: &[f64], halfwidth: f64, d: usize) -> PhiStar {
    let h = halfwidth;
    // Chebyshev basis in x (ascending coefficients), support-scaled.
    let mut t: Vec<Vec<f64>> = Vec::with_capacity(d + 1);
    let mut t0 = vec![0.0; d + 1];
    t0[0] = 1.0;
    let mut t1 = vec![0.0; d + 1];
    t1[1] = 1.0 / h;
    t.push(t0);
    t.push(t1);
    for n in 2..=d {
        // T[n] = 2 * shift(T[n-1])[:D+1] / h - T[n-2]
        let shifted = shift_mul(&t[n - 1]);
        let mut tn = vec![0.0; d + 1];
        tn[0] = 2.0 * 0.0 / h - t[n - 2][0]; // shifted[0] == 0.0
        for k in 1..=d {
            tn[k] = 2.0 * shifted[k] / h - t[n - 2][k];
        }
        t.push(tn);
    }
    let a = a_functional_monos(m, d);
    // Two-pass classical Gram-Schmidt w.r.t. the Hankel form.
    let mut q: Vec<Vec<f64>> = Vec::new();
    let mut degenerate = false;
    for tn in t.iter().take(d + 1) {
        let mut v = tn.clone();
        for _ in 0..2 {
            for qv in &q {
                let coef = inner(&v, qv, m);
                for idx in 0..v.len() {
                    v[idx] -= coef * qv[idx];
                }
            }
        }
        let nrm2 = inner(&v, &v, m);
        if nrm2 < 1e-13 {
            degenerate = true;
            break;
        }
        let sq = nrm2.sqrt();
        let qn: Vec<f64> = v.iter().map(|&x| x / sq).collect();
        q.push(qn);
    }
    let nq = q.len();
    let mut partial = vec![0.0; nq];
    let mut hcoef = vec![0.0; nq];
    for (n, qv) in q.iter().enumerate() {
        let mut aq = 0.0;
        let jmax = qv.len().min(a.len());
        for j in 1..jmax {
            aq += qv[j] * a[j];
        }
        hcoef[n] = aq;
        let prev = if n > 0 { partial[n - 1] } else { 0.0 };
        partial[n] = prev + aq * aq;
    }
    PhiStar {
        partial,
        hcoef,
        q,
        degenerate,
        d,
        n_ops: nq,
    }
}

/// Free score function `h(x) = sum_n A(q_n) q_n(x)` evaluated on the
/// real grid `xs` (by Horner per point, in the same accumulation order
/// as Python's vectorized loop).
pub fn h_curve_from_phi(phi: &PhiStar, xs: &[f64]) -> Vec<f64> {
    let mut h = vec![0.0; xs.len()];
    for (n, qv) in phi.q.iter().enumerate() {
        let coef = phi.hcoef[n];
        for (idx, &x) in xs.iter().enumerate() {
            let mut val = 0.0;
            for k in (0..qv.len()).rev() {
                val = val * x + qv[k];
            }
            h[idx] += coef * val;
        }
    }
    h
}

// ======================================================================
// laws (symmetric ones with analytic support halfwidths)
// ======================================================================

/// Free cumulants of the semicircle with variance `v`
/// (`r[2] = v`, everything else 0). For `d < 2` the Python original
/// raises IndexError; this port returns the all-zero series instead.
pub fn semicircle_cumulants(v: f64, d: usize) -> Vec<f64> {
    let mut r = vec![0.0; d + 1];
    if d >= 2 {
        r[2] = v;
    }
    r
}

/// Support halfwidth of the two-point law on `{-a, +a}`.
pub fn two_point_halfwidth(a: f64) -> f64 {
    a
}

/// Moments of the two-point law on `{-a, +a}` with equal weights:
/// `m_{2n} = a^{2n}`, odd moments 0.
pub fn two_point_moments(a: f64, d: usize) -> Vec<f64> {
    let mut m = vec![0.0; d + 1];
    m[0] = 1.0;
    let mut n = 2;
    while n <= d {
        m[n] = a.powf(n as f64);
        n += 2;
    }
    m
}

/// Moments of the arcsine law on `(-c, c)`:
/// `mu_{2n} = C(2n,n) (c^2/4)^n`, odd moments 0.
///
/// CENTRAL binomial coefficients — NOT Catalan; Catalan gives the
/// semicircle.
pub fn arcsine_centered_moments(c: f64, d: usize) -> Vec<f64> {
    let mut m = vec![0.0; d + 1];
    m[0] = 1.0;
    let cc = c * c / 4.0;
    let mut binom = 1.0;
    for k in 1..=(d / 2) {
        // C(2k, k) recurrence; the Python guard 2k <= D is always
        // true for k <= D//2, so it is not repeated here.
        binom = binom * (4.0 * k as f64 - 2.0) / k as f64;
        m[2 * k] = binom * cc.powf(k as f64);
    }
    m
}

/// Moments of the semicircle law with variance `v`:
/// `m_{2n} = Catalan_n * v^n`, odd moments 0.
pub fn law_semicircle_moments(v: f64, d: usize) -> Vec<f64> {
    let mut m = vec![0.0; d + 1];
    m[0] = 1.0;
    let mut c = 1.0;
    for k in 1..=(d / 2) {
        // Catalan recurrence; the Python guard 2k <= D is always true
        // for k <= D//2.
        c = c * (4.0 * k as f64 - 2.0) / (k as f64 + 1.0);
        m[2 * k] = c * v.powf(k as f64);
    }
    m
}

/// Free additive convolution: cumulants add. Takes any number of
/// cumulant series (Python's variadic `*rs`) and returns the sum
/// truncated to the longest input.
///
/// Panics when `rs` is empty (Python's `max()` raises ValueError).
pub fn boxplus_cumulants(rs: &[&[f64]]) -> Vec<f64> {
    let d = rs
        .iter()
        .map(|r| r.len())
        .max()
        .expect("boxplus_cumulants: at least one cumulant series is required")
        - 1;
    let mut out = vec![0.0; d + 1];
    for r in rs {
        for t in 0..r.len() {
            out[t] += r[t];
        }
    }
    out
}

/// Marchenko-Pastur-type cumulants: `r_n = lam * alpha^{n-1}` for
/// `n >= 1`. With the default `alpha = 1.0` this is the freecps MP
/// convention `r_n = lam` (mean `m_1 = lam`, atom `1 - lam` at 0 for
/// `lam < 1`).
pub fn mp_cumulants(lam: f64, d: usize, alpha: f64) -> Vec<f64> {
    let mut r = vec![0.0; d + 1];
    for (n, rn) in r.iter_mut().enumerate() {
        if n >= 1 {
            *rn = lam * alpha.powf((n - 1) as f64);
        }
    }
    r
}

/// [`mp_cumulants`] with the Python default `alpha = 1.0`
/// (the heavily used two-argument form).
pub fn mp_cumulants_default(lam: f64, d: usize) -> Vec<f64> {
    mp_cumulants(lam, d, 1.0)
}

// ======================================================================
// S-transform machinery
// ======================================================================

/// S-transform series from moments:
/// `S(z) = (1+z)/z * chi(z)` with `chi = psi^{-1}`,
/// `psi(z) = sum_{n>=1} m_n z^n`.
///
/// Fails when `m[1]` vanishes (`psi` is not invertible): symmetric laws
/// have no S-transform on this route (the Python `ValueError`).
pub fn s_from_moments(m: &[f64], d: usize) -> Result<Vec<f64>, FreeProbError> {
    let mut psi = vec![0.0; d + 2];
    let n = (d + 2).min(m.len());
    psi[1..n].copy_from_slice(&m[1..n]);
    let chi = ser_revert(&psi, d + 1)?;
    let mut s = vec![0.0; d + 1];
    for k in 0..=d {
        // Python guards chi[k+1] with `k+1 <= D+1`, which always holds
        // because chi has length D+2.
        s[k] = chi[k + 1] + chi[k];
    }
    Ok(s)
}

/// Moments from an S-transform series: inverts
/// `psi(z) (1 + psi) = z S(psi)`.
///
/// `s` must have at least `d + 1` entries (numpy raises a broadcast
/// error otherwise; the slice access panics here).
pub fn moments_from_s(s: &[f64], d: usize) -> Result<Vec<f64>, FreeProbError> {
    let mut inv = vec![0.0; d + 2];
    for (k, v) in inv.iter_mut().enumerate() {
        *v = if k % 2 == 0 { 1.0 } else { -1.0 }; // (-1.0) ** k
    }
    let mut zs = vec![0.0; d + 2];
    zs[1..d + 2].copy_from_slice(&s[..d + 1]);
    let w = ser_mul(&zs, &inv, d + 1);
    let psi = ser_revert(&w, d + 1)?;
    let mut m = vec![0.0; d + 1];
    m[0] = 1.0;
    m[1..=d].copy_from_slice(&psi[1..=d]);
    Ok(m)
}

/// Multiplicative free convolution: S-transforms multiply as POWER
/// SERIES (Cauchy product), not elementwise.
pub fn boxtimes_s(s1: &[f64], s2: &[f64], d: usize) -> Vec<f64> {
    ser_mul(s1, s2, d)
}

// ======================================================================
// Cauchy transforms & Biane subordination (for density curves only)
// ======================================================================

/// `sqrt(z^2 - c)` with the branch ~ `+z` at infinity (the correct
/// Stieltjes boundary values from the upper half plane). Python
/// `_sqrt_zbranch`.
fn sqrt_zbranch(z: Complex, c: f64) -> Complex {
    let mut s = (z * z - Complex::new(c, 0.0)).sqrt();
    // Keep the branch with s ~ +z at infinity: flip when
    // Re(conj(z) * s) < 0.
    if (z.conj() * s).re < 0.0 {
        s = -s;
    }
    s
}

/// Cauchy transform of the semicircle with variance `v`, as a
/// function: `G(z) = (z - sqrt(z^2 - 4v)) / (2v)`.
///
/// Example (Stieltjes transform at `z = i/2` for `v = 1/2`):
/// ```
/// use freecps_core::freeprob::{g_semicircle, Complex};
/// let g = g_semicircle(0.5);
/// let val = g(Complex::new(0.0, 0.5));
/// assert_eq!(val.im, -1.0);
/// ```
pub fn g_semicircle(v: f64) -> impl Fn(Complex) -> Complex {
    move |z| (z - sqrt_zbranch(z, 4.0 * v)) / (2.0 * v)
}

/// Cauchy transform of the two-point law on `{-a, +a}` with equal
/// weights: `G(z) = z / (z^2 - a^2)`.
pub fn g_two_point(a: f64) -> impl Fn(Complex) -> Complex {
    move |z| z / (z * z - Complex::new(a * a, 0.0))
}

/// Cauchy transform of `mu boxplus semicircle(w)` via Biane's
/// subordination fixed point:
/// `G(z) = G_mu(z - w G(z))`, damped by averaging
/// (`0.5 g + 0.5 G_mu(z - w g)`) for up to 800 iterations, stopping
/// when successive iterates agree to `1e-15`.
pub fn biane_compose<G>(g_mu: G, w: f64) -> impl Fn(Complex) -> Complex
where
    G: Fn(Complex) -> Complex,
{
    move |z| {
        let mut g = g_mu(z);
        for _ in 0..800 {
            let arg = z - g * w;
            let gg = g_mu(arg);
            // gnew = 0.5*g + 0.5*G_mu(z - w*g)
            let gnew = Complex::new(0.5 * g.re + 0.5 * gg.re, 0.5 * g.im + 0.5 * gg.im);
            if (gnew - g).abs() < 1e-15 {
                return gnew;
            }
            g = gnew;
        }
        g
    }
}

/// Density curve from a Cauchy transform: evaluates `G` at
/// `z = x + i*eps` and returns `max(-Im G(z) / pi, 0)` per point.
///
/// NaN imaginary parts propagate (as with `np.maximum`), so a NaN
/// stays NaN rather than being clamped to 0.
pub fn density_curve<G>(g: G, xs: &[f64], eps: f64) -> Vec<f64>
where
    G: Fn(Complex) -> Complex,
{
    xs.iter()
        .map(|&x| {
            let gz = g(Complex::new(x, eps));
            let v = -gz.im / std::f64::consts::PI;
            if v.is_nan() { v } else { v.max(0.0) }
        })
        .collect()
}

// ==== TESTS: everything below is generated by scripts/gen_rust_goldens.py ====

#[cfg(test)]
mod tests {
    // pasted golden values may coincide with constants like SQRT_2
    #![allow(clippy::approx_constant)]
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

    fn assert_cx(got: Complex, want: (f64, f64), what: &str) {
        assert_rel(got.re, want.0, &format!("{what}.re"));
        assert_rel(got.im, want.1, &format!("{what}.im"));
    }

    // Machine anchors -------------------------------------------------

    /// Phi*(S(0.5)) = 1/v = 2.0 exactly, at every order (machine anchor).
    #[test]
    fn anchor_phi_star_semicircle_half() {
        for d in [24usize, 40, 60] {
            let m = law_semicircle_moments(0.5, 2 * d);
            let ph = chebyshev_phi_star(&m, 2.0 * 0.5_f64.sqrt(), d);
            let val = ph.partial[ph.partial.len() - 1];
            assert!(
                (val - 2.0).abs() < 1e-15,
                "Phi*(S(0.5)) = {val:e} at D={d} (want 2, err {:.3e} > 1e-15)",
                (val - 2.0).abs()
            );
        }
        // Same anchor through the cumulant route (moments from cumulants).
        let m = moments_from_cumulants(&semicircle_cumulants(0.5, 50), 50);
        let ph = chebyshev_phi_star(&m, 2.0 * 0.5_f64.sqrt(), 24);
        let val = ph.partial[ph.partial.len() - 1];
        assert!(
            (val - 2.0).abs() < 1e-15,
            "cumulant route: Phi*(S(0.5)) = {val:e} (err {:.3e})",
            (val - 2.0).abs()
        );
    }

    /// S-transform of mean-1 MP(0.5) (r_n = 0.5^(n-1)) is 1/(1+0.5z).
    #[test]
    fn anchor_s_transform_mp() {
        let d = 30;
        let r = mp_cumulants(1.0, d, 0.5); // r_n = 0.5^(n-1)
        let m = moments_from_cumulants(&r, d);
        let s = s_from_moments(&m, d - 2).unwrap();
        for (k, &sk) in s.iter().enumerate().take(11) {
            let want = if k % 2 == 0 {
                0.5_f64.powi(k as i32)
            } else {
                -0.5_f64.powi(k as i32)
            };
            assert_rel(sk, want, &format!("S(MP(0.5))[{k}]"));
        }
        assert!((s[0] - 1.0).abs() < 1e-15 && (s[1] + 0.5).abs() < 1e-15);
    }

    /// two-point(+-1) is atomic: Gram-Schmidt degenerates.
    #[test]
    fn anchor_two_point_degenerate() {
        let ph = chebyshev_phi_star(&two_point_moments(1.0, 48), 1.0, 24);
        assert!(ph.degenerate);
        assert_eq!(ph.n_ops, 2);
    }

    /// Round trips: cumulants <-> moments, moments <-> S (series precision).
    #[test]
    fn anchor_round_trips() {
        // MP(0.5) freecps convention (r_n = 0.5) through moments.
        let r = mp_cumulants_default(0.5, 40);
        let m = moments_from_cumulants(&r, 40);
        let r2 = cumulants_from_moments(&m, 40).unwrap();
        assert_series(&r2[..16], &r[..16], "cumulant round trip (MP)");
        // Two-block law through the S-transform.
        let mut mb = vec![2.5_f64; 31];
        mb[0] = 1.0;
        for (n, v) in mb.iter_mut().enumerate() {
            if n >= 1 {
                *v = 0.5 + 0.5 * 2.5_f64.powf(n as f64);
            }
        }
        let s = s_from_moments(&mb, 30).unwrap();
        let m2 = moments_from_s(&s, 30).unwrap();
        assert_series(&m2[..16], &mb[..16], "S round trip (two-block)");
    }

    /// Bernoulli(0.5) (x) Bernoulli(0.5) = Bernoulli(0.25) via S-transforms
    /// (the free-compression anchor of the Python self-test; the
    /// S-route is exact here, Python's self-test also sees rtol 0).
    #[test]
    fn anchor_bernoulli_boxtimes() {
        let d = 20;
        let ma = moments_from_cumulants(&mp_cumulants(1.0, d, 0.5), d);
        let mut mb = vec![0.5_f64; d + 1];
        mb[0] = 1.0;
        let s_prod = boxtimes_s(
            &s_from_moments(&ma, d).unwrap(),
            &s_from_moments(&mb, d).unwrap(),
            d,
        );
        let mp = moments_from_s(&s_prod, d).unwrap();
        // ground truth: (1-q) d0 + q MP(q*lam), q = lam = 0.5:
        // moments m_k = q * nu_k with nu the mean-1 MP(0.25) law
        let nu = moments_from_cumulants(&mp_cumulants(1.0, d, 0.25), d);
        for k in 1..=8 {
            assert_rel(mp[k], 0.5 * nu[k], &format!("compression m[{k}]"));
        }
    }

    // Golden vectors (generated from the Python reference) ------------
    #[test]
    fn golden_ser_mul() {
        let a1 = vec![1.0, -0.5, 0.25, -0.125, 0.0625, -0.03125];
        let b1 = vec![0.0, 1.0, 0.5, 0.25];
        let got = ser_mul(&a1, &b1, 8);
        let want = vec![
            0.0, 1.0, 0.0, 0.25, -0.125, 0.0625, -0.03125, 0.0, -0.0078125,
        ];
        assert_series(&got, &want, "ser_mul case 1");
        let a2 = vec![0.75, 1.5, -2.25, 3.0, 0.5];
        let b2 = vec![0.0, 0.1, 0.02, -0.003, 0.0001, 5e-05, -3e-05];
        let got = ser_mul(&a2, &b2, 6);
        let want = vec![
            0.0,
            0.07500000000000001,
            0.16500000000000004,
            -0.19725,
            0.25057500000000005,
            0.1169375,
            0.0008274999999999984,
        ];
        assert_series(&got, &want, "ser_mul case 2");
    }

    #[test]
    fn golden_ser_compose() {
        let a = vec![1.0, 0.5, -0.25, 0.125];
        let b = vec![0.0, 2.0, -1.0, 0.5];
        let got = ser_compose(&a, &b, 6);
        let want = vec![1.0, 1.0, -1.5, 2.25, -2.25, 1.75, -0.9375];
        assert_series(&got, &want, "ser_compose case 1");
        let got = ser_compose(&a, &b, 2);
        let want = vec![1.0, 1.0, -1.5];
        assert_series(&got, &want, "ser_compose case 2 (D=2)");
        let a2 = vec![1.5, -0.5];
        let got = ser_compose(&a2, &b, 5);
        let want = vec![1.5, -1.0, 0.5, -0.25, 0.0, 0.0];
        assert_series(&got, &want, "ser_compose case 3 (short a)");
    }

    #[test]
    fn golden_ser_revert() {
        let b = vec![0.0, 1.0, 0.5, 0.25, 0.125];
        let got = ser_revert(&b, 8).unwrap();
        let want = vec![
            0.0, 1.0, -0.5, 0.25, -0.125, 0.125, -0.21875, 0.34375, -0.4453125,
        ];
        assert_series(&got, &want, "ser_revert");
        // b[0] not ~0 -> not invertible
        let bad = [1e-9, 1.0, 0.5];
        assert!(matches!(
            ser_revert(&bad, 4),
            Err(FreeProbError::SeriesNotInvertible { .. })
        ));
        // b[1] ~ 0 -> not invertible
        let bad = [0.0, 1e-15, 1.0];
        assert!(matches!(
            ser_revert(&bad, 4),
            Err(FreeProbError::SeriesNotInvertible { .. })
        ));
        // fewer than 2 coefficients
        assert!(matches!(
            ser_revert(&[0.0], 4),
            Err(FreeProbError::SeriesTooShort { len: 1 })
        ));
    }

    #[test]
    fn golden_moments_from_cumulants() {
        // semicircle v=0.5 (Catalan moments)
        let got = moments_from_cumulants(&semicircle_cumulants(0.5, 40), 40);
        let want = vec![
            1.0, 0.0, 0.5, 0.0, 0.5, 0.0, 0.625, 0.0, 0.875, 0.0, 1.3125, 0.0, 2.0625, 0.0,
            3.3515625, 0.0, 5.5859375,
        ];
        assert_series(&got[..17], &want, "moments semicircle [0..17)");
        let want = vec![6260.033054351807];
        assert_series(&got[40..41], &want, "moments semicircle m40");
        // mean-1 MP(0.5): r_n = 0.5^(n-1)
        let r = vec![
            0.0,
            1.0,
            0.5,
            0.25,
            0.125,
            0.0625,
            0.03125,
            0.015625,
            0.0078125,
            0.00390625,
            0.001953125,
            0.0009765625,
            0.00048828125,
            0.000244140625,
            0.0001220703125,
            6.103515625e-05,
            3.0517578125e-05,
            1.52587890625e-05,
            7.62939453125e-06,
            3.814697265625e-06,
            1.9073486328125e-06,
            9.5367431640625e-07,
            4.76837158203125e-07,
            2.384185791015625e-07,
            1.1920928955078125e-07,
            5.960464477539063e-08,
            2.9802322387695312e-08,
            1.4901161193847656e-08,
            7.450580596923828e-09,
            3.725290298461914e-09,
            1.862645149230957e-09,
        ];
        let got = moments_from_cumulants(&r, 30);
        let want = vec![
            1.0,
            1.0,
            1.5,
            2.75,
            5.625,
            12.3125,
            28.21875,
            66.859375,
            162.4453125,
            402.53515625,
            1013.396484375,
            2584.6904296875,
            6664.48681640625,
        ];
        assert_series(&got[..13], &want, "moments MP(0.5)");
        // multi-law: two_point(+-1) boxplus S(0.6) (heat flow)
        let r2 = cumulants_from_moments(&two_point_moments(1.0, 34), 34).unwrap();
        let r_heat = boxplus_cumulants(&[&r2[..25], &semicircle_cumulants(0.6, 24)]);
        let want = vec![
            0.0, 0.0, 1.6, 0.0, -1.0, 0.0, 2.0, 0.0, -5.0, 0.0, 14.0, 0.0, -42.0, 0.0, 132.0, 0.0,
            -429.0, 0.0, 1430.0, 0.0, -4862.0, 0.0, 16796.0, 0.0, -58786.0,
        ];
        assert_series(&r_heat, &want, "heat-law cumulants");
        let got = moments_from_cumulants(&r_heat, 48);
        let want = vec![
            1.0,
            0.0,
            1.6,
            0.0,
            4.120000000000001,
            0.0,
            12.880000000000006,
            0.0,
            44.67040000000003,
            0.0,
            165.28192000000013,
            0.0,
            639.2005120000006,
        ];
        assert_series(&got[..13], &want, "moments heat law");
    }

    #[test]
    fn golden_cumulants_from_moments() {
        let got = cumulants_from_moments(&two_point_moments(1.0, 34), 34).unwrap();
        let want = vec![
            0.0, 0.0, 1.0, 0.0, -1.0, 0.0, 2.0, 0.0, -5.0, 0.0, 14.0, 0.0, -42.0,
        ];
        assert_series(&got[..13], &want, "cumulants two_point");
        let got = cumulants_from_moments(&arcsine_centered_moments(0.5, 34), 34).unwrap();
        let want = vec![
            0.0,
            0.0,
            0.125,
            0.0,
            -0.0078125,
            0.0,
            0.0009765625,
            0.0,
            -0.000152587890625,
            0.0,
            2.6702880859375e-05,
            0.0,
            -5.0067901611328125e-06,
        ];
        assert_series(&got[..13], &want, "cumulants arcsine");
        // MP round trip through moments (also an anchor, checked at 1e-12)
        let got = cumulants_from_moments(
            &moments_from_cumulants(&mp_cumulants_default(0.5, 30), 30),
            30,
        )
        .unwrap();
        let want = vec![
            0.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5,
        ];
        assert_series(&got[..13], &want, "cumulants MP round trip");
    }

    #[test]
    fn golden_a_functional_monos() {
        let got = a_functional_monos(&law_semicircle_moments(0.5, 48), 24);
        let want = vec![
            0.0,
            1.0,
            0.0,
            1.0,
            0.0,
            1.25,
            0.0,
            1.75,
            0.0,
            2.625,
            0.0,
            4.125,
            0.0,
            6.703125,
            0.0,
            11.171875,
            0.0,
            18.9921875,
            0.0,
            32.8046875,
            0.0,
            57.408203125,
            0.0,
            101.568359375,
            0.0,
        ];
        assert_series(&got, &want, "A monomials semicircle v=0.5");
        let got = a_functional_monos(
            &moments_from_cumulants(&mp_cumulants_default(0.7, 20), 20),
            20,
        );
        let want = vec![
            0.0,
            1.0,
            1.4,
            2.87,
            6.691999999999999,
            16.8105,
            44.352419999999995,
            121.175943,
            339.84092239999995,
            972.6852524899999,
            2829.7227784699994,
            8342.750917183897,
            24871.818926415155,
            74851.26232267206,
            227092.35642472724,
            693828.4976394122,
            2132894.538594145,
            6592379.745613793,
            20474362.39520423,
            63863771.277200185,
            199980739.66773283,
        ];
        assert_series(&got, &want, "A monomials MP(0.7)");
    }

    #[test]
    fn golden_chebyshev_phi_star_semicircle() {
        let ph = chebyshev_phi_star(&law_semicircle_moments(0.5, 48), 2.0 * 0.5_f64.sqrt(), 24);
        assert_eq!(ph.d, 24);
        assert!(!ph.degenerate);
        assert_eq!(ph.n_ops, 25);
        assert_series(
            &ph.partial,
            &[
                0.0,
                2.0000000000000004,
                2.0000000000000004,
                2.0000000000000004,
                2.0000000000000004,
                2.0000000000000004,
                2.0000000000000004,
                2.0000000000000004,
                2.0000000000000004,
                2.0000000000000004,
                2.0000000000000004,
                2.0000000000000004,
                2.0000000000000004,
                2.0000000000000004,
                2.0000000000000004,
                2.0000000000000004,
                2.0000000000000004,
                2.0000000000000004,
                2.0000000000000004,
                2.0000000000000004,
                2.0000000000000004,
                2.0000000000000004,
                2.0000000000000004,
                2.0000000000000004,
                2.0000000000000004,
            ],
            "Phi* partials",
        );
        assert_series(
            &ph.hcoef,
            &[
                0.0,
                1.4142135623730951,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                3.552713678800501e-15,
                0.0,
                1.4210854715202004e-14,
                0.0,
                1.1368683772161603e-13,
                0.0,
                3.410605131648481e-13,
                0.0,
                -2.7284841053187847e-12,
                0.0,
                -6.366462912410498e-12,
                0.0,
                -1.2732925824820995e-10,
                0.0,
                5.384208634495735e-10,
                0.0,
                -4.0745362639427185e-10,
                0.0,
            ],
            "Phi* hcoef",
        );
        assert_series(
            &ph.q[0],
            &[
                1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            "q[0]",
        );
        assert_series(
            &ph.q[1],
            &[
                0.0,
                1.4142135623730951,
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
            "q[1]",
        );
        assert_series(
            &ph.q[2],
            &[
                -1.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            "q[2]",
        );
        let diag = vec![
            1.0,
            1.4142135623730951,
            2.0,
            2.8284271247461894,
            3.9999999999999987,
            5.6568542494923575,
            8.000000000000224,
            11.313708498984111,
            16.00000000001454,
            22.627416997969505,
            31.999999999941767,
            45.254833996268275,
            63.99999997299159,
            90.50966801821977,
            127.99999937415109,
            181.01934036702835,
            255.99999618530248,
            362.0384966367494,
            511.99986267095295,
            724.0454088519425,
            1024.0161136615873,
            1448.4337442319538,
            2039.8149563485813,
            2879.573387541682,
            3943.0182508703624,
        ];
        for (n, &d) in diag.iter().enumerate() {
            assert_rel(ph.q[n][n], d, &format!("q[{n}][{n}]"));
        }
        // high order D=40: the Gram degenerates (numerically) at n=27
        let ph40 = chebyshev_phi_star(&law_semicircle_moments(0.5, 80), 2.0 * 0.5_f64.sqrt(), 40);
        assert!(ph40.degenerate);
        assert_eq!(ph40.n_ops, 27);
        assert_series(
            &ph40.partial,
            &[
                0.0,
                2.0000000000000004,
                2.0000000000000004,
                2.0000000000000004,
                2.0000000000000004,
                2.0000000000000004,
                2.0000000000000004,
                2.0000000000000004,
                2.0000000000000004,
                2.0000000000000004,
                2.0000000000000004,
                2.0000000000000004,
                2.0000000000000004,
                2.0000000000000004,
                2.0000000000000004,
                2.0000000000000004,
                2.0000000000000004,
                2.0000000000000004,
                2.0000000000000004,
                2.0000000000000004,
                2.0000000000000004,
                2.0000000000000004,
                2.0000000000000004,
                2.0000000000000004,
                2.0000000000000004,
                2.0000000000000004,
                2.0000000000000004,
            ],
            "Phi* partials D=40",
        );
    }

    #[test]
    fn golden_chebyshev_phi_star_two_point() {
        let ph = chebyshev_phi_star(&two_point_moments(1.0, 48), 1.0, 24);
        assert!(ph.degenerate);
        assert_eq!(ph.n_ops, 2);
        assert_series(&ph.partial, &[0.0, 1.0], "two_point partials");
        assert_series(&ph.hcoef, &[0.0, 1.0], "two_point hcoef");
        assert_series(
            &ph.q[0],
            &[
                1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            "two_point q[0]",
        );
        assert_series(
            &ph.q[1],
            &[
                0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            "two_point q[1]",
        );
    }

    #[test]
    fn golden_chebyshev_phi_star_arcsine() {
        let ph = chebyshev_phi_star(&arcsine_centered_moments(0.5, 48), 0.5, 24);
        assert_eq!(ph.n_ops, 23);
        assert_series(
            &ph.partial,
            &[
                0.0,
                7.999999999999998,
                7.999999999999998,
                15.999999999999996,
                15.999999999999996,
                23.999999999999964,
                23.999999999999964,
                32.00000000000347,
                32.00000000000347,
                40.000000000203606,
                40.000000000203606,
                48.00000000060246,
                48.00000000060246,
                55.999999915004665,
                55.999999915004665,
                63.99999400963406,
                63.99999400963406,
                72.00003257384382,
                72.00003257384382,
                79.99686912699406,
                79.99686912699406,
                87.76591353705386,
                87.76591353705386,
            ],
            "arcsine partials",
        );
        // Idealized linear growth A(q_n)^2 = 8 for odd n. The exact
        // prediction holds to ~1e-13 for n <= 8, then drifts with the
        // Gram-Schmidt conditioning (the Python self-test only prints
        // these partials, it does not assert them); the pasted golden
        // vector above is the exact reference.
        for (n, p) in ph.partial.iter().enumerate() {
            if n % 2 == 1 {
                let want = 8.0 * n.div_ceil(2) as f64;
                let err = rel_err(*p, want);
                let tol = if n <= 8 { 1e-12 } else { 5e-2 };
                assert!(
                    err <= tol,
                    "arcsine partial[{n}] = {p:e}, want {want:e} (err {err:.3e})"
                );
            }
        }
    }

    #[test]
    fn golden_chebyshev_phi_star_heat_law() {
        // two_point(+-1) boxplus S(0.6): multi-law golden
        let r2 = cumulants_from_moments(&two_point_moments(1.0, 34), 34).unwrap();
        let r_heat = boxplus_cumulants(&[&r2[..25], &semicircle_cumulants(0.6, 24)]);
        let m = moments_from_cumulants(&r_heat, 48);
        let ph = chebyshev_phi_star(&m, 1.0 + 2.0 * 0.6_f64.sqrt(), 24);
        assert_eq!(ph.n_ops, 13);
        assert_series(
            &ph.partial,
            &[
                0.0,
                0.6249999999999999,
                0.6249999999999999,
                0.7970057243505058,
                0.7970057243505058,
                0.8491744362959168,
                0.8491744362959168,
                0.8715389176642778,
                0.8715389176642778,
                0.8829450611011392,
                0.8829450611011392,
                0.8894028216650546,
                0.8894028216650546,
            ],
            "heat partials",
        );
        assert_series(
            &ph.hcoef,
            &[
                0.0,
                0.7905694150420948,
                0.0,
                0.4147357283264921,
                0.0,
                -0.2284047108651901,
                0.0,
                0.14954758897541964,
                0.0,
                -0.10679954792442459,
                0.0,
                0.080360192657281,
                0.0,
            ],
            "heat hcoef",
        );
    }

    #[test]
    fn golden_h_curve_from_phi() {
        let xs = vec![-1.0, -0.5, 0.0, 0.5, 1.0, 1.3, -1.3, 0.25];
        let ph = chebyshev_phi_star(&law_semicircle_moments(0.5, 48), 2.0 * 0.5_f64.sqrt(), 24);
        let want = vec![
            -1.999999999228238,
            -1.0000000009758054,
            0.0,
            1.0000000009758054,
            1.999999999228238,
            2.600000000645158,
            -2.600000000645158,
            0.4999999991982471,
        ];
        let got = h_curve_from_phi(&ph, &xs);
        assert_series(&got, &want, "h curve semicircle");
        // heat law h curve (multi-law)
        let r2 = cumulants_from_moments(&two_point_moments(1.0, 34), 34).unwrap();
        let r_heat = boxplus_cumulants(&[&r2[..25], &semicircle_cumulants(0.6, 24)]);
        let m = moments_from_cumulants(&r_heat, 48);
        let ph = chebyshev_phi_star(&m, 1.0 + 2.0 * 0.6_f64.sqrt(), 24);
        let want = vec![
            -0.31106835049154435,
            0.5836142890385261,
            0.0,
            -0.5836142890385261,
            0.31106835049154435,
            0.7162798448815482,
            -0.7162798448815482,
            -0.5028377007428528,
        ];
        let got = h_curve_from_phi(&ph, &xs);
        assert_series(&got, &want, "h curve heat law");
    }

    #[test]
    fn golden_laws() {
        assert_series(
            &semicircle_cumulants(0.7, 8),
            &[0.0, 0.0, 0.7, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "semicircle_cumulants",
        );
        assert_rel(two_point_halfwidth(0.9), 0.9, "two_point_halfwidth");
        assert_series(
            &two_point_moments(0.7, 13),
            &[
                1.0,
                0.0,
                0.48999999999999994,
                0.0,
                0.24009999999999995,
                0.0,
                0.11764899999999996,
                0.0,
                0.05764800999999997,
                0.0,
                0.028247524899999984,
                0.0,
                0.01384128720099999,
                0.0,
            ],
            "two_point_moments",
        );
        assert_series(
            &arcsine_centered_moments(0.9, 13),
            &[
                1.0,
                0.0,
                0.405,
                0.0,
                0.24603750000000005,
                0.0,
                0.16607531250000002,
                0.0,
                0.11770587773437503,
                0.0,
                0.0858075848683594,
                0.0,
                0.06371213176475686,
                0.0,
            ],
            "arcsine_centered_moments",
        );
        assert_series(
            &law_semicircle_moments(0.35, 15),
            &[
                1.0,
                0.0,
                0.35,
                0.0,
                0.24499999999999997,
                0.0,
                0.21437499999999995,
                0.0,
                0.21008749999999995,
                0.0,
                0.22059187499999994,
                0.0,
                0.24265106249999993,
                0.0,
                0.2760155835937499,
                0.0,
            ],
            "law_semicircle_moments",
        );
        assert_series(
            &mp_cumulants(0.5, 8, 1.0),
            &[0.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
            "mp_cumulants alpha=1",
        );
        assert_series(
            &mp_cumulants(1.0, 8, 0.5),
            &[
                0.0, 1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.0078125,
            ],
            "mp_cumulants alpha=0.5",
        );
        assert_series(
            &mp_cumulants_default(0.5, 8),
            &[0.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
            "mp_cumulants_default",
        );
        let ra = vec![0.0, 0.5, 0.25, 0.125, 0.0, 0.0, 0.0, 0.0, 0.001];
        let rb = vec![0.0, 1.0, 0.0, 2.0];
        let rc = vec![0.0, 0.0, 0.75, 0.0, 0.0, -0.125];
        let want = vec![0.0, 1.5, 0.25, 2.125, 0.0, 0.0, 0.0, 0.0, 0.001];
        assert_series(&boxplus_cumulants(&[&ra, &rb]), &want, "boxplus 2 unequal");
        let want = vec![0.0, 1.5, 1.0, 2.125, 0.0, -0.125, 0.0, 0.0, 0.001];
        assert_series(&boxplus_cumulants(&[&ra, &rb, &rc]), &want, "boxplus 3");
    }

    #[test]
    fn golden_s_transform_machinery() {
        // two-block law: m_n = 0.5 + 0.5 * 2.5^n
        let mut mb = vec![0.0_f64; 31];
        mb[0] = 1.0;
        for (n, v) in mb.iter_mut().enumerate() {
            if n >= 1 {
                *v = 0.5 + 0.5 * 2.5_f64.powf(n as f64);
            }
        }
        let got = s_from_moments(&mb, 30).unwrap();
        let want = vec![
            0.5714285714285714,
            -0.10495626822157433,
            0.0385553638364966,
            0.0015736883198569362,
            -0.012139881324610857,
            0.006111232775653286,
            0.0015688595369252045,
            -0.0037426914062722583,
            0.0015230227204430236,
            0.0009737005753849282,
            -0.0014316069393628394,
            0.0003837898584991839,
            0.0005596381418262464,
        ];
        assert_series(&got[..13], &want, "S two-block law");
        let got = moments_from_s(&got, 30).unwrap();
        let want = vec![
            1.0,
            1.75,
            3.6250000000000004,
            8.312500000000002,
            20.031250000000007,
            49.32812500000001,
            122.5703125,
            305.6757812500002,
            763.4394531250022,
            1907.848632812513,
            4768.871582031305,
            11921.428955078287,
            29802.822387695396,
        ];
        assert_series(&got[..13], &want, "moments_from_S round trip");
        // Bernoulli(0.5): S(z) = (1+z)/(0.5+z)
        let mb2 = vec![
            1.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5,
        ];
        let got = s_from_moments(&mb2, 10).unwrap();
        let want = vec![2.0, -2.0, 4.0, -8.0, 16.0, -32.0, 64.0];
        assert_series(&got[..7], &want, "S Bernoulli(0.5)");
        // boxtimes: plain Cauchy product
        let s1 = vec![
            0.5714285714285714,
            -0.10495626822157433,
            0.0385553638364966,
            0.0015736883198569362,
            -0.012139881324610857,
            0.006111232775653286,
            0.0015688595369252045,
            -0.0037426914062722583,
            0.0015230227204430236,
            0.0009737005753849282,
            -0.0014316069393628394,
            0.0003837898584991839,
            0.0005596381418262464,
        ];
        let s2 = vec![1.0, -0.5, 0.25, -0.125, 0.0625, 0.0, 0.0, 0.0001];
        let got = boxtimes_s(&s1, &s2, 12);
        let want = vec![
            0.5714285714285714,
            -0.39067055393586003,
            0.23389064080442662,
            -0.11537163208235637,
            0.04554593471656733,
            0.0011954082745124772,
            -0.002308727982255232,
            -0.0013263294381112662,
            0.002253441001243457,
            -0.0005337834936583188,
            -0.0009716540312707044,
            0.0009175084309469805,
            -1.6071050881917158e-05,
        ];
        assert_series(&got, &want, "boxtimes_s");
    }

    #[test]
    fn golden_compression_boxtimes() {
        // MP(0.5) (x) Bern(0.5) = 0.5 MP(0.25) + 0.5 d0 (multi-law boxtimes)
        let d = 20;
        let r = mp_cumulants(1.0, d, 0.5); // r_n = 0.5^(n-1)
        let ma = moments_from_cumulants(&r, d);
        let mut mb = vec![0.5_f64; d + 1];
        mb[0] = 1.0;
        let s_prod = boxtimes_s(
            &s_from_moments(&ma, d).unwrap(),
            &s_from_moments(&mb, d).unwrap(),
            d,
        );
        let mp = moments_from_s(&s_prod, d).unwrap();
        let want = vec![
            0.5,
            0.625,
            0.90625,
            1.4453125,
            2.455078125,
            4.35791015625,
            7.9888916015625,
            15.009307861328125,
            28.74915313720703,
            55.93186378479004,
        ];
        assert_series(&mp[1..11], &want, "compression moments m1..m10");
    }

    #[test]
    fn golden_cauchy_transforms() {
        let g_semi = g_semicircle(0.5);
        let g_2pt = g_two_point(1.0);
        let g_biane = biane_compose(g_two_point(1.0), 0.5);
        let z0 = Complex::new(0.0, 0.5);
        assert_cx(g_semi(z0), (0.0, -1.0), "G_semicircle z0");
        assert_cx(g_2pt(z0), (-0.0, -0.4), "G_two_point z0");
        assert_cx(g_biane(z0), (0.0, -0.4779672430090114), "biane z0");
        let z1 = Complex::new(1.2, 0.3);
        assert_cx(g_semi(z1), (0.8, -0.6000000000000001), "G_semicircle z1");
        assert_cx(
            g_2pt(z1),
            (0.9923545014822904, -1.184272117334998),
            "G_two_point z1",
        );
        assert_cx(
            g_biane(z1),
            (0.27983648619125834, -0.7883628808299086),
            "biane z1",
        );
        let z2 = Complex::new(-0.8, 0.1);
        assert_cx(
            g_semi(z2),
            (-0.7317672277663725, -1.0724571255302624),
            "G_semicircle z2",
        );
        assert_cx(
            g_2pt(z2),
            (1.7230769230769234, -1.015384615384616),
            "G_two_point z2",
        );
        assert_cx(
            g_biane(z2),
            (0.026501300039803978, -0.8945876313483867),
            "biane z2",
        );
        let z3 = Complex::new(2.0, 1.5);
        assert_cx(
            g_semi(z3),
            (0.30365008404336624, -0.2685030498605532),
            "G_semicircle z3",
        );
        assert_cx(
            g_2pt(z3),
            (0.28717948717948716, -0.29743589743589743),
            "G_two_point z3",
        );
        assert_cx(
            g_biane(z3),
            (0.25518011116814787, -0.3116691958119652),
            "biane z3",
        );
        let z4 = Complex::new(-3.0, -0.2);
        assert_cx(
            g_semi(z4),
            (-0.35210548686415377, 0.026595129459833583),
            "G_semicircle z4",
        );
        assert_cx(
            g_2pt(z4),
            (-0.3722130317769931, 0.030986889212612036),
            "G_two_point z4",
        );
        assert_cx(
            g_biane(z4),
            (-0.4052839439256938, 0.04126609340871084),
            "biane z4",
        );
        let z5 = Complex::new(0.0, 1e-06);
        assert_cx(g_semi(z5), (0.0, -1.4142125623734487), "G_semicircle z5");
        assert_cx(g_2pt(z5), (-0.0, -9.999999999989998e-07), "G_two_point z5");
        assert_cx(g_biane(z5), (0.0, -1.9999999975894327e-06), "biane z5");
    }

    #[test]
    fn golden_density_curve() {
        let xs = vec![
            -2.414213562373095,
            -1.60947570824873,
            -0.804737854124365,
            0.0,
            0.8047378541243648,
            1.6094757082487297,
            2.414213562373095,
        ];
        let got = density_curve(biane_compose(g_two_point(1.0), 0.5), &xs, 1e-4);
        let want = vec![
            1.895665482331096e-05,
            0.28187656690883345,
            0.3123318106799019,
            6.366197214303685e-05,
            0.31233181067990184,
            0.28187656690883345,
            1.895665482331096e-05,
        ];
        assert_series(&got, &want, "density two_point+S(0.5)");
        let got = density_curve(g_semicircle(0.5), &xs, 1e-4);
        let want = vec![
            7.443959503602719e-06,
            3.484307618407353e-05,
            0.3701390280594157,
            0.4501263282153301,
            0.37013902805941573,
            3.4843076184073595e-05,
            7.443959503602719e-06,
        ];
        assert_series(&got, &want, "density semicircle");
    }

    #[test]
    fn golden_complex_helpers() {
        let z = Complex::new(1.5, -2.25);
        assert_cx(
            z.sqrt(),
            (1.449855761204885, -0.7759392555471052),
            "sqrt(1.5-2.25i)",
        );
        assert_rel(z.abs(), 2.704163456597992, "abs");
        assert_cx(z.conj(), (1.5, 2.25), "conj");
        assert_cx(
            Complex::new(-0.75, 0.4) / z,
            (-0.27692307692307694, -0.14871794871794872),
            "Smith div",
        );
        assert_cx(
            Complex::new(-0.75, 0.4) * z,
            (-0.22499999999999998, 2.2875),
            "mul",
        );
    }
}
