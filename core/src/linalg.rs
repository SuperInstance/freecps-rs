//! Complex linear algebra for the Monte-Carlo pipeline.
//!
//! numpy provides `simulate.py` with matrix algebra, `np.linalg.qr` and
//! `np.linalg.eigvalsh`; numpy is unavailable in the Rust edition and
//! external crates are forbidden, so this module hand-rolls exactly what
//! the pipeline needs:
//!
//! * [`CMatrix`] — a square complex matrix with **flat row-major
//!   storage** (`data[i*n + j]`; chosen over `Vec<Vec<Complex>>` for data
//!   locality in the hot eigensolver loops) plus matrix sum, product,
//!   conjugate-transpose product, matrix-vector product and the
//!   rectangular Gram product `X^H X`.
//! * [`qr_mgs`] — modified Gram-Schmidt QR with one re-orthogonalization
//!   pass (MGS2, "twice is enough"), producing an `R` with **real
//!   positive diagonal**.  This is the convention `simulate.py`'s
//!   `haar_unitary` normalizes to (see `simulate::haar_unitary` for the
//!   phase-fix analysis).
//! * [`jacobi_eigenvalues`] / [`jacobi_eigensystem`] — cyclic Jacobi
//!   eigensolver for **Hermitian** matrices, eigenvalues sorted
//!   ascending.
//!
//! Hermitian contract of the Jacobi solver: only the **upper triangle
//!   and the real parts of the diagonal** are ever read; inputs produced
//!   by products like `U D U^H` are Hermitian up to ordinary rounding,
//!   which is exactly what the solver assumes.

use core::ops::{Add, Index, IndexMut, Mul};

use crate::complex::Complex;

// ======================================================================
// square complex matrix
// ======================================================================

/// Square `n × n` complex matrix, flat row-major storage.
#[derive(Debug, Clone, PartialEq)]
pub struct CMatrix {
    n: usize,
    data: Vec<Complex>,
}

impl CMatrix {
    /// `n × n` zero matrix.
    pub fn zeros(n: usize) -> CMatrix {
        CMatrix {
            n,
            data: vec![Complex::ZERO; n * n],
        }
    }

    /// `n × n` identity matrix.
    pub fn identity(n: usize) -> CMatrix {
        let mut m = CMatrix::zeros(n);
        for i in 0..n {
            m.data[i * n + i] = Complex::ONE;
        }
        m
    }

    /// Diagonal matrix with real diagonal `d` (`d.len() × d.len()`).
    pub fn from_diag(d: &[f64]) -> CMatrix {
        let n = d.len();
        let mut m = CMatrix::zeros(n);
        for (i, &di) in d.iter().enumerate() {
            m.data[i * n + i] = Complex::new(di, 0.0);
        }
        m
    }

    /// Wraps a flat row-major `n × n` buffer (panics if the length is not
    /// `n * n`).
    pub fn from_flat_row_major(n: usize, data: Vec<Complex>) -> CMatrix {
        assert_eq!(data.len(), n * n, "from_flat_row_major: bad buffer length");
        CMatrix { n, data }
    }

    /// Matrix dimension.
    pub fn n(&self) -> usize {
        self.n
    }

    /// Conjugate transpose `A^H`.
    pub fn conj_t(&self) -> CMatrix {
        let n = self.n;
        let mut out = CMatrix::zeros(n);
        for i in 0..n {
            for j in 0..n {
                out.data[j * n + i] = self.data[i * n + j].conj();
            }
        }
        out
    }

    /// `self · other^H` (multiply by the conjugate transpose of `other`).
    pub fn mul_adjoint(&self, other: &CMatrix) -> CMatrix {
        let n = self.n;
        assert_eq!(n, other.n, "mul_adjoint: dimension mismatch");
        let mut out = CMatrix::zeros(n);
        for i in 0..n {
            for j in 0..n {
                let mut s = Complex::ZERO;
                for k in 0..n {
                    s += self.data[i * n + k] * other.data[j * n + k].conj();
                }
                out.data[i * n + j] = s;
            }
        }
        out
    }

    /// `self · diag(d)` — scales column `j` by `d[j]` (O(n²), no full
    /// matrix product with a diagonal matrix).
    pub fn mul_diag(&self, d: &[f64]) -> CMatrix {
        let n = self.n;
        assert_eq!(n, d.len(), "mul_diag: dimension mismatch");
        let mut out = CMatrix::zeros(n);
        for i in 0..n {
            for (j, &dj) in d.iter().enumerate() {
                out.data[i * n + j] = self.data[i * n + j] * dj;
            }
        }
        out
    }

    /// Matrix-vector product.
    pub fn matvec(&self, v: &[Complex]) -> Vec<Complex> {
        let n = self.n;
        assert_eq!(n, v.len(), "matvec: dimension mismatch");
        let mut out = vec![Complex::ZERO; n];
        for (i, o) in out.iter_mut().enumerate() {
            let mut s = Complex::ZERO;
            for (j, &vj) in v.iter().enumerate() {
                s += self.data[i * n + j] * vj;
            }
            *o = s;
        }
        out
    }

    /// Trace `Σ A_ii` (real for Hermitian input, but returned as
    /// [`Complex`] for generality).
    pub fn trace(&self) -> Complex {
        let n = self.n;
        let mut s = Complex::ZERO;
        for i in 0..n {
            s += self.data[i * n + i];
        }
        s
    }

    /// `true` if `|A_ij − conj(A_ji)| ≤ tol` for all `i, j`.
    pub fn is_hermitian(&self, tol: f64) -> bool {
        let n = self.n;
        for i in 0..n {
            for j in i..n {
                if (self.data[i * n + j] - self.data[j * n + i].conj()).abs() > tol {
                    return false;
                }
            }
        }
        true
    }

    /// Gram matrix `X^H X` of the `n_rows × m_cols` row-major flat matrix
    /// `x` (returns `m_cols × m_cols`, Hermitian positive semidefinite).
    /// This is the conjugate-transpose product used by the
    /// Marchenko-Pastur Wishart construction.
    pub fn gram(x: &[Complex], n_rows: usize, m_cols: usize) -> CMatrix {
        assert_eq!(
            x.len(),
            n_rows * m_cols,
            "gram: buffer length does not match n_rows x m_cols"
        );
        let mut w = CMatrix::zeros(m_cols);
        for k in 0..n_rows {
            let row = &x[k * m_cols..k * m_cols + m_cols];
            for i in 0..m_cols {
                let xi = row[i].conj();
                for (j, &rj) in row.iter().enumerate() {
                    w.data[i * m_cols + j] += xi * rj;
                }
            }
        }
        w
    }
}

impl Index<(usize, usize)> for CMatrix {
    type Output = Complex;
    /// `m[(i, j)]` — panics if `i` or `j` is out of bounds.
    fn index(&self, (i, j): (usize, usize)) -> &Complex {
        &self.data[i * self.n + j]
    }
}

impl IndexMut<(usize, usize)> for CMatrix {
    fn index_mut(&mut self, (i, j): (usize, usize)) -> &mut Complex {
        &mut self.data[i * self.n + j]
    }
}

/// Matrix sum `a + b` (use as `&a + &b`).
impl Add<&CMatrix> for &CMatrix {
    type Output = CMatrix;
    fn add(self, rhs: &CMatrix) -> CMatrix {
        assert_eq!(self.n, rhs.n, "matrix addition: dimension mismatch");
        let mut out = CMatrix::zeros(self.n);
        for k in 0..out.data.len() {
            out.data[k] = self.data[k] + rhs.data[k];
        }
        out
    }
}

/// Matrix product `a · b` (use as `&a * &b`).
impl Mul<&CMatrix> for &CMatrix {
    type Output = CMatrix;
    fn mul(self, rhs: &CMatrix) -> CMatrix {
        let n = self.n;
        assert_eq!(n, rhs.n, "matrix product: dimension mismatch");
        let mut out = CMatrix::zeros(n);
        // i-k-j loop order: sequential access on both operands.
        for i in 0..n {
            for k in 0..n {
                let a = self.data[i * n + k];
                let orow = &mut out.data[i * n..i * n + n];
                for (j, orow_j) in orow.iter_mut().enumerate() {
                    *orow_j += a * rhs.data[k * n + j];
                }
            }
        }
        out
    }
}

/// Entrywise scaling.
impl Mul<f64> for CMatrix {
    type Output = CMatrix;
    fn mul(self, k: f64) -> CMatrix {
        &self * k
    }
}

/// Entrywise scaling (by reference).
impl Mul<f64> for &CMatrix {
    type Output = CMatrix;
    fn mul(self, k: f64) -> CMatrix {
        let mut out = self.clone();
        for z in &mut out.data {
            *z = *z * k;
        }
        out
    }
}

// ======================================================================
// modified Gram-Schmidt QR
// ======================================================================

/// Result of a QR factorization: `a = q · r` with `q` unitary and `r`
/// upper triangular with **real positive diagonal**.
#[derive(Debug, Clone)]
pub struct Qr {
    /// Unitary factor.
    pub q: CMatrix,
    /// Upper-triangular factor with positive real diagonal.
    pub r: CMatrix,
}

/// Modified Gram-Schmidt QR factorization of a square complex matrix,
/// with one re-orthogonalization pass per column (MGS2 — "twice is
/// enough": single-pass MGS loses orthogonality proportional to the
/// condition number, double-pass restores it to machine precision).
///
/// Convention (this is what `simulate.py::haar_unitary` normalizes to
/// with its `conj(diag(R))/|diag(R)|` phase fix): the diagonal of `r`
/// is real and positive, which makes the factorization unique and the
/// `q`-factor of a Ginibre matrix Haar-distributed.
///
/// Panics on a zero column norm (rank-deficient input); Gaussian input
/// makes this a probability-zero event.
pub fn qr_mgs(a: &CMatrix) -> Qr {
    let n = a.n;
    // Orthonormalized basis, column-major: qcm[j*n + k] = q[k][j].
    let mut qcm = vec![Complex::ZERO; n * n];
    // Residual scratch for the column being orthogonalized.
    let mut v = vec![Complex::ZERO; n];
    let mut q = CMatrix::zeros(n);
    let mut r = CMatrix::zeros(n);
    for j in 0..n {
        // Current column of a (row-major source).
        for (k, vk) in v.iter_mut().enumerate() {
            *vk = a.data[k * n + j];
        }
        // Orthogonalize against q_0..q_{j-1}, twice (MGS2): the second
        // pass adds only O(eps) corrections to r but restores full
        // orthogonality.
        for _pass in 0..2 {
            for i in 0..j {
                let qi = &qcm[i * n..i * n + n];
                let mut dot = Complex::ZERO;
                for k in 0..n {
                    dot += qi[k].conj() * v[k];
                }
                r.data[i * n + j] += dot;
                for k in 0..n {
                    v[k] -= dot * qi[k];
                }
            }
        }
        let mut nrm2 = 0.0;
        for z in &v {
            nrm2 += z.abs_squared();
        }
        let rjj = nrm2.sqrt();
        assert!(
            rjj > 0.0,
            "qr_mgs: column {j} is linearly dependent (rank-deficient input)"
        );
        r.data[j * n + j] = Complex::new(rjj, 0.0);
        for k in 0..n {
            qcm[j * n + k] = v[k] * (1.0 / rjj);
        }
    }
    // Transpose the column-major basis into the row-major matrix.
    for j in 0..n {
        for k in 0..n {
            q.data[k * n + j] = qcm[j * n + k];
        }
    }
    Qr { q, r }
}

// ======================================================================
// cyclic Jacobi eigensolver for Hermitian matrices
// ======================================================================

/// Off-diagonal Frobenius energy `Σ_{i<j} |A_ij|²` of the upper triangle.
fn upper_off_sq(data: &[Complex], n: usize) -> f64 {
    let mut s = 0.0;
    for i in 0..n {
        for j in (i + 1)..n {
            s += data[i * n + j].abs_squared();
        }
    }
    s
}

/// Cyclic Jacobi on the upper triangle of a Hermitian matrix.
///
/// Rotations: for each pair `(p, q)`, `p < q`, with pivot `b = A_pq` the
/// solver applies the unitary `J` that differs from the identity in the
/// 2×2 block `(p, q)`:
///
/// ```text
/// J = D · R,   D = diag(1, e^{-i·arg b}),   R = [[cos, sin], [-sin, cos]],
/// ```
///
/// so that `A ← J^H A J` zeroes `A_pq` (the phase `D` makes the pivot
/// real in the phased block `D^H A D`, then a real symmetric Jacobi
/// rotation `R` diagonalizes it; the tangent is the textbook stable form
/// `t = sign(tau)/(|tau| + sqrt(1+tau²))`, `tau = (a_q - a_p)/(2r)`).
/// Eigenvectors accumulate as `V ← V·J` when requested.
fn jacobi_impl(a: &CMatrix, want_vectors: bool) -> (Vec<f64>, Option<CMatrix>) {
    let n = a.n;
    let mut m = a.data.clone();
    let mut v = if want_vectors {
        Some(CMatrix::identity(n))
    } else {
        None
    };

    // Convergence target: off-diagonal Frobenius norm below
    // n · eps · ||A||_F (quadratic convergence overshoots this by many
    // orders of magnitude in practice).
    let mut fro2 = 0.0;
    for i in 0..n {
        fro2 += m[i * n + i].re * m[i * n + i].re;
    }
    fro2 += 2.0 * upper_off_sq(&m, n);
    let tol = n as f64 * f64::EPSILON * fro2.sqrt();
    let tol_sq = tol * tol;

    const MAX_SWEEPS: usize = 100;
    let mut off_sq = upper_off_sq(&m, n);
    let mut sweeps = 0usize;
    while off_sq > tol_sq {
        sweeps += 1;
        assert!(
            sweeps <= MAX_SWEEPS,
            "cyclic Jacobi failed to converge within {MAX_SWEEPS} sweeps"
        );
        for p in 0..n {
            for q in (p + 1)..n {
                // --- pivot and rotation parameters -------------------
                let b = m[p * n + q];
                let r = b.abs();
                let a_p = m[p * n + p].re;
                let a_q = m[q * n + q].re;
                // Negligible pivot: below the achievable eigenvalue
                // accuracy relative to the diagonal (Weyl: zeroing it
                // perturbs eigenvalues by at most |b|).  Set to zero.
                if r <= f64::EPSILON * 0.5 * (a_p.abs() + a_q.abs()) {
                    m[p * n + q] = Complex::ZERO;
                    continue;
                }
                // Phase alpha = conj(b)/|b| makes the pivot real in the
                // phased block; ac is its conjugate.
                let alpha = b.conj() * (1.0 / r);
                let ac = alpha.conj();
                // Real symmetric Jacobi angle for [[a_p, r], [r, a_q]]:
                // t = sign(tau)/(|tau| + sqrt(1+tau^2)), tau = (a_q-a_p)/(2r),
                // zeroes the phased off-diagonal under the rotation
                // J2 = [[c, s], [-alpha*s, alpha*c]] below.
                let tau = (a_q - a_p) / (2.0 * r);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                // --- off-diagonal rows/columns p and q ----------------
                // Only the upper triangle is maintained.  For each k
                // outside {p, q} exactly two upper entries change.
                // k < p: (k,p), (k,q) — column mixing by J:
                for k in 0..p {
                    let x = m[k * n + p];
                    let y = m[k * n + q];
                    let ay = alpha * y;
                    m[k * n + p] = x * c - ay * s;
                    m[k * n + q] = x * s + ay * c;
                }
                // p < k < q: (p,k), (k,q) — row p and column q mix:
                for k in (p + 1)..q {
                    let x = m[p * n + k];
                    let y = m[k * n + q];
                    let ay = alpha * y;
                    m[p * n + k] = x * c - ay.conj() * s;
                    m[k * n + q] = x.conj() * s + ay * c;
                }
                // k > q: (p,k), (q,k) — row mixing by J^H:
                for k in (q + 1)..n {
                    let x = m[p * n + k];
                    let y = m[q * n + k];
                    let acy = ac * y;
                    m[p * n + k] = x * c - acy * s;
                    m[q * n + k] = x * s + acy * c;
                }
                // --- 2x2 diagonal block: R'^T [[a_p, r], [r, a_q]] R' ---
                m[p * n + p] = Complex::new(a_p * c * c - 2.0 * r * s * c + a_q * s * s, 0.0);
                m[q * n + q] = Complex::new(a_p * s * s + 2.0 * r * s * c + a_q * c * c, 0.0);
                m[p * n + q] = Complex::ZERO;

                // --- eigenvector accumulation V <- V · J ---------------
                if let Some(v) = v.as_mut() {
                    for i in 0..n {
                        let x = v.data[i * n + p];
                        let y = v.data[i * n + q];
                        let ay = alpha * y;
                        v.data[i * n + p] = x * c - ay * s;
                        v.data[i * n + q] = x * s + ay * c;
                    }
                }
            }
        }
        off_sq = upper_off_sq(&m, n);
    }

    // Eigenvalues from the converged diagonal, sorted ascending.
    let lam: Vec<f64> = (0..n).map(|i| m[i * n + i].re).collect();
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&i, &j| lam[i].total_cmp(&lam[j]));
    let lam_sorted: Vec<f64> = idx.iter().map(|&i| lam[i]).collect();
    let vecs = v.map(|vv| {
        let mut sorted = CMatrix::zeros(n);
        for (jj, &src) in idx.iter().enumerate() {
            for i in 0..n {
                sorted.data[i * n + jj] = vv.data[i * n + src];
            }
        }
        sorted
    });
    (lam_sorted, vecs)
}

/// Eigenvalues of a Hermitian matrix (cyclic Jacobi), **sorted
/// ascending**.  Only the upper triangle and the real parts of the
/// diagonal are read; the input must be Hermitian up to ordinary
/// rounding.  Typical cost: 6-12 full sweeps.
pub fn jacobi_eigenvalues(a: &CMatrix) -> Vec<f64> {
    jacobi_impl(a, false).0
}

/// Eigendecomposition of a Hermitian matrix (cyclic Jacobi): returns
/// `(eigenvalues, V)` with eigenvalues **sorted ascending** and `V`
/// unitary with `A · V = V · diag(λ)`, i.e. column `j` of `V` is a
/// unit eigenvector for eigenvalue `λ_j`.
pub fn jacobi_eigensystem(a: &CMatrix) -> (Vec<f64>, CMatrix) {
    let (lam, v) = jacobi_impl(a, true);
    (lam, v.expect("jacobi_eigensystem: vectors were requested"))
}

// ======================================================================
// tests
// ======================================================================
#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    /// Random square complex matrix with iid standard normal real and
    /// imaginary parts (draw-order-insensitive helper for tests).
    fn rand_matrix(n: usize, rng: &mut Rng) -> CMatrix {
        let mut data = Vec::with_capacity(n * n);
        for _ in 0..n * n {
            data.push(Complex::new(rng.next_normal(), rng.next_normal()));
        }
        CMatrix::from_flat_row_major(n, data)
    }

    /// Hermitian matrix H = (Z + Z^H)/2.
    fn rand_hermitian(n: usize, rng: &mut Rng) -> CMatrix {
        let z = rand_matrix(n, rng);
        let zt = z.conj_t();
        &(&z + &zt) * 0.5
    }

    #[test]
    fn matrix_ops_hand_verified() {
        // A = [[1, i], [-i, 2]] is Hermitian.
        let a = CMatrix::from_flat_row_major(
            2,
            vec![
                Complex::new(1.0, 0.0),
                Complex::new(0.0, 1.0),
                Complex::new(0.0, -1.0),
                Complex::new(2.0, 0.0),
            ],
        );
        assert!(a.is_hermitian(1e-15));
        assert_eq!(a.conj_t(), a);
        assert_eq!(a.trace(), Complex::new(3.0, 0.0));

        // A · [[0,1],[1,0]] = [[i, 1], [2, -i]]
        let b = CMatrix::from_flat_row_major(
            2,
            vec![Complex::ZERO, Complex::ONE, Complex::ONE, Complex::ZERO],
        );
        let ab = &a * &b;
        assert_eq!(ab[(0, 0)], Complex::new(0.0, 1.0));
        assert_eq!(ab[(0, 1)], Complex::new(1.0, 0.0));
        assert_eq!(ab[(1, 0)], Complex::new(2.0, 0.0));
        assert_eq!(ab[(1, 1)], Complex::new(0.0, -1.0));

        // A · (1, i)^T = (0, i)^T
        let v = a.matvec(&[Complex::ONE, Complex::I]);
        assert_eq!(v[0], Complex::ZERO);
        assert_eq!(v[1], Complex::I);

        // mul_adjoint: C · C^H for C = [[1, i], [0, 1]] is [[2, i], [-i, 1]].
        let c = CMatrix::from_flat_row_major(
            2,
            vec![Complex::ONE, Complex::I, Complex::ZERO, Complex::ONE],
        );
        let cch = c.mul_adjoint(&c);
        assert_eq!(cch[(0, 0)], Complex::new(2.0, 0.0));
        assert_eq!(cch[(0, 1)], Complex::I);
        assert_eq!(cch[(1, 0)], -Complex::I);
        assert_eq!(cch[(1, 1)], Complex::ONE);

        // mul_diag: [[1,2],[3,4]] · diag(5,6) = [[5,12],[15,24]].
        let d = CMatrix::from_flat_row_major(
            2,
            vec![
                Complex::new(1.0, 0.0),
                Complex::new(2.0, 0.0),
                Complex::new(3.0, 0.0),
                Complex::new(4.0, 0.0),
            ],
        );
        let dd = d.mul_diag(&[5.0, 6.0]);
        assert_eq!(dd[(0, 0)].re, 5.0);
        assert_eq!(dd[(0, 1)].re, 12.0);
        assert_eq!(dd[(1, 0)].re, 15.0);
        assert_eq!(dd[(1, 1)].re, 24.0);

        // sum and scaling.
        let sum = &a + &b;
        assert_eq!(sum[(0, 0)], Complex::ONE);
        assert_eq!(sum[(1, 1)], Complex::new(2.0, 0.0));
        let scaled = &a * 2.0;
        assert_eq!(scaled[(1, 1)], Complex::new(4.0, 0.0));
        let scaled2 = a.clone() * 2.0;
        assert_eq!(scaled, scaled2);

        // gram: X = [[1, i], [0, 1]] (2x2) -> X^H X = [[1, i], [-i, 2]].
        let g = CMatrix::gram(
            &[Complex::ONE, Complex::I, Complex::ZERO, Complex::ONE],
            2,
            2,
        );
        assert_eq!(g, a);

        // identity / from_diag / zeros.
        assert_eq!(CMatrix::identity(3)[(2, 2)], Complex::ONE);
        assert_eq!(
            CMatrix::from_diag(&[1.0, -1.0])[(1, 1)],
            Complex::new(-1.0, 0.0)
        );
        assert_eq!(CMatrix::zeros(4).trace(), Complex::ZERO);
    }

    #[test]
    fn jacobi_2x2_analytic() {
        // H = [[2, 1+i], [1-i, 4]]: lambda = 3 ± sqrt(3) exactly
        // (trace 6, det 6, |b|^2 = 2).
        let h = CMatrix::from_flat_row_major(
            2,
            vec![
                Complex::new(2.0, 0.0),
                Complex::new(1.0, 1.0),
                Complex::new(1.0, -1.0),
                Complex::new(4.0, 0.0),
            ],
        );
        let lam = jacobi_eigenvalues(&h);
        let want = [3.0 - 3.0f64.sqrt(), 3.0 + 3.0f64.sqrt()];
        assert_eq!(lam.len(), 2);
        assert!(
            (lam[0] - want[0]).abs() < 1e-12,
            "lam[0] = {} want {}",
            lam[0],
            want[0]
        );
        assert!(
            (lam[1] - want[1]).abs() < 1e-12,
            "lam[1] = {} want {}",
            lam[1],
            want[1]
        );

        // Eigenvector residuals ||A v - lambda v|| < 1e-10 and unitarity.
        let (lam, v) = jacobi_eigensystem(&h);
        for (j, &l) in lam.iter().enumerate() {
            let evec: Vec<Complex> = (0..2).map(|i| v[(i, j)]).collect();
            let av = h.matvec(&evec);
            let resid = (av[0] - evec[0] * l).abs().max((av[1] - evec[1] * l).abs());
            assert!(resid < 1e-10, "residual {resid}");
        }
        for i in 0..2 {
            for j in 0..2 {
                let dot: Complex = (0..2)
                    .map(|k| v[(k, i)].conj() * v[(k, j)])
                    .fold(Complex::ZERO, |a, b| a + b);
                let want = if i == j { Complex::ONE } else { Complex::ZERO };
                assert!((dot - want).abs() < 1e-12, "V^H V mismatch ({i},{j})");
            }
        }
    }

    #[test]
    fn jacobi_diagonal_input_is_exact() {
        // No rotations happen: eigenvalues are the sorted diagonal.
        let h = CMatrix::from_diag(&[3.0, -1.0, 2.0, 0.5]);
        let lam = jacobi_eigenvalues(&h);
        assert_eq!(lam, vec![-1.0, 0.5, 2.0, 3.0]);
    }

    #[test]
    fn jacobi_random_8x8_verified() {
        let mut rng = Rng::new(3);
        let h = rand_hermitian(8, &mut rng);
        assert!(h.is_hermitian(1e-15));
        let (lam, v) = jacobi_eigensystem(&h);

        // Sorted ascending.
        for w in lam.windows(2) {
            assert!(w[0] <= w[1], "eigenvalues not sorted: {lam:?}");
        }
        // Trace preserved: sum(lam) = tr(H).
        let tr = h.trace().re;
        let sum: f64 = lam.iter().sum();
        assert!(
            (tr - sum).abs() < 1e-10 * (1.0 + tr.abs()),
            "trace {tr} vs sum {sum}"
        );
        // Frobenius: sum(lam^2) = ||H||_F^2 (Hermitian invariants).
        let fro2: f64 = (0..8)
            .flat_map(|i| (0..8).map(move |j| (i, j)))
            .map(|(i, j)| h[(i, j)].abs_squared())
            .sum();
        let lam2: f64 = lam.iter().map(|l| l * l).sum();
        assert!(
            (fro2 - lam2).abs() < 1e-9 * (1.0 + fro2),
            "tr(H^2): {lam2} vs {fro2}"
        );
        // tr(H^3) = sum(lam^3) — checks the rotation algebra on complex
        // off-diagonal entries.
        let h3 = &(&h * &h) * &h;
        let tr3 = h3.trace().re;
        let lam3: f64 = lam.iter().map(|l| l.powi(3)).sum();
        assert!(
            (tr3 - lam3).abs() < 1e-8 * (1.0 + tr3.abs()),
            "tr(H^3): {tr3} vs {lam3}"
        );
        // Per-eigenpair residual ||H v - lambda v||_inf < 1e-10 and V
        // unitarity.
        for (j, &l) in lam.iter().enumerate() {
            let evec: Vec<Complex> = (0..8).map(|i| v[(i, j)]).collect();
            let hv = h.matvec(&evec);
            let resid = hv
                .iter()
                .zip(&evec)
                .map(|(&a, &b)| (a - b * l).abs())
                .fold(0.0f64, f64::max);
            assert!(resid < 1e-10, "eigenpair {j} residual {resid}");
        }
        let max_orth: f64 = (0..8)
            .flat_map(|i| (0..8).map(move |j| (i, j)))
            .map(|(i, j)| {
                let dot: Complex = (0..8)
                    .map(|k| v[(k, i)].conj() * v[(k, j)])
                    .fold(Complex::ZERO, |a, b| a + b);
                let want = if i == j { Complex::ONE } else { Complex::ZERO };
                (dot - want).abs()
            })
            .fold(0.0f64, f64::max);
        assert!(max_orth < 1e-12, "V^H V - I max entry {max_orth}");
    }

    #[test]
    fn qr_mgs_unitarity_reconstruction_determinism() {
        let cases: [(usize, u64); 3] = [(24, 7), (64, 11), (192, 13)];
        for (n, seed) in cases {
            let mut rng = Rng::new(seed);
            let z = rand_matrix(n, &mut rng);
            let qr = qr_mgs(&z);

            // Q^H Q = I within 1e-12.
            let qhq = qr.q.mul_adjoint(&qr.q);
            let mut err = 0.0f64;
            for i in 0..n {
                for j in 0..n {
                    let want = if i == j { Complex::ONE } else { Complex::ZERO };
                    err = err.max((qhq[(i, j)] - want).abs());
                }
            }
            assert!(err < 1e-12, "n={n}: max |Q^H Q - I| = {err}");

            // Q R = A to rounding.
            let qr_prod = &qr.q * &qr.r;
            let fro: f64 = qr_prod
                .data
                .iter()
                .zip(&z.data)
                .map(|(&x, &y)| (x - y).abs_squared())
                .sum::<f64>()
                .sqrt();
            assert!(fro < 1e-9 * (1.0 + n as f64), "n={n}: ||QR - A||_F = {fro}");

            // R upper triangular with real positive diagonal.
            for i in 0..n {
                for j in 0..i {
                    assert_eq!(qr.r[(i, j)], Complex::ZERO, "n={n}: R[{i}][{j}] nonzero");
                }
            }
            for i in 0..n {
                let d = qr.r[(i, i)];
                assert_eq!(d.im, 0.0, "n={n}: R[{i}][{i}] not real");
                assert!(d.re > 0.0, "n={n}: R[{i}][{i}] = {} not positive", d.re);
            }

            // Determinism: same seed -> identical factor.
            let mut rng2 = Rng::new(seed);
            let z2 = rand_matrix(n, &mut rng2);
            assert_eq!(qr_mgs(&z2).q, qr.q, "n={n}: qr not deterministic");
        }
    }

    #[test]
    #[should_panic(expected = "qr_mgs")]
    fn qr_mgs_rank_deficient_panics() {
        // Column 1 = 2 * column 0: the residual cancels exactly, so the
        // zero pivot is hit in f64 arithmetic (not just in theory).
        let mut z = CMatrix::zeros(3);
        z[(0, 0)] = Complex::ONE;
        z[(0, 1)] = Complex::new(2.0, 0.0);
        z[(2, 2)] = Complex::ONE;
        let _ = qr_mgs(&z);
    }
}
