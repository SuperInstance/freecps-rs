//! Minimal complex arithmetic (`f64` real and imaginary parts).
//!
//! This mirrors the `numpy.complex128` support that the Python original
//! (`freecps/simulate.py`) gets from numpy: numpy is not available in the
//! Rust edition and external crates are forbidden, so the type is
//! hand-rolled.  It backs both the random-matrix Monte-Carlo pipeline
//! (linalg, simulate) and the Cauchy-transform layer of `freeprob`
//! (Smith division and the principal square root are kept bit-compatible
//! with CPython/numpy so the ported goldens reproduce).
//!
//! Design notes:
//! * [`Complex`] is `Copy` (16 bytes) and matrices store it by value.
//! * All arithmetic is standard rectangular-form algebra; division by
//!   zero yields `inf`/`NaN` following `f64` semantics (no panics).
//! * [`PartialEq`] is exact componentwise comparison (no epsilon
//!   tolerance).
//! * The operators are `#[inline(always)]` so that debug builds of the
//!   inner loops of the Jacobi eigensolver and the modified Gram-Schmidt
//!   QR do not pay a function-call penalty per complex multiply.

use core::fmt;
use core::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};

/// A complex number: `re + im·i` with `f64` parts.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Complex {
    /// Real part.
    pub re: f64,
    /// Imaginary part.
    pub im: f64,
}

impl Complex {
    /// The additive identity `0 + 0i`.
    pub const ZERO: Complex = Complex { re: 0.0, im: 0.0 };
    /// The multiplicative identity `1 + 0i`.
    pub const ONE: Complex = Complex { re: 1.0, im: 0.0 };
    /// The imaginary unit `0 + 1i`.
    pub const I: Complex = Complex { re: 0.0, im: 1.0 };

    /// Constructs `re + im·i`.
    #[inline]
    pub const fn new(re: f64, im: f64) -> Complex {
        Complex { re, im }
    }

    /// Complex conjugate: `re - im·i`.
    #[inline]
    pub const fn conj(self) -> Complex {
        Complex {
            re: self.re,
            im: -self.im,
        }
    }

    /// Squared modulus `re² + im²`.  Prefer this over [`Complex::abs`] in
    /// comparisons and norms: it avoids the square root and cannot
    /// overflow for any non-infinite input of practical magnitude.
    #[inline]
    pub fn abs_squared(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    /// Modulus `|z| = hypot(re, im)` (overflow-safe, like Python
    /// `abs(complex)`).
    #[inline]
    pub fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }

    /// Polar construction `z = r·(cos θ + i·sin θ)`.
    #[inline]
    pub fn from_polar(r: f64, theta: f64) -> Complex {
        Complex {
            re: r * theta.cos(),
            im: r * theta.sin(),
        }
    }

    /// Principal square root (the branch with nonnegative real part),
    /// computed the way `numpy.sqrt` does for complex inputs
    /// (C99-style: the dominant component comes from `(r + a)/2`, the
    /// other from `b / (2 * other)`, which avoids the cancellation of
    /// computing both components through `(r ± a)/2`).
    #[inline]
    pub fn sqrt(self) -> Complex {
        let (a, b) = (self.re, self.im);
        if a == 0.0 && b == 0.0 {
            // csqrt(±0 ± 0i) keeps the signed zeros.
            return Complex::new(a, b);
        }
        let r = a.hypot(b);
        if a > 0.0 {
            let re = ((r + a) * 0.5).sqrt();
            Complex::new(re, b / (2.0 * re))
        } else {
            let im = ((r - a) * 0.5).sqrt().copysign(b);
            Complex::new(b / (2.0 * im), im)
        }
    }
}

impl Div<f64> for Complex {
    type Output = Complex;
    /// Componentwise division by a real scalar, like Python
    /// `complex / float`.
    #[inline(always)]
    fn div(self, k: f64) -> Complex {
        Complex::new(self.re / k, self.im / k)
    }
}

impl Add for Complex {
    type Output = Complex;
    #[inline(always)]
    fn add(self, rhs: Complex) -> Complex {
        Complex::new(self.re + rhs.re, self.im + rhs.im)
    }
}

impl Sub for Complex {
    type Output = Complex;
    #[inline(always)]
    fn sub(self, rhs: Complex) -> Complex {
        Complex::new(self.re - rhs.re, self.im - rhs.im)
    }
}

impl Mul for Complex {
    type Output = Complex;
    #[inline(always)]
    fn mul(self, rhs: Complex) -> Complex {
        Complex::new(
            self.re * rhs.re - self.im * rhs.im,
            self.re * rhs.im + self.im * rhs.re,
        )
    }
}

impl Div for Complex {
    type Output = Complex;
    /// Smith's algorithm (the CPython `_Py_c_quot` formula), so complex
    /// division is bit-compatible with the Python reference
    /// implementation.
    #[inline(always)]
    fn div(self, o: Complex) -> Complex {
        if o.re.abs() >= o.im.abs() {
            let ratio = o.im / o.re;
            let denom = o.re + o.im * ratio;
            Complex::new(
                (self.re + self.im * ratio) / denom,
                (self.im - self.re * ratio) / denom,
            )
        } else {
            let ratio = o.re / o.im;
            let denom = o.re * ratio + o.im;
            Complex::new(
                (self.re * ratio + self.im) / denom,
                (self.im * ratio - self.re) / denom,
            )
        }
    }
}

impl Neg for Complex {
    type Output = Complex;
    #[inline(always)]
    fn neg(self) -> Complex {
        Complex::new(-self.re, -self.im)
    }
}

/// Scaling by a real scalar (used by the Jacobi rotations and the GUE
/// variance scaling).
impl Mul<f64> for Complex {
    type Output = Complex;
    #[inline(always)]
    fn mul(self, k: f64) -> Complex {
        Complex::new(self.re * k, self.im * k)
    }
}

impl AddAssign for Complex {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Complex) {
        *self = *self + rhs;
    }
}

impl SubAssign for Complex {
    #[inline(always)]
    fn sub_assign(&mut self, rhs: Complex) {
        *self = *self - rhs;
    }
}

impl fmt::Display for Complex {
    /// Formats as `re±imi`, e.g. `1.5-0.5i` or `-0.25+2i`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}{:+}i", self.re, self.im)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: Complex, b: Complex, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    #[test]
    fn constants_and_construction() {
        assert_eq!(Complex::ZERO, Complex::new(0.0, 0.0));
        assert_eq!(Complex::ONE * Complex::I, Complex::I);
        assert_eq!(Complex::I * Complex::I + Complex::ONE, Complex::ZERO);
        assert_eq!(Complex::default(), Complex::ZERO);
    }

    #[test]
    fn arithmetic_matches_hand_computed_values() {
        // (1 + 2i) + (3 - i) = 4 + i
        assert_eq!(
            Complex::new(1.0, 2.0) + Complex::new(3.0, -1.0),
            Complex::new(4.0, 1.0)
        );
        // (1 + 2i) - (3 - i) = -2 + 3i
        assert_eq!(
            Complex::new(1.0, 2.0) - Complex::new(3.0, -1.0),
            Complex::new(-2.0, 3.0)
        );
        // (1 + 2i)(3 + 4i) = 3 - 8 + i(4 + 6) = -5 + 10i
        assert_eq!(
            Complex::new(1.0, 2.0) * Complex::new(3.0, 4.0),
            Complex::new(-5.0, 10.0)
        );
        // (1 + 2i)/(3 + 4i) = (11 + 2i)/25
        let q = Complex::new(1.0, 2.0) / Complex::new(3.0, 4.0);
        assert!(close(q, Complex::new(11.0 / 25.0, 2.0 / 25.0), 1e-15));
        // (3 + 4i)/(3 + 4i) = 1 exactly through the conj/|b|^2 route
        let z = Complex::new(3.0, 4.0);
        let one = z / z;
        assert!(close(one, Complex::ONE, 1e-15));
        // real scaling, negation
        assert_eq!(Complex::new(1.5, -2.5) * 2.0, Complex::new(3.0, -5.0));
        assert_eq!(-Complex::new(1.5, -2.5), Complex::new(-1.5, 2.5));
    }

    #[test]
    fn conj_abs_polar() {
        let z = Complex::new(3.0, -4.0);
        assert_eq!(z.conj(), Complex::new(3.0, 4.0));
        assert_eq!(z.abs_squared(), 25.0);
        assert_eq!(z.abs(), 5.0);
        // z * conj(z) == |z|^2
        assert!((z * z.conj()).re - 25.0 < 1e-15 && (z * z.conj()).im == 0.0);
        // from_polar round trip
        let w = Complex::from_polar(2.0, 0.7);
        assert!(close(
            w,
            Complex::new(2.0 * 0.7f64.cos(), 2.0 * 0.7f64.sin()),
            1e-15
        ));
        assert!((w.abs() - 2.0).abs() < 1e-15);
        // pure imaginary via polar
        assert!(close(
            Complex::from_polar(1.0, core::f64::consts::FRAC_PI_2),
            Complex::I,
            1e-16
        ));
    }

    #[test]
    fn display_formatting() {
        assert_eq!(Complex::new(1.5, 0.5).to_string(), "1.5+0.5i");
        assert_eq!(Complex::new(1.5, -0.5).to_string(), "1.5-0.5i");
        assert_eq!(Complex::new(-2.0, 0.0).to_string(), "-2+0i");
    }

    #[test]
    fn assign_ops() {
        let mut z = Complex::new(1.0, 1.0);
        z += Complex::new(0.5, -0.5);
        assert_eq!(z, Complex::new(1.5, 0.5));
        z -= Complex::new(0.5, 0.5);
        assert_eq!(z, Complex::new(1.0, 0.0));
    }
}
