//! Deterministic pseudo-random number generator for the Monte-Carlo layer.
//!
//! The Python original threads `numpy.random.default_rng(seed)` (PCG64)
//! through every experiment.  numpy is not available in the Rust edition
//! and external crates are forbidden, so this module hand-rolls a
//! generator with the same *contract* but a different underlying stream:
//!
//! **DEVIATION FROM THE PYTHON EDITION (documented requirement):** the
//! PRNG stream differs from numpy's, so Rust Monte-Carlo results will NOT
//! match the Python edition sample-by-sample.  Parity is statistical —
//! the same error bounds hold (see the `simulate` tests, which assert the
//! bounds rather than Python's samples).
//!
//! Generator: **xoshiro256++** (Blackman & Vigna) seeded via **splitmix64**
//! (the seeding recipe recommended by the xoshiro authors: the 64-bit
//! seed is run through splitmix64 four times to fill the 256-bit state,
//! with a guard against the probability-2⁻²⁵⁶ all-zero state).  Same
//! seed ⇒ bit-identical stream.
//!
//! Sampling:
//! * [`Rng::next_u64`] — raw 64-bit draw.
//! * [`Rng::next_f64`] — 53-bit uniform in `[0, 1)`.
//! * [`Rng::next_normal`] — standard normal via the Box-Muller transform;
//!   each transform produces a pair `(z₀, z₁)`, `z₁` is cached and
//!   returned by the following call, so the uniform consumption is two
//!   draws per *pair*, not per draw.  The first variate of a pair is
//!   always the cosine branch.

/// Splitmix64 (2015, Sebastiano Vigna) — used only to expand a 64-bit
/// seed into the 256-bit xoshiro state.
#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// 2⁻⁵³: spacing of the 53-bit uniform grid in [0, 1).
const F64_SCALE: f64 = 1.0 / (1u64 << 53) as f64;

/// xoshiro256++ generator with a Box-Muller normal cache.
///
/// `Copy` snapshots the full state *including* the cached Box-Muller
/// variate, so a copied generator continues the exact same stream (this
/// is what the determinism tests rely on).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rng {
    s: [u64; 4],
    /// Cached second variate of the last Box-Muller pair, if still unused.
    cached_normal: Option<f64>,
}

impl Rng {
    /// Creates a generator from a 64-bit seed via splitmix64 expansion.
    /// Any two distinct seeds give statistically independent streams and
    /// the same seed always gives the identical stream.
    pub fn new(seed: u64) -> Rng {
        let mut sm = seed;
        let mut s = [0u64; 4];
        for slot in &mut s {
            *slot = splitmix64(&mut sm);
        }
        if s == [0u64; 4] {
            // Probability 2^-256; the all-zero state is degenerate.
            s[0] = 0x9E37_79B9_7F4A_7C15;
        }
        Rng {
            s,
            cached_normal: None,
        }
    }

    /// Re-seeds `self` in place; afterwards the stream is identical to
    /// `Rng::new(seed)` (this is asserted in the tests).
    pub fn seed_from_u64(&mut self, seed: u64) {
        *self = Rng::new(seed);
    }

    /// Raw xoshiro256++ draw.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// Uniform in `[0, 1)` with 53-bit resolution (the top 53 bits of
    /// `next_u64`, scaled by 2⁻⁵³ — exact, no rounding).
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * F64_SCALE
    }

    /// Standard normal `N(0, 1)` draw via Box-Muller.
    ///
    /// Consumption pattern: the first call (and every odd call overall)
    /// consumes two uniforms and computes a pair; the cosine branch is
    /// returned and the sine branch is cached.  The next call returns the
    /// cache without consuming anything.  `1 - next_f64()` is used for
    /// the log argument so it lies in `(0, 1]` and the log is always
    /// finite.
    pub fn next_normal(&mut self) -> f64 {
        if let Some(z) = self.cached_normal.take() {
            return z;
        }
        let u1 = 1.0 - self.next_f64();
        let u2 = self.next_f64();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = core::f64::consts::TAU * u2;
        let (sin_t, cos_t) = theta.sin_cos();
        self.cached_normal = Some(r * sin_t);
        r * cos_t
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Golden values: filled once from this very implementation (seed 42)
    /// with `cargo run --bin gen_goldens`; they pin the exact stream so
    /// any accidental change to the generator is caught.
    const GOLDEN_U64_SEED42: [u64; 16] = [
        15021278609987233951,
        5881210131331364753,
        18149643915985481100,
        12933668939759105464,
        14637574242682825331,
        10848501901068131965,
        2312344417745909078,
        11162538943635311430,
        3831705504650218695,
        17217215411128672468,
        10321681451779520834,
        15680282660304795149,
        12543905331768826776,
        1282610804685344189,
        7435390023275438269,
        10071993084810367336,
    ];
    /// Same for seed 0.
    const GOLDEN_U64_SEED0: [u64; 16] = [
        5987356902031041503,
        7051070477665621255,
        6633766593972829180,
        211316841551650330,
        9136120204379184874,
        379361710973160858,
        15813423377499357806,
        15596884590815070553,
        5439680534584881407,
        1369371744833522710,
        5801907570356623720,
        1218794611651792380,
        1922567838318857409,
        1730529730722719520,
        1213597949509767418,
        7385107341883250423,
    ];
    /// First 16 uniforms (seed 42).
    const GOLDEN_F64_SEED42: [f64; 16] = [
        0.8143051451229099,
        0.3188210400616611,
        0.9838941681774888,
        0.7011355981347556,
        0.793504489691729,
        0.5880984664675596,
        0.1253524420627421,
        0.6051224486571726,
        0.2077171716233216,
        0.9333471176448307,
        0.5595394726861346,
        0.8500298262744621,
        0.6800064706078132,
        0.06953047104466148,
        0.40307330082561377,
        0.5460038391905189,
    ];
    /// First 16 normals (seed 42).
    const GOLDEN_NORMAL_SEED42: [f64; 16] = [
        -0.7689930538210061,
        1.6661184587142,
        -0.8684461074702454,
        -2.7391511556643047,
        -1.5109749830006707,
        -0.9337600430935515,
        -0.4087085854552936,
        -0.31753081986790815,
        0.6234300868627343,
        -0.27750426222321717,
        0.7528964489229345,
        -1.0358647740344584,
        1.367822247581449,
        0.6387263162776957,
        -0.9736935457165814,
        -0.2895561934935731,
    ];

    #[test]
    fn golden_stream_seed42_u64() {
        let mut rng = Rng::new(42);
        for (i, &g) in GOLDEN_U64_SEED42.iter().enumerate() {
            assert_eq!(rng.next_u64(), g, "draw {i}");
        }
    }

    #[test]
    fn golden_stream_seed0_u64() {
        let mut rng = Rng::new(0);
        for (i, &g) in GOLDEN_U64_SEED0.iter().enumerate() {
            assert_eq!(rng.next_u64(), g, "draw {i}");
        }
    }

    #[test]
    fn golden_stream_seed42_uniform() {
        let mut rng = Rng::new(42);
        for (i, &g) in GOLDEN_F64_SEED42.iter().enumerate() {
            let x = rng.next_f64();
            assert_eq!(x.to_bits(), g.to_bits(), "draw {i}");
        }
    }

    #[test]
    fn golden_stream_seed42_normal() {
        // Tolerance rather than bit equality: normals pass through libm
        // (ln/sin/cos), whose last-ulp behaviour is not guaranteed to be
        // identical across every optimization level.
        let mut rng = Rng::new(42);
        for (i, &g) in GOLDEN_NORMAL_SEED42.iter().enumerate() {
            let x = rng.next_normal();
            assert!(
                (x - g).abs() <= 1e-14 * (1.0 + g.abs()),
                "draw {i}: {x} vs {g}"
            );
        }
    }

    #[test]
    fn determinism_same_seed_identical_streams() {
        let mut a = Rng::new(7);
        let mut b = Rng::new(7);
        for _ in 0..1000 {
            assert_eq!(a.next_u64(), b.next_u64());
            assert_eq!(a.next_f64().to_bits(), b.next_f64().to_bits());
            assert_eq!(a.next_normal().to_bits(), b.next_normal().to_bits());
        }
        // Copying snapshots the stream, cache included.
        let mut c = a;
        assert_eq!(a.next_normal().to_bits(), c.next_normal().to_bits());
        // Different seeds give different streams.
        let mut d = Rng::new(8);
        assert_ne!(a.next_u64(), d.next_u64());
    }

    #[test]
    fn seed_from_u64_matches_new() {
        let mut rng = Rng::new(123);
        for _ in 0..50 {
            rng.next_u64();
            rng.next_normal();
        }
        rng.seed_from_u64(123);
        let mut fresh = Rng::new(123);
        for i in 0..50 {
            assert_eq!(rng.next_u64(), fresh.next_u64(), "draw {i}");
            assert_eq!(rng.next_normal(), fresh.next_normal(), "draw {i}");
        }
    }

    #[test]
    fn uniformity_100k() {
        let mut rng = Rng::new(12345);
        let draws: Vec<f64> = (0..100_000).map(|_| rng.next_f64()).collect();
        let n = draws.len() as f64;
        let mean = draws.iter().sum::<f64>() / n;
        let var = draws.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / n;
        let std = var.sqrt();
        assert!(
            (0.49..=0.51).contains(&mean),
            "mean {mean} outside [0.49, 0.51]"
        );
        assert!(
            (0.288..=0.289).contains(&std),
            "std {std} outside [0.288, 0.289]"
        );
        // All draws inside [0, 1), and 100k of them come close to both ends.
        let lo = draws.iter().cloned().fold(1.0, f64::min);
        let hi = draws.iter().cloned().fold(0.0, f64::max);
        assert!((0.0..1.0).contains(&lo) && (0.0..1.0).contains(&hi));
        assert!(
            lo < 1e-4 && hi > 1.0 - 1e-4,
            "range [{lo}, {hi}] suspiciously narrow"
        );
    }

    #[test]
    fn normal_moments_100k() {
        let mut rng = Rng::new(54321);
        let draws: Vec<f64> = (0..100_000).map(|_| rng.next_normal()).collect();
        assert!(
            draws.iter().all(|x| x.is_finite()),
            "non-finite normal draw"
        );
        let n = draws.len() as f64;
        let mean = draws.iter().sum::<f64>() / n;
        let mu2 = draws.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / n;
        let mu3 = draws.iter().map(|x| (x - mean).powi(3)).sum::<f64>() / n;
        let mu4 = draws.iter().map(|x| (x - mean).powi(4)).sum::<f64>() / n;
        let std = mu2.sqrt();
        let skew = mu3 / (mu2 * std);
        let kurt = mu4 / (mu2 * mu2);
        assert!(mean.abs() < 0.01, "mean {mean}");
        assert!((0.99..=1.01).contains(&std), "std {std}");
        assert!(skew.abs() < 0.05, "skewness {skew}");
        assert!((kurt - 3.0).abs() < 0.1, "kurtosis {kurt}");
    }
}
