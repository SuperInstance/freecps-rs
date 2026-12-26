//! control.rs — control-theory experiments layer for freecps (Rust port
//! of `freecps/control.py`, plus the experiments-layer helpers the CLI
//! wraps: `phi_star_of_law`, `gap_table` and `cascade_prediction`,
//! ported from `freecps/research/experiments.py`).
//!
//! Three experiments operationalize the program's control loop, in which
//! the free Fisher information Phi* serves as a Lyapunov-type quantity
//! for decentralized feedback loops:
//!
//! 1. [`dissipation_corridor`] — the dissipation corridor for the
//!    observation-channel flow X_t = X_0 ⊞ S(w): the loop spends
//!    observation budget w (a semicircle of variance w is free-convolved
//!    onto the base law X_0).  Phi*(X_t) is squeezed between the free
//!    Cramer-Rao floor 1/(Var(X_0) + w) and the Blachman ceiling 1/w, and
//!    the decentralization gap Delta(w) = 2/w - Phi*(X_t) satisfies
//!    w·Delta(w) -> 1 as the budget w grows (E7).
//!
//! 2. [`consensus_margins`] — random-gain consensus margins: the loop
//!    gain of a k-stage cascade is the product law whose S-transform is
//!    the product of the stage S-transforms (E3/E8).  The predicted
//!    moments feed a Cantelli (one-sided Chebyshev) upper bound on the
//!    probability that the loop gain crosses a threshold.
//!
//! 3. [`k_sensor_budget`] — the k-sensor coordination-budget explorer
//!    for open problem S1.  This is a CONJECTURE explorer: the k-tuple
//!    formula Phi*(X; Y_1..Y_k) = Phi*(X) + k·(2/w) for a free k-sensor
//!    array is UNPROVEN for k >= 2 and is labeled as such everywhere;
//!    only the k = 1 budget 2/w is proved (Theorem B, Iteration 2).
//!
//! Charter discipline: every returned struct carries explicit
//! claim-status strings ('verified', 'conditional', 'conjectured',
//! 'proved') so that nothing is silently promoted.
//!
//! # API-port notes (Python -> Rust)
//!
//! * The Python functions return plain dicts; here each becomes a
//!   struct with snake_case fields matching the dict keys
//!   (`phi_star_X` -> `phi_star_x`, `tau_etaX2` -> `tau_eta_x2` style,
//!   following the established freepair mapping).
//! * Python's default arguments (`v0=1.0`, `w_grid=None`, `D=32`, …)
//!   become explicit parameters plus `*_default` variants for the
//!   defaults the CLI always passes.
//! * Python raises `ValueError`; here the functions return
//!   `Result<_, ControlError>` whose message mirrors the Python
//!   `ValueError` text exactly (including `ser_revert`'s, which the
//!   Python cascade reaches through `S_from_moments`).
//! * The cascade computation that cli.py's `cascade` command runs via
//!   `research.experiments.cascade_moments` (E8: the 3-stage loop-gain
//!   cascade via S-transform products, mean exactly 2.45) is ported as
//!   [`cascade_prediction`] so the CLI just prints.

use core::fmt;

use crate::freeprob as fp;

/// Slack for the corridor membership test (numerical tail truncation);
/// Python `control._CORRIDOR_TOL`.
pub const CORRIDOR_TOL: f64 = 1e-6;

/// Default dissipation-corridor grid (Python `dissipation_corridor`).
pub const DEFAULT_CORRIDOR_GRID: [f64; 6] = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0];
/// Default gap-table grid (Python `gap_table`).
pub const DEFAULT_GAP_GRID: [f64; 5] = [0.2, 0.5, 1.0, 2.0, 4.0];
/// Default k-sensor grid (Python `k_sensor_budget`).
pub const DEFAULT_KSENSOR_GRID: [f64; 5] = [0.25, 0.5, 1.0, 2.0, 4.0];
/// Default cascade stages: the E8 anchor trio (mean exactly 2.45).
pub const DEFAULT_STAGES: [(&str, f64); 3] =
    [("wishart", 0.5), ("two_block", 2.5), ("two_block", 1.8)];

/// Error type mirroring the Python `ValueError`s raised by the control
/// layer (message text is byte-identical where the CLI prints it).
#[derive(Debug, Clone, PartialEq)]
pub struct ControlError(pub String);

impl ControlError {
    fn new(msg: impl Into<String>) -> Self {
        ControlError(msg.into())
    }
}

impl fmt::Display for ControlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::error::Error for ControlError {}

/// Map a [`fp::FreeProbError`] onto the `ValueError` message the Python
/// edition would raise for the same condition (`ser_revert`'s message;
/// the Python original does not append the offending coefficients).
fn py_value_error(e: fp::FreeProbError) -> ControlError {
    match e {
        fp::FreeProbError::SeriesNotInvertible { .. } => ControlError::new(
            "ser_revert: needs b[0]=0 and b[1]!=0 (S-transforms require \
             a nonzero first moment)",
        ),
        fp::FreeProbError::SeriesTooShort { len } => {
            ControlError::new(format!("ser_revert: needs >= 2 coefficients, got {len}"))
        }
    }
}

// ======================================================================
// experiment-layer helpers (ports of research/experiments.py)
// ======================================================================

/// Result of [`phi_star_of_law`] (E1-style: Phi* of a named law via
/// Chebyshev-Gram-Schmidt).  Fields mirror the Python dict keys.
#[derive(Debug, Clone)]
pub struct PhiStarOfLaw {
    /// Law name (`semicircle`, `two_point_soft`, `arcsine_soft`).
    pub law: String,
    /// Softening / variance parameter.
    pub v: f64,
    /// The E1 tail value `partial[-8]` (last 8 partial sums discarded
    /// as burn-in).
    pub phi_star: f64,
    /// All Phi* partial sums `partial[n] = sum_{k<=n} A(q_k)^2`.
    pub partial: Vec<f64>,
    /// Auto support halfwidth `|m[2D]|^(1/2D) · (1 + 3/(8D))`.
    pub halfwidth: f64,
    /// Exact value when known (`1/v` for the semicircle), else `None`.
    pub exact: Option<f64>,
    /// `|phi_star - exact|` when `exact` is known.
    pub error: Option<f64>,
}

/// Phi* of a named law via the E1 recipe (port of
/// `research.experiments.phi_star_of_law`).
///
/// `law` in {semicircle, two_point_soft, arcsine_soft}; the two `*_soft`
/// variants add a semicircle of variance `v` (the softening budget) to
/// the fixed base law (two-point ±1 / centered arcsine on ±0.5).
pub fn phi_star_of_law(law: &str, v: f64, d: usize) -> Result<PhiStarOfLaw, ControlError> {
    if v <= 0.0 {
        return Err(ControlError::new("v must be positive"));
    }
    let ext = 2 * d + 2;
    let (r, exact): (Vec<f64>, Option<f64>) = match law {
        "semicircle" => (fp::semicircle_cumulants(v, ext), Some(1.0 / v)),
        "two_point_soft" => {
            let r2 = fp::cumulants_from_moments(&fp::two_point_moments(1.0, ext), ext)
                .map_err(py_value_error)?;
            (
                fp::boxplus_cumulants(&[&r2, &fp::semicircle_cumulants(v, ext)]),
                None,
            )
        }
        "arcsine_soft" => {
            let ra = fp::cumulants_from_moments(&fp::arcsine_centered_moments(0.5, ext), ext)
                .map_err(py_value_error)?;
            (
                fp::boxplus_cumulants(&[&ra, &fp::semicircle_cumulants(v, ext)]),
                None,
            )
        }
        _ => {
            return Err(ControlError::new(format!("unknown law '{law}'")));
        }
    };
    let m = fp::moments_from_cumulants(&r, ext);
    let hw = m[2 * d].abs().powf(1.0 / (2.0 * d as f64)) * (1.0 + 3.0 / (8.0 * d as f64));
    let ph = fp::chebyshev_phi_star(&m, hw, d);
    let partial = ph.partial;
    let val = if partial.len() > 8 {
        partial[partial.len() - 8]
    } else {
        partial[partial.len() - 1]
    };
    let error = exact.map(|e| (val - e).abs());
    Ok(PhiStarOfLaw {
        law: law.to_string(),
        v,
        phi_star: val,
        partial,
        halfwidth: hw,
        exact,
        error,
    })
}

/// One row of the decentralization gap table (E7); fields mirror the
/// Python `gap_table` dict keys.
#[derive(Debug, Clone, PartialEq)]
pub struct GapRow {
    /// Observation budget.
    pub w: f64,
    /// Measured Phi*(X ⊞ S_w).
    pub phi_flow: f64,
    /// Gap `Delta = 2/w - Phi*`.
    pub delta: f64,
    /// The proved floor `1/w`.
    pub floor: f64,
    /// `Delta >= 1/w - 1e-9` (the bound check).
    pub bound_ok: bool,
    /// Scaled statistic `w·Delta` (claim B5: -> 1).
    pub w_delta: f64,
}

/// Decentralization gap table `Delta(w) = 2/w - Phi*(mu ⊞ S_w)` (port
/// of `research.experiments.gap_table`, E7-style).
///
/// Returns one row per grid point with the gap, the `1/w` floor and
/// the bound check `Delta >= 1/w`.  `w_grid = None` uses the default
/// grid `[0.2, 0.5, 1, 2, 4]`; an empty explicit grid yields no rows.
pub fn gap_table(w_grid: Option<&[f64]>, d: usize) -> Result<Vec<GapRow>, ControlError> {
    let ws: Vec<f64> = match w_grid {
        Some(g) => g.to_vec(),
        None => DEFAULT_GAP_GRID.to_vec(),
    };
    if ws.iter().any(|&w| w <= 0.0) {
        return Err(ControlError::new("every w in w_grid must be positive"));
    }
    let ext = 2 * d + 2;
    let r_base = fp::cumulants_from_moments(&fp::two_point_moments(1.0, ext), ext)
        .map_err(py_value_error)?;
    let mut rows = Vec::with_capacity(ws.len());
    for &w in &ws {
        let r = fp::boxplus_cumulants(&[&r_base, &fp::semicircle_cumulants(w, ext)]);
        let m = fp::moments_from_cumulants(&r, ext);
        let hw = m[2 * d].abs().powf(1.0 / (2.0 * d as f64)) * (1.0 + 3.0 / (8.0 * d as f64));
        let ph = fp::chebyshev_phi_star(&m, hw, d);
        let val = if ph.partial.len() > 8 {
            ph.partial[ph.partial.len() - 8]
        } else {
            ph.partial[ph.partial.len() - 1]
        };
        let delta = 2.0 / w - val;
        rows.push(GapRow {
            w,
            phi_flow: val,
            delta,
            floor: 1.0 / w,
            bound_ok: delta >= 1.0 / w - 1e-9,
            w_delta: delta * w,
        });
    }
    Ok(rows)
}

/// Free cascade moment prediction (port of
/// `research.experiments.cascade_moments`, E3/E8-style) — the
/// computation behind cli.py's `cascade` command.
///
/// `stages` is a list of `(kind, param)` with kind in {wishart,
/// two_block}: `wishart` param = aspect lambda of the mean-1 MP law
/// (`r_n = lam^(n-1)`), `two_block` param = alpha (law {1, alpha} with
/// equal weights).  The predicted moments of the product law with
/// S-transform `S_{A1} · ... · S_{Ak}` are returned; the default trio
/// [`DEFAULT_STAGES`] has mean exactly 2.45 (the E8 anchor).
pub fn cascade_prediction(
    stages: Option<&[(String, f64)]>,
    d: usize,
) -> Result<CascadePrediction, ControlError> {
    let stages: Vec<(String, f64)> = match stages {
        Some(s) => s.to_vec(),
        None => DEFAULT_STAGES
            .iter()
            .map(|&(k, p)| (k.to_string(), p))
            .collect(),
    };
    if stages.is_empty() {
        return Err(ControlError::new(
            "cascade_prediction needs at least one stage",
        ));
    }
    let mut s: Option<Vec<f64>> = None;
    for (kind, p) in &stages {
        let m: Vec<f64> = match kind.as_str() {
            // mean-1 MP (E3/E8 convention): r_n = lam^(n-1)
            "wishart" => {
                let mut r = vec![0.0; d + 1];
                for (n, rn) in r.iter_mut().enumerate().skip(1) {
                    *rn = p.powf((n - 1) as f64);
                }
                fp::moments_from_cumulants(&r, d)
            }
            "two_block" => {
                let mut m = vec![0.0; d + 1];
                m[0] = 1.0;
                for (n, mn) in m.iter_mut().enumerate().skip(1) {
                    *mn = 0.5 * (1.0 + p.powf(n as f64));
                }
                m
            }
            _ => return Err(ControlError::new(kind.clone())),
        };
        let sk = fp::s_from_moments(&m, d).map_err(py_value_error)?;
        s = Some(match s {
            None => sk,
            Some(prev) => fp::boxtimes_s(&prev, &sk, d),
        });
    }
    let s = s.expect("stages is non-empty, so S was set");
    let m_p = fp::moments_from_s(&s, d).map_err(py_value_error)?;
    let mean = m_p[1];
    Ok(CascadePrediction {
        stages,
        moments: m_p,
        mean,
    })
}

/// Result of [`cascade_prediction`]; fields mirror the Python dict
/// keys `stages`, `moments`, `mean`.
#[derive(Debug, Clone)]
pub struct CascadePrediction {
    /// The `(kind, param)` stages, in order.
    pub stages: Vec<(String, f64)>,
    /// Predicted moments `m_0..m_D` of the product law.
    pub moments: Vec<f64>,
    /// Predicted mean `m_1` (2.45 for the E8 anchor trio).
    pub mean: f64,
}

// ======================================================================
// helpers (ports of control.py's private functions)
// ======================================================================

/// Phi* of `(two-point ±a) ⊞ S(w)` via the E1 recipe (Python
/// `_phi_flow_two_point`).
///
/// Same pipeline as [`phi_star_of_law`](`"two_point_soft"`) — which
/// hardcodes a = 1 — for an arbitrary atom radius `a`: cumulants add
/// under ⊞, moments from cumulants, support halfwidth from the (2D)-th
/// root of `m_{2D}` (with the `+3/(8D)` safety margin), Chebyshev basis
/// plus Gram-Schmidt Phi* partial sums, and the `partial[-8]` tail
/// convention of E1.
fn phi_flow_two_point(a: f64, w: f64, d: usize) -> Result<f64, ControlError> {
    let ext = 2 * d + 4;
    let r = fp::boxplus_cumulants(&[
        &fp::cumulants_from_moments(&fp::two_point_moments(a, ext), ext).map_err(py_value_error)?,
        &fp::semicircle_cumulants(w, ext),
    ]);
    let m = fp::moments_from_cumulants(&r, ext);
    let hw = m[2 * d].abs().powf(1.0 / (2.0 * d as f64)) * (1.0 + 3.0 / (8.0 * d as f64));
    let ph = fp::chebyshev_phi_star(&m, hw, d);
    let partial = ph.partial;
    Ok(if partial.len() > 8 {
        partial[partial.len() - 8]
    } else {
        partial[partial.len() - 1]
    })
}

/// One row of the dissipation corridor table (Python `_corridor_row`).
fn corridor_row(v0: f64, w: f64, phi_flow: f64) -> CorridorRow {
    CorridorRow {
        w,
        phi_flow,
        cr_floor: 1.0 / (v0 + w),    // free Cramer-Rao: Phi* >= 1/Var
        blachman_ceiling: 1.0 / w,   // Blachman / free Stam: Phi* <= 1/w
        w_delta: 2.0 - w * phi_flow, // E7: w*Delta -> 1
        in_corridor: (1.0 / (v0 + w)) - CORRIDOR_TOL <= phi_flow
            && phi_flow <= (1.0 / w) + CORRIDOR_TOL,
    }
}

/// The row of `rows` with the largest `w` (Python's
/// `max(rows, key=lambda r: r["w"])`: first maximum wins on ties).
fn row_of_max_w(rows: &[CorridorRow]) -> &CorridorRow {
    let mut best = &rows[0];
    for r in &rows[1..] {
        if r.w > best.w {
            best = r;
        }
    }
    best
}

// ======================================================================
// experiment 1: the dissipation corridor
// ======================================================================

/// One row of the corridor table; fields mirror the Python dict keys
/// `w`, `phi_flow`, `cr_floor`, `blachman_ceiling`, `w_delta`,
/// `in_corridor`.
#[derive(Debug, Clone, PartialEq)]
pub struct CorridorRow {
    /// Observation budget.
    pub w: f64,
    /// Measured Phi* of the flow X_0 ⊞ S(w).
    pub phi_flow: f64,
    /// Free Cramer-Rao floor `1/(v0 + w)`.
    pub cr_floor: f64,
    /// Blachman ceiling `1/w` (conditional, claim A6).
    pub blachman_ceiling: f64,
    /// Gap statistic `2 - w·Phi*` (limit 1 by E7).
    pub w_delta: f64,
    /// `cr_floor - tol <= phi_flow <= blachman_ceiling + tol`.
    pub in_corridor: bool,
}

/// Claim-status strings of [`DissipationCorridor`] (the Python
/// `statuses` dict).
#[derive(Debug, Clone, PartialEq)]
pub struct CorridorStatuses {
    /// Status of the measured Phi* values.
    pub phi_values: &'static str,
    /// Status of the corridor membership.
    pub corridor: &'static str,
}

/// Result of [`dissipation_corridor`]; fields mirror the Python dict
/// keys `v0`, `rows`, `w_delta_limit`, `statuses`.
#[derive(Debug, Clone)]
pub struct DissipationCorridor {
    /// Variance of the base law.
    pub v0: f64,
    /// One row per grid point.
    pub rows: Vec<CorridorRow>,
    /// `w_delta` at the largest w on the grid (E7 limit 1).
    pub w_delta_limit: f64,
    /// Claim-status strings.
    pub statuses: CorridorStatuses,
}

/// Dissipation corridor for the observation-channel flow (port of
/// `control.dissipation_corridor`).
///
/// The loop's observation channel spends budget w: the base law X_0
/// (two-point ±sqrt(v0), variance v0) is driven along the free heat flow
/// `X_t = X_0 ⊞ S(w)`.  For each w on the grid the table reports the
/// measured Phi*(X_t) (`phi_flow`, E1/E7-verified numerics), the free
/// Cramer-Rao floor `1/(v0 + w)`, the Blachman ceiling `1/w`
/// (conditional on claim A6), the gap statistic `w_delta = 2 - w·Phi*`
/// (limit 1 by E7), and whether the measured value stays inside the
/// corridor.
///
/// `v0 == 1.0` uses the validated `phi_star_of_law("two_point_soft")`
/// path; any other v0 recomputes the moments from
/// `two_point_moments(sqrt(v0))` through the same recipe (the library
/// call hardcodes ±1).
pub fn dissipation_corridor(
    v0: f64,
    w_grid: Option<&[f64]>,
    d: usize,
) -> Result<DissipationCorridor, ControlError> {
    if v0 <= 0.0 {
        return Err(ControlError::new("v0 must be positive"));
    }
    let ws: Vec<f64> = match w_grid {
        Some(g) => g.to_vec(),
        None => DEFAULT_CORRIDOR_GRID.to_vec(),
    };
    if ws.is_empty() {
        return Err(ControlError::new("w_grid must be non-empty"));
    }
    if ws.iter().any(|&w| w <= 0.0) {
        return Err(ControlError::new("every w in w_grid must be positive"));
    }

    let mut rows = Vec::with_capacity(ws.len());
    if v0 == 1.0 {
        // validated path: base law two-point ±1 (hardcoded in the library)
        for &w in &ws {
            let phi = phi_star_of_law("two_point_soft", w, d)?.phi_star;
            rows.push(corridor_row(v0, w, phi));
        }
    } else {
        // general base law two-point ±sqrt(v0): same recipe, computed here
        let a = v0.powf(0.5);
        for &w in &ws {
            rows.push(corridor_row(v0, w, phi_flow_two_point(a, w, d)?));
        }
    }

    let w_delta_limit = row_of_max_w(&rows).w_delta;
    Ok(DissipationCorridor {
        v0,
        rows,
        w_delta_limit,
        statuses: CorridorStatuses {
            phi_values: "verified (E1/E7)",
            corridor: "conditional (Blachman ceiling, claim A6)",
        },
    })
}

/// [`dissipation_corridor`] with the Python default `D = 32`.
pub fn dissipation_corridor_default(
    v0: f64,
    w_grid: Option<&[f64]>,
) -> Result<DissipationCorridor, ControlError> {
    dissipation_corridor(v0, w_grid, 32)
}

// ======================================================================
// experiment 2: random-gain consensus margins
// ======================================================================

/// Claim-status strings of [`ConsensusMargins`].
#[derive(Debug, Clone, PartialEq)]
pub struct ConsensusStatuses {
    /// Status of the moment prediction.
    pub moment_prediction: &'static str,
    /// Status of the Cantelli bound.
    pub cantelli: &'static str,
}

/// Result of [`consensus_margins`]; fields mirror the Python dict keys
/// `stages`, `mean`, `variance`, `threshold`,
/// `cantelli_p_ge_threshold`, `moments_1_to_4`, `statuses`.
#[derive(Debug, Clone)]
pub struct ConsensusMargins {
    /// The `(kind, param)` cascade stages.
    pub stages: Vec<(String, f64)>,
    /// Predicted loop-gain mean.
    pub mean: f64,
    /// Predicted loop-gain variance.
    pub variance: f64,
    /// The crossing threshold.
    pub threshold: f64,
    /// Cantelli upper bound `P(gain >= threshold)`.
    pub cantelli_p_ge_threshold: f64,
    /// Predicted moments `m_1..m_4`.
    pub moments_1_to_4: Vec<f64>,
    /// Claim-status strings.
    pub statuses: ConsensusStatuses,
}

/// Cantelli gain-crossing margin for a random-gain consensus loop
/// (port of `control.consensus_margins`).
///
/// The loop gain of the cascade is the product law with S-transform
/// `S_{A1} · ... · S_{Ak}` (E3/E8-verified prediction,
/// [`cascade_prediction`]).  From the predicted moments m1..m4 the table
/// carries the mean, the variance, and the Cantelli (one-sided Chebyshev)
/// upper bound `P(gain >= threshold) <= var / (var + (threshold -
/// mean)^2)` (proved, classical; the bound is 1.0 when `threshold <=
/// mean`).  Default stages are the E8 anchor trio with mean exactly
/// 2.45.
pub fn consensus_margins(
    stages: Option<&[(String, f64)]>,
    threshold: f64,
    d: usize,
) -> Result<ConsensusMargins, ControlError> {
    if d < 4 {
        return Err(ControlError::new("D must be >= 4 (need moments m1..m4)"));
    }
    let stages: Vec<(String, f64)> = match stages {
        Some(s) => s.to_vec(),
        None => DEFAULT_STAGES
            .iter()
            .map(|&(k, p)| (k.to_string(), p))
            .collect(),
    };
    let out = cascade_prediction(Some(&stages), d)?;
    let m = &out.moments;
    let mean = m[1];
    let var = m[2] - mean * mean;
    let cantelli = if threshold > mean {
        var / (var + (threshold - mean) * (threshold - mean))
    } else {
        1.0
    };
    Ok(ConsensusMargins {
        stages,
        mean,
        variance: var,
        threshold,
        cantelli_p_ge_threshold: cantelli,
        moments_1_to_4: m[1..5].to_vec(),
        statuses: ConsensusStatuses {
            moment_prediction: "verified (E3/E8)",
            cantelli: "proved (classical)",
        },
    })
}

/// [`consensus_margins`] with the Python default `D = 24`.
pub fn consensus_margins_default(
    stages: Option<&[(String, f64)]>,
    threshold: f64,
) -> Result<ConsensusMargins, ControlError> {
    consensus_margins(stages, threshold, 24)
}

// ======================================================================
// experiment 3: k-sensor coordination budget (S1 conjecture explorer)
// ======================================================================

/// One row of the k-sensor table; fields mirror the Python dict keys
/// (`phi_star_X` -> `phi_star_x`).
#[derive(Debug, Clone, PartialEq)]
pub struct KSensorRow {
    /// Number of sensors.
    pub k: usize,
    /// Per-sensor budget w.
    pub w: f64,
    /// Phi* of the base law (two-point ±1 ⊞ S(0.2), E1).
    pub phi_star_x: f64,
    /// The CONJECTURED tuple value `phi_star_x + k·2/w`.
    pub conjectured_phi_tuple: f64,
    /// The conjectured budget `k·2/w`.
    pub budget: f64,
    /// Candidate floor `k/(2w)`.
    pub candidate_floor: f64,
    /// Claim status of the row ('proved (Thm B) for k=1' / conjectured).
    pub status: &'static str,
}

/// Claim-status strings of [`KSensorBudget`].
#[derive(Debug, Clone, PartialEq)]
pub struct KSensorStatuses {
    /// Status of the k-tuple formula.
    pub tuple_formula: &'static str,
    /// Status of the budget claim.
    pub budget: &'static str,
    /// Status of the proved k = 1 case.
    pub theorem_b_k1: &'static str,
}

/// Result of [`k_sensor_budget`]; fields mirror the Python dict keys.
#[derive(Debug, Clone)]
pub struct KSensorBudget {
    /// Number of sensors.
    pub k: usize,
    /// One row per grid point.
    pub rows: Vec<KSensorRow>,
    /// Claim-status strings.
    pub statuses: KSensorStatuses,
    /// The catalog problem this explores (`"S1"`).
    pub target: &'static str,
    /// The CONJECTURE disclaimer.
    pub note: &'static str,
}

/// Coordination-budget explorer for catalog problem S1 (port of
/// `control.k_sensor_budget`).  CONJECTURE.
///
/// Base observation-channel budget per sensor: 2/w (Theorem B, proved
/// for k = 1).  The k-tuple conjecture under exploration:
/// `Phi*(X; Y_1..Y_k) = Phi*(X) + k·(2/w)` [UNPROVEN for k >= 2].
///
/// The base law is the softened two-point ±1 ⊞ S(0.2) (E1: Phi* about
/// 2.56), so every row reports the CONJECTURED tuple value
/// `phi_star_x + k·2/w` and the candidate floor `k/(2w)`.  Nothing in
/// this output is a verified prediction for k >= 2: the row-level
/// `status` strings and the `statuses` / `note` fields say so
/// explicitly.
///
/// `k` follows the Python `int` convention: `k < 1` is an error (the
/// CLI rejects it before the call for nonnegative parses).
pub fn k_sensor_budget(
    k: i64,
    w: Option<f64>,
    w_grid: Option<&[f64]>,
    d: usize,
) -> Result<KSensorBudget, ControlError> {
    if k < 1 {
        return Err(ControlError::new("k must be >= 1"));
    }
    let k = k as usize;
    let grid: Vec<f64> = if let Some(w) = w {
        vec![w]
    } else if let Some(g) = w_grid {
        g.to_vec()
    } else {
        DEFAULT_KSENSOR_GRID.to_vec()
    };
    if grid.iter().any(|&x| x <= 0.0) {
        return Err(ControlError::new("every w must be positive"));
    }

    let phi_star_x = phi_star_of_law("two_point_soft", 0.2, d)?.phi_star;
    let row_status = if k == 1 {
        "proved (Thm B) for k=1"
    } else {
        "conjectured (catalog S1, k-tuple formula unproven for k>=2)"
    };

    let mut rows = Vec::with_capacity(grid.len());
    for &wv in &grid {
        let budget = k as f64 * 2.0 / wv;
        rows.push(KSensorRow {
            k,
            w: wv,
            phi_star_x,
            conjectured_phi_tuple: phi_star_x + budget,
            budget,
            candidate_floor: k as f64 / (2.0 * wv),
            status: row_status,
        });
    }

    Ok(KSensorBudget {
        k,
        rows,
        statuses: KSensorStatuses {
            tuple_formula: "conjectured (catalog S1)",
            budget: "conjectured (follows from tuple formula)",
            theorem_b_k1: "proved (Thm B, Iteration 2)",
        },
        target: "S1",
        note: "CONJECTURE explorer (catalog problem S1): the k-tuple \
               formula Phi*(X; Y_1..Y_k) = Phi*(X) + k*(2/w) is proved \
               only for k = 1 (Theorem B); for k >= 2 it is unproven, so \
               every 'conjectured_phi_tuple' below is a conjecture, not \
               a verified prediction.",
    })
}

/// [`k_sensor_budget`] with the Python default `D = 24`.
pub fn k_sensor_budget_default(
    k: i64,
    w: Option<f64>,
    w_grid: Option<&[f64]>,
) -> Result<KSensorBudget, ControlError> {
    k_sensor_budget(k, w, w_grid, 24)
}

// ======================================================================
// tests: golden vectors vs the Python edition + documented invariants
// ======================================================================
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
                "{what}[{i}]: got {g:.17e}, want {w:.17e}, rel err {:.3e} > 1e-12",
                rel_err(g, w)
            );
        }
    }

    fn stages(v: &[(&str, f64)]) -> Vec<(String, f64)> {
        v.iter().map(|&(k, p)| (k.to_string(), p)).collect()
    }

    // -- phi_star_of_law goldens (generated with the Python edition) --

    #[test]
    fn golden_phi_star_of_law() {
        // semicircle v=0.5, D=24: Phi* = 2 up to 4.4e-16.
        let o = phi_star_of_law("semicircle", 0.5, 24).unwrap();
        assert_eq!(o.law, "semicircle");
        assert_rel(o.phi_star, 2.0000000000000004, "phi_star");
        assert_rel(o.halfwidth, 1.283871814903865, "halfwidth");
        assert_series(
            &o.partial,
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
            "semicircle partials",
        );
        assert_eq!(o.exact, Some(2.0));
        assert_rel(o.error.unwrap(), 4.440892098500626e-16, "error");
        // machine anchor: Phi*(S(0.5)) = 2 to 1e-15.
        assert!(o.error.unwrap() < 1e-15);

        // semicircle v=0.7, D=16.
        let o = phi_star_of_law("semicircle", 0.7, 16).unwrap();
        assert_rel(o.exact.unwrap(), 1.0 / 0.7, "exact 1/v");
        assert_rel(o.phi_star, 1.4285714285714284, "phi_star v=0.7");
        assert_eq!(o.partial.len(), 17);

        // two_point_soft v=0.5, D=24 (E1 tail convention partial[-8]).
        let o = phi_star_of_law("two_point_soft", 0.5, 24).unwrap();
        assert_eq!(o.exact, None);
        assert_rel(o.phi_star, 1.0643316245319052, "tps v=0.5 phi_star");
        assert_rel(o.halfwidth, 1.9237317880058078, "tps v=0.5 halfwidth");
        assert_eq!(o.partial.len(), 25);
        assert_rel(o.partial[23], 1.0662523066785687, "tps v=0.5 last partial");
        assert_rel(o.partial[0], 0.0, "tps partial[0]");

        // two_point_soft v=0.2, D=24: the E1 reference value ~2.564.
        let o = phi_star_of_law("two_point_soft", 0.2, 24).unwrap();
        assert_rel(o.phi_star, 2.5639864868560576, "tps v=0.2 phi_star");
        assert_rel(o.halfwidth, 1.5457191925047662, "tps v=0.2 halfwidth");
        assert_eq!(o.partial.len(), 24);
        // last partial: the only golden that drifts above 1e-12 vs the
        // Python reference (2.6e-12, still at the 1e-12 level — the
        // Gram-Schmidt tail at n=24 is the most volatile quantity);
        // phi_star / halfwidth are bit-exact.
        assert!(rel_err(o.partial[23], 2.5641433299034557) <= 1e-11);

        // arcsine_soft v=0.5, D=24.
        let o = phi_star_of_law("arcsine_soft", 0.5, 24).unwrap();
        assert_rel(o.phi_star, 1.6006793002810134, "arcsine phi_star");
        assert_rel(o.halfwidth, 1.4241485268851237, "arcsine halfwidth");
        assert_eq!(o.partial.len(), 25);
        // arcsine last partial: tail drift vs Python is 1.5e-12 (same
        // note as the two_point_soft tail above).
        assert!(rel_err(o.partial[24], 1.6006793002810176) <= 1e-11);

        // errors mirror the Python ValueError texts.
        assert_eq!(
            phi_star_of_law("semicircle", 0.0, 24).unwrap_err().0,
            "v must be positive"
        );
        assert_eq!(
            phi_star_of_law("bogus", 0.5, 24).unwrap_err().0,
            "unknown law 'bogus'"
        );
    }

    // -- gap_table goldens + the E7 bound invariant ------------------

    #[test]
    fn golden_gap_table() {
        let rows = gap_table(None, 32).unwrap();
        let want = [
            (
                0.2,
                2.5640967870893325,
                7.4359032129106675,
                5.0,
                1.4871806425821337,
            ),
            (
                0.5,
                1.0658858093921424,
                2.9341141906078576,
                2.0,
                1.4670570953039288,
            ),
            (
                1.0,
                0.5716419681442277,
                1.4283580318557723,
                1.0,
                1.4283580318557723,
            ),
            (
                2.0,
                0.339681092649707,
                0.6603189073502931,
                0.5,
                1.3206378147005862,
            ),
            (
                4.0,
                0.20038141978315768,
                0.2996185802168423,
                0.25,
                1.1984743208673692,
            ),
        ];
        assert_eq!(rows.len(), 5);
        for (r, &(w, phi, delta, floor, w_delta)) in rows.iter().zip(want.iter()) {
            assert_rel(r.w, w, "gap w");
            assert_rel(r.phi_flow, phi, "gap phi_flow");
            assert_rel(r.delta, delta, "gap delta");
            assert_rel(r.floor, floor, "gap floor");
            assert_rel(r.w_delta, w_delta, "gap w_delta");
            assert!(r.bound_ok, "Delta >= 1/w bound must hold at w={w}");
        }
        // INVARIANT (E7, proved): Delta(w) >= 1/w on the grid.
        let fine = [0.15, 0.3, 0.7, 1.5, 3.0, 6.0];
        for r in gap_table(Some(&fine), 24).unwrap() {
            assert!(r.delta >= r.floor - 1e-9, "gap bound violated at w={}", r.w);
        }
        // D=24 grid golden.
        let rows = gap_table(Some(&[0.5, 1.0, 2.0]), 24).unwrap();
        let want = [
            (1.0643316245319052, 1.4678341877340473),
            (0.5716419669702073, 1.4283580330297927),
            (0.3396777433998864, 1.3206445132002274),
        ];
        for (r, &(phi, w_delta)) in rows.iter().zip(want.iter()) {
            assert_rel(r.phi_flow, phi, "gap D24 phi_flow");
            assert_rel(r.w_delta, w_delta, "gap D24 w_delta");
        }
        // single-point grid.
        let rows = gap_table(Some(&[0.25]), 24).unwrap();
        assert_eq!(rows.len(), 1);
        assert!(rows[0].bound_ok);
        // empty explicit grid: no rows, no error.
        assert!(gap_table(Some(&[]), 24).unwrap().is_empty());
        assert_eq!(
            gap_table(Some(&[0.5, -0.1]), 24).unwrap_err().0,
            "every w in w_grid must be positive"
        );
    }

    // -- cascade goldens + the E8 mean anchor ------------------------

    #[test]
    fn golden_cascade() {
        // default E8 trio at D=24: mean 2.45 (anchor, see below),
        // moments pinned to the Python reference.
        let o = cascade_prediction(None, 24).unwrap();
        assert_eq!(
            o.stages,
            stages(&[("wishart", 0.5), ("two_block", 2.5), ("two_block", 1.8)])
        );
        assert_series(
            &o.moments[..10],
            &[
                1.0,
                2.4499999999999997,
                10.59625,
                58.66065625000001,
                366.9962570312502,
                2467.9329826757835,
                17410.04711497121,
                127092.99954499642,
                951934.4806713811,
                7274400.957644513,
            ],
            "cascade moments",
        );
        // ANCHOR (E8): the predicted mean is exactly 2.45 = 1.0 · 1.75 · 1.4
        // (the float lands one ulp below the decimal: 2.4499999999999997).
        assert!(
            (o.mean - 2.45).abs() <= 1e-12,
            "cascade mean {} != 2.45 (E8 anchor)",
            o.mean
        );
        assert_eq!(o.mean.to_string(), "2.4499999999999997");

        // single wishart stage lam=0.7: mean-1 MP, m1 = 1 exactly.
        let o = cascade_prediction(Some(&stages(&[("wishart", 0.7)])), 24).unwrap();
        assert_series(
            &o.moments[..8],
            &[1.0, 1.0, 1.7, 3.59, 8.483, 21.4701, 56.91957, 156.032619],
            "cascade wishart 0.7",
        );

        // two two-block stages at D=20 (mean-1.75 x mean-1.4 = 2.45).
        let o = cascade_prediction(Some(&stages(&[("two_block", 2.5), ("two_block", 1.8)])), 20)
            .unwrap();
        assert_rel(o.mean, 2.4499999999999997, "two-block-only mean");
        assert_rel(o.moments[2], 7.595, "two-block-only m2");

        // unknown stage kind mirrors Python's ValueError(kind).
        assert_eq!(
            cascade_prediction(Some(&stages(&[("foo", 1.0)])), 24)
                .unwrap_err()
                .0,
            "foo"
        );
        // a degenerate two-block (p = -1: m1 = 0) fails in ser_revert with
        // the Python message.
        assert_eq!(
            cascade_prediction(Some(&stages(&[("two_block", -1.0)])), 24)
                .unwrap_err()
                .0,
            "ser_revert: needs b[0]=0 and b[1]!=0 (S-transforms require \
             a nonzero first moment)"
        );
    }

    // -- dissipation corridor goldens + ordering invariant -----------

    #[test]
    fn golden_dissipation_corridor() {
        // default: v0 = 1, grid [0.25..8], D = 32.
        let o = dissipation_corridor_default(1.0, None).unwrap();
        assert_eq!(o.rows.len(), 6);
        let want: [(f64, f64, f64, f64); 6] = [
            (2.064425466209745, 0.8, 4.0, 1.4838936334475639),
            (
                1.0658858093921424,
                0.6666666666666666,
                2.0,
                1.4670570953039288,
            ),
            (0.5716419681442277, 0.5, 1.0, 1.4283580318557723),
            (
                0.339681092649707,
                0.3333333333333333,
                0.5,
                1.3206378147005862,
            ),
            (0.20038141978315768, 0.2, 0.25, 1.1984743208673692),
            (
                0.11112910201118348,
                0.1111111111111111,
                0.125,
                1.1109671839105322,
            ),
        ];
        for (r, &(phi, floor, ceil, w_delta)) in o.rows.iter().zip(want.iter()) {
            assert_rel(r.phi_flow, phi, "corridor phi_flow");
            assert_rel(r.cr_floor, floor, "corridor cr_floor");
            assert_rel(r.blachman_ceiling, ceil, "corridor blachman_ceiling");
            assert_rel(r.w_delta, w_delta, "corridor w_delta");
            assert!(r.in_corridor, "corridor membership at w={}", r.w);
            // INVARIANT: corridor bounds are ordered,
            // cr_floor <= phi_flow <= blachman_ceiling (within tol).
            assert!(r.cr_floor <= r.blachman_ceiling);
            assert!(r.cr_floor - CORRIDOR_TOL <= r.phi_flow);
            assert!(r.phi_flow <= r.blachman_ceiling + CORRIDOR_TOL);
        }
        assert_rel(o.w_delta_limit, 1.1109671839105322, "w_delta_limit");
        assert_eq!(o.statuses.phi_values, "verified (E1/E7)");
        assert_eq!(
            o.statuses.corridor,
            "conditional (Blachman ceiling, claim A6)"
        );

        // general base law v0 = 0.5, D = 24 (the _phi_flow_two_point
        // path, since the library call hardcodes +/-1).
        let o = dissipation_corridor(0.5, Some(&[0.25, 0.5, 1.0, 2.0]), 24).unwrap();
        let want = [
            (2.1255885812522397, 1.3333333333333333, 1.46860285468694),
            (1.1432839344675017, 1.0, 1.428358032766249),
            (0.6793554867767609, 0.6666666666666666, 1.3206445132232392),
            (0.4007628395663279, 0.4, 1.1984743208673443),
        ];
        for (r, &(phi, floor, w_delta)) in o.rows.iter().zip(want.iter()) {
            assert_rel(r.phi_flow, phi, "corridor v0.5 phi_flow");
            assert_rel(r.cr_floor, floor, "corridor v0.5 cr_floor");
            assert_rel(r.w_delta, w_delta, "corridor v0.5 w_delta");
            assert!(r.in_corridor);
        }
        assert_rel(o.w_delta_limit, 1.1984743208673443, "v0.5 w_delta_limit");

        // E7: w*Delta -> 1 from above as w grows on the default grid.
        assert!(o.w_delta_limit > 1.0 && o.w_delta_limit < 1.2);

        // error paths mirror Python's ValueErrors.
        assert_eq!(
            dissipation_corridor(0.0, None, 32).unwrap_err().0,
            "v0 must be positive"
        );
        assert_eq!(
            dissipation_corridor(1.0, Some(&[]), 32).unwrap_err().0,
            "w_grid must be non-empty"
        );
        assert_eq!(
            dissipation_corridor(1.0, Some(&[0.5, 0.0]), 32)
                .unwrap_err()
                .0,
            "every w in w_grid must be positive"
        );
    }

    // -- consensus margins goldens -----------------------------------

    #[test]
    fn golden_consensus_margins() {
        let o = consensus_margins_default(None, 3.0).unwrap();
        assert_eq!(o.stages.len(), 3);
        assert_rel(o.mean, 2.4499999999999997, "consensus mean");
        assert_rel(o.variance, 4.593750000000001, "consensus variance");
        assert_rel(
            o.cantelli_p_ge_threshold,
            0.9382180239979576,
            "cantelli t=3",
        );
        assert_series(
            &o.moments_1_to_4,
            &[
                2.4499999999999997,
                10.59625,
                58.66065625000001,
                366.9962570312502,
            ],
            "consensus moments 1..4",
        );
        assert_eq!(o.statuses.moment_prediction, "verified (E3/E8)");
        assert_eq!(o.statuses.cantelli, "proved (classical)");

        // threshold <= mean: Cantelli bound is 1.0 (proved convention).
        let o = consensus_margins_default(None, 2.0).unwrap();
        assert_eq!(o.cantelli_p_ge_threshold, 1.0);

        // single-stage cascade.
        let o = consensus_margins(Some(&stages(&[("wishart", 0.5)])), 3.0, 24).unwrap();
        assert_rel(o.mean, 1.0, "wishart-only mean");
        assert_rel(o.variance, 0.5, "wishart-only variance");
        // Var = m2 - m1^2; mean-1 MP(0.5): m2 = 1.5.
        assert_rel(o.moments_1_to_4[1], 1.5, "wishart-only m2");

        // D < 4 mirrors the Python ValueError.
        assert_eq!(
            consensus_margins(None, 3.0, 3).unwrap_err().0,
            "D must be >= 4 (need moments m1..m4)"
        );
    }

    // -- k-sensor budget goldens (CONJECTURE explorer) ----------------

    #[test]
    fn golden_k_sensor_budget() {
        let o = k_sensor_budget_default(2, None, None).unwrap();
        assert_eq!(o.k, 2);
        assert_eq!(o.target, "S1");
        assert_eq!(o.rows.len(), 5);
        let want = [
            (0.25, 18.56398648685606, 16.0, 4.0),
            (0.5, 10.563986486856058, 8.0, 2.0),
            (1.0, 6.563986486856058, 4.0, 1.0),
            (2.0, 4.563986486856058, 2.0, 0.5),
            (4.0, 3.5639864868560576, 1.0, 0.25),
        ];
        for (r, &(w, tuple, budget, floor)) in o.rows.iter().zip(want.iter()) {
            assert_rel(r.w, w, "ksensors w");
            assert_rel(r.phi_star_x, 2.5639864868560576, "ksensors phi_star_x");
            assert_rel(r.conjectured_phi_tuple, tuple, "ksensors tuple");
            assert_rel(r.budget, budget, "ksensors budget");
            assert_rel(r.candidate_floor, floor, "ksensors floor");
            assert_eq!(r.k, 2);
            assert_eq!(
                r.status,
                "conjectured (catalog S1, k-tuple formula unproven for k>=2)"
            );
        }
        assert_eq!(o.statuses.tuple_formula, "conjectured (catalog S1)");
        assert_eq!(
            o.statuses.budget,
            "conjectured (follows from tuple formula)"
        );
        assert_eq!(o.statuses.theorem_b_k1, "proved (Thm B, Iteration 2)");
        assert!(o.note.contains("CONJECTURE explorer"));
        assert!(o.note.contains("unproven"));

        // k = 1: the proved Theorem-B row.
        let o = k_sensor_budget_default(1, None, None).unwrap();
        assert_eq!(o.rows[0].status, "proved (Thm B) for k=1");
        assert_rel(
            o.rows[0].conjectured_phi_tuple,
            10.563986486856058,
            "k=1 tuple",
        );

        // k = 3 at a single w.
        let o = k_sensor_budget_default(3, Some(0.7), None).unwrap();
        assert_eq!(o.rows.len(), 1);
        assert_rel(o.rows[0].budget, 8.571428571428571, "k=3 budget");
        assert_rel(o.rows[0].candidate_floor, 2.142857142857143, "k=3 floor");
        assert_rel(
            o.rows[0].conjectured_phi_tuple,
            11.135415058284629,
            "k=3 tuple",
        );

        // wgrid variant.
        let o = k_sensor_budget_default(2, None, Some(&[0.25, 1.0, 4.0])).unwrap();
        assert_eq!(o.rows.len(), 3);

        // error paths.
        assert_eq!(
            k_sensor_budget(0, None, None, 24).unwrap_err().0,
            "k must be >= 1"
        );
        assert_eq!(
            k_sensor_budget_default(2, Some(-0.5), None).unwrap_err().0,
            "every w must be positive"
        );
    }
}
