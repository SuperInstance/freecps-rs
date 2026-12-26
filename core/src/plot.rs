//! plot.rs — a zero-dependency SVG plotting engine for the freecps
//! research workbench (Rust replacement for the matplotlib layer of
//! `freecps/plotting.py`).
//!
//! This module is a pure rendering library: callers (the numerics and
//! Monte-Carlo modules) inject their data as [`Series`] values, and the
//! renderer produces a deterministic, standalone SVG line chart with
//! matplotlib-style conventions — auto-computed data ranges with a
//! small padding (overridable), "nice" 1/2/5×10^k axis ticks, a subtle
//! grid, axes, axis titles, a figure title, and a legend placed OUTSIDE
//! the plot area on the right.
//!
//! # Flagship-figure recipes
//!
//! The four flagship figures of the Python workbench map onto this API
//! as follows:
//!
//! * *Phi-star convergence vs order* — one [`Plot`], one [`Series`] per
//!   law (x = orthonormalization index n, y = partial sums) plus one
//!   dashed horizontal reference [`Series`] at the exact limit 1/v.
//! * *Decentralization gap* — one [`Plot`] per panel: the top panel
//!   holds the gap Delta(w) plus the dashed 1/w floor (and optionally
//!   the dashed 2/w asymptote), the bottom panel holds w*Delta(w) plus
//!   a dashed reference at the proved limit 1.
//! * *Dissipation corridor* — one [`Plot`], three curves: the dashed
//!   Blachman ceiling 1/w, the dashed free Cramer-Rao floor 1/(v0+w)
//!   and the measured Phi-star of the flow. (The shaded band of the
//!   Python figure is represented by its two dashed boundary curves;
//!   filled areas are not supported.)
//! * *Theory vs simulation* — one [`Plot`]: the exact boxplus series
//!   prediction and the seeded Monte-Carlo spectral moments as two
//!   [`Series`] over the moment order k (rendered as lines, since
//!   bar charts and markers are out of scope).
//!
//! # Determinism
//!
//! The renderer uses only total IEEE-754 operations (+, −, ×, ÷ and
//! correctly-rounded formatting) and visits every collection in
//! insertion order — no random numbers, no hash maps, no clocks — so
//! the same input produces a byte-identical SVG on every run.
//!
//! # Limits
//!
//! * Linear axes only. Log axes (the Python figures use them for the
//!   gap and corridor plots) are emulated by the caller taking `log10`
//!   of the data and passing explicit ticks via [`Plot::set_x_ticks`]
//!   or [`Plot::set_y_ticks`], e.g. ticks at `log10(0.25), 0.0,
//!   log10(4)` labelled "0.25", "1", "4", with the range set in the
//!   transformed space.
//! * Polylines only: no markers, scatter dots, bars, fills,
//!   annotations or multi-panel figures (render one [`Plot`] per
//!   panel).
//! * Non-finite points (`NaN`, ±inf) are dropped, and `xs`/`ys` are
//!   zipped to the shorter length, without panicking.
//! * The legend grows the right margin (shrinking the plot area) down
//!   to a minimum plot width; absurdly wide custom tick labels may be
//!   clipped at the canvas edge.

use std::fmt::Write as _;
use std::io;
use std::path::Path;

// ----------------------------------------------------------------------
// layout constants (pixels)
// ----------------------------------------------------------------------
const MARGIN_TOP: f64 = 46.0; // >= 40 required: figure title
const MARGIN_BOTTOM: f64 = 58.0; // >= 50 required: tick labels + x title
const LEFT_MARGIN_BASE: f64 = 80.0; // >= 70 required: y ticks + rotated y title
const RIGHT_MARGIN_MIN: f64 = 170.0; // legend column
const MIN_PLOT_W: f64 = 40.0;
const MIN_PLOT_H: f64 = 40.0;

const LEGEND_PAD: f64 = 18.0; // plot right edge -> legend stub
const LEGEND_STUB: f64 = 26.0; // legend stub length
const LEGEND_GAP: f64 = 8.0; // legend stub -> label
const LEGEND_RIGHT: f64 = 10.0; // legend label -> canvas edge
const LEGEND_ROW: f64 = 20.0; // one legend row per series

const TICK_FONT: f64 = 12.0;
const AXIS_TITLE_FONT: f64 = 13.0;
const LEGEND_FONT: f64 = 12.0;
const TITLE_FONT: f64 = 16.0;
const TITLE_Y: f64 = 27.0;

const GRID_COLOR: &str = "#dcdcdc";
const AXIS_COLOR: &str = "#444444";
const TICK_TEXT_COLOR: &str = "#333333";
const LABEL_TEXT_COLOR: &str = "#222222";
const TITLE_TEXT_COLOR: &str = "#111111";
const SERIES_WIDTH: f64 = 1.6;
const LEGEND_STUB_WIDTH: f64 = 2.2;
const DASH_ARRAY: &str = "7,5";
const FONT_STACK: &str = "Helvetica, Arial, sans-serif";

// ----------------------------------------------------------------------
// color palette
// ----------------------------------------------------------------------

/// Line color for a [`Series`].
///
/// A small fixed palette of well-separated hues (the tab10 family of
/// matplotlib plus black for reference lines).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Color {
    /// matplotlib tab:blue `#1f77b4` — primary data curve.
    Blue,
    /// matplotlib tab:orange `#ff7f0e` — second curve / Monte-Carlo.
    Orange,
    /// matplotlib tab:green `#2ca02c` — proved bounds / floors.
    Green,
    /// matplotlib tab:red `#d62728` — ceilings / alerts.
    Red,
    /// matplotlib tab:purple `#9467bd`.
    Purple,
    /// matplotlib tab:brown `#8c564b`.
    Brown,
    /// matplotlib tab:gray `#7f7f7f`.
    Gray,
    /// Pure black — exact reference / asymptote lines.
    Black,
}

impl Color {
    /// The six-digit hex code of this color, e.g. `"#1f77b4"`.
    #[must_use]
    pub fn as_hex(&self) -> &'static str {
        match self {
            Color::Blue => "#1f77b4",
            Color::Orange => "#ff7f0e",
            Color::Green => "#2ca02c",
            Color::Red => "#d62728",
            Color::Purple => "#9467bd",
            Color::Brown => "#8c564b",
            Color::Gray => "#7f7f7f",
            Color::Black => "#000000",
        }
    }
}

// ----------------------------------------------------------------------
// series
// ----------------------------------------------------------------------

/// One line to draw: paired x/y samples in data coordinates.
///
/// `xs` and `ys` are zipped to the shorter length; pairs in which
/// either coordinate is non-finite are dropped at render time (they
/// neither break the line nor contribute to the auto-range). A series
/// with `dashed == true` is drawn with a dash pattern — the convention
/// for reference, floor and asymptote curves.
#[derive(Clone, Debug)]
pub struct Series {
    /// Legend label (XML-escaped at render time).
    pub label: String,
    /// Sample abscissas.
    pub xs: Vec<f64>,
    /// Sample ordinates.
    pub ys: Vec<f64>,
    /// Line color.
    pub color: Color,
    /// Draw dashed (reference / asymptote curves) instead of solid.
    pub dashed: bool,
}

impl Series {
    /// Create a solid series from a label and paired x/y samples.
    #[must_use]
    pub fn new(label: impl Into<String>, xs: Vec<f64>, ys: Vec<f64>, color: Color) -> Self {
        Series {
            label: label.into(),
            xs,
            ys,
            color,
            dashed: false,
        }
    }

    /// Builder-style switch to a dashed line (reference curves).
    #[must_use]
    pub fn with_dashed(mut self, dashed: bool) -> Self {
        self.dashed = dashed;
        self
    }
}

// ----------------------------------------------------------------------
// figure configuration
// ----------------------------------------------------------------------

/// Figure-level configuration: title, axis titles and canvas size.
///
/// Empty strings suppress the corresponding text element. The default
/// canvas is 900×560 px with the `viewBox` identical to `width`/`height`.
#[derive(Clone, Debug)]
pub struct PlotConfig {
    /// Figure title, centered above the plot area (empty = omitted).
    pub title: String,
    /// X-axis title, centered below the tick labels (empty = omitted).
    pub x_label: String,
    /// Y-axis title, rotated 90° left of the tick labels (empty = omitted).
    pub y_label: String,
    /// Canvas width in pixels.
    pub width: u32,
    /// Canvas height in pixels.
    pub height: u32,
}

impl Default for PlotConfig {
    /// 900×560 px with no title and no axis labels.
    fn default() -> Self {
        PlotConfig {
            title: String::new(),
            x_label: String::new(),
            y_label: String::new(),
            width: 900,
            height: 560,
        }
    }
}

// ----------------------------------------------------------------------
// plot / figure
// ----------------------------------------------------------------------

/// A single-axes line figure: configuration plus an ordered list of
/// [`Series`], rendered to SVG by [`Plot::render_to_string`] or
/// [`Plot::render_to_file`].
///
/// The caller may override the auto-computed axis ranges
/// ([`Plot::set_x_range`], [`Plot::set_y_range`]) and the automatic
/// "nice" ticks ([`Plot::set_x_ticks`], [`Plot::set_y_ticks`]); see
/// the module documentation for the log-axis recipe.
#[derive(Clone, Debug, Default)]
pub struct Plot {
    config: PlotConfig,
    series: Vec<Series>,
    x_range: Option<(f64, f64)>,
    y_range: Option<(f64, f64)>,
    x_ticks: Option<Vec<(f64, String)>>,
    y_ticks: Option<Vec<(f64, String)>>,
}

impl Plot {
    /// An empty figure with the default [`PlotConfig`] (900×560).
    #[must_use]
    pub fn new() -> Self {
        Plot::default()
    }

    /// An empty figure with an explicit [`PlotConfig`].
    #[must_use]
    pub fn with_config(config: PlotConfig) -> Self {
        Plot {
            config,
            ..Plot::default()
        }
    }

    /// Append a series (rendered in insertion order; the legend lists
    /// one row per series in the same order). Chainable.
    pub fn add_series(&mut self, series: Series) -> &mut Self {
        self.series.push(series);
        self
    }

    /// Override the auto-computed x range. `min`/`max` may be given in
    /// either order; a degenerate equal range is expanded by ±0.5 and
    /// a non-finite range is ignored (auto stays in effect).
    pub fn set_x_range(&mut self, min: f64, max: f64) -> &mut Self {
        self.x_range = Some((min, max));
        self
    }

    /// Override the auto-computed y range (see [`Plot::set_x_range`]).
    pub fn set_y_range(&mut self, min: f64, max: f64) -> &mut Self {
        self.y_range = Some((min, max));
        self
    }

    /// Replace the automatic x ticks with explicit
    /// position-in-data-space / label pairs. Ticks outside the (final)
    /// x range are dropped. Use this for log axes: positions in
    /// `log10` space, labels in original units.
    pub fn set_x_ticks(&mut self, ticks: Vec<(f64, String)>) -> &mut Self {
        self.x_ticks = Some(ticks);
        self
    }

    /// Replace the automatic y ticks (see [`Plot::set_x_ticks`]).
    pub fn set_y_ticks(&mut self, ticks: Vec<(f64, String)>) -> &mut Self {
        self.y_ticks = Some(ticks);
        self
    }

    /// Render the figure to a standalone SVG document (XML
    /// declaration, single `svg` root, inline text). Deterministic:
    /// the same [`Plot`] content always yields the same bytes.
    #[must_use]
    pub fn render_to_string(&self) -> String {
        let x_range = self.resolved_x_range();
        let y_range = self.resolved_y_range();
        let x_ticks = self.resolved_x_ticks(x_range);
        let y_ticks = self.resolved_y_ticks(y_range);
        let layout = self.layout(&y_ticks);

        let xmap = |v: f64| lin_map(v, x_range.0, x_range.1, layout.left, layout.right);
        let ymap = |v: f64| lin_map(v, y_range.0, y_range.1, layout.bottom, layout.top);
        let (w, h) = (self.config.width, self.config.height);

        let mut s = String::with_capacity(8192);
        let _ = writeln!(s, "<?xml version=\"1.0\" encoding=\"UTF-8\"?>");
        let _ = write!(
            s,
            "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{}\" height=\"{}\" \
             viewBox=\"0 0 {} {}\" font-family=\"{}\">",
            w, h, w, h, FONT_STACK
        );
        let _ = write!(
            s,
            "<rect width=\"{}\" height=\"{}\" fill=\"#ffffff\"/>",
            w, h
        );

        // subtle grid at every tick
        for (v, _) in &x_ticks {
            let x = fmt_coord(xmap(*v));
            let _ = write!(
                s,
                "<line x1=\"{x}\" y1=\"{}\" x2=\"{x}\" y2=\"{}\" stroke=\"{GRID_COLOR}\" \
                 stroke-width=\"1\"/>",
                fmt_coord(layout.top),
                fmt_coord(layout.bottom)
            );
        }
        for (v, _) in &y_ticks {
            let y = fmt_coord(ymap(*v));
            let _ = write!(
                s,
                "<line x1=\"{}\" y1=\"{y}\" x2=\"{}\" y2=\"{y}\" stroke=\"{GRID_COLOR}\" \
                 stroke-width=\"1\"/>",
                fmt_coord(layout.left),
                fmt_coord(layout.right)
            );
        }

        // axes (left + bottom spines)
        let _ = write!(
            s,
            "<line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"{AXIS_COLOR}\" \
             stroke-width=\"1\"/>",
            fmt_coord(layout.left),
            fmt_coord(layout.top),
            fmt_coord(layout.left),
            fmt_coord(layout.bottom)
        );
        let _ = write!(
            s,
            "<line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"{AXIS_COLOR}\" \
             stroke-width=\"1\"/>",
            fmt_coord(layout.left),
            fmt_coord(layout.bottom),
            fmt_coord(layout.right),
            fmt_coord(layout.bottom)
        );

        // tick marks + labels
        for (v, label) in &x_ticks {
            let x = fmt_coord(xmap(*v));
            let _ = write!(
                s,
                "<line x1=\"{x}\" y1=\"{}\" x2=\"{x}\" y2=\"{}\" stroke=\"{AXIS_COLOR}\" \
                 stroke-width=\"1\"/>",
                fmt_coord(layout.bottom),
                fmt_coord(layout.bottom + 5.0)
            );
            let _ = write!(
                s,
                "<text x=\"{x}\" y=\"{}\" text-anchor=\"middle\" font-size=\"12\" \
                 fill=\"{TICK_TEXT_COLOR}\">{}</text>",
                fmt_coord(layout.bottom + 20.0),
                xml_escape(label)
            );
        }
        for (v, label) in &y_ticks {
            let y = fmt_coord(ymap(*v));
            let _ = write!(
                s,
                "<line x1=\"{}\" y1=\"{y}\" x2=\"{}\" y2=\"{y}\" stroke=\"{AXIS_COLOR}\" \
                 stroke-width=\"1\"/>",
                fmt_coord(layout.left - 5.0),
                fmt_coord(layout.left)
            );
            let _ = write!(
                s,
                "<text x=\"{}\" y=\"{}\" text-anchor=\"end\" font-size=\"12\" \
                 fill=\"{TICK_TEXT_COLOR}\">{}</text>",
                fmt_coord(layout.left - 9.0),
                fmt_coord(ymap(*v) + 4.0),
                xml_escape(label)
            );
        }

        // axis titles
        if !self.config.x_label.is_empty() {
            let _ = write!(
                s,
                "<text x=\"{}\" y=\"{}\" text-anchor=\"middle\" font-size=\"{}\" \
                 fill=\"{LABEL_TEXT_COLOR}\">{}</text>",
                fmt_coord((layout.left + layout.right) / 2.0),
                fmt_coord(layout.bottom + 40.0),
                fmt_coord(AXIS_TITLE_FONT),
                xml_escape(&self.config.x_label)
            );
        }
        if !self.config.y_label.is_empty() {
            let cy = fmt_coord((layout.top + layout.bottom) / 2.0);
            let _ = write!(
                s,
                "<text x=\"15\" y=\"{cy}\" text-anchor=\"middle\" font-size=\"{}\" \
                 fill=\"{LABEL_TEXT_COLOR}\" transform=\"rotate(-90 15 {cy})\">{}</text>",
                fmt_coord(AXIS_TITLE_FONT),
                xml_escape(&self.config.y_label)
            );
        }

        // figure title
        if !self.config.title.is_empty() {
            let _ = write!(
                s,
                "<text x=\"{}\" y=\"{}\" text-anchor=\"middle\" font-size=\"{}\" \
                 font-weight=\"bold\" fill=\"{TITLE_TEXT_COLOR}\">{}</text>",
                fmt_coord((layout.left + layout.right) / 2.0),
                fmt_coord(TITLE_Y),
                fmt_coord(TITLE_FONT),
                xml_escape(&self.config.title)
            );
        }

        // series: one polyline per series with at least one finite pair
        for ser in &self.series {
            let pts: Vec<String> = series_points(ser)
                .map(|(x, y)| format!("{},{}", fmt_coord(xmap(x)), fmt_coord(ymap(y))))
                .collect();
            if pts.is_empty() {
                continue;
            }
            let dash = if ser.dashed {
                format!(" stroke-dasharray=\"{DASH_ARRAY}\"")
            } else {
                String::new()
            };
            let _ = write!(
                s,
                "<polyline fill=\"none\" stroke=\"{}\" stroke-width=\"{}\" \
                 stroke-linejoin=\"round\" stroke-linecap=\"round\"{dash} points=\"{}\"/>",
                ser.color.as_hex(),
                fmt_coord(SERIES_WIDTH),
                pts.join(" ")
            );
        }

        // legend, OUTSIDE the plot area on the right
        let mut cy = layout.top + LEGEND_ROW / 2.0;
        for ser in &self.series {
            let x1 = layout.right + LEGEND_PAD;
            let x2 = x1 + LEGEND_STUB;
            let dash = if ser.dashed {
                format!(" stroke-dasharray=\"{DASH_ARRAY}\"")
            } else {
                String::new()
            };
            let _ = write!(
                s,
                "<line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"{}\" \
                 stroke-width=\"{}\"{dash}/>",
                fmt_coord(x1),
                fmt_coord(cy),
                fmt_coord(x2),
                fmt_coord(cy),
                ser.color.as_hex(),
                fmt_coord(LEGEND_STUB_WIDTH)
            );
            let _ = write!(
                s,
                "<text x=\"{}\" y=\"{}\" font-size=\"{}\" fill=\"{LABEL_TEXT_COLOR}\">{}</text>",
                fmt_coord(x2 + LEGEND_GAP),
                fmt_coord(cy + 4.0),
                fmt_coord(LEGEND_FONT),
                xml_escape(&ser.label)
            );
            cy += LEGEND_ROW;
        }

        s.push_str("</svg>\n");
        s
    }

    /// Render the figure and write it to `path`, creating parent
    /// directories as needed. The file is UTF-8 and byte-identical to
    /// [`Plot::render_to_string`].
    pub fn render_to_file<P: AsRef<Path>>(&self, path: P) -> io::Result<()> {
        let path = path.as_ref();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, self.render_to_string())
    }

    // ------------------------------------------------------------------
    // internals: layout
    // ------------------------------------------------------------------

    /// Plot-area rectangle in canvas pixels.
    fn layout(&self, y_ticks: &[(f64, String)]) -> PlotArea {
        let w = f64::from(self.config.width);
        let h = f64::from(self.config.height);
        // left margin: y tick labels + gap + rotated y title + paddings
        let max_yw = y_ticks
            .iter()
            .map(|(_, l)| text_width(l, TICK_FONT))
            .fold(0.0, f64::max);
        let left = (42.0 + max_yw).max(LEFT_MARGIN_BASE);
        // right margin: legend column (stub + widest label)
        let legend_w = self
            .series
            .iter()
            .map(|s| text_width(&s.label, LEGEND_FONT))
            .fold(0.0, f64::max);
        let right_margin =
            (LEGEND_PAD + LEGEND_STUB + LEGEND_GAP + legend_w + LEGEND_RIGHT).max(RIGHT_MARGIN_MIN);
        let mut right = w - right_margin;
        if right < left + MIN_PLOT_W {
            right = left + MIN_PLOT_W; // labels may clip; see module docs
        }
        let top = MARGIN_TOP;
        let mut bottom = h - MARGIN_BOTTOM;
        if bottom < top + MIN_PLOT_H {
            bottom = top + MIN_PLOT_H;
        }
        PlotArea {
            left,
            right,
            top,
            bottom,
        }
    }

    // ------------------------------------------------------------------
    // internals: ranges
    // ------------------------------------------------------------------

    fn resolved_x_range(&self) -> (f64, f64) {
        if let Some(r) = self.x_range.and_then(|(a, b)| sanitize_override(a, b)) {
            return r;
        }
        match extent(
            self.series
                .iter()
                .flat_map(|s| series_points(s).map(|p| p.0)),
        ) {
            Some((lo, hi)) => padded(lo, hi),
            None => (0.0, 1.0),
        }
    }

    fn resolved_y_range(&self) -> (f64, f64) {
        if let Some(r) = self.y_range.and_then(|(a, b)| sanitize_override(a, b)) {
            return r;
        }
        match extent(
            self.series
                .iter()
                .flat_map(|s| series_points(s).map(|p| p.1)),
        ) {
            Some((lo, hi)) => padded(lo, hi),
            None => (0.0, 1.0),
        }
    }

    // ------------------------------------------------------------------
    // internals: ticks
    // ------------------------------------------------------------------

    fn resolved_x_ticks(&self, range: (f64, f64)) -> Vec<(f64, String)> {
        resolved_ticks(&self.x_ticks, range)
    }

    fn resolved_y_ticks(&self, range: (f64, f64)) -> Vec<(f64, String)> {
        resolved_ticks(&self.y_ticks, range)
    }
}

/// Plot-area rectangle in canvas pixels.
struct PlotArea {
    left: f64,
    right: f64,
    top: f64,
    bottom: f64,
}

// ----------------------------------------------------------------------
// tick generation and number formatting
// ----------------------------------------------------------------------

/// Custom ticks win; out-of-range positions are dropped. Otherwise the
/// "nice" 1/2/5×10^k ticks of the range, labelled with
/// [`format_number`].
fn resolved_ticks(custom: &Option<Vec<(f64, String)>>, range: (f64, f64)) -> Vec<(f64, String)> {
    if let Some(ticks) = custom {
        let (lo, hi) = range;
        let tol = (hi - lo).abs() * 1e-9;
        return ticks
            .iter()
            .filter(|(v, _)| v.is_finite() && *v >= lo - tol && *v <= hi + tol)
            .cloned()
            .collect();
    }
    nice_ticks(range.0, range.1)
        .into_iter()
        .map(|v| (v, format_number(v)))
        .collect()
}

/// "Nice" tick positions covering `[lo, hi]`: about five intervals
/// with a spacing of 1, 2 or 5 times a power of ten.
fn nice_ticks(lo: f64, hi: f64) -> Vec<f64> {
    let span = hi - lo;
    if !span.is_finite() || span <= 0.0 {
        return Vec::new();
    }
    let raw = span / 5.0;
    let mag = pow10(decade_exponent(raw));
    let frac = raw / mag; // in [1, 10)
    let nf = if frac < 1.5 {
        1.0
    } else if frac < 3.0 {
        2.0
    } else if frac < 7.0 {
        5.0
    } else {
        10.0
    };
    let step = nf * mag;
    let dec = tick_decimals(step);
    let first = (lo / step).ceil();
    let last = (hi / step).floor();
    let mut out = Vec::new();
    if last >= first {
        let n = (last - first) as i64;
        for i in 0..=n {
            let v = round_to_decimals((first + i as f64) * step, dec);
            if v >= lo - step * 1e-6 && v <= hi + step * 1e-6 {
                out.push(v);
            }
        }
    }
    out
}

/// Decimal places needed to write `step` exactly (steps are 1/2/5×10^k).
fn tick_decimals(step: f64) -> i32 {
    let mut d = 0_i32;
    let mut s = step;
    while d < 18 && (s - s.round()).abs() > s.abs() * 1e-9 {
        s *= 10.0;
        d += 1;
    }
    d
}

/// Snap `v` to `dec` decimal places (kills accumulated float error).
fn round_to_decimals(v: f64, dec: i32) -> f64 {
    let m = pow10(dec);
    (v * m).round() / m
}

/// `10^e` via repeated exact multiplication/division only (no `powf`),
/// so the whole renderer stays on total IEEE-751 operations.
fn pow10(e: i32) -> f64 {
    let mut r = 1.0;
    if e >= 0 {
        for _ in 0..e {
            r *= 10.0;
        }
    } else {
        for _ in 0..(-e) {
            r /= 10.0;
        }
    }
    r
}

/// `floor(log10(v))` for `v > 0` without `log10` (see [`pow10`]).
fn decade_exponent(v: f64) -> i32 {
    if !v.is_finite() || v <= 0.0 {
        return 0;
    }
    let mut e = 0_i32;
    let mut x = v;
    while x >= 10.0 {
        x /= 10.0;
        e += 1;
    }
    while x < 1.0 {
        x *= 10.0;
        e -= 1;
    }
    e
}

/// Format a tick/axis number for display.
///
/// Plain decimal with trailing zeros trimmed (`0.5`, `1`, `2500`);
/// exponent form (`2.5e6`, `1e-5`) only beyond `|v| > 1e6` or
/// `|v| < 1e-4`, matching the project label convention.
#[must_use]
pub fn format_number(v: f64) -> String {
    if v == 0.0 {
        return "0".to_string(); // also canonicalizes -0.0
    }
    let a = v.abs();
    if a > 1e6 || a < 1e-4 {
        return format!("{v:e}");
    }
    format!("{v}") // Display is the shortest round-trip decimal
}

// ----------------------------------------------------------------------
// small helpers
// ----------------------------------------------------------------------

/// The finite (x, y) pairs of a series, zipped to the shorter length.
fn series_points(s: &Series) -> impl Iterator<Item = (f64, f64)> + '_ {
    s.xs.iter()
        .zip(s.ys.iter())
        .filter(|(x, y)| x.is_finite() && y.is_finite())
        .map(|(x, y)| (*x, *y))
}

/// Min/max over an iterator, or `None` when it yields nothing.
fn extent(values: impl Iterator<Item = f64>) -> Option<(f64, f64)> {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for v in values {
        if v < lo {
            lo = v;
        }
        if v > hi {
            hi = v;
        }
    }
    if lo <= hi { Some((lo, hi)) } else { None }
}

/// Caller-supplied range: order-normalized; degenerate ranges are
/// expanded by ±0.5; non-finite input is rejected (falls back to auto).
fn sanitize_override(a: f64, b: f64) -> Option<(f64, f64)> {
    if !a.is_finite() || !b.is_finite() {
        return None;
    }
    let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
    if lo < hi {
        Some((lo, hi))
    } else {
        Some((lo - 0.5, lo + 0.5))
    }
}

/// Auto range: data extent plus 5% padding per side; degenerate
/// extents (single point, constant curve) are expanded by ±0.5.
fn padded(lo: f64, hi: f64) -> (f64, f64) {
    if hi > lo {
        let p = (hi - lo) * 0.05;
        (lo - p, hi + p)
    } else {
        (lo - 0.5, lo + 0.5)
    }
}

/// Map `v` from data space `[d0, d1]` linearly onto `[r0, r1]`.
fn lin_map(v: f64, d0: f64, d1: f64, r0: f64, r1: f64) -> f64 {
    r0 + (v - d0) / (d1 - d0) * (r1 - r0)
}

/// Coordinate as a compact fixed-point string (`"88"`, `"642.5"`).
fn fmt_coord(v: f64) -> String {
    let mut s = format!("{v:.2}");
    if s.contains('.') {
        while s.ends_with('0') {
            s.pop();
        }
        if s.ends_with('.') {
            s.pop();
        }
    }
    if s == "-0" {
        s = "0".to_string();
    }
    s
}

/// Estimated rendered width of `s` at `font` px (Helvetica-ish:
/// 0.6 em per ASCII glyph, 1.0 em per non-ASCII glyph).
fn text_width(s: &str, font: f64) -> f64 {
    s.chars()
        .map(|c| if c.is_ascii() { font * 0.6 } else { font })
        .sum()
}

/// XML-escape `& < > " '` (quotes included so labels are safe in any
/// attribute context; non-ASCII passes through as UTF-8).
fn xml_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

// ----------------------------------------------------------------------
// tests — hand-rolled structural checkers (no XML crate)
// ----------------------------------------------------------------------
#[cfg(test)]
mod tests {
    use super::*;

    /// Bodies of every `<...>` tag, in document order.
    fn tag_bodies(svg: &str) -> Vec<String> {
        let mut out = Vec::new();
        let mut rest = svg;
        while let Some(start) = rest.find('<') {
            let after = &rest[start + 1..];
            let end = after
                .find('>')
                .unwrap_or_else(|| panic!("tag never closed: {after}"));
            out.push(after[..end].to_string());
            rest = &after[end + 1..];
        }
        out
    }

    /// Well-formedness: every open tag closed with a matching name,
    /// attribute values double-quoted, exactly one root `<svg>`,
    /// and no `NaN`/`inf` leaked into the document.
    fn check_well_formed(svg: &str) {
        assert!(
            !svg.contains("NaN") && !svg.contains("inf"),
            "non-finite leak"
        );
        let mut stack: Vec<String> = Vec::new();
        let mut roots = 0;
        for body in tag_bodies(svg) {
            if body.starts_with('?') || body.starts_with('!') {
                continue; // XML declaration (no comments are emitted)
            }
            let closing = body.starts_with('/');
            let body = body.strip_prefix('/').unwrap_or(&body).to_string();
            let self_closing = body.ends_with('/');
            let body = body.strip_suffix('/').unwrap_or(&body).to_string();
            if body.starts_with('?') || body.starts_with('!') {
                continue;
            }
            let mut parts = body.splitn(2, ' ');
            let name = parts.next().unwrap_or_default().to_string();
            let attrs = parts.next().unwrap_or("").to_string();
            if closing {
                assert!(!self_closing, "self-closing close tag </{name}>");
                assert_eq!(
                    stack.pop().as_deref(),
                    Some(name.as_str()),
                    "mismatched closing tag </{name}>"
                );
                continue;
            }
            assert!(!name.is_empty(), "anonymous tag");
            if name == "svg" {
                roots += 1;
            }
            check_attributes(&name, &attrs);
            if !self_closing {
                stack.push(name);
            }
        }
        assert!(stack.is_empty(), "unclosed tags: {stack:?}");
        assert_eq!(roots, 1, "expected exactly one root <svg>");
    }

    /// Every attribute must be `name="value"` with the value
    /// double-quoted (whitespace inside quoted values is legal).
    fn check_attributes(name: &str, attrs: &str) {
        let mut tokens: Vec<String> = Vec::new();
        let mut cur = String::new();
        let mut quoted = false;
        for ch in attrs.chars() {
            match ch {
                '"' => {
                    quoted = !quoted;
                    cur.push(ch);
                }
                c if c.is_whitespace() && !quoted => {
                    if !cur.is_empty() {
                        tokens.push(std::mem::take(&mut cur));
                    }
                }
                c => cur.push(c),
            }
        }
        if !cur.is_empty() {
            tokens.push(cur);
        }
        for t in &tokens {
            let Some(eq) = t.find('=') else {
                panic!("tag <{name}>: attribute without '=': {t}");
            };
            let (k, v) = t.split_at(eq);
            assert!(
                !k.is_empty()
                    && k.chars()
                        .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == ':'),
                "tag <{name}>: bad attribute name {k}"
            );
            assert!(
                v.starts_with("=\"") && v.ends_with('"') && v.len() >= 3,
                "tag <{name}>: value not double-quoted: {t}"
            );
            assert!(!v[2..v.len() - 1].contains('"'), "tag <{name}>: {t}");
        }
    }

    /// Value of an attribute of a (non-root) tag body.
    fn attr_value(body: &str, name: &str) -> String {
        let needle = format!("{name}=\"");
        let i = body
            .find(&needle)
            .unwrap_or_else(|| panic!("attribute {name} missing in <{body}>"));
        let rest = &body[i + needle.len()..];
        let end = rest.find('"').expect("closing quote");
        rest[..end].to_string()
    }

    /// Parsed `points` of every `<polyline>`, in document order.
    fn polylines(svg: &str) -> Vec<Vec<(f64, f64)>> {
        let mut out = Vec::new();
        for body in tag_bodies(svg) {
            if body.starts_with("polyline") {
                let pts = attr_value(&body, "points");
                let v: Vec<(f64, f64)> = pts
                    .split_whitespace()
                    .map(|p| {
                        let (x, y) = p.split_once(',').expect("x,y pair");
                        (
                            x.parse::<f64>().expect("x coord"),
                            y.parse::<f64>().expect("y coord"),
                        )
                    })
                    .collect();
                out.push(v);
            }
        }
        out
    }

    /// Plot-area rect (left, right, top, bottom) parsed from the two
    /// long axis lines (stroke #444444; tick marks are only 5 px long).
    fn plot_rect(svg: &str) -> (f64, f64, f64, f64) {
        let mut rect = (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
        for body in tag_bodies(svg) {
            if body.starts_with("line") && body.contains("stroke=\"#444444\"") {
                let x1: f64 = attr_value(&body, "x1").parse().unwrap();
                let x2: f64 = attr_value(&body, "x2").parse().unwrap();
                let y1: f64 = attr_value(&body, "y1").parse().unwrap();
                let y2: f64 = attr_value(&body, "y2").parse().unwrap();
                if y1 == y2 && (x2 - x1).abs() > 100.0 {
                    rect.0 = x1;
                    rect.1 = x2;
                }
                if x1 == x2 && (y2 - y1).abs() > 100.0 {
                    rect.2 = y1.min(y2);
                    rect.3 = y1.max(y2);
                }
            }
        }
        for (name, v) in [
            ("left", rect.0),
            ("right", rect.1),
            ("top", rect.2),
            ("bottom", rect.3),
        ] {
            assert!(v.is_finite(), "axis {name} not found");
        }
        rect
    }

    /// Legend stub lines: lines to the right of the plot area.
    fn legend_stubs(svg: &str, plot_right: f64) -> Vec<String> {
        let mut stubs = Vec::new();
        for body in tag_bodies(svg) {
            if body.starts_with("line") {
                let x1: f64 = attr_value(&body, "x1").parse().unwrap();
                if x1 > plot_right {
                    stubs.push(body);
                }
            }
        }
        stubs
    }

    fn two_series_plot() -> Plot {
        let mut p = Plot::new();
        p.add_series(Series::new(
            "first",
            vec![0.0, 1.0, 2.0],
            vec![0.0, 1.0, 0.5],
            Color::Blue,
        ));
        p.add_series(
            Series::new(
                "second",
                vec![0.0, 1.0, 2.0],
                vec![0.2, 0.4, 0.6],
                Color::Orange,
            )
            .with_dashed(true),
        );
        p
    }

    // -- 1. well-formedness ------------------------------------------

    #[test]
    fn svg_is_well_formed_with_single_root() {
        let svg = two_series_plot().render_to_string();
        check_well_formed(&svg);
        assert_eq!(svg.matches("<polyline").count(), 2);
        assert!(svg.starts_with("<?xml"));
        assert!(svg.contains("width=\"900\""));
        assert!(svg.contains("height=\"560\""));
        assert!(svg.contains("viewBox=\"0 0 900 560\""));
        assert!(svg.contains("font-family=\"Helvetica, Arial, sans-serif\""));
        assert!(svg.ends_with("</svg>\n"));
    }

    // -- 2. determinism ----------------------------------------------

    #[test]
    fn rendering_is_deterministic() {
        let a = two_series_plot().render_to_string();
        let a2 = two_series_plot().render_to_string();
        let b = two_series_plot();
        let b1 = b.render_to_string();
        let b2 = b.render_to_string();
        assert_eq!(a, a2, "fresh instances differ");
        assert_eq!(a, b1);
        assert_eq!(b1, b2, "re-render of one instance differs");
    }

    // -- 3. point mapping ---------------------------------------------

    #[test]
    fn explicit_range_endpoints_map_to_plot_bounds() {
        let mut p = Plot::new();
        p.add_series(Series::new(
            "diag",
            vec![0.0, 2.5, 5.0, 7.5, 10.0],
            vec![0.0, 2.5, 5.0, 7.5, 10.0],
            Color::Blue,
        ));
        p.set_x_range(0.0, 10.0);
        p.set_y_range(10.0, 0.0); // reversed on purpose: normalized
        let svg = p.render_to_string();
        check_well_formed(&svg);
        let (left, right, top, bottom) = plot_rect(&svg);
        let pts = &polylines(&svg)[0];
        let (x0, y0) = pts[0];
        let (x1, y1) = pts[pts.len() - 1];
        assert!((x0 - left).abs() <= 0.5, "first x {x0} != left {left}");
        assert!(
            (y0 - bottom).abs() <= 0.5,
            "first y {y0} != bottom {bottom}"
        );
        assert!((x1 - right).abs() <= 0.5, "last x {x1} != right {right}");
        assert!((y1 - top).abs() <= 0.5, "last y {y1} != top {top}");
    }

    // -- 4. series fidelity / legend / escaping ----------------------

    #[test]
    fn series_fidelity_legend_and_escaping() {
        let mut p = Plot::new();
        p.add_series(Series::new(
            "alpha & beta <gamma>",
            vec![0.0, 1.0, 2.0, 3.0, 4.0],
            vec![0.0; 5],
            Color::Blue,
        ));
        p.add_series(
            Series::new(
                "plain",
                vec![0.0, 1.0, 2.0],
                vec![1.0, 2.0, 3.0],
                Color::Orange,
            )
            .with_dashed(true),
        );
        p.add_series(Series::new(
            "Δ → ≈ ⊞",
            vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            vec![2.0; 7],
            Color::Green,
        ));
        let svg = p.render_to_string();
        check_well_formed(&svg);
        let pls = polylines(&svg);
        assert_eq!(pls.len(), 3, "one polyline per series");
        let counts: Vec<usize> = pls.iter().map(|v| v.len()).collect();
        assert_eq!(counts, vec![5, 3, 7], "point counts");
        assert!(
            svg.contains("alpha &amp; beta &lt;gamma&gt;"),
            "escaped label"
        );
        assert!(!svg.contains("alpha & beta"), "raw & must not appear");
        assert!(!svg.contains("<gamma>"), "raw < > must not appear");
        assert!(svg.contains("Δ → ≈ ⊞"), "non-ASCII passes through as UTF-8");
        let (_, right, _, _) = plot_rect(&svg);
        let stubs = legend_stubs(&svg, right);
        assert_eq!(stubs.len(), 3, "one legend row per series");
        assert!(stubs[0].contains("#1f77b4"));
        assert!(stubs[1].contains("#ff7f0e") && stubs[1].contains("stroke-dasharray"));
        assert!(stubs[2].contains("#2ca02c"));
        // dashed series polyline carries the dash pattern, solid ones do not
        let dashed = tag_bodies(&svg)
            .into_iter()
            .find(|b| b.starts_with("polyline") && b.contains("stroke=\"#ff7f0e\""))
            .expect("orange polyline");
        assert!(dashed.contains("stroke-dasharray"));
        let solid = tag_bodies(&svg)
            .into_iter()
            .find(|b| b.starts_with("polyline") && b.contains("stroke=\"#1f77b4\""))
            .expect("blue polyline");
        assert!(!solid.contains("stroke-dasharray"));
    }

    // -- 5. auto range -------------------------------------------------

    #[test]
    fn auto_range_pads_and_contains_all_data() {
        let mut p = Plot::new();
        p.add_series(Series::new(
            "data",
            vec![1.0, 3.0, 5.0, 7.0, 9.0],
            vec![2.0, 3.0, 4.0, 5.0, 6.0],
            Color::Blue,
        ));
        let svg = p.render_to_string();
        let (left, right, top, bottom) = plot_rect(&svg);
        let pts = &polylines(&svg)[0];
        for &(x, y) in pts {
            assert!(x > left && x < right, "x {x} outside ({left},{right})");
            assert!(y > top && y < bottom, "y {y} outside ({top},{bottom})");
        }
        // 5% padding keeps the data extremes well inside the bounds
        assert!(pts[0].0 - left >= 5.0, "no left padding");
        assert!(right - pts[4].0 >= 5.0, "no right padding");
        assert!(bottom - pts[0].1 >= 5.0, "no bottom padding");
        assert!(pts[4].1 - top >= 5.0, "no top padding");
    }

    // -- 6. single point ------------------------------------------------

    #[test]
    fn single_point_series_renders_without_panic() {
        let mut p = Plot::new();
        p.add_series(Series::new("lone", vec![3.0], vec![4.0], Color::Red));
        let svg = p.render_to_string();
        check_well_formed(&svg);
        let pls = polylines(&svg);
        assert_eq!(pls.len(), 1);
        assert_eq!(pls[0].len(), 1);
        let (left, right, top, bottom) = plot_rect(&svg);
        let (x, y) = pls[0][0];
        assert!(x >= left && x <= right && y >= top && y <= bottom);
    }

    // -- 7. empty figure -------------------------------------------------

    #[test]
    fn empty_figure_renders_axes_only() {
        let svg = Plot::new().render_to_string();
        check_well_formed(&svg);
        assert_eq!(svg.matches("<polyline").count(), 0);
        plot_rect(&svg); // axes exist, no panic

        let cfg = PlotConfig {
            title: "Empty grid".into(),
            x_label: "w".into(),
            y_label: "Φ*".into(),
            ..Default::default()
        };
        let svg2 = Plot::with_config(cfg).render_to_string();
        check_well_formed(&svg2);
        assert!(svg2.contains("Empty grid") && svg2.contains("Φ*"));
        assert_eq!(svg2.matches("<polyline").count(), 0);

        // a series with no points: no polyline, but its legend row remains
        let mut p3 = Plot::new();
        p3.add_series(Series::new("no data", vec![], vec![], Color::Blue));
        let svg3 = p3.render_to_string();
        check_well_formed(&svg3);
        assert_eq!(svg3.matches("<polyline").count(), 0);
        assert!(svg3.contains("no data"));
    }

    // -- 8. nice ticks -----------------------------------------------------

    #[test]
    fn nice_ticks_use_1_2_5_steps() {
        let ranges = [
            (0.0, 10.0),
            (0.0, 1.0),
            (2.3, 7.7),
            (0.0, 2500.0),
            (-5.0, 5.0),
            (0.98, 1.02),
            (0.0, 1e6),
        ];
        for (lo, hi) in ranges {
            let ticks = nice_ticks(lo, hi);
            assert!(ticks.len() >= 2, "too few ticks for ({lo}, {hi})");
            for t in &ticks {
                assert!(t >= &lo && t <= &hi, "tick {t} outside ({lo}, {hi})");
            }
            for w in ticks.windows(2) {
                let d = w[1] - w[0];
                assert!(d > 0.0);
                assert!(is_nice_step(d), "step {d} is not 1/2/5 × 10^k");
            }
        }
    }

    fn is_nice_step(step: f64) -> bool {
        let base = step / pow10(decade_exponent(step));
        (base - 1.0).abs() < 1e-9 || (base - 2.0).abs() < 1e-9 || (base - 5.0).abs() < 1e-9
    }

    // -- 9. number formatting ---------------------------------------------

    #[test]
    fn format_number_cases() {
        assert_eq!(format_number(0.5), "0.5");
        assert_eq!(format_number(1.0), "1");
        assert_eq!(format_number(2500.0), "2500");
        assert_eq!(format_number(1e-5), "1e-5");
        assert_eq!(format_number(0.0), "0");
        assert_eq!(format_number(-0.0), "0");
        assert_eq!(format_number(-0.3), "-0.3");
        assert_eq!(format_number(0.0001), "0.0001");
        assert_eq!(format_number(2.5e6), "2.5e6");
        assert_eq!(format_number(12345678.0), "1.2345678e7");
        assert_eq!(format_number(-88.4), "-88.4");
        // tick values snap to the step decimals (no 0.6000000000000001)
        assert_eq!(format_number(round_to_decimals(3.0 * 0.2, 1)), "0.6");
    }

    // -- 10. custom ticks ----------------------------------------------------

    #[test]
    fn custom_ticks_override_auto_and_clip_to_range() {
        let mut p = Plot::new();
        p.add_series(Series::new(
            "d",
            vec![0.0, 10.0],
            vec![0.0, 10.0],
            Color::Blue,
        ));
        p.set_x_range(0.0, 10.0);
        p.set_x_ticks(vec![
            (1.0, "one".into()),
            (5.0, "five".into()),
            (9.0, "nine".into()),
            (99.0, "out of range".into()),
            (-4.0, "also out".into()),
        ]);
        let svg = p.render_to_string();
        check_well_formed(&svg);
        assert!(svg.contains(">one</text>"));
        assert!(svg.contains(">five</text>"));
        assert!(svg.contains(">nine</text>"));
        assert!(!svg.contains("out of range"));
        assert!(!svg.contains("also out"));
        // exactly three vertical grid lines at the in-range custom ticks
        let mut vgrid = 0;
        for body in &tag_bodies(&svg) {
            if body.starts_with("line") && body.contains("stroke=\"#dcdcdc\"") {
                let x1: f64 = attr_value(body, "x1").parse().unwrap();
                let x2: f64 = attr_value(body, "x2").parse().unwrap();
                if x1 == x2 {
                    vgrid += 1;
                }
            }
        }
        assert_eq!(vgrid, 3);
    }

    // -- 11. NaN / mismatched inputs -----------------------------------------

    #[test]
    fn nan_points_and_mismatched_lengths_are_handled() {
        let mut p = Plot::new();
        p.add_series(Series::new(
            "nan mid",
            vec![0.0, 1.0, 2.0, 3.0],
            vec![1.0, f64::NAN, 3.0, 4.0],
            Color::Blue,
        ));
        p.add_series(Series::new(
            "short ys",
            vec![0.0, 1.0, 2.0, 3.0],
            vec![0.5, 1.5],
            Color::Orange,
        ));
        p.add_series(Series::new(
            "nan x",
            vec![0.0, f64::NAN, 2.0],
            vec![1.0, 1.0, 1.0],
            Color::Green,
        ));
        let svg = p.render_to_string();
        check_well_formed(&svg);
        let pls = polylines(&svg);
        assert_eq!(pls.len(), 3);
        assert_eq!(pls[0].len(), 3, "NaN pair skipped");
        assert_eq!(pls[1].len(), 2, "xs/ys zipped to shorter length");
        assert_eq!(pls[2].len(), 2);
    }

    // -- 12. layout: nothing overlaps the plot area ---------------------------

    #[test]
    fn labels_and_legend_stay_outside_plot_area() {
        let mut p = Plot::with_config(PlotConfig {
            title: "Figure title".into(),
            x_label: "x axis".into(),
            y_label: "y axis".into(),
            ..Default::default()
        });
        p.add_series(Series::new(
            "legend row",
            vec![0.0, 1.0],
            vec![0.0, 1.0],
            Color::Blue,
        ));
        let svg = p.render_to_string();
        assert!(svg.contains("Figure title"));
        let (left, right, top, bottom) = plot_rect(&svg);
        for body in tag_bodies(&svg) {
            if !body.starts_with("text") {
                continue;
            }
            let fs = attr_value(&body, "font-size");
            let y: f64 = attr_value(&body, "y").parse().unwrap();
            let x: f64 = attr_value(&body, "x").parse().unwrap();
            match fs.as_str() {
                "16" => assert!(y <= top - 8.0, "figure title overlaps plot area"),
                "13" if body.contains("transform") => {
                    assert!(x <= left - 20.0, "y-axis title overlaps plot area");
                }
                "13" => assert!(y >= bottom + 30.0, "x-axis title overlaps plot area"),
                "12" if body.contains("text-anchor=\"middle\"") => {
                    assert!(y >= bottom + 8.0, "x-tick label overlaps plot area");
                }
                "12" => {
                    if body.contains("text-anchor=\"end\"") {
                        assert!(x <= left - 4.0, "y-tick label overlaps plot area");
                    } else {
                        assert!(x >= right + 40.0, "legend label overlaps plot area");
                    }
                }
                other => panic!("unexpected font size {other}"),
            }
        }
        // legend stubs sit right of the plot area, in series order
        let stubs = legend_stubs(&svg, right);
        assert_eq!(stubs.len(), 1);
        assert!(attr_value(&stubs[0], "x1").parse::<f64>().unwrap() >= right + 10.0);
    }

    // -- 13. demo figure ---------------------------------------------------------

    fn demo_plot() -> Plot {
        let ws = [0.25, 0.4, 0.6, 1.0, 1.6, 2.5, 4.0, 6.5, 8.0];
        let mut p = Plot::with_config(PlotConfig {
            title: "Demo: gap Δ(w) vs the 1/w floor (E7)".into(),
            x_label: "observation budget w".into(),
            y_label: "gap Δ(w) = 2/w − Φ*(X ⊞ S_w)".into(),
            ..Default::default()
        });
        let delta: Vec<f64> = ws.iter().map(|w| 1.2 / w + 0.05).collect();
        let mc: Vec<f64> = ws
            .iter()
            .enumerate()
            .map(|(i, w)| (1.2 / w + 0.05) * (1.0 + 0.03 * (i % 3) as f64 - 0.03))
            .collect();
        let floor: Vec<f64> = ws.iter().map(|w| 1.0 / w).collect();
        p.add_series(Series::new(
            "Δ(w) = 2/w − Φ*(X ⊞ S_w)",
            ws.to_vec(),
            delta,
            Color::Blue,
        ));
        p.add_series(Series::new(
            "Monte-Carlo (N = 512, seed = 0) & finite-N bias",
            ws.to_vec(),
            mc,
            Color::Orange,
        ));
        p.add_series(
            Series::new(
                "floor 1/w (proved) < Δ(w) ≤ 2/w → gap",
                ws.to_vec(),
                floor,
                Color::Green,
            )
            .with_dashed(true),
        );
        p
    }

    #[test]
    fn demo_figure_written() {
        let plot = demo_plot();
        let svg = plot.render_to_string();
        check_well_formed(&svg);
        assert_eq!(svg.matches("<polyline").count(), 3);
        assert!(svg.contains("stroke-dasharray"));
        assert!(svg.contains("&amp;") && svg.contains("&lt;"));
        assert!(svg.len() > 2000);
        // side effect guarded: only write demo.svg from the scratch crate,
        // so running the tests after the file is copied elsewhere is inert
        let manifest = env!("CARGO_MANIFEST_DIR");
        if manifest.ends_with("rust-port-c") {
            let path = std::path::Path::new(manifest).join("demo.svg");
            plot.render_to_file(&path).expect("demo.svg written");
            let size = std::fs::metadata(&path).expect("demo.svg stat").len();
            assert!(size > 2000, "demo suspiciously small: {size} bytes");
        }
    }
}
