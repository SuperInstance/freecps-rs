//! freecps CLI — command-line interface to the workbench (Rust,
//! zero-dependency edition).  Port of the computational subset of
//! `freecps/cli.py`: phi, gap, theoremb, cascade, simulate, corridor,
//! consensus, ksensors, plot, check, selftest (+ --version).
//! Research-engine commands (iterate, lint, claims, catalog) live in
//! the Python edition.

use std::fmt::Write as _;
use std::process::ExitCode;

use freecps_core::control as ctrl;
use freecps_core::freepair as fpp;
use freecps_core::freeprob as fp;
use freecps_core::plot::{Color, Plot, PlotConfig, Series};
use freecps_core::simulate as sim;

const VERSION: &str = env!("CARGO_PKG_VERSION");

// ======================================================================
// Python-compatible number formatting
// ======================================================================

/// Python `str(float)` / `repr(float)`: shortest round-trip digits,
/// always with a decimal point in fixed form, `e±dd` exponent (2+
/// digits) in scientific form, scientific when the decimal exponent
/// is < -4 or >= 16.
pub fn fmt_py(v: f64) -> String {
    if v == 0.0 {
        return if v.is_sign_negative() {
            "-0.0".into()
        } else {
            "0.0".into()
        };
    }
    if !v.is_finite() {
        return if v.is_nan() {
            "nan".into()
        } else if v > 0.0 {
            "inf".into()
        } else {
            "-inf".into()
        };
    }
    let s = format!("{v:e}");
    let (mant, exps) = s.split_once('e').expect("scientific form");
    let exp: i32 = exps.parse().expect("exponent");
    let (sign, mant) = match mant.strip_prefix('-') {
        Some(m) => ("-", m),
        None => ("", mant),
    };
    let digits: String = mant.chars().filter(|&c| c != '.').collect();
    let mut out = String::from(sign);
    if !(-4..16).contains(&exp) {
        out.push(digits.as_bytes()[0] as char);
        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        out.push('e');
        out.push(if exp < 0 { '-' } else { '+' });
        let ae = exp.abs();
        if ae < 10 {
            out.push('0');
        }
        out.push_str(&ae.to_string());
    } else if exp >= 0 {
        let ip = (exp + 1) as usize;
        if digits.len() <= ip {
            out.push_str(&digits);
            for _ in 0..(ip - digits.len()) {
                out.push('0');
            }
            out.push_str(".0");
        } else {
            out.push_str(&digits[..ip]);
            out.push('.');
            out.push_str(&digits[ip..]);
        }
    } else {
        out.push_str("0.");
        for _ in 0..((-exp - 1) as usize) {
            out.push('0');
        }
        out.push_str(&digits);
    }
    out
}

/// Python `f"{v:.{prec}e}"` scientific format: mantissa with `prec`
/// fraction digits, 2-digit exponent with sign.
pub fn fmt_e(v: f64, prec: usize) -> String {
    if v == 0.0 {
        let mut m = String::from("0");
        if prec > 0 {
            m.push('.');
            for _ in 0..prec {
                m.push('0');
            }
        }
        return format!("{m}e+00");
    }
    let s = format!("{v:.prec$e}");
    let (mant, exps) = s.split_once('e').expect("scientific form");
    let exp: i32 = exps.parse().expect("exponent");
    format!("{mant}e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs())
}

/// Python f"{v:g}" (%g): 6 significant digits, trailing zeros
/// stripped, scientific when the exponent is < -4 or >= 6.
pub fn fmt_g(v: f64) -> String {
    if v == 0.0 {
        return "0".into();
    }
    if !v.is_finite() {
        return fmt_py(v);
    }
    let s = format!("{v:.5e}");
    let (mant, exps) = s.split_once('e').expect("scientific form");
    let exp: i32 = exps.parse().expect("exponent");
    let mut digits: String = mant.chars().filter(|&c| c != '.' && c != '-').collect();
    while digits.len() > 1 && digits.ends_with('0') {
        digits.pop();
    }
    if !(-4..6).contains(&exp) {
        let mut out = String::new();
        out.push(digits.as_bytes()[0] as char);
        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        out.push('e');
        out.push(if exp < 0 { '-' } else { '+' });
        let ae = exp.abs();
        if ae < 10 {
            out.push('0');
        }
        out.push_str(&ae.to_string());
        out
    } else if exp >= 0 {
        let ip = (exp + 1) as usize;
        if digits.len() <= ip {
            let mut o = digits.clone();
            for _ in 0..(ip - digits.len()) {
                o.push('0');
            }
            o
        } else {
            format!("{}.{}", &digits[..ip], &digits[ip..])
        }
    } else {
        format!("0.{}{}", "0".repeat((-exp - 1) as usize), digits)
    }
}

/// Python f"{100*v:.prec f}%" (e.g. {:.2%}).
pub fn fmt_pct(v: f64, prec: usize) -> String {
    format!("{:.prec$}%", 100.0 * v)
}

/// Python `round(v, ndigits)`: nearest multiple of 10^-nd, ties to
/// even, returned as the double nearest that multiple.
pub fn py_round(v: f64, nd: u32) -> f64 {
    let p = nd as usize;
    format!("{v:.p$}").parse().expect("round trip")
}

// ======================================================================
// hand-rolled argument parsing (no clap; argparse-compatible errors)
// ======================================================================

#[derive(Clone, Debug)]
enum Val {
    F(f64),
    I(i64),
    S(String),
    FL(Vec<f64>),
    SL(Vec<String>),
}

#[derive(Clone, Copy, Debug)]
enum Kind {
    Float,
    Int,
    Str,
    Choice(&'static [&'static str]),
    FloatList,
    StrList,
}

struct Def {
    name: &'static str,
    kind: Kind,
    default: Val,
}

#[derive(Debug)]
struct Args {
    vals: Vec<(&'static str, Val)>,
}

impl Args {
    fn get(&self, n: &str) -> &Val {
        self.vals
            .iter()
            .find(|(k, _)| *k == n)
            .map(|(_, v)| v)
            .expect("default present")
    }
    fn f(&self, n: &str) -> f64 {
        match self.get(n) {
            Val::F(x) => *x,
            _ => unreachable!(),
        }
    }
    fn i(&self, n: &str) -> i64 {
        match self.get(n) {
            Val::I(x) => *x,
            _ => unreachable!(),
        }
    }
    fn s(&self, n: &str) -> String {
        match self.get(n) {
            Val::S(x) => x.clone(),
            _ => unreachable!(),
        }
    }
    fn fl(&self, n: &str) -> Vec<f64> {
        match self.get(n) {
            Val::FL(x) => x.clone(),
            _ => unreachable!(),
        }
    }
    fn sl(&self, n: &str) -> Vec<String> {
        match self.get(n) {
            Val::SL(x) => x.clone(),
            _ => unreachable!(),
        }
    }
}

/// argparse's negative-number matcher (inside nargs lists a token
/// starting '-' counts as a value when it looks like `-12` / `-1.5`).
fn is_neg_number(tok: &str) -> bool {
    match tok.strip_prefix('-') {
        Some(rest) => !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit() || c == '.'),
        None => false,
    }
}

#[derive(Debug)]
struct ParseErr {
    usage: String,
    msg: String,
}

fn parse(cmd: &str, argv: &[String], defs: &[Def]) -> Result<Args, ParseErr> {
    let usage = usage_line(cmd, defs);
    let mut vals: Vec<(&'static str, Val)> =
        defs.iter().map(|d| (d.name, d.default.clone())).collect();
    let set = |vals: &mut Vec<(&'static str, Val)>, name: &str, v: Val| {
        if let Some(slot) = vals.iter_mut().find(|(k, _)| *k == name) {
            slot.1 = v;
        }
    };
    let mut i = 0usize;
    while i < argv.len() {
        let tok = argv[i].clone();
        if tok == "-h" || tok == "--help" {
            return Err(ParseErr {
                usage: String::new(),
                msg: String::new(),
            });
        }
        if !tok.starts_with('-') || is_neg_number(&tok) {
            return Err(ParseErr {
                msg: format!("unrecognized arguments: {tok}"),
                usage,
            });
        }
        let (flag, inline) = match tok.split_once('=') {
            Some((f, v)) => (f.to_string(), Some(v.to_string())),
            None => (tok.clone(), None),
        };
        let Some(def) = defs.iter().find(|d| d.name == flag) else {
            return Err(ParseErr {
                msg: format!("unrecognized arguments: {tok}"),
                usage,
            });
        };
        let name = def.name;
        match def.kind {
            Kind::FloatList | Kind::StrList => {
                if inline.is_some() {
                    return Err(ParseErr {
                        msg: format!("unrecognized arguments: {tok}"),
                        usage,
                    });
                }
                let mut fl = Vec::new();
                let mut sl = Vec::new();
                i += 1;
                while let Some(t) = argv.get(i) {
                    if t.starts_with('-') && !is_neg_number(t) {
                        break;
                    }
                    if matches!(def.kind, Kind::FloatList) {
                        match t.parse::<f64>() {
                            Ok(x) => fl.push(x),
                            Err(_) => {
                                return Err(ParseErr {
                                    msg: format!("argument {name}: invalid float value: '{t}'"),
                                    usage,
                                });
                            }
                        }
                    } else {
                        sl.push(t.clone());
                    }
                    i += 1;
                }
                if matches!(def.kind, Kind::StrList) && sl.is_empty() {
                    return Err(ParseErr {
                        msg: format!("argument {name}: expected at least one argument"),
                        usage,
                    });
                }
                let val = if matches!(def.kind, Kind::FloatList) {
                    Val::FL(fl)
                } else {
                    Val::SL(sl)
                };
                set(&mut vals, name, val);
                continue; // i already points at the next flag
            }
            Kind::Float | Kind::Int | Kind::Str | Kind::Choice(_) => {
                let raw = match inline {
                    Some(v) => v,
                    None => {
                        i += 1;
                        match argv.get(i) {
                            Some(v) => v.clone(),
                            None => {
                                return Err(ParseErr {
                                    msg: format!("argument {name}: expected one argument"),
                                    usage,
                                });
                            }
                        }
                    }
                };
                let val = match def.kind {
                    Kind::Float => match raw.parse::<f64>() {
                        Ok(x) => Val::F(x),
                        Err(_) => {
                            return Err(ParseErr {
                                msg: format!("argument {name}: invalid float value: '{raw}'"),
                                usage,
                            });
                        }
                    },
                    Kind::Int => match raw.parse::<i64>() {
                        Ok(x) => Val::I(x),
                        Err(_) => {
                            return Err(ParseErr {
                                msg: format!("argument {name}: invalid int value: '{raw}'"),
                                usage,
                            });
                        }
                    },
                    Kind::Str => Val::S(raw),
                    Kind::Choice(choices) => {
                        if choices.contains(&raw.as_str()) {
                            Val::S(raw)
                        } else {
                            return Err(ParseErr {
                                msg: format!(
                                    "argument {name}: invalid choice: '{raw}' (choose from {})",
                                    choices.join(", ")
                                ),
                                usage,
                            });
                        }
                    }
                    Kind::FloatList | Kind::StrList => unreachable!(),
                };
                set(&mut vals, name, val);
            }
        }
        i += 1;
    }
    Ok(Args { vals })
}

// ======================================================================
// help texts (mirror of cli.py's argparse help)
// ======================================================================

fn usage_line(cmd: &str, defs: &[Def]) -> String {
    let mut parts: Vec<String> = vec!["[-h] ".into()];
    for d in defs {
        let up = d.name.trim_start_matches('-').to_uppercase();
        match d.kind {
            Kind::Choice(c) => parts.push(format!("[{} {{{}}}] ", d.name, c.join(","))),
            Kind::FloatList => parts.push(format!("[{} [{} ...]] ", d.name, up)),
            Kind::StrList => parts.push(format!("[{} {} [{} ...]] ", d.name, up, up)),
            _ => parts.push(format!("[{} {}] ", d.name, up)),
        }
    }
    let first = format!("usage: freecps {cmd} ");
    let mut out = String::new();
    let mut line = first.clone();
    for piece in &parts {
        if line.len() + piece.len() > 79 && line != first {
            out.push_str(line.trim_end());
            out.push('\n');
            line = " ".repeat(first.len());
        }
        line.push_str(piece);
    }
    out.push_str(line.trim_end());
    out
}

fn help_text(cmd: &str, defs: &[Def]) -> String {
    let mut s = usage_line(cmd, defs);
    s.push_str("\n\noptions:\n");
    s.push_str("  -h, --help            show this help message and exit\n");
    for d in defs {
        let up = d.name.trim_start_matches('-').to_uppercase();
        let meta = match d.kind {
            Kind::Choice(c) => format!("{} {{{}}}", d.name, c.join(",")),
            Kind::FloatList => format!("{} [{} ...]", d.name, up),
            Kind::StrList => format!("{} {} [{} ...]", d.name, up, up),
            _ => format!("{} {}", d.name, up),
        };
        let helpstr = match (cmd, d.name) {
            ("cascade", "--stages") => "kind:param pairs",
            _ => "",
        };
        if helpstr.is_empty() {
            let _ = writeln!(s, "  {meta}");
        } else if meta.len() + 4 >= 24 {
            let _ = writeln!(s, "  {meta}");
            let _ = writeln!(s, "                        {helpstr}");
        } else {
            let pad = " ".repeat(24usize.saturating_sub(2 + meta.len()));
            let _ = writeln!(s, "  {meta}{pad}{helpstr}");
        }
    }
    s
}

fn top_help() -> String {
    let cmds = [
        ("phi", "Phi* of a named law"),
        ("gap", "decentralization gap table"),
        ("theoremb", "verify the observation theorem"),
        ("cascade", "cascade moment prediction"),
        ("simulate", "Monte-Carlo cross-validation (finite N)"),
        ("corridor", "dissipation corridor of the channel flow"),
        ("consensus", "random-gain consensus margins"),
        ("ksensors", "k-sensor budget (S1 conjecture explorer)"),
        ("plot", "render the flagship figures (SVG)"),
        ("check", "aggregate guardrail check (CI gate)"),
        ("selftest", "anchor checks"),
    ];
    let mut s = String::from(
        "usage: freecps [-h] [--version]\n\
         \x20              {phi,gap,theoremb,cascade,simulate,corridor,consensus,\n\
         \x20               ksensors,plot,check,selftest}\n\
         \x20              ...\n\n",
    );
    s.push_str("freecps CLI: command-line interface to the workbench.\n\n");
    s.push_str("positional arguments:\n");
    s.push_str(
        "  {phi,gap,theoremb,cascade,simulate,corridor,consensus,ksensors,\n\
         \x20  check,selftest}\n",
    );
    for (c, h) in &cmds {
        let _ = writeln!(s, "    {c:<20} {h}");
    }
    s.push_str("\noptions:\n  -h, --help            show this help message and exit\n");
    s.push_str("  --version             show program's version number and exit\n\n");
    s.push_str(
        "research-engine commands (iterate, lint, claims, catalog) live in\n\
         the Python edition of the workbench.\n",
    );
    s
}

const PYTHON_EDITION: [&str; 4] = ["iterate", "lint", "claims", "catalog"];
const KNOWN: [&str; 11] = [
    "phi",
    "gap",
    "theoremb",
    "cascade",
    "simulate",
    "corridor",
    "consensus",
    "ksensors",
    "plot",
    "check",
    "selftest",
];

// ======================================================================
// command specs
// ======================================================================

const LAWS: [&str; 3] = ["semicircle", "two_point_soft", "arcsine_soft"];
const SIM_LAWS: [&str; 2] = ["two_point_boxplus", "marchenko_pastur"];
const FIGURES: [&str; 5] = ["phi", "gap", "corridor", "sim", "all"];

fn spec(cmd: &str) -> Vec<Def> {
    let f = |n: &'static str, d: f64| Def {
        name: n,
        kind: Kind::Float,
        default: Val::F(d),
    };
    let i = |n: &'static str, d: i64| Def {
        name: n,
        kind: Kind::Int,
        default: Val::I(d),
    };
    let s = |n: &'static str, d: &'static str| Def {
        name: n,
        kind: Kind::Str,
        default: Val::S(d.into()),
    };
    let fl = |n: &'static str| Def {
        name: n,
        kind: Kind::FloatList,
        default: Val::FL(vec![]),
    };
    let sl = |n: &'static str, d: &'static [&'static str]| Def {
        name: n,
        kind: Kind::StrList,
        default: Val::SL(d.iter().map(|x| x.to_string()).collect()),
    };
    match cmd {
        "phi" => vec![
            Def {
                name: "--law",
                kind: Kind::Choice(&LAWS),
                default: Val::S("semicircle".into()),
            },
            f("--v", 0.5),
            i("--D", 24),
        ],
        "gap" => vec![fl("--w"), i("--D", 32)],
        "theoremb" => vec![
            f("--w", 0.6),
            i("--maxdeg", 4),
            i("--D", 24),
            i("--hdeg", 10),
        ],
        "cascade" => vec![
            sl(
                "--stages",
                &["wishart:0.5", "two_block:2.5", "two_block:1.8"],
            ),
            i("--D", 24),
        ],
        "simulate" => vec![
            Def {
                name: "--law",
                kind: Kind::Choice(&SIM_LAWS),
                default: Val::S("two_point_boxplus".into()),
            },
            f("--a", 1.0),
            f("--w", 0.2),
            f("--lam", 0.5),
            i("--N", 512),
            i("--trials", 10),
            i("--seed", 0),
            i("--kmax", 6),
        ],
        "corridor" => vec![f("--v0", 1.0), fl("--w"), i("--D", 32)],
        "consensus" => vec![
            sl(
                "--stages",
                &["wishart:0.5", "two_block:2.5", "two_block:1.8"],
            ),
            f("--threshold", 3.0),
            i("--D", 24),
        ],
        "ksensors" => vec![i("--k", 2), f("--w", f64::NAN), fl("--wgrid"), i("--D", 24)],
        "plot" => vec![
            Def {
                name: "--figure",
                kind: Kind::Choice(&FIGURES),
                default: Val::S("all".into()),
            },
            s("--out", "figures"),
            i("--D", 24),
            f("--v0", 1.0),
            f("--a", 1.0),
            f("--w", 0.2),
            i("--N", 512),
            i("--trials", 10),
            i("--seed", 0),
            i("--kmax", 6),
        ],
        _ => vec![],
    }
}

fn nonneg(name: &str, v: i64) -> Result<usize, String> {
    if v < 0 {
        Err(format!("{name} must be a nonnegative integer (got {v})"))
    } else {
        Ok(v as usize)
    }
}

fn parse_stages(specs: &[String]) -> Result<Vec<(String, f64)>, String> {
    let mut out = Vec::new();
    for sp in specs {
        let (kind, p) = sp
            .split_once(':')
            .ok_or("not enough values to unpack (expected 2, got 1)")?;
        let p: f64 = p
            .parse()
            .map_err(|_| format!("could not convert string to float: '{p}'"))?;
        out.push((kind.to_string(), p));
    }
    Ok(out)
}

fn fmt_stages(stages: &[(String, f64)]) -> String {
    let inner: Vec<String> = stages
        .iter()
        .map(|(k, p)| format!("['{}', {}]", k, fmt_py(*p)))
        .collect();
    format!("[{}]", inner.join(", "))
}

fn boxplus_theory(a: f64, w: f64, kmax: usize) -> Vec<f64> {
    let d = 2 * kmax + 4;
    let r = fp::boxplus_cumulants(&[
        &fp::cumulants_from_moments(&fp::two_point_moments(a, d), d).expect("two-point law"),
        &fp::semicircle_cumulants(w, d),
    ]);
    fp::moments_from_cumulants(&r, kmax)[1..=kmax].to_vec()
}

// ======================================================================
// commands
// ======================================================================

type CmdResult = Result<i32, String>;

fn cmd_phi(a: &Args) -> CmdResult {
    let d = nonneg("D", a.i("--D"))?;
    let out = ctrl::phi_star_of_law(&a.s("--law"), a.f("--v"), d).map_err(|e| e.0)?;
    let mut s = String::from("{\n");
    let _ = writeln!(s, "  \"law\": \"{}\",", out.law);
    let _ = writeln!(s, "  \"v\": {},", fmt_py(out.v));
    let _ = writeln!(s, "  \"phi_star\": {},", fmt_py(out.phi_star));
    s.push_str("  \"partial\": [");
    if out.partial.is_empty() {
        s.push(']');
    } else {
        s.push('\n');
        for (idx, p) in out.partial.iter().enumerate() {
            if idx + 1 < out.partial.len() {
                let _ = writeln!(s, "    {},", fmt_py(*p));
            } else {
                let _ = writeln!(s, "    {}", fmt_py(*p));
            }
        }
        s.push_str("  ]");
    }
    let _ = writeln!(s, ",");
    let _ = write!(s, "  \"halfwidth\": {}", fmt_py(out.halfwidth));
    if let Some(exact) = out.exact {
        let _ = write!(s, ",\n  \"exact\": {}", fmt_py(exact));
        let _ = write!(s, ",\n  \"error\": {}", fmt_py(out.error.unwrap()));
    }
    s.push_str("\n}");
    println!("{s}");
    if let Some(exact) = out.exact {
        let ok = out.error.unwrap() < 1e-3;
        println!(
            "\nexact = {}  |  error = {}  -> {}",
            fmt_py(exact),
            fmt_e(out.error.unwrap(), 2),
            if ok { "PASS" } else { "FAIL" }
        );
        return Ok(if ok { 0 } else { 1 });
    }
    Ok(0)
}

fn cmd_gap(a: &Args) -> CmdResult {
    let d = nonneg("D", a.i("--D"))?;
    let w: Vec<f64> = a.fl("--w");
    let grid: Option<Vec<f64>> = if w.is_empty() { None } else { Some(w) };
    let rows = ctrl::gap_table(grid.as_deref(), d).map_err(|e| e.0)?;
    println!(
        "{:>6} {:>12} {:>10} {:>8} {:>8} bound",
        "w", "Phi*(flow)", "Delta", "1/w", "w*Delta"
    );
    for r in &rows {
        println!(
            "{:6.2} {:12.4} {:10.4} {:8.3} {:8.3} {}",
            r.w,
            r.phi_flow,
            r.delta,
            r.floor,
            r.w_delta,
            if r.bound_ok { "ok" } else { "VIOLATED" }
        );
    }
    let ok = rows.iter().all(|r| r.bound_ok);
    println!(
        "\nDelta >= 1/w: {}",
        if ok { "PASS on grid" } else { "FAIL" }
    );
    Ok(if ok { 0 } else { 1 })
}

fn cmd_theoremb(a: &Args) -> CmdResult {
    let max_deg = nonneg("maxdeg", a.i("--maxdeg"))?;
    let d = nonneg("D", a.i("--D"))?;
    let h_deg = nonneg("hdeg", a.i("--hdeg"))?;
    let w = a.f("--w");
    let ext = 82usize;
    let r_soft = fp::boxplus_cumulants(&[
        &fp::cumulants_from_moments(&fp::two_point_moments(1.0, ext), 80)
            .map_err(|e| e.to_string())?,
        &fp::semicircle_cumulants(0.2, 80),
    ]);
    let out = fpp::verify_observation_theorem(
        &r_soft,
        1.0 + 2.0 * 0.2f64.sqrt(),
        w,
        max_deg,
        d,
        Some(h_deg),
    );
    let worst = match &out.worst {
        Some((word, dx, dy)) => format!("('{}', {}, {})", word, fmt_py(*dx), fmt_py(*dy)),
        None => "None".into(),
    };
    let lines = [
        ("resX", fmt_py(out.res_x)),
        ("resY", fmt_py(out.res_y)),
        ("worst", worst),
        ("n_words", fmt_py(out.n_words as f64)),
        ("phi_star_X", fmt_py(out.phi_star_x)),
        ("var", fmt_py(out.var)),
        ("dropped", fmt_py(out.dropped)),
        ("tau_hs", fmt_py(out.tau_hs)),
        ("tau_etaX2", fmt_py(out.tau_eta_x2)),
        ("tau_etaY2", fmt_py(out.tau_eta_y2)),
        ("phi_pair_direct", fmt_py(out.phi_pair_direct)),
        ("phi_pair_formula", fmt_py(out.phi_pair_formula)),
    ];
    for (k, v) in &lines {
        println!("{k}: {v}");
    }
    let res = out.res_x.max(out.res_y);
    let ok = res < 1e-8;
    println!(
        "\nmax identity residual = {} -> {}",
        fmt_e(res, 2),
        if ok { "PASS" } else { "FAIL" }
    );
    Ok(if ok { 0 } else { 1 })
}

fn cmd_cascade(a: &Args) -> CmdResult {
    let d = nonneg("D", a.i("--D"))?;
    let stages = parse_stages(&a.sl("--stages"))?;
    let out = ctrl::cascade_prediction(Some(&stages), d).map_err(|e| e.0)?;
    println!("stages: {}", fmt_stages(&out.stages));
    println!("mean (m1) = {:.4}", out.mean);
    let mom: Vec<String> = out
        .moments
        .iter()
        .take(9)
        .map(|x| fmt_py(py_round(*x, 4)))
        .collect();
    println!("moments: [{}]", mom.join(", "));
    Ok(0)
}

fn cmd_simulate(a: &Args) -> CmdResult {
    let law = a.s("--law");
    let n = nonneg("N", a.i("--N"))?;
    let trials = nonneg("trials", a.i("--trials"))?;
    let seed = a.i("--seed");
    if seed < 0 {
        return Err(format!("seed must be a nonnegative integer (got {seed})"));
    }
    let kmax = nonneg("kmax", a.i("--kmax"))?;
    let out = if law == "marchenko_pastur" {
        let lam = a.f("--lam");
        let theory = fp::moments_from_cumulants(&fp::mp_cumulants_default(lam, 2 * kmax + 4), kmax)
            [1..=kmax]
            .to_vec();
        sim::mp_moments_mc(lam, n, trials, seed as u64, kmax, &theory)
    } else {
        let (aw, ww) = (a.f("--a"), a.f("--w"));
        let theory = boxplus_theory(aw, ww, kmax);
        sim::boxplus_moments_mc(aw, ww, n, trials, seed as u64, kmax, &theory)
    }
    .map_err(|e| format!("invalid parameter: {e}"))?;
    let name = if law == "marchenko_pastur" {
        format!("MP(lam={})", fmt_py(a.f("--lam")))
    } else {
        format!(
            "two_point({}) boxplus S({})",
            fmt_py(a.f("--a")),
            fmt_py(a.f("--w"))
        )
    };
    println!(
        "{name}  |  N={}, trials={}, seed={}",
        out.n, out.trials, seed
    );
    println!(
        "{:>2} {:>14} {:>14} {:>10}",
        "k", "theory", "monte carlo", "rel err"
    );
    for (idx, ((t, x), e)) in out
        .theory_moments
        .iter()
        .zip(&out.empirical_moments)
        .zip(&out.rel_err)
        .enumerate()
    {
        println!("{:2} {:14.6} {:14.6} {:10.6}", idx + 1, t, x, e);
    }
    let ok = out.max_rel_err < 0.03;
    println!(
        "\nmax rel err = {:.6}  (target < 0.03)  -> {}",
        out.max_rel_err,
        if ok { "PASS" } else { "FAIL" }
    );
    Ok(if ok { 0 } else { 1 })
}

fn cmd_corridor(a: &Args) -> CmdResult {
    let d = nonneg("D", a.i("--D"))?;
    let w: Vec<f64> = a.fl("--w");
    let grid: Option<Vec<f64>> = if w.is_empty() { None } else { Some(w) };
    let out = ctrl::dissipation_corridor(a.f("--v0"), grid.as_deref(), d).map_err(|e| e.0)?;
    println!(
        "base law: two-point +/-sqrt({})   [{}]",
        fmt_py(out.v0),
        out.statuses.corridor
    );
    println!(
        "{:>6} {:>12} {:>10} {:>10} {:>9} {:>8}",
        "w", "Phi*(flow)", "CR floor", "Blachman", "w*Delta", "in corr"
    );
    for r in &out.rows {
        println!(
            "{:6.2} {:12.6} {:10.6} {:10.6} {:9.4} {:>8}",
            r.w,
            r.phi_flow,
            r.cr_floor,
            r.blachman_ceiling,
            r.w_delta,
            if r.in_corridor { "ok" } else { "OUT" }
        );
    }
    let ok = out.rows.iter().all(|r| r.in_corridor);
    println!(
        "\nw*Delta -> {:.4} at the grid edge (limit 1 as w grows)",
        out.w_delta_limit
    );
    println!("corridor: {}", if ok { "PASS on grid" } else { "FAIL" });
    Ok(if ok { 0 } else { 1 })
}

fn cmd_consensus(a: &Args) -> CmdResult {
    let d = nonneg("D", a.i("--D"))?;
    let stages = parse_stages(&a.sl("--stages"))?;
    let out = ctrl::consensus_margins(Some(&stages), a.f("--threshold"), d).map_err(|e| e.0)?;
    println!("stages: {}", fmt_stages(&out.stages));
    println!(
        "loop gain: mean = {:.4}, variance = {:.4}  [{}]",
        out.mean, out.variance, out.statuses.moment_prediction
    );
    println!(
        "Cantelli P(gain >= {:.2}) <= {:.4}  [{}]",
        out.threshold, out.cantelli_p_ge_threshold, out.statuses.cantelli
    );
    Ok(0)
}

fn cmd_ksensors(a: &Args) -> CmdResult {
    let d = nonneg("D", a.i("--D"))?;
    let k = a.i("--k");
    let w = a.f("--w");
    let w_opt = if w.is_nan() { None } else { Some(w) };
    let wgrid: Vec<f64> = a.fl("--wgrid");
    let grid: Option<Vec<f64>> = if wgrid.is_empty() { None } else { Some(wgrid) };
    let out = ctrl::k_sensor_budget(k, w_opt, grid.as_deref(), d).map_err(|e| e.0)?;
    println!("{}", "=".repeat(64));
    println!("CONJECTURE EXPLORER -- catalog problem {}", out.target);
    println!("{}", "=".repeat(64));
    println!("{}\n", out.note);
    println!(
        "{:>6} {:>10} {:>12} {:>8} {:>8}",
        "w", "Phi*(X)", "conj. tuple", "budget", "floor"
    );
    for r in &out.rows {
        println!(
            "{:6.2} {:10.4} {:12.4} {:8.4} {:8.4}",
            r.w, r.phi_star_x, r.conjectured_phi_tuple, r.budget, r.candidate_floor
        );
    }
    println!("\nstatus: {}", out.statuses.tuple_formula);
    println!("        {}", out.statuses.theorem_b_k1);
    Ok(0)
}

fn cmd_selftest(_a: &Args) -> CmdResult {
    let mut ok = true;
    let r = fp::semicircle_cumulants(0.5, 50);
    let m = fp::moments_from_cumulants(&r, 50);
    let ph = fp::chebyshev_phi_star(&m, 2.0 * 0.5f64.sqrt(), 24);
    let last = ph.partial[ph.partial.len() - 1];
    let e1 = (last - 2.0).abs();
    println!(
        "anchor 1  Phi*(S(0.5)) = {:.12} (expect 2)        err {}",
        last,
        fmt_e(e1, 1)
    );
    ok &= e1 < 1e-9;
    let r_x = [0.0, 0.0, 0.5];
    let t = fpp::tau_word("xsxs", &r_x);
    println!(
        "anchor 2  tau(xsxs) = {:.12} (expect 0)              err {}",
        t,
        fmt_e(t.abs(), 1)
    );
    ok &= t.abs() < 1e-12;
    let lam = 0.5f64;
    let mut r = vec![0.0; 30];
    for (n, slot) in r.iter_mut().enumerate().skip(1) {
        *slot = lam.powf((n - 1) as f64);
    }
    let m = fp::moments_from_cumulants(&r, 30);
    let s = fp::s_from_moments(&m, 28).map_err(|e| e.to_string())?;
    let e3 = (s[0] - 1.0).abs() + (s[1] - (-lam)).abs();
    println!(
        "anchor 3  S_MP: S0={:.9} (expect 1), S1={:.9} (expect {})  err {}",
        s[0],
        s[1],
        -lam,
        fmt_e(e3, 1)
    );
    ok &= e3 < 1e-9;
    println!("\nSELFTEST: {}", if ok { "PASS" } else { "FAIL" });
    Ok(if ok { 0 } else { 1 })
}

// ======================================================================
// figures (SVG; ports of plotting.py via core::plot)
// ======================================================================

/// Per-figure status rows `(label, value)` printed after rendering.
type StatusRows = Vec<(&'static str, String)>;

fn log10s(v: &[f64]) -> Vec<f64> {
    v.iter().map(|x| x.log10()).collect()
}

fn idx(len: usize) -> Vec<f64> {
    (0..len).map(|i| i as f64).collect()
}

fn plot_phi_convergence(outdir: &str, d: usize) -> Result<(String, StatusRows), String> {
    let semi = ctrl::phi_star_of_law("semicircle", 0.5, d).map_err(|e| e.0)?;
    let soft = ctrl::phi_star_of_law("two_point_soft", 0.2, d).map_err(|e| e.0)?;
    let arc = fp::chebyshev_phi_star(&fp::arcsine_centered_moments(0.5, 2 * d + 4), 0.5, d);
    let arc_last = arc.partial[arc.partial.len() - 1];
    let mut p = Plot::with_config(PlotConfig {
        title: format!(
            "Existence diagnostic: partial sums of Phi* vs orthonormalization index (D = {d})"
        ),
        x_label: "orthonormalization index n".into(),
        y_label: "Phi* partial sum (log10 scale)".into(),
        ..Default::default()
    });
    p.add_series(Series::new(
        "semicircle S(0.5): partial sums",
        idx(semi.partial.len()),
        log10s(&semi.partial),
        Color::Blue,
    ));
    p.add_series(Series::new(
        "two-point \u{b1}1 \u{2281} S(0.2): partial sums \u{2192} \u{2248}2.56",
        idx(soft.partial.len()),
        log10s(&soft.partial),
        Color::Orange,
    ));
    p.add_series(Series::new(
        "arcsine on [-0.5, 0.5] (unsoftened): diverges",
        idx(arc.partial.len()),
        log10s(&arc.partial),
        Color::Red,
    ));
    let xmax = d as f64;
    p.add_series(
        Series::new(
            "exact semicircle limit 1/v = 2.0",
            vec![0.0, xmax],
            vec![2.0f64.log10(); 2],
            Color::Black,
        )
        .with_dashed(true),
    );
    p.set_y_range(0.0, 2.0);
    p.set_y_ticks(vec![
        (0.0, "1".into()),
        (1.0, "10".into()),
        (2.0, "100".into()),
    ]);
    let path = format!("{outdir}/phi_convergence.svg");
    p.render_to_file(&path).map_err(|e| e.to_string())?;
    Ok((
        path,
        vec![
            ("semicircle_limit", fmt_py(semi.phi_star)),
            ("two_point_soft_limit", fmt_py(soft.phi_star)),
            ("arcsine_terminal", fmt_py(arc_last)),
        ],
    ))
}

fn w_ticks() -> Vec<(f64, String)> {
    [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
        .iter()
        .map(|&w: &f64| (w.log10(), format!("{w}")))
        .collect()
}

fn plot_gap_curve(outdir: &str, d: usize) -> Result<(String, String, StatusRows), String> {
    let (lo, hi) = (0.25f64.log10(), 8.0f64.log10());
    let ws: Vec<f64> = (0..10)
        .map(|i| 10f64.powf(lo + (hi - lo) * i as f64 / 9.0))
        .collect();
    let mut rows = ctrl::gap_table(Some(&ws), d).map_err(|e| e.0)?;
    rows.sort_by(|a, b| a.w.partial_cmp(&b.w).unwrap());
    let x = log10s(&ws);
    let delta: Vec<f64> = rows.iter().map(|r| r.delta.log10()).collect();
    let floor: Vec<f64> = rows.iter().map(|r| r.floor.log10()).collect();
    let w_delta: Vec<f64> = rows.iter().map(|r| r.w_delta).collect();
    let edge = rows[rows.len() - 1].w_delta;
    let mut p1 = Plot::with_config(PlotConfig {
        title: "Decentralization gap \u{394}(w): floor bound and the scaled statistic w\u{b7}\u{394}(w) (E7)".into(),
        x_label: "observation budget w".into(),
        y_label: "\u{394}(w) = 2/w \u{2212} \u{a6}(X \u{2281} S_w) (log10 scale)".into(),
        ..Default::default()
    });
    p1.add_series(Series::new(
        "\u{394}(w) = 2/w \u{2212} \u{a6}(X \u{2281} S_w)",
        x.clone(),
        delta,
        Color::Blue,
    ));
    p1.add_series(
        Series::new("floor 1/w (proved)", x.clone(), floor, Color::Green).with_dashed(true),
    );
    p1.set_x_range(x[0], x[x.len() - 1]);
    p1.set_x_ticks(w_ticks());
    p1.set_y_ticks(vec![
        (0.5f64.log10(), "0.5".into()),
        (0.0, "1".into()),
        (2.0f64.log10(), "2".into()),
        (5.0f64.log10(), "5".into()),
    ]);
    let path1 = format!("{outdir}/gap_curve.svg");
    p1.render_to_file(&path1).map_err(|e| e.to_string())?;
    let mut p2 = Plot::with_config(PlotConfig {
        title: "Decentralization gap \u{394}(w): scaled statistic w\u{b7}\u{394}(w) (E7, panel 2)"
            .into(),
        x_label: "observation budget w".into(),
        y_label: "scaled statistic w\u{b7}\u{394}(w)".into(),
        ..Default::default()
    });
    let mn = w_delta.iter().cloned().fold(f64::INFINITY, f64::min);
    let mx = w_delta.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    p2.add_series(Series::new(
        "w\u{b7}\u{394}(w) (scaled gap)",
        x.clone(),
        w_delta,
        Color::Orange,
    ));
    p2.add_series(
        Series::new(
            "proved limit w\u{b7}\u{394}(w) \u{2192} 1 (claim B5)",
            vec![x[0], x[x.len() - 1]],
            vec![1.0, 1.0],
            Color::Black,
        )
        .with_dashed(true),
    );
    p2.set_y_range(1.0f64.min(mn) - 0.05, 1.05f64.max(mx * 1.06));
    p2.set_x_range(x[0], x[x.len() - 1]);
    p2.set_x_ticks(w_ticks());
    let path2 = format!("{outdir}/gap_curve_scaled.svg");
    p2.render_to_file(&path2).map_err(|e| e.to_string())?;
    Ok((path1, path2, vec![("w_delta_edge", fmt_py(edge))]))
}

fn plot_dissipation_corridor(
    outdir: &str,
    v0: f64,
    d: usize,
) -> Result<(String, StatusRows), String> {
    let out = ctrl::dissipation_corridor(v0, None, d).map_err(|e| e.0)?;
    let mut rows = out.rows.clone();
    rows.sort_by(|a, b| a.w.partial_cmp(&b.w).unwrap());
    let x = log10s(&rows.iter().map(|r| r.w).collect::<Vec<_>>());
    let ceil: Vec<f64> = rows.iter().map(|r| r.blachman_ceiling.log10()).collect();
    let floor: Vec<f64> = rows.iter().map(|r| r.cr_floor.log10()).collect();
    let phi: Vec<f64> = rows.iter().map(|r| r.phi_flow.log10()).collect();
    let all_in = rows.iter().all(|r| r.in_corridor);
    let mut title = format!(
        "Dissipation corridor for \u{a6}(X_t), X_t = two-point(\u{b1}\u{221a}v\u{2080}) \u{2281} S(w), v\u{2080} = {}",
        fmt_g(v0)
    );
    if !rows.is_empty() && !all_in {
        title.push_str(" \u{2014} corridor VIOLATED on this grid");
    }
    let mut p = Plot::with_config(PlotConfig {
        title,
        x_label: "observation budget w".into(),
        y_label: "free Fisher information \u{a6} (log10 scale)".into(),
        ..Default::default()
    });
    p.add_series(
        Series::new("Blachman ceiling 1/w", x.clone(), ceil, Color::Red).with_dashed(true),
    );
    p.add_series(
        Series::new(
            "free Cramer-Rao floor 1/(v\u{2080}+w)",
            x.clone(),
            floor,
            Color::Green,
        )
        .with_dashed(true),
    );
    p.add_series(Series::new(
        "measured \u{a6}(X_t) (E1/E7-verified)",
        x,
        phi,
        Color::Blue,
    ));
    p.set_x_ticks(w_ticks());
    p.set_y_ticks(vec![
        (0.2f64.log10(), "0.2".into()),
        (0.5f64.log10(), "0.5".into()),
        (0.0, "1".into()),
        (2.0f64.log10(), "2".into()),
        (4.0f64.log10(), "4".into()),
    ]);
    let path = format!("{outdir}/dissipation_corridor.svg");
    p.render_to_file(&path).map_err(|e| e.to_string())?;
    Ok((
        path,
        vec![
            (
                "all_in_corridor",
                if all_in {
                    "True".into()
                } else {
                    "False".into()
                },
            ),
            ("w_delta_limit", fmt_py(out.w_delta_limit)),
        ],
    ))
}

fn plot_theory_vs_simulation(
    outdir: &str,
    a: f64,
    w: f64,
    n: usize,
    trials: usize,
    seed: u64,
    kmax: usize,
) -> Result<(String, StatusRows), String> {
    let theory = boxplus_theory(a, w, kmax);
    let out = sim::boxplus_moments_mc(a, w, n, trials, seed, kmax, &theory)
        .map_err(|e| format!("invalid parameter: {e}"))?;
    let ks: Vec<f64> = (2..=kmax).map(|k| k as f64).collect();
    let t: Vec<f64> = ks.iter().map(|k| theory[*k as usize - 1]).collect();
    let mc: Vec<f64> = ks
        .iter()
        .map(|k| out.empirical_moments[*k as usize - 1])
        .collect();
    let ymax = t
        .iter()
        .cloned()
        .chain(mc.iter().cloned())
        .fold(0.0f64, f64::max);
    let ymax = if ymax <= 0.0 { 1.0 } else { ymax };
    let mut p = Plot::with_config(PlotConfig {
        title: format!(
            "two-point(\u{b1}{}) \u{2281} S({}): exact series vs Monte Carlo \u{2014} max rel err {}",
            fmt_g(a),
            fmt_g(w),
            fmt_pct(out.max_rel_err, 2)
        ),
        x_label: "moment order k".into(),
        y_label: "spectral moment m_k".into(),
        ..Default::default()
    });
    p.add_series(Series::new(
        "exact series (boxplus prediction)",
        ks.clone(),
        t,
        Color::Blue,
    ));
    p.add_series(Series::new(
        format!(
            "Monte Carlo (N = {}, {} trials, seed = {})",
            fmt_g(n as f64),
            fmt_g(trials as f64),
            fmt_g(seed as f64)
        ),
        ks.clone(),
        mc,
        Color::Orange,
    ));
    p.set_x_ticks(
        ks.iter()
            .map(|k| (*k, format!("k = {}", *k as usize)))
            .collect(),
    );
    p.set_y_range(0.0, ymax * 1.2);
    let path = format!("{outdir}/theory_vs_simulation.svg");
    p.render_to_file(&path).map_err(|e| e.to_string())?;
    Ok((path, vec![("max_rel_err", fmt_py(out.max_rel_err))]))
}

fn cmd_plot(a: &Args) -> CmdResult {
    let outdir = a.s("--out");
    std::fs::create_dir_all(&outdir).map_err(|e| e.to_string())?;
    let d = nonneg("D", a.i("--D"))?;
    let figure = a.s("--figure");
    let todo: Vec<&str> = if figure == "all" {
        vec!["phi", "gap", "corridor", "sim"]
    } else {
        vec![&figure]
    };
    let mut prints: Vec<(String, String, StatusRows)> = Vec::new();
    for name in &todo {
        match *name {
            "phi" => {
                let (p, kv) = plot_phi_convergence(&outdir, d)?;
                prints.push(("phi".into(), p, kv));
            }
            "gap" => {
                let (p1, p2, kv) = plot_gap_curve(&outdir, d)?;
                let mut kv2 = kv;
                kv2.push(("panel 2", p2));
                prints.push(("gap".into(), p1, kv2));
            }
            "corridor" => {
                let (p, kv) = plot_dissipation_corridor(&outdir, a.f("--v0"), d)?;
                prints.push(("corridor".into(), p, kv));
            }
            "sim" => {
                let n = nonneg("N", a.i("--N"))?;
                let trials = nonneg("trials", a.i("--trials"))?;
                let seed = a.i("--seed");
                if seed < 0 {
                    return Err(format!("seed must be a nonnegative integer (got {seed})"));
                }
                let kmax = nonneg("kmax", a.i("--kmax"))?;
                let (p, kv) = plot_theory_vs_simulation(
                    &outdir,
                    a.f("--a"),
                    a.f("--w"),
                    n,
                    trials,
                    seed as u64,
                    kmax,
                )?;
                prints.push(("sim".into(), p, kv));
            }
            _ => unreachable!(),
        }
    }
    for (name, path, kv) in &prints {
        println!("{:<9} -> {}", name, path);
        for (k, v) in kv {
            if *k == "panel 2" {
                println!("           panel 2 -> {v}");
            } else {
                println!("           {k} = {v}");
            }
        }
    }
    Ok(0)
}

// ======================================================================
// check: the CI gate (Rust edition)
// ======================================================================

fn cmd_check(_a: &Args) -> CmdResult {
    let mut ok = true;
    let mut check = |name: &str, detail_ok: bool, detail: String| {
        ok &= detail_ok;
        println!(
            "[{}] {}: {}",
            if detail_ok { "PASS" } else { "FAIL" },
            name,
            detail
        );
    };

    let o = ctrl::phi_star_of_law("semicircle", 0.5, 24).map_err(|e| e.0)?;
    let err = o.error.unwrap();
    check(
        "anchor_phi",
        err < 1e-15,
        format!(
            "Phi*(S(0.5)) = {:.12}, exact 2.0, error {} (< 1e-15)",
            o.phi_star,
            fmt_e(err, 2)
        ),
    );
    let t = fpp::tau_word("xsxs", &[0.0, 0.0, 0.5]);
    check(
        "anchor_tau",
        t.abs() < 1e-12,
        format!("tau(xsxs) = {} (free Wick: exactly 0)", fmt_py(t)),
    );
    // mean-1 MP(0.5): r_n = lam^(n-1) (Python cli.py's r[n] = lam ** (n - 1);
    // mp_cumulants_default(lam, D) is the r_n = lam convention, mean lam)
    let r = fp::mp_cumulants(1.0, 30, 0.5);
    let m = fp::moments_from_cumulants(&r, 30);
    let s = fp::s_from_moments(&m, 28).map_err(|e| e.to_string())?;
    let e3 = (s[0] - 1.0).abs() + (s[1] + 0.5).abs();
    check(
        "anchor_s_mp",
        e3 < 1e-9,
        format!(
            "S0 = {:.9}, S1 = {:.9} (exact 1, -0.5), err {}",
            s[0],
            s[1],
            fmt_e(e3, 1)
        ),
    );
    let ext = 82usize;
    let r_soft = fp::boxplus_cumulants(&[
        &fp::cumulants_from_moments(&fp::two_point_moments(1.0, ext), 80)
            .map_err(|e| e.to_string())?,
        &fp::semicircle_cumulants(0.2, 80),
    ]);
    let out =
        fpp::verify_observation_theorem(&r_soft, 1.0 + 2.0 * 0.2f64.sqrt(), 0.6, 4, 24, Some(10));
    let res = out.res_x.max(out.res_y);
    check(
        "anchor_theorem_b",
        res < 1e-12,
        format!(
            "max identity residual = {} over {} words (< 1e-12)",
            fmt_e(res, 2),
            out.n_words
        ),
    );
    let cas = ctrl::cascade_prediction(None, 24).map_err(|e| e.0)?;
    check(
        "anchor_cascade",
        (cas.mean - 2.45).abs() < 1e-9,
        format!("cascade mean = {:.12} (E8 anchor 2.45)", cas.mean),
    );
    let rows = ctrl::gap_table(Some(&[0.5, 1.0, 2.0]), 24).map_err(|e| e.0)?;
    let bad: Vec<String> = rows
        .iter()
        .filter(|r| !r.bound_ok)
        .map(|r| format!("{}", r.w))
        .collect();
    let wd: Vec<String> = rows
        .iter()
        .map(|r| format!("{}->{:.3}", fmt_g(r.w), r.w_delta))
        .collect();
    let gap_ok = bad.is_empty();
    check(
        "anchor_gap",
        gap_ok,
        format!(
            "Delta >= 1/w on w = 0.5, 1, 2 (w*Delta: {}){}",
            wd.join(", "),
            if gap_ok {
                String::new()
            } else {
                format!("; VIOLATED at w = {}", bad.join(", "))
            }
        ),
    );
    let th = boxplus_theory(1.0, 0.2, 2);
    let mc = sim::boxplus_moments_mc(1.0, 0.2, 96, 2, 0, 2, &th)
        .map_err(|e| format!("invalid parameter: {e}"))?;
    check(
        "mc_smoke",
        mc.max_rel_err < 0.05,
        format!(
            "boxplus MC N=96, trials=2, kmax=2 (Rust PRNG stream): max rel err = {:.6} (< 0.05)",
            mc.max_rel_err
        ),
    );
    let tmp = std::env::temp_dir().join("freecps-check-figures");
    let tmps = tmp.to_string_lossy().to_string();
    std::fs::create_dir_all(&tmp).map_err(|e| e.to_string())?;
    let mut paths: Vec<String> = Vec::new();
    if let Ok((p, _)) = plot_phi_convergence(&tmps, 24) {
        paths.push(p);
    }
    if let Ok((p1, _, _)) = plot_gap_curve(&tmps, 24) {
        paths.push(p1);
    }
    if let Ok((p, _)) = plot_dissipation_corridor(&tmps, 1.0, 24) {
        paths.push(p);
    }
    if let Ok((p, _)) = plot_theory_vs_simulation(&tmps, 1.0, 0.2, 64, 2, 0, 4) {
        paths.push(p);
    }
    let sizes: Vec<u64> = paths
        .iter()
        .map(|p| std::fs::metadata(p).map(|md| md.len()).unwrap_or(0))
        .collect();
    let figs_ok = paths.len() == 4 && sizes.iter().all(|&sz| sz > 500);
    check(
        "figures_smoke",
        figs_ok,
        format!(
            "4 flagship SVGs rendered to {} (sizes {} bytes; smoke N=64)",
            tmps,
            sizes
                .iter()
                .map(|s| s.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        ),
    );
    let mut help_ok = true;
    for c in KNOWN {
        let h = help_text(c, &spec(c));
        help_ok &= h.starts_with("usage: freecps") && h.contains("options:");
    }
    help_ok &= top_help().starts_with("usage: freecps");
    check(
        "help_smoke",
        help_ok,
        "--help renders for all 11 ported commands + top level".to_string(),
    );

    println!("\nCHECK: {}", if ok { "PASS" } else { "FAIL" });
    Ok(if ok { 0 } else { 1 })
}

// ======================================================================
// main
// ======================================================================

fn run(cmd: &str, argv: &[String]) -> Result<i32, String> {
    let defs = spec(cmd);
    let args = match parse(cmd, argv, &defs) {
        Ok(a) => a,
        Err(e) => {
            if e.msg.is_empty() {
                println!("{}", help_text(cmd, &defs));
                return Ok(0);
            }
            eprintln!("{}", e.usage);
            eprintln!("freecps {cmd}: error: {}", e.msg);
            std::process::exit(2);
        }
    };
    match cmd {
        "phi" => cmd_phi(&args),
        "gap" => cmd_gap(&args),
        "theoremb" => cmd_theoremb(&args),
        "cascade" => cmd_cascade(&args),
        "simulate" => cmd_simulate(&args),
        "corridor" => cmd_corridor(&args),
        "consensus" => cmd_consensus(&args),
        "ksensors" => cmd_ksensors(&args),
        "plot" => cmd_plot(&args),
        "check" => cmd_check(&args),
        "selftest" => cmd_selftest(&args),
        _ => unreachable!(),
    }
}

fn top_err(msg: &str) -> ! {
    let h = top_help();
    let usage: String = h.lines().take(3).collect::<Vec<_>>().join("\n");
    eprintln!("{usage}");
    eprintln!("freecps: error: {msg}");
    std::process::exit(2);
}

fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = argv.first() else {
        top_err("the following arguments are required: cmd");
    };
    match cmd.as_str() {
        "-h" | "--help" => {
            print!("{}", top_help());
            ExitCode::SUCCESS
        }
        "--version" => {
            println!("freecps {VERSION}");
            ExitCode::SUCCESS
        }
        tok if tok.starts_with('-') => {
            top_err(&format!("unrecognized arguments: {tok}"));
        }
        cmd if PYTHON_EDITION.contains(&cmd) => {
            top_err(&format!(
                "command '{cmd}' lives in the Python edition of the workbench \
                 (not ported to this Rust edition)"
            ));
        }
        cmd if KNOWN.contains(&cmd) => {
            let rest: Vec<String> = argv[1..].to_vec();
            match run(cmd, &rest) {
                Ok(code) => ExitCode::from(code as u8),
                Err(msg) => {
                    eprintln!("error: {msg}");
                    ExitCode::from(2)
                }
            }
        }
        cmd => {
            top_err(&format!(
                "argument cmd: invalid choice: '{cmd}' (choose from {})",
                KNOWN.join(", ")
            ));
        }
    }
}

// ======================================================================
// tests
// ======================================================================

#[cfg(test)]
mod tests {
    use super::*;

    /// Golden reprs generated with Python 3.12 (repr/str of float).
    #[test]
    fn fmt_py_matches_python_repr() {
        let cases = [
            (0.0, "0.0"),
            (-0.0, "-0.0"),
            (2.0, "2.0"),
            (0.5, "0.5"),
            (2.45, "2.45"),
            (0.1, "0.1"),
            (-1e-5, "-1e-05"),
            (1e16, "1e+16"),
            (9.9e15, "9900000000000000.0"),
            (1e-4, "0.0001"),
            (4.440892098500626e-16, "4.440892098500626e-16"),
            (5.1958437552457326e-14, "5.1958437552457326e-14"),
            (1e6, "1000000.0"),
            (2.5e22, "2.5e+22"),
            (0.30000000000000004, "0.30000000000000004"),
            (123456789.123, "123456789.123"),
            (1.5e-5, "1.5e-05"),
            (1e15, "1000000000000000.0"),
            (0.9999999999999999, "0.9999999999999999"),
            (1.0643316245319052, "1.0643316245319052"),
            (88.4, "88.4"),
            (-0.0004445, "-0.0004445"),
            (2.4499999999999997, "2.4499999999999997"),
        ];
        for (v, want) in cases {
            assert_eq!(fmt_py(v), want, "fmt_py({v})");
        }
    }

    #[test]
    fn fmt_e_fmt_g_fmt_pct_match_python() {
        assert_eq!(fmt_e(0.0, 1), "0.0e+00");
        assert_eq!(fmt_e(4.440892098500626e-16, 2), "4.44e-16");
        assert_eq!(fmt_e(1e-5, 1), "1.0e-05");
        assert_eq!(fmt_e(2.2e-16, 1), "2.2e-16");
        assert_eq!(fmt_e(1.0, 2), "1.00e+00");
        assert_eq!(fmt_e(-3.5e-7, 3), "-3.500e-07");
        let g = [
            (512.0, "512"),
            (10.0, "10"),
            (1.0, "1"),
            (0.2, "0.2"),
            (2.5, "2.5"),
            (1e6, "1e+06"),
            (999999.0, "999999"),
            (0.0001, "0.0001"),
            (1e-5, "1e-05"),
            (123.456, "123.456"),
            (1e-7, "1e-07"),
        ];
        for (v, want) in g {
            assert_eq!(fmt_g(v), want, "fmt_g({v})");
        }
        assert_eq!(fmt_pct(0.000527, 2), "0.05%");
        assert_eq!(fmt_pct(0.05, 2), "5.00%");
        assert_eq!(fmt_pct(0.123456, 2), "12.35%");
    }

    /// Python round(x, 4) goldens (repr of the result).
    #[test]
    fn py_round_matches_python() {
        let cases = [
            (2.45, "2.45"),
            (10.59625, "10.5962"),
            (2467.9329826757835, "2467.933"),
            (17410.04711497121, "17410.0471"),
            (951934.4806713811, "951934.4807"),
            (0.00001, "0.0"),
            (-0.00001, "-0.0"),
            (123.45675, "123.4567"),
            (123.45685, "123.4569"),
        ];
        for (v, want) in cases {
            assert_eq!(fmt_py(py_round(v, 4)), want, "round({v}, 4)");
        }
    }

    #[test]
    fn parser_defaults_and_errors() {
        let d = spec("phi");
        let a = parse("phi", &[], &d).unwrap();
        assert_eq!(a.s("--law"), "semicircle");
        assert_eq!(a.f("--v"), 0.5);
        assert_eq!(a.i("--D"), 24);
        let argv: Vec<String> = ["--law", "two_point_soft", "--v=0.7", "--D", "16"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let a = parse("phi", &argv, &d).unwrap();
        assert_eq!(a.s("--law"), "two_point_soft");
        assert_eq!(a.f("--v"), 0.7);
        assert_eq!(a.i("--D"), 16);
        let bad: Vec<String> = ["--law", "bogus"].map(|s| s.to_string()).to_vec();
        let e = parse("phi", &bad, &d).unwrap_err();
        assert!(e.msg.contains("invalid choice: 'bogus'"));
        let bad: Vec<String> = ["--v", "abc"].map(|s| s.to_string()).to_vec();
        let e = parse("phi", &bad, &d).unwrap_err();
        assert_eq!(e.msg, "argument --v: invalid float value: 'abc'");
        let e = parse("phi", &["--v".to_string()], &d).unwrap_err();
        assert_eq!(e.msg, "argument --v: expected one argument");
        let e = parse("phi", &["--zz".to_string()], &d).unwrap_err();
        assert_eq!(e.msg, "unrecognized arguments: --zz");
        // negative numbers are values inside nargs lists (the parser accepts
        // them; positivity is enforced later by gap_table, not the parser)
        let d = spec("gap");
        let argv: Vec<String> = ["--w", "0.3", "-0.5", "--D", "16"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let a = parse("gap", &argv, &d).unwrap();
        assert_eq!(a.fl("--w"), vec![0.3, -0.5]);
        assert_eq!(a.i("--D"), 16);
        let argv: Vec<String> = ["--w", "0.3", "0.5"].map(|s| s.to_string()).to_vec();
        let a = parse("gap", &argv, &d).unwrap();
        assert_eq!(a.fl("--w"), vec![0.3, 0.5]);
        let a = parse("gap", &["--w".to_string(), "--D".into(), "8".into()], &d).unwrap();
        assert!(a.fl("--w").is_empty());
        let d = spec("cascade");
        let e = parse(
            "cascade",
            &["--stages".to_string(), "--D".into(), "8".into()],
            &d,
        )
        .unwrap_err();
        assert_eq!(e.msg, "argument --stages: expected at least one argument");
        let a = parse(
            "cascade",
            &["--stages".to_string(), "wishart:0.5".into()],
            &d,
        )
        .unwrap();
        assert_eq!(a.sl("--stages"), vec!["wishart:0.5".to_string()]);
    }

    /// CLI-level parity: the gap table formatting must equal the Python
    /// CLI's output byte-for-byte (golden captured from
    /// `python -m freecps gap`, default grid, D=32).
    #[test]
    fn parity_gap_table_output() {
        let want = "     w   Phi*(flow)      Delta      1/w  w*Delta bound
  0.20       2.5641     7.4359    5.000    1.487 ok
  0.50       1.0659     2.9341    2.000    1.467 ok
  1.00       0.5716     1.4284    1.000    1.428 ok
  2.00       0.3397     0.6603    0.500    1.321 ok
  4.00       0.2004     0.2996    0.250    1.198 ok

Delta >= 1/w: PASS on grid";
        let rows = ctrl::gap_table(None, 32).unwrap();
        let mut got = format!(
            "{:>6} {:>12} {:>10} {:>8} {:>8} bound",
            "w", "Phi*(flow)", "Delta", "1/w", "w*Delta"
        );
        for r in &rows {
            got.push('\n');
            let _ = write!(
                got,
                "{:6.2} {:12.4} {:10.4} {:8.3} {:8.3} {}",
                r.w,
                r.phi_flow,
                r.delta,
                r.floor,
                r.w_delta,
                if r.bound_ok { "ok" } else { "VIOLATED" }
            );
        }
        got.push_str("\n\nDelta >= 1/w: PASS on grid");
        assert_eq!(got, want);
    }

    /// CLI-level parity: cascade output (Python golden).
    #[test]
    fn parity_cascade_output() {
        let out = ctrl::cascade_prediction(None, 24).unwrap();
        let mom: Vec<String> = out
            .moments
            .iter()
            .take(9)
            .map(|x| fmt_py(py_round(*x, 4)))
            .collect();
        let got = format!(
            "stages: {}\nmean (m1) = {:.4}\nmoments: [{}]",
            fmt_stages(&out.stages),
            out.mean,
            mom.join(", ")
        );
        let want = "stages: [['wishart', 0.5], ['two_block', 2.5], \
['two_block', 1.8]]\nmean (m1) = 2.4500\nmoments: [1.0, 2.45, 10.5962, 58.6607, \
366.9963, 2467.933, 17410.0471, 127092.9995, 951934.4807]";
        assert_eq!(got, want);
    }
}
