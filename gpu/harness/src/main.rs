//! Three-arm harness for the freecps E10 GPU experiment.
//!
//! The experiment compares three ways of computing the spectral moments of
//! the *same* Hermitian matrix `H`:
//!
//! | arm | what it does | where |
//! |---|---|---|
//! | A | `m_k = (1/N) Σ λ_i^k` via the cyclic Jacobi eigensolver | Rust, the published `freecps-core` path |
//! | B | `m_k = (1/N) tr(H^k)` via repeated matrix multiplication, 2 threads | Rust, this harness |
//! | C | `m_k = (1/N) tr(H^k)` via repeated matrix multiplication, CUDA | the `e10` probe (`gpu/probe/e10.cu`) |
//!
//! Arms B and C are the same arithmetic on the same data, so the gap between
//! them is hardware. Arm A is the published reference, so the gap between A
//! and B is the algorithmic change (dropping the eigensolver) and must not
//! be credited to the GPU.
//!
//! The instance is generated with `freecps-core`'s own RNG and Haar/GUE
//! routines, in exactly the order `simulate::boxplus_moments_mc` uses, so
//! it is the same kind of object the E10 experiment cross-validates.
//!
//! Usage:
//!   cargo run --release -- --probe /path/to/e10 --n 512 --kmax 6 --trials 1

use std::process::Command;
use std::time::Instant;

use freecps_core::complex::Complex;
use freecps_core::linalg::CMatrix;
use freecps_core::rng::Rng;
use freecps_core::simulate::{gue, haar_unitary, spectral_moments, two_point_matrix};

/// Builds `H = U diag(±a) U^H + V G V^H` with `U`, `V` independent Haar
/// unitaries and `G ~ GUE(w)` — the instance `simulate::boxplus_moments_mc`
/// draws, in the same RNG order.
fn build_instance(n: usize, a: f64, w: f64, seed: u64) -> CMatrix {
    let mut rng = Rng::new(seed);
    let a_mat = two_point_matrix(n, &mut rng, a);
    let v = haar_unitary(n, &mut rng);
    let g = gue(n, &mut rng, w);
    let b = (&v * &g).mul_adjoint(&v);
    &a_mat + &b
}

/// Row-major flat copy of a matrix.
fn flat(h: &CMatrix) -> Vec<Complex> {
    let n = h.n();
    let mut out = Vec::with_capacity(n * n);
    for i in 0..n {
        for j in 0..n {
            out.push(h[(i, j)]);
        }
    }
    out
}

/// `C = A * B` for row-major complex matrices, split over two threads.
fn gemm_2threads(a: &[Complex], b: &[Complex], n: usize) -> Vec<Complex> {
    fn block(a: &[Complex], b: &[Complex], n: usize, lo: usize, hi: usize) -> Vec<Complex> {
        let mut c = vec![Complex::ZERO; (hi - lo) * n];
        for i in lo..hi {
            let row = &mut c[(i - lo) * n..(i - lo + 1) * n];
            for k in 0..n {
                let av = a[i * n + k];
                if av.re == 0.0 && av.im == 0.0 {
                    continue;
                }
                let brow = &b[k * n..k * n + n];
                for j in 0..n {
                    let bv = brow[j];
                    row[j].re += av.re * bv.re - av.im * bv.im;
                    row[j].im += av.re * bv.im + av.im * bv.re;
                }
            }
        }
        c
    }

    let mid = n / 2;
    let (first, second) = std::thread::scope(|s| {
        let h1 = s.spawn(|| block(a, b, n, 0, mid));
        let h2 = s.spawn(|| block(a, b, n, mid, n));
        (h1.join().expect("gemm thread 1"), h2.join().expect("gemm thread 2"))
    });
    let mut c = first;
    c.extend_from_slice(&second);
    c
}

/// `m_k = (1/N) tr(H^k)` for k = 1..kmax, on the CPU with two threads.
fn trace_moments_cpu(a: &[Complex], n: usize, kmax: usize) -> Vec<f64> {
    let mut cur = a.to_vec();
    let mut out = Vec::with_capacity(kmax);
    for k in 1..=kmax {
        if k > 1 {
            cur = gemm_2threads(&cur, a, n);
        }
        let mut sre = 0.0f64;
        let mut sim = 0.0f64;
        for i in 0..n {
            sre += cur[i * n + i].re;
            sim += cur[i * n + i].im;
        }
        debug_assert!(sim.abs() < 1e-9, "trace of a Hermitian power is real");
        out.push(sre / n as f64);
    }
    out
}

/// Writes the instance in the probe's format: row-major, interleaved
/// real/imaginary f64 little-endian.
fn write_instance(path: &str, h: &CMatrix) -> std::io::Result<()> {
    let n = h.n();
    let mut bytes = Vec::with_capacity(n * n * 16);
    for i in 0..n {
        for j in 0..n {
            let v = h[(i, j)];
            bytes.extend_from_slice(&v.re.to_le_bytes());
            bytes.extend_from_slice(&v.im.to_le_bytes());
        }
    }
    std::fs::write(path, bytes)
}

/// Runs the CUDA probe and returns (moments, seconds, gflops).
fn run_probe(
    probe: &str,
    n: usize,
    kmax: usize,
    reps: usize,
    path: &str,
) -> Result<(Vec<f64>, f64, f64), String> {
    let out = Command::new(probe)
        .args([
            &n.to_string(),
            &kmax.to_string(),
            &reps.to_string(),
            path,
        ])
        .output()
        .map_err(|e| format!("cannot run probe {probe}: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "probe failed: {}\n{}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut moments = vec![f64::NAN; kmax];
    let mut secs = f64::NAN;
    let mut gflops = f64::NAN;
    for line in stdout.lines() {
        if let Some(rest) = line.strip_prefix("MOMENT ") {
            let mut it = rest.split_whitespace();
            let k: usize = it.next().unwrap_or("").parse().map_err(|_| "bad k".to_string())?;
            let re: f64 = it.next().unwrap_or("").parse().map_err(|_| "bad re".to_string())?;
            let _im: f64 = it.next().unwrap_or("").parse().map_err(|_| "bad im".to_string())?;
            if k >= 1 && k <= kmax {
                moments[k - 1] = re;
            }
        } else if let Some(rest) = line.strip_prefix("GPU_SECONDS ") {
            secs = rest.trim().parse().map_err(|_| "bad seconds".to_string())?;
        } else if let Some(rest) = line.strip_prefix("GPU_GFLOPS ") {
            gflops = rest.trim().parse().map_err(|_| "bad gflops".to_string())?;
        }
    }
    Ok((moments, secs, gflops))
}

fn rel_err(a: f64, b: f64) -> f64 {
    let m = a.abs().max(b.abs());
    if m == 0.0 {
        0.0
    } else {
        (a - b).abs() / m
    }
}

fn main() {
    let mut n = 512usize;
    let mut kmax = 6usize;
    let mut a = 1.0f64;
    let mut w = 1.0f64;
    let mut seed = 20261226u64;
    let mut trials = 1usize;
    let mut reps = 3usize;
    let mut probe = String::from("gpu/probe/e10");

    let args: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < args.len() {
        let key = args[i].as_str();
        let value = args.get(i + 1).cloned().unwrap_or_default();
        match key {
            "--n" => n = value.parse().expect("--n"),
            "--kmax" => kmax = value.parse().expect("--kmax"),
            "--a" => a = value.parse().expect("--a"),
            "--w" => w = value.parse().expect("--w"),
            "--seed" => seed = value.parse().expect("--seed"),
            "--trials" => trials = value.parse().expect("--trials"),
            "--reps" => reps = value.parse().expect("--reps"),
            "--probe" => probe = value,
            other => panic!("unknown argument {other}"),
        }
        i += 2;
    }

    println!("# E10 three-arm experiment");
    println!("n = {n}, kmax = {kmax}, a = {a}, w = {w}, trials = {trials}, seed = {seed}");
    println!("probe = {probe}, reps = {reps}");
    println!();

    let mut worst_ab = 0.0f64;
    let mut worst_ac = 0.0f64;
    let mut worst_bc = 0.0f64;
    let mut jacobi_total = 0.0f64;
    let mut cpu_total = 0.0f64;
    let mut gpu_total = 0.0f64;
    let mut gpu_gflops_min = f64::INFINITY;
    let mut gpu_gflops_max = f64::NEG_INFINITY;
    let mut gpu_gflops_sum = 0.0f64;

    for trial in 0..trials {
        let trial_seed = seed + trial as u64;
        let h = build_instance(n, a, w, trial_seed);
        let hflat = flat(&h);

        // Arm A — Jacobi reference (the published freecps-core path).
        let t0 = Instant::now();
        let arm_a = spectral_moments(&h, kmax);
        let jacobi_s = t0.elapsed().as_secs_f64();

        // Arm B — CPU trace-of-powers, two threads.
        let t0 = Instant::now();
        let arm_b = trace_moments_cpu(&hflat, n, kmax);
        let cpu_s = t0.elapsed().as_secs_f64();

        // Arm C — CUDA trace-of-powers.
        let path = std::env::temp_dir().join(format!("e10_instance_{trial_seed}.bin"));
        write_instance(path.to_str().unwrap(), &h).expect("write instance");
        let (arm_c, gpu_s, gflops) =
            run_probe(&probe, n, kmax, reps, path.to_str().unwrap()).expect("probe");
        let _ = std::fs::remove_file(&path);

        jacobi_total += jacobi_s;
        cpu_total += cpu_s;
        gpu_total += gpu_s;
        gpu_gflops_min = gpu_gflops_min.min(gflops);
        gpu_gflops_max = gpu_gflops_max.max(gflops);
        gpu_gflops_sum += gflops;

        println!("## trial {trial} (seed {trial_seed})");
        println!("| k | A: Jacobi | B: CPU trace | C: CUDA trace | rel(A,B) | rel(A,C) | rel(B,C) |");
        println!("|---|---|---|---|---|---|---|");
        for k in 0..kmax {
            let (x, y, z) = (arm_a[k], arm_b[k], arm_c[k]);
            let (ab, ac, bc) = (rel_err(x, y), rel_err(x, z), rel_err(y, z));
            worst_ab = worst_ab.max(ab);
            worst_ac = worst_ac.max(ac);
            worst_bc = worst_bc.max(bc);
            println!(
                "| {} | {:.15e} | {:.15e} | {:.15e} | {:.2e} | {:.2e} | {:.2e} |",
                k + 1,
                x,
                y,
                z,
                ab,
                ac,
                bc
            );
        }
        println!();
        println!(
            "times: Jacobi {jacobi_s:.4} s | CPU trace (2 threads) {cpu_s:.4} s | CUDA trace {gpu_s:.4} s \
             ({gflops:.2} GFLOP/s effective)"
        );
        println!(
            "speedup: CUDA vs 2-thread CPU {:.2}x | CUDA vs Jacobi reference {:.2}x",
            cpu_s / gpu_s,
            jacobi_s / gpu_s
        );
        println!();
    }

    println!("## aggregate over {trials} trial(s)");
    println!("worst relative disagreement: A-B {:.3e} | A-C {:.3e} | B-C {:.3e}", worst_ab, worst_ac, worst_bc);
    println!(
        "mean times: Jacobi {:.4} s | CPU trace {:.4} s | CUDA trace {:.4} s",
        jacobi_total / trials as f64,
        cpu_total / trials as f64,
        gpu_total / trials as f64
    );
    println!(
        "mean speedup: CUDA vs 2-thread CPU {:.2}x | CUDA vs Jacobi reference {:.2}x",
        cpu_total / gpu_total,
        jacobi_total / gpu_total
    );
    println!(
        "CUDA effective throughput: mean {:.2} GFLOP/s, range {:.2}–{:.2} GFLOP/s (FP64)",
        gpu_gflops_sum / trials as f64,
        gpu_gflops_min,
        gpu_gflops_max
    );
}
