#!/usr/bin/env python3
"""Thor GPU math proving-ground queue. Continuous rounds, JSONL receipts.
Experiments:
 1 freecps E10 FULL pipeline incl GPU Haar QR (the unmeasured 32N^3 risk),
   trace moments kmax=6, theory check, I3 (SE~T^-1/2) / I4 (bias~N^-1) cells.
 2 palaver-math style consensus: 1M participants iterated weighted averaging /
   gossip spectral convergence (batch invariant: mass conservation).
 3 qprobe betainc batch: regularized incomplete beta via continued fraction
   vectorized, vs symmetry identity I_x(a,b)=1-I_{1-x}(b,a).
 4 conservation sheaf spectral: graph Laplacian spectra batch (eigvalsh),
   Fiedler values, trace invariants.
 5 ergodic transport: 1M-particle Langevin / OU trajectories, invariant moments.
 6 eisenstein / harmony: batch Eisenstein norm lattice sums + FFT harmonic sums.
Yield: if other GPU procs spike, we just share (unified memory, small batches).
"""
import json, math, os, sys, time
import torch

DEV = "cuda"
OUT = os.path.expanduser("~/thor-gpu-math/results.jsonl")
torch.set_num_threads(2)  # CPU cap doctrine
g = torch.Generator(device=DEV)

def log(rec):
    rec["ts"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    with open(OUT, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)

def sync_t(fn):
    torch.cuda.synchronize(); t0 = time.time()
    r = fn(); torch.cuda.synchronize()
    return r, time.time() - t0

# ---------- 1. freecps E10 full pipeline ----------
def haar(batch, n, dtype=torch.complex128):
    z = torch.randn(batch, n, n, device=DEV, dtype=torch.float64, generator=g) \
        + 1j * torch.randn(batch, n, n, device=DEV, dtype=torch.float64, generator=g)
    q, r = torch.linalg.qr(z)
    d = torch.diagonal(r, dim1=-2, dim2=-1)
    ph = d.conj() / d.abs()
    return q * ph.unsqueeze(-2)  # Mezzadri phase fix, column scaling

def e10_trials(n, trials, a=1.0, w=1.0, kmax=6, chunk=None):
    """Returns per-trial moments (trials,kmax), timings dict."""
    if chunk is None:
        chunk = max(1, min(trials, int(2**31 // (16 * n * n * 12))))  # ~mem bound
    moms, t_qr, t_rest = [], 0.0, 0.0
    done = 0
    signs = torch.where(torch.arange(n, device=DEV) % 2 == 0, a, -a).to(torch.complex128)
    while done < trials:
        b = min(chunk, trials - done)
        def gen():
            u = haar(b, n); v = haar(b, n); return u, v
        (u, v), dt = sync_t(gen); t_qr += dt
        def rest():
            amat = (u * signs) @ u.conj().transpose(-1, -2)
            s = math.sqrt(0.5)
            ga = s * (torch.randn(b, n, n, device=DEV, dtype=torch.float64, generator=g)
                      + 1j * torch.randn(b, n, n, device=DEV, dtype=torch.float64, generator=g))
            gue = (ga + ga.conj().transpose(-1, -2)) * (0.5 * math.sqrt(2 * w / n))
            h = amat + v @ gue @ v.conj().transpose(-1, -2)
            p = h; ms = []
            for k in range(1, kmax + 1):
                if k > 1: p = p @ h
                ms.append(torch.diagonal(p, dim1=-2, dim2=-1).sum(-1).real / n)
            return torch.stack(ms, -1)
        m, dt = sync_t(rest); t_rest += dt
        moms.append(m.cpu()); done += b
        del u, v
    return torch.cat(moms), {"qr_s": t_qr, "rest_s": t_rest, "chunk": chunk}

THEORY = {(1.0, 1.0): [0, 2, 0, 7, 0, 30], (1.0, 0.2): [0, 1.2, 0, 1.88, 0, 3.44]}

def exp_freecps(round_no):
    # throughput / QR-share sweep (Thor scale box: up to 4096)
    for n, trials in [(256, 256), (512, 128), (1024, 32), (2048, 8), (4096, 2)]:
        m, tm = e10_trials(n, trials, 1.0, 1.0)
        tot = tm["qr_s"] + tm["rest_s"]
        flops = 93 * n**3 * trials  # design model incl QR 21.3N^3 of 93N^3
        mean = m.mean(0).tolist()
        log({"exp": "freecps_e10_full", "round": round_no, "n": n, "trials": trials,
             "a": 1.0, "w": 1.0, "wall_s": round(tot, 4), "qr_s": round(tm["qr_s"], 4),
             "qr_share_pct": round(100 * tm["qr_s"] / tot, 2),
             "s_per_trial": round(tot / trials, 5),
             "eff_gflops_93N3": round(flops / tot / 1e9, 2),
             "mean_moments": [round(x, 6) for x in mean],
             "theory": THEORY[(1.0, 1.0)],
             "max_abs_err_even": round(max(abs(mean[1]-2), abs(mean[3]-7), abs(mean[5]-30)), 6)})
    # I2 design point
    m, tm = e10_trials(512, 64, 1.0, 0.2)
    mean = m.mean(0).tolist(); th = THEORY[(1.0, 0.2)]
    rel = [abs(mean[k]-th[k]) / max(abs(th[k]), 1e-12) if abs(th[k]) > 1e-12 else abs(mean[k])
           for k in range(6)]
    log({"exp": "freecps_I2_design_point", "round": round_no, "n": 512, "trials": 64,
         "a": 1.0, "w": 0.2, "mean_moments": [round(x, 6) for x in mean],
         "theory": th, "max_rel_err": round(max(rel), 6), "pass_3e-3": bool(max(rel) <= 3e-3)})
    # I3: SE vs T (R seeds, N=256 for volume; also 512 spot)
    for n in (256, 512):
        ses = {}
        for T in (16, 64, 256, 1024):
            R = 32 if n == 256 else 16
            if n == 512 and T > 256: continue
            ests = []
            for _ in range(R):
                m, _ = e10_trials(n, T, 1.0, 0.2)
                ests.append(m.mean(0))
            ests = torch.stack(ests)
            ses[T] = ests.std(0, unbiased=True).tolist()
        Ts = sorted(ses)
        slopes = []
        for k in range(6):
            xs = [math.log(t) for t in Ts]; ys = [math.log(max(ses[t][k], 1e-300)) for t in Ts]
            mx, my = sum(xs)/len(xs), sum(ys)/len(ys)
            slopes.append(round(sum((x-mx)*(y-my) for x, y in zip(xs, ys)) /
                                sum((x-mx)**2 for x in xs), 4))
        log({"exp": "freecps_I3_se_scaling", "round": round_no, "n": n,
             "Ts": Ts, "se_by_T": {str(t): [round(x, 8) for x in ses[t]] for t in Ts},
             "loglog_slopes_k1_6": slopes,
             "pass_k2_6_in_-0.55_-0.45": bool(all(-0.55 <= slopes[k] <= -0.45 for k in range(1, 6)))})
    # I4: bias vs N
    biases = {}
    for n, T in [(128, 2048), (256, 1024), (512, 512), (1024, 128)]:
        m, _ = e10_trials(n, T, 1.0, 0.2)
        biases[n] = (m.mean(0) - torch.tensor(THEORY[(1.0, 0.2)], dtype=torch.float64)).tolist()
    ratios = {}
    for n1, n2 in [(128, 256), (256, 512), (512, 1024)]:
        ratios[f"{n1}/{n2}"] = [round(biases[n1][k] / biases[n2][k], 3)
                                 if abs(biases[n2][k]) > 1e-9 else None for k in range(6)]
    log({"exp": "freecps_I4_bias_scaling", "round": round_no,
         "bias_by_n": {str(n): [round(x, 8) for x in b] for n, b in biases.items()},
         "bias_ratios_expect_2": ratios})

# ---------- 2. palaver consensus 1M ----------
def exp_palaver(round_no):
    for npart, steps in [(1_000_000, 2000), (4_000_000, 1000)]:
        def run():
            x = torch.randn(npart, device=DEV, dtype=torch.float64, generator=g)
            mass0 = x.sum(); mean0 = x.mean()
            # gossip: ring averaging x_i <- (x_{i-1}+2x_i+x_{i+1})/4 (mass conserving)
            for _ in range(steps):
                x = 0.25 * (torch.roll(x, 1) + 2 * x + torch.roll(x, -1))
            return x, mass0, mean0
        (x, mass0, mean0), dt = sync_t(run)
        log({"exp": "palaver_consensus_gossip", "round": round_no, "participants": npart,
             "steps": steps, "wall_s": round(dt, 3),
             "participant_steps_per_s": round(npart * steps / dt),
             "mass_drift_rel": float(abs(x.sum() - mass0) / abs(mass0)),
             "mean_drift": float(abs(x.mean() - mean0)),
             "final_std": float(x.std()), "consensus_gap_max": float((x - x.mean()).abs().max())})

# ---------- 3. qprobe betainc batch ----------
def betainc_cf(x, a, b, iters=200):
    # Lentz continued fraction, vectorized (Numerical Recipes betacf)
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1, a - 1
    c = torch.ones_like(x); d = 1 - qab * x / qap
    d = 1 / torch.where(d.abs() < tiny, torch.full_like(d, tiny), d)
    h = d.clone()
    for m in range(1, iters + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1 + aa * d; d = 1 / torch.where(d.abs() < tiny, torch.full_like(d, tiny), d)
        c = 1 + aa / c; c = torch.where(c.abs() < tiny, torch.full_like(c, tiny), c)
        h = h * d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1 + aa * d; d = 1 / torch.where(d.abs() < tiny, torch.full_like(d, tiny), d)
        c = 1 + aa / c; c = torch.where(c.abs() < tiny, torch.full_like(c, tiny), c)
        de = d * c; h = h * de
    bt = torch.exp(torch.lgamma(a + b) - torch.lgamma(a) - torch.lgamma(b)
                   + a * torch.log(x) + b * torch.log1p(-x))
    front = x < (a + 1) / (a + b + 2)
    return torch.where(front, bt * h / a, 1 - bt * h / b)  # note: CF as coded for front branch

def exp_qprobe(round_no):
    # Correct symmetric evaluation: compute both branches properly via swapped CF.
    def betainc(x, a, b):
        # use torch's? no betainc in torch; use CF with branch swap by recursion on swapped args
        front = x < (a + 1) / (a + b + 2)
        # evaluate CF only in its convergent region by swapping where needed
        xs = torch.where(front, x, 1 - x); aa_ = torch.where(front, a, b); bb_ = torch.where(front, b, a)
        val = betainc_cf(xs, aa_, bb_)
        return torch.where(front, val, 1 - val)
    for batch in (1_000_000, 16_000_000):
        def run():
            x = torch.rand(batch, device=DEV, dtype=torch.float64, generator=g) * 0.998 + 0.001
            a = torch.rand(batch, device=DEV, dtype=torch.float64, generator=g) * 50 + 0.1
            b = torch.rand(batch, device=DEV, dtype=torch.float64, generator=g) * 50 + 0.1
            y = betainc(x, a, b)
            y2 = betainc(1 - x, b, a)
            return y, (y + y2 - 1).abs().max(), ((y < -1e-12) | (y > 1 + 1e-12)).float().mean()
        (y, sym, oor), dt = sync_t(run)
        log({"exp": "qprobe_betainc_batch", "round": round_no, "batch": batch,
             "wall_s": round(dt, 3), "evals_per_s": round(batch / dt),
             "symmetry_max_err": float(sym), "out_of_range_frac": float(oor),
             "mean": float(y.mean())})

# ---------- 4. conservation sheaf spectral ----------
def exp_sheaf(round_no):
    for n, batch in [(256, 512), (512, 128), (1024, 16)]:
        def run():
            a_ = torch.rand(batch, n, n, device=DEV, dtype=torch.float64, generator=g)
            a_ = (a_ + a_.transpose(-1, -2)) / 2
            mask = torch.rand(batch, n, n, device=DEV, generator=g) < 8 / n
            mask = mask | mask.transpose(-1, -2)  # symmetric sparsity (round-1 bug: asymmetric mask broke Laplacian PSD)
            a_ = a_ * mask
            a_ = a_ - torch.diag_embed(torch.diagonal(a_, dim1=-2, dim2=-1))
            lap = torch.diag_embed(a_.sum(-1)) - a_
            ev = torch.linalg.eigvalsh(lap)
            return ev, torch.diagonal(lap, dim1=-2, dim2=-1).sum(-1)
        (ev, trace), dt = sync_t(run)
        log({"exp": "conservation_sheaf_laplacian_spectral", "round": round_no,
             "n": n, "batch": batch, "wall_s": round(dt, 3),
             "graphs_per_s": round(batch / dt, 2),
             "lambda0_max_abs": float(ev[:, 0].abs().max()),
             "fiedler_mean": float(ev[:, 1].mean()),
             "trace_vs_eigsum_max_rel": float(((ev.sum(-1) - trace).abs() / trace).max()),
             "neg_eig_frac": float((ev < -1e-9).float().mean())})

# ---------- 5. ergodic transport ----------
def exp_ergodic(round_no):
    for npart, steps in [(1_000_000, 2000), (4_000_000, 1000)]:
        theta, sigma, dt_ = 1.3, 0.7, 0.01  # OU: invariant var sigma^2/(2 theta)
        def run():
            x = torch.zeros(npart, device=DEV, dtype=torch.float64)
            s1 = torch.zeros((), device=DEV, dtype=torch.float64)
            s2 = torch.zeros((), device=DEV, dtype=torch.float64); cnt = 0
            decay = math.exp(-theta * dt_)
            noise = sigma * math.sqrt((1 - decay**2) / (2 * theta))
            for i in range(steps):
                x = decay * x + noise * torch.randn(npart, device=DEV, dtype=torch.float64, generator=g)
                if i >= steps // 2:
                    s1 += x.sum(); s2 += (x * x).sum(); cnt += npart
            return s1 / cnt, s2 / cnt
        (mean, m2), dt = sync_t(run)
        log({"exp": "ergodic_transport_ou", "round": round_no, "particles": npart,
             "steps": steps, "wall_s": round(dt, 3),
             "particle_steps_per_s": round(npart * steps / dt),
             "invariant_mean": float(mean), "invariant_var": float(m2 - mean**2),
             "theory_var": sigma**2 / (2 * theta)})

# ---------- 6. eisenstein / harmony batch ----------
def exp_eisenstein(round_no):
    for R in (2000, 4000):
        def run():
            i = torch.arange(-R, R + 1, device=DEV, dtype=torch.float64)
            a_, b_ = torch.meshgrid(i, i, indexing="ij")
            norm = a_**2 - a_ * b_ + b_**2  # Eisenstein norm
            mask = (norm > 0) & (norm <= R * R)
            return mask.sum(), (1.0 / norm[mask]).sum(), (1.0 / norm[mask]**2).sum()
        (cnt, s1, s2), dt = sync_t(run)
        log({"exp": "eisenstein_lattice_sums", "round": round_no, "R": R,
             "wall_s": round(dt, 3), "points": int(cnt),
             "sum_inv_norm": float(s1), "sum_inv_norm_sq": float(s2)})

def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    torch.manual_seed(20261226); g.manual_seed(20261226)
    log({"exp": "queue_start", "device": torch.cuda.get_device_name(0),
         "torch": torch.__version__, "pid": os.getpid()})
    # warmup (discarded)
    e10_trials(256, 8, 1.0, 1.0)
    round_no = 0
    while True:
        round_no += 1
        for fn in (exp_freecps, exp_palaver, exp_qprobe, exp_sheaf, exp_ergodic, exp_eisenstein):
            try:
                fn(round_no)
            except Exception as e:
                log({"exp": "error", "fn": fn.__name__, "round": round_no, "err": repr(e)[:500]})
                torch.cuda.empty_cache(); time.sleep(5)

if __name__ == "__main__":
    main()
