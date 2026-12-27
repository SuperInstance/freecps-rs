# E10 GPU experiment — measured results

**Machine:** RTX 4050 Laptop (20 SMs, 6141 MiB), WSL2, driver 616.92, CUDA
UMD 13.4, `nvcc` 13.1.115 at `/usr/local/cuda/bin/nvcc` (not on `PATH`).
**Date:** 2026-12-26. **Raw output:**
[`../gpu/results/e10-three-arm-n512-kmax6.txt`](../gpu/results/e10-three-arm-n512-kmax6.txt).

This is the experiment designed in
[`gpu-experiment-design.md`](gpu-experiment-design.md): the finite-N
Monte-Carlo cross-validation of the one-sided free additive convolution
(E10), with the eigensolver replaced by a trace-of-powers computation on
the GPU.

**It also corrects the feasibility record published in 1.0.2.** The
correction is in section 4, and it is not a small one: the earlier
document measured 53.66 GFLOP/s and called it the part's compute-bound
FP64 ceiling. That number was a property of the kernel that produced it,
not of the GPU.

## 1. The three arms

All three arms compute the spectral moments of the **same** matrix `H`,
drawn exactly as `simulate::boxplus_moments_mc` draws it — `H = U diag(±a)
U^H + V G V^H` with `U`, `V` independent Haar unitaries and `G ~ GUE(w)`,
`N = 512`, `a = w = 1`, `kmax = 6`.

| arm | computation | implementation |
|---|---|---|
| **A** | `m_k = (1/N) Σ λ_i^k` — cyclic Jacobi eigensolver | the published `freecps-core` path, unchanged |
| **B** | `m_k = (1/N) tr(H^k)` — repeated matrix multiplication | Rust, 2 threads, `gpu/harness` |
| **C** | `m_k = (1/N) tr(H^k)` — repeated matrix multiplication | CUDA, hand-written tiled FP64 GEMM, `gpu/probe/e10.cu` |

Arms B and C are two independent implementations of the *same* arithmetic on
the *same* data, so the gap between them is hardware and nothing else. Arm A
is the published reference, so the gap between A and B is the algorithmic
change (dropping the eigensolver) — which, per the design's own rule, must
**not** be credited to the GPU. The GPU's honest number is C against B.

## 2. Accuracy

Trial 0 of the committed record (all five trials are in the raw file):

| k | A: Jacobi | B: CPU trace | C: CUDA trace | rel(A,B) | rel(A,C) | rel(B,C) |
|---|---|---|---|---|---|---|
| 1 | -1.246057334251947e-3 | -1.246057334252863e-3 | -1.246057334252866e-3 | 7.35e-13 | 7.37e-13 | 2.09e-15 |
| 2 | 1.992765063066286e0 | 1.992765063065831e0 | 1.992765063065832e0 | 2.28e-13 | 2.28e-13 | 2.23e-16 |
| 3 | -1.108123440983367e-2 | -1.108123440983763e-2 | -1.108123440983763e-2 | 3.58e-13 | 3.58e-13 | 1.57e-16 |
| 4 | 6.934292899649936e0 | 6.934292899646733e0 | 6.934292899646735e0 | 4.62e-13 | 4.62e-13 | 2.56e-16 |
| 5 | -6.461040550773992e-2 | -6.461040550775020e-2 | -6.461040550775025e-2 | 1.59e-13 | 1.60e-13 | 8.59e-16 |
| 6 | 2.955298569234807e1 | 2.955298569232730e1 | 2.955298569232729e1 | 7.03e-13 | 7.03e-13 | 4.81e-16 |

Over all five trials and all six moments:

| comparison | worst relative disagreement |
|---|---|
| A vs B (Jacobi vs CPU trace) | **6.657e-12** |
| A vs C (Jacobi vs CUDA trace) | **6.653e-12** |
| B vs C (CPU trace vs CUDA trace) | **6.345e-14** |

Two independent implementations of the trace formulation agree to
**6.3e-14** — the CUDA arm is not the source of disagreement at any level
tighter than that. The Jacobi reference sits ~6.7e-12 away from both.

Where that 6.7e-12 comes from is *not* settled by this experiment, and the
honest reading is that it is a property of the **formulation**, not of the
hardware: the trace formulation and the eigenvalue formulation compute the
same quantity by different routes, and `tr(H^6)` sums terms that nearly
cancel (`m_6 ≈ 29.6` from terms of order `|λ|^6`), so both trace
implementations inherit the same conditioning while the eigenvalues do not.
The GPU is exonerated either way, because B and C agree.

This is much better than the ~1e-9 parity risk the earlier probe predicted.
That prediction was for a 64M-element reduction; the E10 reduction is over
**512 diagonal terms** per moment, and short reductions are far better
conditioned. The design's 1e-12 acceptance criterion is met on the
trace-versus-trace comparison (6.3e-14) and is *not* met on the
Jacobi-versus-trace comparison (6.7e-12), which is a statement about the
two formulations, not about the device.

## 3. Speed

Mean over five trials, same instances:

| arm | mean time | effective FP64 throughput |
|---|---|---|
| A: Jacobi reference | 3.5557 s | — |
| B: CPU trace, 2 threads | 0.2204 s | ~24 GFLOP/s |
| C: CUDA trace | **0.0337 s** | **159.5 GFLOP/s** |

* CUDA vs the 2-thread CPU running the *same* algorithm: **6.55×** mean
  (5.75×–7.03× per trial).
* CUDA vs the published Jacobi reference: **105.6×** mean (101.7×–112.6× per
  trial) — this number is the *algorithmic* win plus the hardware win, and
  it must not be quoted as a GPU speedup.

The GPU time is stable at 0.0337 s (159.44–159.52 GFLOP/s across the five
trials). Across *separate runs* of the whole experiment the same binary
measured 0.0276 s (194.5 GFLOP/s) on the fastest trial, so the device's
clock state moves the figure by up to ~20% between runs.

## 4. Correction to the 1.0.2 feasibility record

[`gpu-probe-results.md`](gpu-probe-results.md) reported, and this release
published, the following:

> the real sustained FP64 figure on this part is 53.7 GFLOP/s compute-bound
> and ~20 GFLOP/s when streaming. The design's speedup estimate (58× over
> the reference, 9× over the 2-thread CPU arm) must be recomputed against
> these numbers; the 9× figure is plausible, the 58× figure is not.

**That is wrong, and the error was mine.** 53.66 GFLOP/s was never the
part's compute-bound FP64 rate; it was what one particular kernel achieved.
Three measurements on the same GPU, same session:

| kernel | what it measures | measured |
|---|---|---|
| `gpu/probe/fma.cu` — one *dependent* FMA chain per thread | chain latency, not issue throughput | 72.15 GFLOP/s |
| `gpu/probe/fma4.cu` — four *independent* chains per thread | still not issue throughput | 57.01 GFLOP/s |
| `gpu/probe/e10.cu` — tiled FP64 GEMM, 4 independent accumulators | the SM's actual FP64 throughput on a real workload | **159.5 GFLOP/s** |

Adding independent chains to the FMA kernel does not raise its rate, so the
FMA kernel was never throughput-bound in the way it was assumed to be; the
tiled GEMM, whose accumulators are independent and whose operands come from
shared memory, is ~2.2× faster on the same silicon.

Consequences, stated plainly:

* the design's **~190 GFLOP/s FP64 peak estimate was essentially right**,
  not "not achievable". The measured GEMM reaches 159.5 GFLOP/s on a
  sustained basis and 194.5 GFLOP/s at its best. The earlier document's
  claim that the estimate was unreachable is withdrawn.
* the f64 arm survives the design's 30 GFLOP/s abort threshold — but the
  margin is **5.3×**, not the 1.8× the earlier document implied.
* the design's "9× over the 2-thread CPU arm" was a reasonable guess and
  the measurement lands close to it: **6.55×**. The "58× over the
  reference" was never a GPU number and should not have been framed as one;
  the measured figure against the published reference is 105.6×, and the
  GPU-only share of it is the 6.55×.

WSL2 clock and power telemetry is not usable for this: `nvidia-smi` reports
210 MHz, 4.8 W and 0% utilization while the kernels are running. No
clock-based peak inference is made anywhere in this document; every
throughput figure is from CUDA events around the kernels, or from wall time
around a whole arm.

## 5. Against the design's thresholds

| threshold (design §7) | measured | verdict |
|---|---|---|
| abort if f64 effective < 30 GFLOP/s | 159.5 GFLOP/s | **not aborted** — 5.3× margin |
| ≥ 25× vs the published Jacobi reference | 105.6× | **met** — 4.2× margin |
| ≥ 8× vs the 2-thread CPU arm | 6.55× | **not met** against this baseline |
| parity within 1e-12 | 6.3e-14 (trace vs trace) | **met** |

The third row needs a caveat rather than a verdict. The CPU arm is a
straightforward scalar `i-k-j` complex multiply, split across two threads;
it is *not* tuned, and the host is a 12-core Zen 5 with AVX-512, so a
blocked, vectorised CPU baseline would be substantially faster than
24 GFLOP/s. Against a *tuned* baseline the GPU's advantage would be smaller
than 6.55×, not larger. The honest statement is that the experiment
measures 6.55× against an untuned 2-thread baseline, and that the design's
≥8× threshold is therefore **not demonstrated** — it is unmet against this
baseline and would be harder to meet against a better one.

## 6. Methodology notes

* **The three-arm design caught a real bug, and that is the argument for
  it.** The first version of the CUDA GEMM transposed two entries of the
  A-tile load. Arms A and B agreed to 8.3e-14; arm C disagreed by 51% at
  `k = 2` and by 170% at `k = 3`. Because arm B is an independent
  implementation of the same arithmetic, the fault was located in minutes
  (an index pairing in the shared-memory load) instead of being mistaken
  for a property of the GPU. A GPU-only experiment would have reported
  those numbers as a result.
* **The instance is shared, not regenerated per arm.** The harness writes
  `H` to disk once and every arm consumes the same bytes, so no arm can
  win by drawing an easier matrix.
* **The GPU arm does not include the Haar generation.** The design's flop
  model puts the two modified Gram-Schmidt QR factorisations (32N³) inside
  the GPU trial. Here the instance is generated on the CPU with
  `freecps-core`'s own routines, so the measured CUDA time covers the
  trace-of-powers only. The GPU-side QR is therefore **still unmeasured**,
  and remains the largest untested risk in the design.

## 7. Reproducing

```bash
# the CUDA arm (nvcc is NOT on PATH on this host)
cd gpu/probe
/usr/local/cuda/bin/nvcc -O3 -arch=sm_89 -o /home/proart/gpu-probe/e10 e10.cu \
    -L/usr/lib/wsl/lib -lcuda -lcudart

# the harness (its own workspace; it does not touch the published crates)
cd gpu/harness
cargo build --release
./target/release/e10-gpu-harness --probe /home/proart/gpu-probe/e10 \
    --n 512 --kmax 6 --trials 5 --reps 5
```

`--n`, `--kmax`, `--a`, `--w`, `--seed`, `--trials` and `--reps` are all
available; the defaults reproduce the record above.
