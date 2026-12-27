# GPU experiment design — freecps E10 boxplus Monte-Carlo on CUDA

Design only: no code, no publication. Numbers are **VERIFIED** (read from this
machine/repo) or **ESTIMATE** (arithmetic model, to be replaced by measurement).

> **Status (2026-12-26): Gate -1 has been probed AND the experiment has been
> run.** The measurements are in [`e10-gpu-results.md`](e10-gpu-results.md)
> (primary) and [`gpu-probe-results.md`](gpu-probe-results.md) (the earlier
> feasibility record, which carries a correction). Summary of what the
> measurements did to the numbers in this document:
>
> * the **~190 GFLOP/s FP64 peak estimate was right** — the E10 GEMM
>   measures 159.5 GFLOP/s sustained (194.5 GFLOP/s at best) on this part;
> * the **58× speedup estimate over the reference arm was never a GPU
>   number**: the measured figure against the published Jacobi reference is
>   105.6×, and the GPU's own share of it is **6.55×** against the same
>   algorithm on two CPU threads;
> * the f64 arm is **not aborted** (5.3× above the 30 GFLOP/s threshold),
>   and the parity risk is measured at 6.3e-14 between two independent
>   implementations of the trace formulation;
> * the design's ≥8× threshold against a 2-thread CPU arm is **not
>   demonstrated** — 6.55× against an untuned baseline.
>
> The *design* — the mathematical target, the three-arm comparison, and the
> rejected routes — is unchanged and still governs the build. Where this
> document and the measurements disagree on a number, the measurements win.

## 0. Verified environment facts

| item | value |
|---|---|
| GPU | RTX 4050 Laptop, 6141 MiB total, **675 MiB already resident at idle** |
| power | cap **75 W** (max 95 W); idle 60 °C, P8, 4 W; max SM clock 3105 MHz |
| driver | 616.92, CUDA UMD **13.4** |
| host nvcc | **13.1** at `/usr/local/cuda/bin/nvcc` — **not on `PATH`** |
| host `nvidia-smi` | `/usr/lib/wsl/lib/nvidia-smi` — **not on `PATH`** |
| Linux toolkit libs | `libcudart.so.13.1.80`, `libcudart_static.a`, `stubs/libcuda.so` — **no cuBLAS, no cuSOLVER, no `cublas_v2.h`/`cusolverDn.h`** |
| Windows toolkit | `/mnt/c/.../CUDA/v13.3/bin/x64`: `cublas64_13.dll`, `cusolver64_12.dll` — PE binaries, **unlinkable from ELF** |
| host | 24 threads, 15 GiB RAM (13 GiB available) |
| crates.io | `freecps-gpu` → 404 "does not exist"; `freecps-cuda` → 404 "does not exist" |

Consequence: **no cuBLAS and no cuSOLVER are usable.** Every GEMM and QR must be
hand-written CUDA C. No `rust-cuda`, no `cuda-driver` crate, no bindgen.

## 1. Mathematical target

**Primary target (exactly one): the E10 finite-N Monte-Carlo cross-validation of
the one-sided free additive convolution, `freecps_core::simulate::boxplus_moments_mc`.**

Each trial builds `H = U diag(±a) U^H + V G V^H` with `U`, `V` independent Haar
unitaries and `G ~ GUE(w)`, and compares empirical spectral moments
`m_k = (1/N) Σ_i λ_i^k` (`k ≤ kmax = 6`) with the exact prediction `mu_a ⊞ mu_w`.
It is the only candidate with a GPU-shaped workload: `O(N^3)` per trial,
parallel across trials, and — verified in `core/src/simulate.rs` — its tests
assert *error bounds*, not samples, so an equivalent algorithm is admissible.

**The one reformulation.** The GPU path computes no eigenvalues; it uses
`m_k = (1/N) tr(H^k)`, identical to `(1/N) Σ_i λ_i^k`
(`simulate::spectral_moments`, `core/src/simulate.rs:307`), replacing the cyclic
Jacobi eigensolver with 5 complex GEMMs. Real-flop model per trial, complex128,
`N^3(512) = 1.342e8`:

| arm | breakdown | flops/trial | N=512 |
|---|---|---|---|
| A: existing reference | Jacobi ≈10 sweeps × 16N³ = 160N³; 3 complex matmuls 24N³; 2× MGS2 QR 32N³ | **216 N³** | 29 GFLOP |
| B/C: trace-of-powers | 9 GEMM × 8N³ = 72N³ (4 Haar conjugations + `H²..H⁶`); 2× blocked Householder QR ≈ 21.3N³ | **93 N³** | 12.5 GFLOP |

Dropping Jacobi is itself a 2.3× flop cut, so a **three-arm comparison is
mandatory** to avoid crediting the GPU with an algorithmic win:

* **A** — `boxplus_moments_mc` as published (bit-reproducible, seeds pinned).
* **B** — CPU trace-of-powers, 1 and 2 threads, no CUDA.
* **C** — CUDA trace-of-powers, f64 and f32.

### Why not the alternatives

* **Phi\* by Chebyshev–Gram–Schmidt (`freeprob::chebyshev_phi_star`,
  `core/src/freeprob.rs:295`) — rejected; it does not parallelise.** (i) `O(d^3)`
  at `d ≤ 60` is 216k flops — microseconds, nothing to accelerate. (ii) It is a
  strictly sequential recurrence: `q_n` depends on `q_0..q_{n-1}` via two
  classical Gram–Schmidt sweeps against the Hankel form, so only the `d`-length
  inner products (`inner`, line 270) parallelise — `d ≤ 61`-way parallelism on
  2560 cores. (iii) It is precision-critical exactly where GPUs are not:
  degeneracy is decided by `nrm2 < 1e-13`, and the golden at
  `core/src/freeprob.rs:1154-1156` shows `d=40` degenerating at `n_ops = 27`.
  Any GPU reduction reorders the summation, perturbs `nrm2` at the 1e-13 scale
  and flips `degenerate`/`n_ops`, breaking the goldens. Large-degree Phi\* is a
  **conditioning** problem, not a throughput problem.
* **Series compose/revert and S-transform composition/inversion** — `ser_revert`
  (`core/src/freeprob.rs:134`) is sequential in `n`, Rust/Python parity is
  *bitwise* for most series ops, and a parallel reduction destroys the pinned
  accumulation order. `d ≤ 100` is ~1 ms scalar anyway. Rejected.
* **Two-variable free convolution (`freepair`)** — combinatorial word basis,
  serial, tiny. Rejected.
* **Biane subordination density** — genuinely parallel (independent complex grid
  evaluations), but current grids are ~10³ points ≈ 10⁶ flops, below launch
  cost. **Runner-up**, deferred until a ≥10⁶-point grid is needed.
* **Monte-Carlo random matrices — chosen**: the only candidate with `O(N^3)`
  per-sample cost, trial-level parallelism and non-bitwise invariants.

## 2. Invariants

`m_k` = exact theory moment, `m̂_k` = T-trial MC estimate, `m̂_k^{ref}` = arm-A value.

* **I1 — theory goldens (CPU, unchanged).** `m_2 = a² + w`,
  `m_4 = 2(a²+w)² − a⁴` exactly; for `(a,w) = (1.0, 0.2)` this reproduces the
  pinned `BOXPLUS_THEORY_A1_W02_K6 = [0, 1.2, 0, 1.88, 0, 3.44]`
  (`core/src/simulate.rs:526`). Theory is injected as the module documents:
  `moments_from_cumulants(boxplus_cumulants([cumulants_from_moments(two_point_moments(a, 2kmax+4), 2kmax+4), semicircle_cumulants(w, 2kmax+4)]), kmax)[1..=kmax]`.
  Pass: `|Δ| ≤ 1e-12` relative.
* **I2 — accuracy at the pinned point.** `(a,w)=(1.0,0.2)`, `N=512`, `T=10`,
  `kmax=6`. Pass: `max_k rel_err(m_k, m̂_k) ≤ 3e-3`, with `rel_err` exactly as
  `simulate::rel_err` defines it (absolute error when `|m_k| ≤ 1e-12`, the
  odd-moment case here).
* **I3 — standard error scales as `T^{-1/2}`.** Bias must be separated from
  variance: `R=32` seeds per `T ∈ {16, 64, 256, 1024}` at fixed `N`,
  `SE(T) = std over seeds of m̂_k`. Pass: OLS slope of `log SE` on `log T` in
  **[−0.55, −0.45]** for every `k = 2..6`.
* **I4 — bias scales as `N^{-1}`.** `bias_k(N) = mean_seeds(m̂_k) − m_k`. Pass:
  `bias_k(512)/bias_k(1024) ∈ [1.6, 2.5]`. (Measured separately from I3: at large
  `T` the `O(1/N)` bias floor would otherwise flatten the I3 slope.)
* **I5 — exact MC constant, pure-GUE control only.** For `H ~ GUE(w)` with no
  Haar conjugation, `Var((1/N) tr H²) = 2w²/N²`, so `SE(m̂_2) = √2·w/(N·√T)`.
  Pass: measured `SE·N·√T/w ∈ [0.80√2, 1.25√2]`. No exact constant is claimed
  for the boxplus (the `2·tr(AB)` cross term is law-dependent); only I3/I4 apply.
* **I6 — CPU↔GPU parity (the publishable claim).** Identical `(a,w,N,T)` and
  identical Philox key/counter schedule on arms B and C. Pass: (a) the Philox
  uint32 stream is **bitwise** equal — hash of the first 2²⁰ outputs on host and
  device; (b) Ginibre entries agree to **≤ 4 ulp** at `N=64`; (c)
  `|m̂_k^C − m̂_k^B| / max(|m̂_k^B|, 1e-12) ≤ 1e-12` in f64 for all `k`.
* **I7 — f32 error budget.** Pass only if `|m̂_k^{C,f32} − m̂_k^B| ≤ 3e-5`
  relative **and** that error is **≥ 5× below the measured MC `SE_k`** at every
  `(N,T)` in the matrix. (ESTIMATE at `N=512, T=1024`: `SE_2/m_2 ≈ 1.4e-5` vs f32
  roundoff `≈ 2.6e-6` — a margin of only ~5×, the tightest constraint here.)
* **I8 — no regression.** With default features all existing tests, the nine
  `freecps check` gates, `Phi*(S(0.5)) = 2` (`4.44e-16`) and the Theorem-B
  residuals (`< 1e-12`, 22 words) stay green, and no build step probes for CUDA.

## 3. GPU kernels

All data resident on the device per trial; only 6 f64 (`48 B`) return to the host.

| # | kernel | launches/trial | note |
|---|---|---|---|
| 1 | `k_fill_ginibre` — Philox4x32-10 (counter-based, random access) + Box–Muller, 2 normals/entry | 3 | `Z₁→U`, `Z₂→V`, `G₀→G` |
| 2 | `k_symmetrize_scale` — `(G₀+G₀ᴴ)/2 · √(2w/N)` | 1 | matches `simulate::gue` |
| 3 | `k_qr_householder_blocked` (panel + GEMM trailing update, block 32) + `k_form_q` | 2 QR | replaces `linalg::qr_mgs` |
| 4 | `k_phase_fix` — Mezzadri: column `j` × `conj(R_jj)/|R_jj|` | 2 | same recipe as `simulate::haar_unitary` |
| 5 | `k_gemm_c128` / `k_gemm_c64` — 32×32 tiles, 4×4 register blocking, shared memory | 9 | 4 Haar conjugations + `H²..H⁶` |
| 6 | `k_add` — `H = A + B` | 1 | |
| 7 | `k_trace_scale` — diagonal sums accumulated in **f64** | 1 (5 outputs) | |

~30 launches/trial ≈ 0.15 ms at 5 µs each — negligible. **Precision:**
complex128 primary; a complex64-GEMM arm with f64 trace accumulation ships only
if I7 passes. **FP64 is 1/64 rate here**: ESTIMATE peak ≈ 190 GFLOP/s
(12.1 TFLOP/s FP32 ÷ 64), so a hand-written complex128 GEMM at 25–45 % of peak
gives 50–85 GFLOP/s; plan on 50.

**ESTIMATE seconds/trial at N=512** (A/B at 2–3 GFLOP/s scalar Rust, C-f64 at
50 GFLOP/s, C-f32 at 4 TFLOP/s): A ≈ 14, B-1t ≈ 4.2, B-2t ≈ 2.3,
**C-f64 ≈ 0.25 (≈58× vs A, ≈9× vs B-2t)**, C-f32 ≈ 0.003 (≈4700× vs A, but
accuracy-limited by I7).

**The QR is on the critical path.** A hybrid "CPU QR + GPU GEMM" split caps the
win at ≈6×, because the two CPU MGS2 QRs alone cost ≈2.1 s/trial (ESTIMATE)
against a 0.25 s GPU trial. GPU Householder QR is mandatory.

**VRAM (hard cap 2 GB, plan 1.8 GB).** 14 complex128 matrices in flight per
trial = `14·16N²` B. `N=512`: 59 MB/trial, 8 concurrent = 470 MB. `N=1024`:
235 MB/trial, concurrency 4 = 940 MB. Rule:
`concurrency = min(8, floor(1.8e9 / (224·N²)))`, re-checked against
`cudaMemGetInfo` at startup. Host RAM stays in the tens of MB (no host
matrices); the 4 GB host cap is enforced by a `MemAvailable ≥ 8 GiB` pre-check
per cell, with `cargo build -j 2` and `--test-threads=2`.

**Cargo integration — zero crates.io dependencies in every configuration.**

* New workspace member `gpu/` = crate **`freecps-gpu` 0.1.0**, default-OFF
  feature `cuda`. `[dependencies]` holds only
  `freecps-core = { version = "1.0.1", path = "../core" }`;
  `[build-dependencies]` is **empty**. `freecps-core` is not modified, so its
  published zero-dependency, no-build-script artifact is untouched.
* `gpu/build.rs`: returns immediately unless `CARGO_FEATURE_CUDA` is set — no
  nvcc probe, no link directives, default builds unchanged. When set it probes
  `$CUDA_HOME/bin/nvcc`, then `/usr/local/cuda/bin/nvcc` (verified path here),
  then `nvcc` on `PATH`, failing with an actionable message. It compiles
  `gpu/cuda/*.cu` with `-O3 --std=c++17 -arch=native` (override
  `FREECPS_CUDA_ARCH`, required for cross-box builds) `-Xcompiler -fPIC
  -cudart static` into `libfreecps_cuda.a` and emits
  `cargo:rustc-link-lib=static=freecps_cuda` plus the search path.
* **Rust never declares a CUDA symbol.** The `.cu` unit owns device allocation,
  kernels and cudart calls, exposing a plain C ABI of 8 functions declared by
  hand in `gpu/src/cuda/ffi.rs`.
* **Layout.** `#[repr(C)] struct Cpx64 { re: f64, im: f64 }` in `freecps-gpu`;
  `freecps_core::complex::Complex` is 16 B with `re`/`im` fields but has **no
  `repr(C)`**, so convert elementwise rather than aliasing memory.
* **Fallback.** `Backend::new()` returns `Backend::CpuTrace` with a
  `degraded_reason` when the feature is off, no device is present, or free VRAM
  is insufficient. It never panics on a missing GPU. One trait, three impls:

```rust
pub trait McBackend {
    fn name(&self) -> &'static str;
    fn boxplus_moments(&self, req: &BoxplusRequest) -> Result<MomentsResult, BackendError>;
}
```

`BoxplusRequest { a, w, n, trials, seed, kmax, precision }`,
`MomentsResult { empirical_moments: Vec<f64>, wall_secs: f64, vram_peak_bytes: u64, degraded_reason: Option<String> }`.
Impls: `JacobiReference` (delegates to `freecps_core::simulate::boxplus_moments_mc`),
`TraceCpu { threads }`, `CudaTrace { precision }`. The same crate and trait run
on the 4050 and on the Jetson AGX Thor.

## 4. Measurement protocol

**Gate 0 (kill switch, ~1 min, before any CUDA).** Time arm A at `N=512, T=1`.
If the pinned `N=512, T=10` cell already runs in **< 2 s**, the premise fails and
the experiment is abandoned.

| cell | (a,w) | N | T | seeds/repeats | purpose |
|---|---|---|---|---|---|
| P parity | (1.0, 0.2) | 512 | 10 | seeds 0,1,2 | I2, I6 |
| T-scale | (1.0, 0.2) | 1024 | 16, 64, 256, 1024 | R=32 seeds | I3 |
| N-scale | (1.0, 0.2) | 256, 512, 1024 | 64 | R=16 seeds | I4 |
| GUE control | GUE(w=1.0) | 512 | 64, 256 | R=32 seeds | I5 |
| Throughput | (1.0, 0.2) | 256, 512, 1024 | 16 | R=5 timed | speedup table |
| f32 | (1.0, 0.2) | 256, 512, 1024 | 16, 1024 | R=5 | I7 |
| Thor | (1.0, 0.2) | 2048, 4096 | 16 | R=3 | scale box only |

Arm A runs only at `N ∈ {256, 512}` (ESTIMATE 22 min); B-1t only at `N ≤ 512`,
B-2t at `N ≤ 1024`. ESTIMATE total budget ≈ 3 h including idle.

**Warm-up.** 3 discarded runs of `(N=512, T=8)` per arm (kernel load, workspace
allocation, clock ramp), then 60 s idle; start only at SM clock ≥ 1500 MHz.

**Duty cycle (75 W cap, do not raise).** Split each timed cell into chunks of
**≤ 10 s** of GPU work separated by **≥ 20 s** idle. Record `temperature.gpu`,
`clocks.sm`, `power.draw`, `memory.used` from `/usr/lib/wsl/lib/nvidia-smi`
before and after each chunk. Re-run a chunk if temperature > 80 °C or
end-of-chunk SM clock < 0.85 × start-of-chunk clock; report the re-run fraction.

**Statistics per cell.** Median/min/IQR wall time; trials/s; effective GFLOP/s
(`93·N³·T / t`); max and mean absolute and relative error vs theory and vs arm
A; measured `SE_k`, `bias_k`; fitted I3/I4 slopes; VRAM high-water mark; GPU
temp/clock/power.

**Output.** One table (arm × N × precision → median s, trials/s, GFLOP/s,
speedup vs A and vs B-2t, max rel err vs theory, max rel err vs reference) and
two `freecps_core::plot` SVGs (byte-stable): `log SE` vs `log T` with the
`T^{-1/2}` reference, and wall time vs `N` log-log with the `N³` reference.

**Acceptance — success only if all hold:** I1–I6 and I8 pass; C-f64 speedup
**≥ 8× vs B-2t and ≥ 25× vs A** at `N=512`; C-f64 **≥ 30 GFLOP/s** effective;
GPU QR share **≤ 35 %** of trial time; peak VRAM **≤ 1.8 GB**; host RAM ≤ 4 GB;
thermal re-runs ≤ 10 % of chunks. The f32 arm ships only if I7 holds at every
cell **and** it reaches ≥ 100× vs B-2t.

## 5. Deliverable layout

```
docs/gpu-experiment-design.md     this document
docs/gpu-results.md               measured numbers (placeholders until run)
gpu/Cargo.toml                    freecps-gpu 0.1.0, default = [], cuda = []
gpu/build.rs                      feature-gated nvcc driver, no build-deps
gpu/src/lib.rs                    McBackend trait + dispatch
gpu/src/philox.rs                 host Philox4x32-10 (mirrors the .cu)
gpu/src/trace_cpu.rs              arm B
gpu/src/jacobi_ref.rs             arm A wrapper over freecps_core::simulate
gpu/src/cuda/mod.rs               safe wrapper (feature = "cuda")
gpu/src/cuda/ffi.rs               hand-written extern "C" declarations
gpu/cuda/kernels.cu               Philox/Box-Muller, GEMM, trace, add
gpu/cuda/qr_householder.cu        blocked Householder QR + form-Q + phase fix
gpu/cuda/pipeline.cu              C ABI entry points, cudart, workspace
gpu/src/bin/gpuexp.rs             harness (matrix, duty cycle, CSV)
gpu/tests/parity.rs               I6 (CPU path always; CUDA path gated)
gpu/tests/scaling.rs              I3/I4 at small N, CPU-only
.github/workflows/ci.yml          + 2 jobs (below)
Cargo.toml                        workspace members += "gpu"
```

**CI.** Leave the existing `test` job untouched — it now also builds the new
member with default features, which is the CPU-only guarantee. Add `gpu-cpu` on
`ubuntu-latest`: `cargo test -p freecps-gpu --all-targets` and
`cargo clippy -p freecps-gpu --all-targets -- -D warnings`, **no CUDA, no
nvcc**, so CI stays green without a GPU. Add `gpu-cuda` on
`runs-on: [self-hosted, cuda]` (the Thor, aarch64):
`cargo test -p freecps-gpu --features cuda --release` plus a smoke cell
`(N=256, T=8)`. The WSL2/4050 box produces `docs/gpu-results.md` manually; it is
not a CI runner.

**crates.io.** A **NEW crate**, `freecps-gpu` **0.1.0** — not a new version of
`freecps-core`. Namespace verified free (§0). Published versions are permanent,
and adding a `build.rs` to `freecps-core` would permanently change the tarball
of a crate whose published invariants are "zero dependencies, no registry
contact, no build script". `0.x` keeps the CUDA ABI revisable.
`keywords = ["free-probability","monte-carlo","cuda","random-matrix","numerics"]`,
`categories = ["science","mathematics","simulation"]`, `default = []`, `cuda`
default-OFF. Publish only after acceptance passes, with `docs/gpu-results.md`
committed in the same release.

## 6. Risks and abort criteria

| # | risk | abort criterion |
|---|---|---|
| R0 | Premise wrong: the CPU reference is already fast | Gate 0 — abandon before writing CUDA if `N=512,T=10` < 2 s |
| R1 | FP64 at 1/64 rate, no cuBLAS → hand-written complex128 GEMM under-performs | < 30 GFLOP/s at `N=512` (speedup < 8× vs B-2t) → drop the f64 GPU arm |
| R2 | GPU Householder QR is the hard kernel; hybrid CPU-QR caps the win at ≈6× | QR share > 35 % of trial time after blocked (32/64) implementation → drop the f64 GPU arm |
| R3 | Device `log`/`sin`/`cos` differ from host libm → I6 fails | entries > 4 ulp or moments > 1e-12 → downgrade to "statistically equivalent stream"; the strict CPU↔GPU claim is dropped, the throughput claim may still ship |
| R4 | f32 margin collapses at large `T` (I7 margin ESTIMATE only ~5× at `N=512,T=1024`) | margin < 3× at any cell → f32 arm does not ship |
| R5 | Thermal/power artefacts (75 W cap, idle 60 °C, 675 MiB VRAM pre-used) | > 10 % of chunks re-run → fix the duty cycle or invalidate the timing table |
| R6 | Toolchain skew: nvcc 13.1 vs UMD 13.4 (fine, driver newer); Thor's arch may need a newer nvcc | if one binary cannot target both, the "same code" claim is **source-level portability only**, stated in `docs/gpu-results.md` |
| R7 | Scope: hand-written GEMM + QR ≈ 800 lines of CUDA C | > 3 engineer-weeks → cut the f32 arm and the Marchenko–Pastur law (both non-gating) |

**Abandon entirely** if R0 triggers, or if R1 and R2 both trigger (no f64 arm and
no f32 arm → nothing publishable). Ship a **reduced** result — CPU arm B plus its
measured 2.3× algorithmic win over arm A, no CUDA — if R1 or R2 triggers alone.
