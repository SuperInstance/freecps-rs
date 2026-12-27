# GPU probe — measured on the ProArt RTX 4050, 2026-12-26

> **CORRECTION (2026-12-26, later the same day).** This document's central
> claim about FP64 throughput is **wrong**, and the error was in the
> interpretation, not the arithmetic. Section "Probe 2" measured 53.66
> GFLOP/s and called it the part's compute-bound FP64 ceiling; it was the
> rate of one kernel, not a ceiling. A later tiled-GEMM measurement on the
> same GPU reached **159.5 GFLOP/s** on the actual E10 workload. The full
> correction, with the three measurements side by side, is in
> [`e10-gpu-results.md`](e10-gpu-results.md) §4. The passages below are
> annotated where they were wrong. The memory-bound figures in Probe 1 and
> the environment table are unaffected, and the conclusion that the f64 arm
> is not aborted stands — with a larger margin than claimed here.

This is the **Gate -1 feasibility record** for the experiment designed in
[`gpu-experiment-design.md`](gpu-experiment-design.md). It answers two
questions with real numbers before any of the E10 machinery is written:

1. Does the full CUDA toolchain work under WSL2 on this laptop?
2. What is the achievable FP64 throughput, and is it above the abort
   threshold the design set?

Every number below was measured on this machine. Source for both probes:
[`../gpu/probe/`](../gpu/probe/).

## Environment (measured)

| item | value |
|---|---|
| GPU | NVIDIA GeForce RTX 4050 Laptop, 20 SMs, 6141 MiB |
| driver / UMD | 616.92 / CUDA 13.4 |
| host compiler | `/usr/local/cuda/bin/nvcc` 13.1.115 (not on `PATH`) |
| host runtime | `libcudart.so.13.1.80` — **no cuBLAS, no cuSOLVER** |
| driver API | `/usr/lib/wsl/lib/libcuda.so` |
| compile flags | `-O3 -arch=sm_89 -lcuda -lcudart` |

The Linux-side toolkit carries **no cuBLAS and no cuSOLVER** (the Windows
toolkit's `cublas64_13.dll` is a PE binary and cannot be linked from ELF).
Every GEMM and QR in the real experiment must therefore be hand-written
CUDA C. That was already the design's conclusion; this confirms it on the
machine rather than from a datasheet.

## Probe 1 — `probe.cu`: memory-bound FP64 reduction

A double-precision dot product over two 512 MB arrays, 64M elements,
50 launches. This is the *same arithmetic shape* as the trace-of-powers
inner loops (`m_k = tr(H^k)`) and the same *reduction* whose summation
order the GPU reorders.

| | value |
|---|---|
| CPU (single thread) | 2.23 s — **3.00 GFLOP/s** |
| GPU | 0.33 s — **19.5–20.2 GFLOP/s** |
| speedup | **6.5× – 8.6×** |
| GPU vs CPU agreement, well-conditioned sum | rel_err **1.15e-09** |
| GPU vs CPU agreement, cancelling sum, n=64M | rel_err **1.40e-12** |
| GPU vs CPU agreement, cancelling sum, n=1M | rel_err **5.93e-14** |

The three agreement figures are the direct measurement of the design's
third risk (CPU↔GPU reduction order). Agreement degrades with reduction
length and with cancellation — **1e-9 at 64M elements**, not 1e-15. Any
invariant the experiment claims at a tolerance tighter than that must be
computed on the CPU side, or the GPU path must be stated as
*statistically* rather than *numerically* identical.

## Probe 2 — `fma.cu`: compute-bound FP64 ceiling

The dot product above is bandwidth-bound, so it measures a *lower bound*.
This probe keeps its data resident in L2 and issues 64 chained
fused-multiply-adds per element, so the arithmetic dominates and the FP64
rate of the SM is what is measured.

| | value |
|---|---|
| GPU | 0.031 s — **53.66 GFLOP/s** (FP64, compute-bound) |
| CPU (single thread) | 2.17 s — **0.77 GFLOP/s** |
| speedup | **69.4×** |
| achieved vs the 1/64-of-FP32 rate model | consistent |

**This is the decisive number.** The design set an abort criterion of
"abort the f64 arm below 30 GFLOP/s effective". The measured compute-bound
FP64 ceiling is **53.66 GFLOP/s**, comfortably above it, so **the f64 arm
is not aborted by this probe.** The measured value is also consistent with
the consumer-part model in which FP64 runs at 1/64 of FP32.

> **CORRECTED.** The sentence above is right in its conclusion and wrong in
> its reasoning. 53.66 GFLOP/s is **not** this part's compute-bound FP64
> ceiling: this kernel chains every FMA on the previous one, so it measures
> the latency of a dependent FMA chain rather than the SM's FP64 issue
> throughput. Giving the same kernel four independent chains does not help
> (57.01 GFLOP/s), while a tiled FP64 GEMM on the same GPU reaches
> **159.5 GFLOP/s** on the real E10 workload. The conclusion survives — the
> f64 arm is not aborted — but the margin is 5.3× the threshold, not 1.8×.
> See [`e10-gpu-results.md`](e10-gpu-results.md) §4.

## What this changes for the design

* The f64 arm survives Gate -1. The abort criteria that remain live are
  the *QR* one (Haar QR on the critical path) and the parity one.
* The throughput the design estimated (≈190 GFLOP/s FP64 peak) is **not**
  achievable: the real sustained FP64 figure on this part is 53.7 GFLOP/s
  compute-bound and ~20 GFLOP/s when streaming. The design's speedup
  estimate (58× over the reference, 9× over the 2-thread CPU arm) must be
  recomputed against these numbers; the 9× figure is plausible, the 58×
  figure is not.
  > **CORRECTED — this bullet is wrong.** The ≈190 GFLOP/s estimate was
  > essentially right: the real E10 GEMM reaches 159.5 GFLOP/s sustained on
  > this part (194.5 GFLOP/s at its best), not 53.7. The design's "9× over
  > the 2-thread CPU arm" was a good guess — measured **6.55×** — and the
  > "58× over the reference" was never a GPU number: the measured figure
  > against the published Jacobi reference is 105.6×, of which the GPU's
  > own share is the 6.55× over the same algorithm on the CPU. See
  > [`e10-gpu-results.md`](e10-gpu-results.md) §3–§4.
* The parity risk is now **quantified** at ~1e-9 for a 64M-element
  reduction — but the E10 measurement that followed came in at **6.3e-14**
  between two independent implementations of the trace formulation, because
  the E10 reduction is over 512 diagonal terms, not 64M elements. The
  prediction was a bound of the right kind and a poor estimate of the
  number.
* The `freecps-gpu` crate must ship its own GEMM and Householder QR. There
  is no cuBLAS to fall back on. That is a larger implementation than the
  design's estimate assumes, and it is the single largest risk in the
  build.
  > **PARTLY RETIRED.** The GEMM is written and measured
  > ([`e10-gpu-results.md`](e10-gpu-results.md)); the QR is still
  > unwritten and unmeasured.

## Reproducing

```bash
cd gpu/probe
/usr/local/cuda/bin/nvcc -O3 -arch=sm_89 -o probe probe.cu -L/usr/lib/wsl/lib -lcuda -lcudart
/usr/local/cuda/bin/nvcc -O3 -arch=sm_89 -o fma   fma.cu   -L/usr/lib/wsl/lib -lcuda -lcudart
./probe 67108864 50 pos      # well-conditioned: correctness
./probe 67108864 50 cancel   # cancelling: reduction-order sensitivity
./fma   65536 64 200         # compute-bound FP64 ceiling
```

Both probes run on the GPU only; the host RAM cost is the two 512 MB
vectors, well inside the 4 GB cap.
