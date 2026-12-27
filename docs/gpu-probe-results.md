# GPU probe — measured on the ProArt RTX 4050, 2026-12-26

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

## What this changes for the design

* The f64 arm survives Gate -1. The abort criteria that remain live are
  the *QR* one (Haar QR on the critical path) and the parity one.
* The parity risk is now **quantified**, not hypothetical: expect ~1e-9
  agreement for a 64M-element reduction, degrading with cancellation. The
  E10 moment computation is O(N^3) per trial at N=512, i.e. ~1.3e8 flops
  per trial — reduction lengths are far shorter than 64M, so the observed
  1e-9 figure is an *upper* bound on the disagreement, and the acceptance
  criterion of 1e-12 must be re-checked against the real reduction shape
  rather than assumed.
* The throughput the design estimated (≈190 GFLOP/s FP64 peak) is **not**
  achievable: the real sustained FP64 figure on this part is 53.7 GFLOP/s
  compute-bound and ~20 GFLOP/s when streaming. The design's speedup
  estimate (58× over the reference, 9× over the 2-thread CPU arm) must be
  recomputed against these numbers; the 9× figure is plausible, the 58×
  figure is not.
* The `freecps-gpu` crate must ship its own GEMM and Householder QR. There
  is no cuBLAS to fall back on. That is a larger implementation than the
  design's estimate assumes, and it is the single largest risk in the
  build.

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
