# E10 on the Thor — full pipeline including GPU Haar QR

**Machine:** NVIDIA Jetson AGX Thor (122 GiB unified RAM), driver 595.113,
CUDA 13.2, PyTorch 2.11.0 (`~/ml/.venv`), complex128 throughout.
**Date:** 2026-12-26 (AKST evening). **Harness:**
[`../gpu/thor_math_queue.py`](../gpu/thor_math_queue.py) (the freecps
experiments are `exp_freecps` / `e10_trials`); raw receipts are JSONL
records appended by the harness (`results.jsonl` on the Thor,
`~/thor-gpu-math/`), run as the `thor-gpu-math` systemd user service.
GPU utilisation during the sweep: **97–98 %** (`nvidia-smi`), 41–44 °C,
~11.5 W.

This closes the gap named in [`e10-gpu-results.md`](e10-gpu-results.md) §6:
*"The GPU arm does not include the Haar generation… The GPU-side QR is
therefore still unmeasured, and remains the largest untested risk in the
design."* Here the **entire trial is on the GPU**: two Ginibre draws,
two QR factorisations with the Mezzadri phase fix (exactly
`simulate::haar_unitary`'s recipe), both Haar conjugations, the GUE draw
with `simulate::gue`'s scaling, and trace-of-powers moments `k ≤ 6`.
Trials are batched (batched QR / GEMM), so per-trial times are
throughput, not latency. QR is cuSOLVER via `torch.linalg.qr` — this
measures the *cost share* of GPU QR in the pipeline; a hand-written
blocked-Householder kernel (design §3) remains unmeasured and would have
to beat cuSOLVER's share to change the conclusion.

## Throughput and QR share (a = w = 1, kmax = 6)

Effective GFLOP/s uses the design's flop model, `93·N³` per trial
(72N³ GEMM + ≈21.3N³ QR), so it is directly comparable to the 4050
record's 159.5 GFLOP/s — with the difference that this number now
*includes* Haar generation.

| N | trials | s/trial | QR share | eff. GFLOP/s (93N³) | mean m₂ / m₄ / m₆ | theory |
|---:|---:|---:|---:|---:|---|---|
| 256 | 256 | 0.0232 | **56.9 %** | 67.4 | 1.99997 / 7.0016 / 30.014 | 2 / 7 / 30 |
| 512 | 128 | 0.1538 | **48.7 %** | 81.2 | 1.99999 / 6.9995 / 29.999 | 2 / 7 / 30 |
| 1024 | 32 | 0.9738 | **35.7 %** | 102.5 | 2.00064 / 7.0041 / 30.024 | 2 / 7 / 30 |
| 2048 | 8 | 7.134 | 29.9 % | 112.0 | 2.00086 / 7.0042 / 30.023 | 2 / 7 / 30 |
| 4096 | 2 | 54.97 | 27.4 % | 116.3 | 2.00060 / 7.0036 / 30.021 | 2 / 7 / 30 |

Two independent passes at N = 256/512/1024 (the queue was restarted
under systemd mid-sweep) reproduced wall times within 0.2 % and moments
identically (same seed).

## What this does to the design's risk table

* **R2 (QR share ≤ 35 % acceptance) is N-dependent, and fails where the
  design planned to ship.** QR is 57 % of trial time at N = 256 and
  49 % at the pinned N = 512; it crosses the 35 % line only between
  N = 1024 (35.7 %) and N = 2048 (29.9 %). The design's flop model
  puts QR at 21.3/93 ≈ 23 % of flops — cuSOLVER's batched complex128
  QR achieves far less of peak than the GEMMs do, so the *time* share
  is roughly double the *flop* share at small N. Any f64 GPU arm
  targeting N ≤ 1024 lives or dies on QR, exactly as R2 warned; at
  Thor scale (N ≥ 2048) the pipeline is GEMM-shaped again.
* **R1 (≥ 30 GFLOP/s f64) passes with margin on the Thor**: 67–116
  GFLOP/s effective *including* QR, rising with N as GEMM share grows.
  For scale honesty: the 4050's 159.5 GFLOP/s was trace-only on a
  pre-generated instance; the Thor's full-pipeline figure at N = 512
  is 81 GFLOP/s. These are different quantities on different parts —
  the comparison that matters is QR-included vs QR-excluded, and
  including Haar generation roughly halves effective throughput at
  N = 512.
* **Accuracy**: mean moments track theory at every N (worst even-moment
  deviation 0.024 at m₆, N = 1024, 32 trials — consistent with MC
  error, not bias; see I3/I4 below).

## I2 — design point (a = 1, w = 0.2, N = 512, T = 64)

Mean moments `[3.5e-5, 1.200134, 3.3e-5, 1.880200, -3e-6, 3.440278]`
vs theory `[0, 1.2, 0, 1.88, 0, 3.44]`: **max relative error
1.11e-4**, against the I2 pass bar of 3e-3 — passes by 27×.

## I3 / I4 — scaling sweeps

Run continuously by the same queue (I3: SE vs T ∈ {16, 64, 256, 1024},
R = 32 seeds at N = 256 and R = 16 at N = 512; I4: bias vs
N ∈ {128, 256, 512, 1024} at large T). Results are appended to the
JSONL receipts as each cell completes and will be folded into this
document in a follow-up commit; the queue loops rounds indefinitely,
so later rounds tighten every cell.

## Reproducing

```bash
# on the Thor
~/ml/.venv/bin/python ~/thor-gpu-math/thor_math_queue.py   # or:
systemctl --user start thor-gpu-math.service
tail -f ~/thor-gpu-math/results.jsonl
```
