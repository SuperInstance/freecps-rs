# GPU-side Haar/QR proving ground — RTX 4050 (2026-12-26 evening)

Casey order: GPUs not running = something wrong. This closes the gap left
open in `e10-gpu-results.md` §6: *"The GPU arm does not include the Haar
generation... The GPU-side QR is therefore still unmeasured."*

**Machine:** RTX 4050 Laptop 6141 MiB, WSL2, driver 616.92.
**Stack:** torch 2.14.1+cu126 (`~/ml/.venv`), complex128 throughout.
**Script:** `gpu/torch_e10_haar.py` (continuous queue version runs detached
on the ProArt at `~/gpu-math-20261226/saturate.py`, log `saturate.log`,
JSONL `results.jsonl`; babysit kill-switch: MemAvailable < 1.5 GiB or
load > 20 stops the swarm, never WSL).

## Method
Everything on GPU: Haar U,V via QR of complex Gaussian with column phase
correction, GUE(w), H = a·U diag(±1) U^H + V G V^H, moments
m_k = (1/N) tr(H^k), k=1..6. a=w=1, seeds 20261226..28.
Free additive convolution prediction: m2 = a²+w² = 2, m4 = a⁴+4a²w²+2w⁴ = 7,
m6 ≈ 30.

## Measured (headline sweep, before continuous queue)
| N | t_gen (2×Haar QR + build) | gen GFLOP/s (32N³ model) | t_moments | moments GFLOP/s | m2 | m4 | m6 |
|---|---|---|---|---|---|---|---|
| 512 | 0.061–0.080 s | 54–71 | 0.030–0.039 s | 137–179 | 1.989–2.009 | 6.92–7.06 | 29.50–30.31 |
| 1024 | 0.343 s | ~100 | 0.232 s | ~185 | 1.998–2.001 | 6.984–6.997 | 29.91–29.98 |
| 2048 | 2.37 s | ~116 | 1.81 s | ~189 | 2.0003 | 7.002–7.004 | 30.01–30.02 |

Unitarity error ‖U^H U − I‖/N ≈ 8.5e-17 (N=2048); Hermiticity exact by
construction. Moments converge to 2 / 7 / 30 as N grows — finite-N noise
shrinks ~1/N as expected. GPU-side QR generation is NOT the bottleneck
feared in the design: at N=2048 generation (116 GFLOP/s effective) is
1.31× the moments time, same order, and total E10 trial ≈ 4.2 s at
N=2048 vs 0.034 s trace-only at N=512 in the CUDA arm.

## Saturation proof
Before: 0% util, 675 MiB (idle `gpu_resident.py`), 3 W, 59 °C, Ollama
loaded no models. During: **100% util, 2250 MiB, 33.7 W, 76 °C**,
load ~3.3, 11 GiB RAM available. Continuous queue alternates E10 trials
(N=1024–2048, a∈{0.5,1,1.5,2}, w∈{0.5,1,1.5}) with batch invariant
sweeps (unitary-conjugation trace preservation err ~6e-14, Markov
stationarity, Sinkhorn transport marginals = 1.0, modular batch verify),
so the GPU does not idle between experiments.

## Caveats
- Torch QR/GEMM (cuSOLVER/cuBLAS via torch), not the hand-written CUDA
  GEMM of `gpu/probe/e10.cu`; numbers are not directly comparable arm-to-arm.
- GUE normalisation here is the standard semicircle-radius-2w convention
  matching m2/m4 predictions above; seed-identical cross-check vs the Rust
  harness instance was not done (different RNG streams) — statistical
  agreement only. Cross-device bit-identical check vs Thor still owed.
- Batch invariant sweeps are generic proving-ground arms (conservation /
  ergodic / transport / modular-verify shapes), not yet wired to the
  individual published crates' APIs.
