// fma4.cu — the same FP64 FMA measurement as fma.cu, but with FOUR
// INDEPENDENT accumulation chains per thread instead of one.
//
// Why this file exists: `fma.cu` chains every FMA on the previous one
// (`acc = fma(av, bv, acc); av = fma(av, 1e-300, av);`), so each thread has
// a single dependent chain and the kernel measures FP64 *latency*, not the
// SM's FP64 *throughput*. It reported 53.66 GFLOP/s and that number was
// published as the part's compute-bound FP64 ceiling. The E10 GEMM
// (`e10.cu`) later measured 159 GFLOP/s effective on the same GPU, which is
// incompatible with 53.66 GFLOP/s being a ceiling.
//
// This kernel keeps the same arithmetic and the same memory traffic but
// gives each thread four independent chains, so the scheduler has the
// instruction-level parallelism it needs to issue FMAs back to back.
// The difference between the two measurements is the latency/throughput
// distinction, measured rather than argued.
//
// Build:
//   /usr/local/cuda/bin/nvcc -O3 -arch=sm_89 -o fma4 fma4.cu \
//       -L/usr/lib/wsl/lib -lcuda -lcudart
// Usage:
//   ./fma4 <n> <k> <reps>

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
  fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); \
  exit(1); } } while (0)

#define NCHAIN 4

__global__ void fma4_kernel(const double *a, const double *b, double *out, int n, int k) {
  __shared__ double sdata[256];
  size_t tid = threadIdx.x;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  double acc[NCHAIN];
#pragma unroll
  for (int c = 0; c < NCHAIN; c++) acc[c] = 0.0;

  for (size_t i = tid; i < (size_t)n; i += stride) {
    double av[NCHAIN], bv[NCHAIN];
#pragma unroll
    for (int c = 0; c < NCHAIN; c++) {
      av[c] = a[i] + c * 1e-9;
      bv[c] = b[i] - c * 1e-9;
    }
    for (int j = 0; j < k; j++) {
#pragma unroll
      for (int c = 0; c < NCHAIN; c++) {
        acc[c] = fma(av[c], bv[c], acc[c]);
        av[c] = fma(av[c], 1e-300, av[c]); // keep each chain dependent
      }
    }
  }
#pragma unroll
  for (int c = 0; c < NCHAIN; c++) sdata[tid] += acc[c];
  __syncthreads();
  for (size_t s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s) sdata[tid] += sdata[tid + s];
    __syncthreads();
  }
  if (tid == 0) atomicAdd(out, sdata[0]);
}

static double wall(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

int main(int argc, char **argv) {
  int n = (argc > 1) ? atoi(argv[1]) : (1 << 16);
  int k = (argc > 2) ? atoi(argv[2]) : 64;
  int reps = (argc > 3) ? atoi(argv[3]) : 200;

  double *h_a = (double *)malloc((size_t)n * sizeof(double));
  double *h_b = (double *)malloc((size_t)n * sizeof(double));
  for (int i = 0; i < n; i++) { h_a[i] = 1e-3 + i * 1e-9; h_b[i] = 2e-3 - i * 1e-9; }

  double *d_a = NULL, *d_b = NULL, *d_out = NULL;
  CHECK(cudaMalloc(&d_a, (size_t)n * sizeof(double)));
  CHECK(cudaMalloc(&d_b, (size_t)n * sizeof(double)));
  CHECK(cudaMalloc(&d_out, sizeof(double)));
  CHECK(cudaMemcpy(d_a, h_a, n * sizeof(double), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(d_b, h_b, n * sizeof(double), cudaMemcpyHostToDevice));

  int dev = 0; cudaDeviceProp prop;
  CHECK(cudaGetDevice(&dev));
  CHECK(cudaGetDeviceProperties(&prop, dev));
  int blocks = prop.multiProcessorCount * 16, threads = 256;

  for (int w = 0; w < 5; w++) {
    CHECK(cudaMemset(d_out, 0, sizeof(double)));
    fma4_kernel<<<blocks, threads>>>(d_a, d_b, d_out, n, k);
  }
  CHECK(cudaDeviceSynchronize());

  double t0 = wall();
  CHECK(cudaMemset(d_out, 0, sizeof(double)));
  for (int r = 0; r < reps; r++) fma4_kernel<<<blocks, threads>>>(d_a, d_b, d_out, n, k);
  CHECK(cudaDeviceSynchronize());
  double dt = wall() - t0;

  // NCHAIN chains, each k FMAs per element; 2 flops per FMA.
  double flops = 2.0 * (double)n * k * reps * NCHAIN;
  printf("n=%d k=%d reps=%d chains=%d blocks=%d threads=%d\n", n, k, reps, NCHAIN,
         blocks, threads);
  printf("gpu: %.4f s  %.2f GFLOP/s (FP64, %d independent chains)\n", dt,
         flops / dt / 1e9, NCHAIN);

  CHECK(cudaFree(d_a)); CHECK(cudaFree(d_b)); CHECK(cudaFree(d_out));
  free(h_a); free(h_b);
  return 0;
}
