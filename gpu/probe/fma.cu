// Compute-bound FP64 ceiling for the RTX 4050 under WSL2.
//
// The dot-product probe (probe.cu) is memory-bandwidth bound: it streams two
// 512 MB arrays. That measures a LOWER BOUND on FP64 throughput. The GPU
// experiment design sets an abort criterion at 30 GFLOP/s "effective" for the
// f64 arm, so we need the compute-bound ceiling to judge it: this kernel
// keeps its data resident (L2) and does 64 fused multiply-adds per element,
// so the arithmetic dominates and the FP64 rate of the SM is what is measured.
//
// The 4050 is a consumer part: FP64 runs at 1/64 of FP32 on GB20x. So the
// interesting question is what the real number is, not what the spec says.

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
  fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); \
  exit(1); } } while (0)

// Each thread walks a small resident array and accumulates K chained FMAs.
__global__ void fma_kernel(const double *a, const double *b, double *out, int n, int k) {
  __shared__ double sdata[256];
  size_t tid = threadIdx.x;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  double acc = 0.0;
  for (size_t i = tid; i < (size_t)n; i += stride) {
    double av = a[i], bv = b[i];
    for (int j = 0; j < k; j++) {
      acc = fma(av, bv, acc);
      av = fma(av, 1e-300, av);  // keep the chain dependent
    }
  }
  sdata[tid] = acc;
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
  int n = (argc > 1) ? atoi(argv[1]) : (1 << 16);   // resident elements
  int k = (argc > 2) ? atoi(argv[2]) : 64;          // FMAs per element
  int reps = (argc > 3) ? atoi(argv[3]) : 200;

  double *h_a = (double *)malloc((size_t)n * sizeof(double));
  double *h_b = (double *)malloc((size_t)n * sizeof(double));
  for (int i = 0; i < n; i++) { h_a[i] = 1e-3 + i * 1e-9; h_b[i] = 2e-3 - i * 1e-9; }

  double *d_a = NULL, *d_b = NULL, *d_out = NULL;
  CHECK(cudaMalloc(&d_a, (size_t)n * sizeof(double)));
  CHECK(cudaMalloc(&d_b, (size_t)n * sizeof(double)));
  CHECK(cudaMalloc(&d_out, sizeof(double)));
  CHECK(cudaMemcpy(d_a, h_a, (size_t)n * sizeof(double), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(d_b, h_b, (size_t)n * sizeof(double), cudaMemcpyHostToDevice));

  int dev = 0; cudaDeviceProp prop;
  CHECK(cudaGetDevice(&dev));
  CHECK(cudaGetDeviceProperties(&prop, dev));
  int blocks = prop.multiProcessorCount * 16, threads = 256;

  // warm up
  for (int w = 0; w < 5; w++) {
    CHECK(cudaMemset(d_out, 0, sizeof(double)));
    fma_kernel<<<blocks, threads>>>(d_a, d_b, d_out, n, k);
  }
  CHECK(cudaDeviceSynchronize());

  double t0 = wall();
  CHECK(cudaMemset(d_out, 0, sizeof(double)));
  for (int r = 0; r < reps; r++) fma_kernel<<<blocks, threads>>>(d_a, d_b, d_out, n, k);
  CHECK(cudaDeviceSynchronize());
  double dt = wall() - t0;

  // 2 flops per FMA, k FMAs per element, n elements, reps launches.
  double flops = 2.0 * (double)n * k * reps;
  printf("n=%d k=%d reps=%d  blocks=%d threads=%d\n", n, k, reps, blocks, threads);
  printf("gpu: %.4f s  %.2f GFLOP/s (FP64, compute-bound)\n", dt, flops / dt / 1e9);

  // CPU reference for the same arithmetic, single thread.
  double t1 = wall();
  double acc = 0.0;
  for (int r = 0; r < reps; r++)
    for (int i = 0; i < n; i++) {
      double av = h_a[i], bv = h_b[i];
      for (int j = 0; j < k; j++) { acc = fma(av, bv, acc); av = fma(av, 1e-300, av); }
    }
  // Keep the accumulator alive: without this the compiler deletes the whole
  // loop and reports an absurd GFLOP/s.
  volatile double sink = acc;
  (void)sink;
  double cdt = wall() - t1;
  printf("cpu: %.4f s  %.2f GFLOP/s (single thread)\n", cdt, flops / cdt / 1e9);
  printf("speedup: %.2fx\n", cdt / dt);

  CHECK(cudaFree(d_a)); CHECK(cudaFree(d_b)); CHECK(cudaFree(d_out));
  free(h_a); free(h_b);
  return 0;
}
