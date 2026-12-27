// Feasibility probe for the freecps GPU experiment.
//
// Two questions, answered with real numbers on this box:
//   1. Does the full toolchain work? nvcc -> ptxas -> link -> run on the
//      RTX 4050 under WSL2, with correct numerical results?
//   2. What is the achievable FP64 throughput? The design's risk list says
//      FP64 runs at 1/64 rate on this consumer part, so the achievable
//      GFLOP/s decides whether the E10 trace-of-powers arm is viable.
//
// The kernel is a dot-product reduction over doubles: it is the same
// arithmetic shape as the trace-of-powers inner loops (m_k = tr(H^k)),
// and it is exactly the kind of reduction whose summation order the GPU
// reorders -- so the probe also shows the CPU/GPU agreement we would have
// to reason about for the real experiment.

#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
  fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); \
  exit(1); } } while (0)

__global__ void dot_kernel(const double *a, const double *b, double *out, size_t n) {
  __shared__ double sdata[256];
  size_t tid = threadIdx.x;
  size_t i = blockIdx.x * (size_t)blockDim.x + tid;
  double acc = 0.0;
  double stride = (size_t)gridDim.x * blockDim.x;
  for (; i < n; i += stride) {
    acc += a[i] * b[i];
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
  size_t n = (argc > 1) ? (size_t)atol(argv[1]) : (size_t)64 * 1024 * 1024;  // doubles
  int reps = (argc > 2) ? atoi(argv[2]) : 50;
  // "pos"    -> well-conditioned sum (all terms positive): isolates toolchain correctness
  // "cancel" -> oscillating terms: isolates reduction-order sensitivity
  const char *mode = (argc > 3) ? argv[3] : "pos";
  int cancelling = strcmp(mode, "cancel") == 0;

  double *h_a = (double *)malloc(n * sizeof(double));
  double *h_b = (double *)malloc(n * sizeof(double));
  for (size_t i = 0; i < n; i++) {
    if (cancelling) {
      h_a[i] = cos((double)i * 0.5) * 1e-3;
      h_b[i] = sin((double)i * 0.25) * 1e-3;
    } else {
      h_a[i] = 1e-3;
      h_b[i] = 2e-3;
    }
  }

  // ---- CPU reference ----
  double t0 = wall();
  double cpu = 0.0;
  for (int r = 0; r < reps; r++) {
    double acc = 0.0;
    for (size_t i = 0; i < n; i++) acc += h_a[i] * h_b[i];
    cpu += acc;
  }
  double cpu_time = wall() - t0;

  // ---- GPU ----
  double *d_a = NULL, *d_b = NULL, *d_out = NULL;
  size_t bytes = n * sizeof(double);
  CHECK(cudaMalloc(&d_a, bytes));
  CHECK(cudaMalloc(&d_b, bytes));
  CHECK(cudaMalloc(&d_out, sizeof(double)));
  CHECK(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));

  int dev = 0;
  cudaDeviceProp prop;
  CHECK(cudaGetDevice(&dev));
  CHECK(cudaGetDeviceProperties(&prop, dev));
  printf("device: %s  SMs=%d  mem=%.2f GB\n",
         prop.name, prop.multiProcessorCount, prop.totalGlobalMem / 1073741824.0);

  int blocks = prop.multiProcessorCount * 8;
  int threads = 256;

  // warm-up + correctness
  double h_out = 0.0;
  for (int w = 0; w < 3; w++) {
    CHECK(cudaMemset(d_out, 0, sizeof(double)));
    dot_kernel<<<blocks, threads>>>(d_a, d_b, d_out, n);
    CHECK(cudaDeviceSynchronize());
  }
  CHECK(cudaMemcpy(&h_out, d_out, sizeof(double), cudaMemcpyDeviceToHost));

  double t1 = wall();
  // Clear the accumulator: the warm-up launches above already added into it.
  CHECK(cudaMemset(d_out, 0, sizeof(double)));
  for (int r = 0; r < reps; r++) {
    dot_kernel<<<blocks, threads>>>(d_a, d_b, d_out, n);
  }
  CHECK(cudaDeviceSynchronize());
  double gpu_time = wall() - t1;
  CHECK(cudaMemcpy(&h_out, d_out, sizeof(double), cudaMemcpyDeviceToHost));

  // Both accumulators total over `reps` launches, so compare like with like:
  // gpu_total vs cpu_total (dividing one side by reps would scale the
  // comparison by exactly `reps`).
  double gpu = h_out;
  double rel = fabs(gpu - cpu) / (fabs(cpu) + 1e-300);

  double gpu_flops = 2.0 * (double)n * reps;
  double cpu_flops = 2.0 * (double)n * reps;

  printf("n=%zu reps=%d\n", n, reps);
  printf("cpu: %.4f s  %.2f GFLOP/s\n", cpu_time, cpu_flops / cpu_time / 1e9);
  printf("gpu: %.4f s  %.2f GFLOP/s\n", gpu_time, gpu_flops / gpu_time / 1e9);
  printf("speedup: %.2fx\n", cpu_time / gpu_time);
  printf("cpu=%.12e gpu=%.12e rel_err=%.3e\n", cpu, gpu, rel);

  CHECK(cudaFree(d_a));
  CHECK(cudaFree(d_b));
  CHECK(cudaFree(d_out));
  free(h_a);
  free(h_b);
  return 0;
}
