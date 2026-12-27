// e10.cu — the CUDA arm of the freecps E10 experiment.
//
// Reads a Hermitian complex128 N x N matrix from a binary file (row-major,
// interleaved real/imaginary parts) and computes the spectral moments
//
//     m_k = (1/N) tr(H^k),    k = 1..kmax
//
// by repeated matrix multiplication with a hand-written tiled FP64 GEMM.
// This host has NO cuBLAS and NO cuSOLVER (the Windows DLLs are PE binaries
// and cannot be linked from ELF), so the GEMM below is written by hand.
//
// The matrix comes from the Rust harness, which also computes the Jacobi
// (eigenvalue) reference on the identical matrix. That makes this the third
// arm of the three-arm comparison:
//
//     A  Jacobi reference    (published freecps-core path)   -- Rust
//     B  CPU trace-of-powers (same maths, CPU, 2 threads)    -- Rust
//     C  CUDA trace-of-powers (same maths, GPU)              -- this file
//
// Arms B and C run the same arithmetic on the same data, so the difference
// between them is hardware, not algorithm.
//
// Build (nvcc is NOT on PATH on this host):
//   /usr/local/cuda/bin/nvcc -O3 -arch=sm_89 -o e10 e10.cu \
//       -L/usr/lib/wsl/lib -lcuda -lcudart
//
// Usage:
//   ./e10 <n> <kmax> <reps> <matrix-file>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>

#define CHECK(x)                                                                       \
    do {                                                                               \
        cudaError_t _e = (x);                                                          \
        if (_e != cudaSuccess) {                                                      \
            fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(_e),       \
                    __FILE__, __LINE__);                                               \
            exit(1);                                                                   \
        }                                                                              \
    } while (0)

// Tiled FP64 GEMM: C = A * B, row-major, n x n.
// Block = 16 x 16 threads, each computing a 2 x 2 output block, so one
// block covers a 32 x 32 tile. Shared memory is transposed on load so the
// inner loop reads contiguous addresses.
#define THREADS 16
#define TILE (THREADS * 2)

__global__ void gemm_kernel(const double *__restrict__ A,
                            const double *__restrict__ B,
                            double *__restrict__ C, int n) {
    __shared__ double As[TILE][TILE + 1];
    __shared__ double Bs[TILE][TILE + 1];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int row0 = blockIdx.y * TILE;
    const int col0 = blockIdx.x * TILE;

    double c00 = 0.0, c01 = 0.0, c10 = 0.0, c11 = 0.0;

    for (int t = 0; t < n; t += TILE) {
        // --- load A tile, transposed: As[k][row] = A[row0+row][t+k]
        {
            const int r = row0 + ty, c = t + tx;
            const int r2 = row0 + ty + THREADS, c2 = c + THREADS;
            As[tx][ty] = (r < n && c < n) ? A[(size_t)r * n + c] : 0.0;
            As[tx][ty + THREADS] =
                (r2 < n && c < n) ? A[(size_t)r2 * n + c] : 0.0;
            As[tx + THREADS][ty] =
                (r < n && c2 < n) ? A[(size_t)r * n + c2] : 0.0;
            As[tx + THREADS][ty + THREADS] =
                (r2 < n && c2 < n) ? A[(size_t)r2 * n + c2] : 0.0;
        }
        // --- load B tile, transposed: Bs[k][col] = B[t+k][col0+col]
        {
            const int r = t + ty, c = col0 + tx;
            Bs[ty][tx] = (r < n && c < n) ? B[(size_t)r * n + c] : 0.0;
            Bs[ty][tx + THREADS] =
                (r < n && c + THREADS < n) ? B[(size_t)r * n + c + THREADS] : 0.0;
            const int r2 = t + ty + THREADS;
            Bs[ty + THREADS][tx] =
                (r2 < n && c < n) ? B[(size_t)r2 * n + c] : 0.0;
            Bs[ty + THREADS][tx + THREADS] =
                (r2 < n && c + THREADS < n) ? B[(size_t)r2 * n + c + THREADS] : 0.0;
        }
        __syncthreads();

#pragma unroll
        for (int k = 0; k < TILE; ++k) {
            const double a0 = As[k][ty * 2];
            const double a1 = As[k][ty * 2 + 1];
            const double b0 = Bs[k][tx * 2];
            const double b1 = Bs[k][tx * 2 + 1];
            c00 += a0 * b0;
            c01 += a0 * b1;
            c10 += a1 * b0;
            c11 += a1 * b1;
        }
        __syncthreads();
    }

    const int r0 = row0 + ty * 2, r1 = r0 + 1;
    const int c0 = col0 + tx * 2, c1 = c0 + 1;
    if (r0 < n && c0 < n) C[(size_t)r0 * n + c0] = c00;
    if (r0 < n && c1 < n) C[(size_t)r0 * n + c1] = c01;
    if (r1 < n && c0 < n) C[(size_t)r1 * n + c0] = c10;
    if (r1 < n && c1 < n) C[(size_t)r1 * n + c1] = c11;
}

// Combine the four real products of a complex multiply into the next power:
//     Pr' = Pr*Hr - Pi*Hi
//     Pi' = Pr*Hi + Pi*Hr
__global__ void combine_kernel(const double *__restrict__ t1,
                               const double *__restrict__ t2,
                               const double *__restrict__ t3,
                               const double *__restrict__ t4,
                               double *__restrict__ out_re,
                               double *__restrict__ out_im, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    out_re[i] = t1[i] - t2[i];
    out_im[i] = t3[i] + t4[i];
}

// tr(P) for a complex matrix stored as separate real/imaginary parts,
// accumulated into out[2*k] (real) and out[2*k+1] (imaginary).
__global__ void trace_kernel(const double *__restrict__ re,
                             const double *__restrict__ im,
                             double *__restrict__ out, int n, int slot) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    atomicAdd(&out[2 * slot], re[(size_t)i * n + i]);
    atomicAdd(&out[2 * slot + 1], im[(size_t)i * n + i]);
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s <n> <kmax> <reps> <matrix-file>\n", argv[0]);
        return 2;
    }
    const int n = atoi(argv[1]);
    const int kmax = atoi(argv[2]);
    const int reps = atoi(argv[3]);
    const char *path = argv[4];

    if (n <= 0 || kmax < 1 || reps <= 0) {
        fprintf(stderr, "bad arguments\n");
        return 2;
    }

    // --- read the matrix (row-major, interleaved re/im) ---
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "cannot open %s\n", path);
        return 1;
    }
    std::vector<double> flat((size_t)n * n * 2);
    const size_t got = fread(flat.data(), sizeof(double), flat.size(), f);
    fclose(f);
    if (got != flat.size()) {
        fprintf(stderr, "short read: %zu of %zu doubles\n", got, flat.size());
        return 1;
    }

    std::vector<double> Ar((size_t)n * n), Ai((size_t)n * n);
    for (size_t i = 0; i < (size_t)n * n; ++i) {
        Ar[i] = flat[2 * i];
        Ai[i] = flat[2 * i + 1];
    }

    // --- device buffers ---
    const size_t bytes = (size_t)n * n * sizeof(double);
    double *dAr, *dAi, *dHr, *dHi;   // H and the current power
    double *dT1, *dT2, *dT3, *dT4;   // the four real products
    double *dTraces;                 // 2*(kmax+1) doubles
    CHECK(cudaMalloc(&dAr, bytes));
    CHECK(cudaMalloc(&dAi, bytes));
    CHECK(cudaMalloc(&dHr, bytes));
    CHECK(cudaMalloc(&dHi, bytes));
    CHECK(cudaMalloc(&dT1, bytes));
    CHECK(cudaMalloc(&dT2, bytes));
    CHECK(cudaMalloc(&dT3, bytes));
    CHECK(cudaMalloc(&dT4, bytes));
    CHECK(cudaMalloc(&dTraces, (size_t)(kmax + 1) * 2 * sizeof(double)));

    CHECK(cudaMemcpy(dAr, Ar.data(), bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dAi, Ai.data(), bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dHr, dAr, bytes, cudaMemcpyDeviceToDevice));
    CHECK(cudaMemcpy(dHi, dAi, bytes, cudaMemcpyDeviceToDevice));

    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

    const dim3 threads(THREADS, THREADS);
    const dim3 grid((n + TILE - 1) / TILE, (n + TILE - 1) / TILE);
    const int trace_blocks = (n + 255) / 256;

    double best_ms = 1e30;
    std::vector<double> traces((size_t)(kmax + 1) * 2, 0.0);

    for (int rep = 0; rep < reps; ++rep) {
        // Zero the trace accumulators and start from P = H.
        CHECK(cudaMemset(dTraces, 0, (size_t)(kmax + 1) * 2 * sizeof(double)));
        CHECK(cudaMemcpy(dHr, dAr, bytes, cudaMemcpyDeviceToDevice));
        CHECK(cudaMemcpy(dHi, dAi, bytes, cudaMemcpyDeviceToDevice));

        CHECK(cudaEventRecord(start));
        trace_kernel<<<trace_blocks, 256>>>(dHr, dHi, dTraces, n, 1);
        for (int k = 2; k <= kmax; ++k) {
            // P = P * H, where P currently lives in (dHr, dHi) and H in
            // (dAr, dAi).
            gemm_kernel<<<grid, threads>>>(dHr, dAr, dT1, n);
            gemm_kernel<<<grid, threads>>>(dHi, dAi, dT2, n);
            gemm_kernel<<<grid, threads>>>(dHr, dAi, dT3, n);
            gemm_kernel<<<grid, threads>>>(dHi, dAr, dT4, n);
            combine_kernel<<<(n * n + 255) / 256, 256>>>(dT1, dT2, dT3, dT4, dHr,
                                                         dHi, n * n);
            trace_kernel<<<trace_blocks, 256>>>(dHr, dHi, dTraces, n, k);
        }
        CHECK(cudaEventRecord(stop));
        CHECK(cudaEventSynchronize(stop));
        CHECK(cudaGetLastError());

        float ms = 0.f;
        CHECK(cudaEventElapsedTime(&ms, start, stop));
        if (ms < best_ms) best_ms = ms;
    }

    CHECK(cudaMemcpy(traces.data(), dTraces, (size_t)(kmax + 1) * 2 * sizeof(double),
                     cudaMemcpyDeviceToHost));

    // (kmax-1) complex multiplies, each 8 n^3 real flops.
    const double flops = (double)(kmax - 1) * 8.0 * (double)n * n * n;
    printf("GPU_SECONDS %.9f\n", best_ms / 1000.0);
    printf("GPU_GFLOPS %.6f\n", flops / (best_ms / 1000.0) / 1e9);
    for (int k = 1; k <= kmax; ++k) {
        printf("MOMENT %d %.17e %.17e\n", k, traces[2 * k] / n, traces[2 * k + 1] / n);
    }
    return 0;
}
