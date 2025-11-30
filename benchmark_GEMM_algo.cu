#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
using namespace std;

// Kernels (same as yours)
__global__ void sgemm_naive(int m, int n, int k, float alpha, const float *A,
                            const float *B, float beta, float *C) {
    const uint x = blockIdx.x * blockDim.x + threadIdx.x;
    const uint y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < m && y < n) {
        float tmp = 0.0f;
        for (int i = 0; i < k; ++i) tmp += A[x * k + i] * B[i * n + y];
        C[x * n + y] = alpha * tmp + beta * C[x * n + y];
    }
}

__global__ void sgemm_global_memory_coalescing(int m, int n, int k, float alpha, const float *A,
                                               const float *B, float beta, float *C) {
    const uint y = blockIdx.x * blockDim.x + threadIdx.x;
    const uint x = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < m && y < n) {
        float tmp = 0.0f;
        for (int i = 0; i < k; ++i) tmp += A[x * k + i] * B[i * n + y];
        C[x * n + y] = alpha * tmp + beta * C[x * n + y];
    }
}

__global__ void gemm_tiled_variable_tile(const float* A, const float* B, float* C,
                                         int m, int n, int k, int TILE_SIZE) {
    extern __shared__ float shared_mem[];
    float* tile_A = shared_mem;
    float* tile_B = shared_mem + TILE_SIZE * TILE_SIZE;

    int row = blockIdx.y * TILE_SIZE + threadIdx.y;
    int col = blockIdx.x * TILE_SIZE + threadIdx.x;
    float sum = 0.0f;
    int num_tiles = (k + TILE_SIZE - 1) / TILE_SIZE;
               
    for (int tileIndex = 0; tileIndex < num_tiles; ++tileIndex) {
        int tiled_col = tileIndex * TILE_SIZE + threadIdx.x;
        int tiled_row = tileIndex * TILE_SIZE + threadIdx.y;

        tile_A[threadIdx.y * TILE_SIZE + threadIdx.x] = 
            (row < m && tiled_col < k) ? A[row * k + tiled_col] : 0.0f;
        tile_B[threadIdx.y * TILE_SIZE + threadIdx.x] = 
            (tiled_row < k && col < n) ? B[tiled_row * n + col] : 0.0f;

        __syncthreads();
        for (int i = 0; i < TILE_SIZE; ++i)
            sum += tile_A[threadIdx.y * TILE_SIZE + i] * tile_B[i * TILE_SIZE + threadIdx.x];
        __syncthreads();
    }

    if (row < m && col < n)
        C[row * n + col] = sum;
}

int main() {
    vector<int> sizes;
    for (int s = 2; s <= 8192; s *= 2)
        sizes.push_back(s);

    ofstream fout("results.csv");
    fout << "MatrixSize,Naive,GlobalCoalesced,Tiled,cuBLAS\n";

    for (int SIZE : sizes) {
        
        cublasHandle_t handle;
        cublasCreate(&handle);
        cudaEvent_t start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);

        int M = SIZE, N = SIZE, K = SIZE;
        cout << "Running size: " << SIZE << "x" << SIZE << endl;

        // Host memory
        vector<float> h_A(M * K, 1.0f);
        vector<float> h_B(K * N, 2.0f);
        vector<float> h_C(M * N, 0.0f);

        // Device memory
        float *d_A, *d_B, *d_C;
        cudaMalloc(&d_A, M * K * sizeof(float));
        cudaMalloc(&d_B, K * N * sizeof(float));
        cudaMalloc(&d_C, M * N * sizeof(float));
        cudaMemcpy(d_A, h_A.data(), M*K*sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_B, h_B.data(), K*N*sizeof(float), cudaMemcpyHostToDevice);

        const float alpha = 1.0f, beta = 0.0f;
        float t1 = 0, t2 = 0, t3 = 0, t4 = 0;
        dim3 block(32, 32);
        dim3 grid((M + block.x - 1)/block.x, (N + block.y - 1)/block.y);

        // ---- Kernel 1 ----
        cudaMemset(d_C, 0, M*N*sizeof(float));
        cudaEventRecord(start,0);
        sgemm_naive<<<grid, block>>>(M, N, K, alpha, d_A, d_B, beta, d_C);
        cudaEventRecord(stop,0);
        cudaEventSynchronize(stop);
        cudaEventElapsedTime(&t1, start, stop);

        // ---- Kernel 2 ----
        cudaMemset(d_C, 0, M*N*sizeof(float));
        cudaEventRecord(start,0);
        sgemm_global_memory_coalescing<<<grid, block>>>(M, N, K, alpha, d_A, d_B, beta, d_C);
        cudaEventRecord(stop,0);
        cudaEventSynchronize(stop);
        cudaEventElapsedTime(&t2, start, stop);

        // ---- Kernel 3 ----
        cudaMemset(d_C, 0, M*N*sizeof(float));
        size_t shared_mem_size = 2 * 32 * 32 * sizeof(float);
        cudaEventRecord(start,0);
        gemm_tiled_variable_tile<<<grid, block, shared_mem_size>>>(d_A, d_B, d_C, M, N, K, 32);
        cudaEventRecord(stop,0);
        cudaEventSynchronize(stop);
        cudaEventElapsedTime(&t3, start, stop);

        // ---- cuBLAS ----
        cudaMemset(d_C, 0, M*N*sizeof(float));
        cudaEventRecord(start,0);
        cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K,
                    &alpha, d_B, N, d_A, K, &beta, d_C, N);
        cudaEventRecord(stop,0);
        cudaEventSynchronize(stop);
        cudaEventElapsedTime(&t4, start, stop);

        fout << SIZE << "," << t1 << "," << t2 << "," << t3 << "," << t4 << "\n";

        cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);

        cublasDestroy(handle);
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
    }

    fout.close();

    cout << "\nBenchmark complete! Results saved to results.csv\n";
    return 0;
}
