#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#include <iostream>

// Matrix dimensions
#define M 2048 // rows of A and C
#define N 2048 // columns of B and C
#define K 2048 // columns of A / rows of B

using namespace std;

__global__ void sgemm_naive(int m, int n, int k, float alpha, const float *A,
                            const float *B, float beta, float *C) {
  const uint x = blockIdx.x * blockDim.x + threadIdx.x;
  const uint y = blockIdx.y * blockDim.y + threadIdx.y;

  if (x < m && y < n) {
    float tmp = 0.0f;
    for (int i = 0; i < k; ++i) {
      tmp += A[x * k + i] * B[i * n + y];
    }
    C[x * n + y] = alpha * tmp + beta * C[x * n + y];
  }
}

__global__ void sgemm_global_memory_coalescing(int m, int n, int k, float alpha, const float *A,
                            const float *B, float beta, float *C) {
  const uint y = blockIdx.x * blockDim.x + threadIdx.x;
  const uint x = blockIdx.y * blockDim.y + threadIdx.y;

  if (x < m && y < n) {
    float tmp = 0.0f;
    for (int i = 0; i < k; ++i) {
      tmp += A[x * k + i] * B[i * n + y];
    }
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

    int num_tiles = (K + TILE_SIZE - 1) / TILE_SIZE;
               
    for (int tileIndex = 0; tileIndex < num_tiles; ++tileIndex) {
        // Load tile from A into shared memory or 0 if out of bounds
        int tiled_col = tileIndex * TILE_SIZE + threadIdx.x;
        if (row < m && tiled_col < k)
            tile_A[threadIdx.y * TILE_SIZE + threadIdx.x] = A[row * K + tiled_col];
        else
            tile_A[threadIdx.y * TILE_SIZE + threadIdx.x] = 0.0f;

        // Load tile from B into shared memory or 0 if out of bounds
        int tiled_row = tileIndex * TILE_SIZE + threadIdx.y;
        if (tiled_row < k && col < n)
            tile_B[threadIdx.y * TILE_SIZE + threadIdx.x] = B[tiled_row * N + col];
        else
            tile_B[threadIdx.y * TILE_SIZE + threadIdx.x] = 0.0f;

        __syncthreads();

        // Compute partial product for this tile
        for (int i = 0; i < TILE_SIZE; ++i) {
            sum += tile_A[threadIdx.y * TILE_SIZE + i] * tile_B[i * TILE_SIZE + threadIdx.x];
        }

        __syncthreads();
    }

    if (row < m && col < n) {
        C[row * n + col] = sum;
    }
}


int main() {
    // Host matrices
    float *h_A = (float*)malloc(M*K*sizeof(float));
    float *h_B = (float*)malloc(K*N*sizeof(float));
    float *h_C = (float*)malloc(M*N*sizeof(float));

    // Initialize input matrices
    for (int i = 0; i < M*K; i++) h_A[i] = 1.0f;
    for (int i = 0; i < K*N; i++) h_B[i] = 2.0f;

    // Device matrices
    float *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, M*K*sizeof(float));
    cudaMalloc(&d_B, K*N*sizeof(float));
    cudaMalloc(&d_C, M*N*sizeof(float));

    cudaMemcpy(d_A, h_A, M*K*sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, K*N*sizeof(float), cudaMemcpyHostToDevice);

    // cuBLAS handle
    // cublasHandle_t handle;
    // cublasCreate(&handle);

    const float alpha = 1.0f;
    const float beta  = 0.0f;

    // ---------------- cuBLAS SGEMM ----------------
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    // cublasLtHeuristicsCacheSetCapacity(0);

    // ---------------- Naive Kernel 1 SGEMM ----------------
    dim3 block(32, 32);
    dim3 grid((M + block.x - 1)/block.x, (N + block.y - 1)/block.y);

    cudaMemset(d_C, 0, M*N*sizeof(float)); // reset C

    cudaEventRecord(start, 0);
    sgemm_naive<<<grid, block>>>(M, N, K, alpha, d_A, d_B, beta, d_C);
    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);

    float naiveTime = 0.0f;
    cudaEventElapsedTime(&naiveTime, start, stop);

    cout << "Naive Kernel 1 SGEMM Time: " << naiveTime << " ms" << endl;

        // ---------------- Global Coalesced Optimized Kernel 2 SGEMM ----------------
    // dim3 block2(32 , 32);
    // dim3 grid2((M + block2.x - 1)/block2.x, (N + block2.y - 1)/block2.y);

    cudaMemset(d_C, 0, M*N*sizeof(float)); // reset C

    cudaEventRecord(start, 0);
    sgemm_global_memory_coalescing<<<grid, block>>>(M, N, K, alpha, d_A, d_B, beta, d_C);
    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);

    float kernel2Time = 0.0f;
    cudaEventElapsedTime(&kernel2Time, start, stop);

    //     cudaMemcpy(h_C, d_C, K*N*sizeof(float), cudaMemcpyHostToDevice);

    // for(int index = 0 ; index < M ; index++){
    //     for(int index1 = 0 ; index1 < K ; index1++){
    //         cout<<h_C[index*M + index1]<<" ";
    //     }
    //     cout<<"\n";
    // }

    cout << "Global Coalesced Optimized Kernel 2 SGEMM Time: " << kernel2Time << " ms" << endl;

            // ---------------- Tiled Matrix Optimization Kernel 3 SGEMM ----------------
    dim3 block3(32 , 32);
    dim3 grid3((M + block3.x - 1)/block3.x, (N + block3.y - 1)/block3.y);
    size_t shared_mem_size = 2 * 32 * 32 * sizeof(float);

    cudaMemset(d_C, 0, M*N*sizeof(float)); // reset C

    cudaEventRecord(start, 0);
    gemm_tiled_variable_tile<<<grid3, block3, shared_mem_size>>>(d_A, d_B, d_C, M, N, K, 32);
    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);

    float kernel3Time = 0.0f;
    cudaEventElapsedTime(&kernel3Time, start, stop);
    // cudaMemcpy(h_C, d_C, K*N*sizeof(float), cudaMemcpyHostToDevice);

    // for(int index = 0 ; index < M ; index++){
    //     for(int index1 = 0 ; index1 < K ; index1++){
    //         cout<<h_C[index*M + index1]<<" ";
    //     }
    //     cout<<"\n";
    // }

    cout << "Tiled Matrix Optimizated Kernel 3 SGEMM Time: " << kernel3Time << " ms" << endl;


    cudaEventRecord(start, 0);
    cublasSgemm(
        handle,
        CUBLAS_OP_N, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        d_B, N,
        d_A, K,
        &beta,
        d_C, N
    );
    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);

    float cublasTime = 0.0f;
    cudaEventElapsedTime(&cublasTime, start, stop);

    cout << "cuBLAS SGEMM Time: " << cublasTime << " ms" << endl;

    // Cleanup
    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    free(h_A); free(h_B); free(h_C);
    cublasDestroy(handle);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return 0;
}
