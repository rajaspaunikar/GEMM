#include <iostream>
#include <cuda_runtime.h>
// CUDA kernel for tiled matrix multiplication with variable tile size
__global__ void gemm_tiled_variable_tile(const float* A, const float* B, float* C,
                                         int M, int N, int K, int TILE_SIZE) {
    extern __shared__ float shared_mem[];
    float* tile_A = shared_mem;
    float* tile_B = shared_mem + TILE_SIZE * TILE_SIZE;
    int row = blockIdx.y * TILE_SIZE + threadIdx.y;
    int col = blockIdx.x * TILE_SIZE + threadIdx.x;
    float sum = 0.0f;
    int num_tiles = (K + TILE_SIZE - 1) / TILE_SIZE;
    for (int t = 0; t < num_tiles; ++t) {
        int tiled_col = t * TILE_SIZE + threadIdx.x;
        if (row < M && tiled_col < K)
            tile_A[threadIdx.y * TILE_SIZE + threadIdx.x] = A[row * K + tiled_col];
        else
            tile_A[threadIdx.y * TILE_SIZE + threadIdx.x] = 0.0f;
        int tiled_row = t * TILE_SIZE + threadIdx.y;
        if (tiled_row < K && col < N)
            tile_B[threadIdx.y * TILE_SIZE + threadIdx.x] = B[tiled_row * N + col];
        else
            tile_B[threadIdx.y * TILE_SIZE + threadIdx.x] = 0.0f;
        __syncthreads();
        for (int i = 0; i < TILE_SIZE; ++i) {
            sum += tile_A[threadIdx.y * TILE_SIZE + i] * tile_B[i * TILE_SIZE + threadIdx.x];
        }
        __syncthreads();
    }
    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}
void checkCuda(cudaError_t result, const char* msg) {
    if (result != cudaSuccess) {
        std::cerr << "CUDA Error: " << msg << " - " << cudaGetErrorString(result) << std::endl;
        exit(EXIT_FAILURE);
    }
}
int main() {
    const int m = 8192, n = 8192, k = 8192;
    size_t bytes_A = m * k * sizeof(float);
    size_t bytes_B = k * n * sizeof(float);
    size_t bytes_C = m * n * sizeof(float);
    // Host memory allocation
    float* h_A = new float[m * k];
    float* h_B = new float[k * n];
    float* h_C = new float[m * n];
    // Initialize matrices with dummy data
    for (int i = 0; i < m * k; i++) h_A[i] = 1.0f;
    for (int i = 0; i < k * n; i++) h_B[i] = 1.0f;
    // Device memory allocation
    float *d_A, *d_B, *d_C;
    checkCuda(cudaMalloc(&d_A, bytes_A), "Allocating device A");
    checkCuda(cudaMalloc(&d_B, bytes_B), "Allocating device B");
    checkCuda(cudaMalloc(&d_C, bytes_C), "Allocating device C");
    checkCuda(cudaMemcpy(d_A, h_A, bytes_A, cudaMemcpyHostToDevice), "Copy A to device");
    checkCuda(cudaMemcpy(d_B, h_B, bytes_B, cudaMemcpyHostToDevice), "Copy B to device");
    // Array of tile sizes to test
    int tile_sizes[] = {8, 16, 32, 64 , 128 , 256 , 512 , 1024};
    int num_tile_sizes = sizeof(tile_sizes) / sizeof(tile_sizes[0]);
    for (int idx = 0; idx < num_tile_sizes; ++idx) {
        int tile_size = tile_sizes[idx];
        dim3 blockDim(tile_size, tile_size);
        dim3 gridDim((n + tile_size - 1) / tile_size, (m + tile_size - 1) / tile_size);
        size_t shared_mem_size = 2 * tile_size * tile_size * sizeof(float);
        // CUDA event timing
        cudaEvent_t start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);
        cudaEventRecord(start);
        gemm_tiled_variable_tile<<<gridDim, blockDim, shared_mem_size>>>(d_A, d_B, d_C, m, n, k, tile_size);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        float kernel_time_ms = 0;
        cudaEventElapsedTime(&kernel_time_ms, start, stop);
        std::cout << tile_size << "," << kernel_time_ms << std::endl;
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
    }
    // Clean up
    delete[] h_A;
    delete[] h_B;
    delete[] h_C;
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    return 0;
}
