#include <iostream>
#include <cuda_runtime.h>
using namespace std;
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
               
    if(threadIdx.x == 0)
    printf("Nmber Of Tiles %d\n" , num_tiles);

    for (int tileIndex = 0; tileIndex < num_tiles; ++tileIndex) {
        // Load tile from A into shared memory or 0 if out of bounds
        int tiled_col = tileIndex * TILE_SIZE + threadIdx.x;
        if (row < M && tiled_col < K)
            tile_A[threadIdx.y * TILE_SIZE + threadIdx.x] = A[row * K + tiled_col];
        else
            tile_A[threadIdx.y * TILE_SIZE + threadIdx.x] = 0.0f;

        // Load tile from B into shared memory or 0 if out of bounds
        int tiled_row = tileIndex * TILE_SIZE + threadIdx.y;
        if (tiled_row < K && col < N)
            tile_B[threadIdx.y * TILE_SIZE + threadIdx.x] = B[tiled_row * N + col];
        else
            tile_B[threadIdx.y * TILE_SIZE + threadIdx.x] = 0.0f;

        __syncthreads();

        if(threadIdx.x == 0){
                    for(int rowIndex = 0 ; rowIndex < TILE_SIZE ; rowIndex++){
            for(int colIndex = 0 ; colIndex < TILE_SIZE ; colIndex++){
                printf("%f " , tile_A[rowIndex * TILE_SIZE + colIndex]);
            }
            printf("\n");
        }
        printf("\n");

        for(int rowIndex = 0 ; rowIndex < TILE_SIZE ; rowIndex++){
            for(int colIndex = 0 ; colIndex < TILE_SIZE ; colIndex++){
                printf("%f " , tile_B[rowIndex * TILE_SIZE + colIndex]);
            }
            printf("\n");
        }
        }

        // Compute partial product for this tile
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
    int m, n, k, tile_size;
    cout << "Enter matrix dimensions m, n, k and tile size: ";
    cin >> m >> n >> k >> tile_size;

    size_t bytes_A = m * k * sizeof(float);
    size_t bytes_B = k * n * sizeof(float);
    size_t bytes_C = m * n * sizeof(float);

    // Host memory allocation
    float* h_A = new float[m * k];
    float* h_B = new float[k * n];
    float* h_C = new float[m * n];

    // Initialize matrices with dummy data
    for (int i = 0; i < m * k; i++) h_A[i] = i;
    for (int i = 0; i < k * n; i++) h_B[i] = i;

    // Device memory allocation
    float *d_A, *d_B, *d_C;
    checkCuda(cudaMalloc(&d_A, bytes_A), "Allocating space for A in GPU");
    checkCuda(cudaMalloc(&d_B, bytes_B), "Allocating space for B in GPU");
    checkCuda(cudaMalloc(&d_C, bytes_C), "Allocating space for C in GPU");

    // Copy data to device
    checkCuda(cudaMemcpy(d_A, h_A, bytes_A, cudaMemcpyHostToDevice), "Copy A to device");
    checkCuda(cudaMemcpy(d_B, h_B, bytes_B, cudaMemcpyHostToDevice), "Copy B to device");

    // Kernel launch parameters
    dim3 blockDim(tile_size, tile_size);
    dim3 gridDim((n + tile_size - 1) / tile_size, (m + tile_size - 1) / tile_size);

    // Shared memory size (2 tiles: A and B)
    size_t shared_mem_size = 2 * tile_size * tile_size * sizeof(float);

    // CUDA event for timing
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);

    // Launch kernel
    gemm_tiled_variable_tile<<<gridDim, blockDim, shared_mem_size>>>(d_A, d_B, d_C, m, n, k, tile_size);

    //Checking if kernel lanch was sccess
    cudaError_t err = cudaGetLastError();

    if (err != cudaSuccess) {
        std::cerr << "Kernel launch failed: "
                << cudaGetErrorString(err) << std::endl;
        exit(EXIT_FAILURE);
    }
    
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float kernel_time_ms = 0;
    cudaEventElapsedTime(&kernel_time_ms, start, stop);

    // Copy result back to host
    checkCuda(cudaMemcpy(h_C, d_C, bytes_C, cudaMemcpyDeviceToHost), "Copy C to host");

    // Calculate FLOPs and memory traffic
    double flops = 2.0 * m * n * k;
    size_t total_bytes = bytes_A + bytes_B + bytes_C;
    double arithmetic_intensity = flops / (double)total_bytes;

    std::cout << "Matrix multiplication with tile size " << tile_size << ":\n";
    std::cout << "FLOPs: " << flops << "\n";
    std::cout << "Memory traffic: " << total_bytes << " bytes\n";
    std::cout << "Arithmetic intensity: " << arithmetic_intensity << " FLOPs/byte\n";
    std::cout << "Kernel execution time: " << kernel_time_ms << " ms\n";

    // Clean up
    delete[] h_A;
    delete[] h_B;
    delete[] h_C;

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return 0;
}