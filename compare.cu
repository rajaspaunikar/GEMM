#include <iostream>
#include <vector>
#include <cuda_runtime.h>
#include <cublas_v2.h>
using namespace std;

// ================= CPU Normal Matrix Multiplication =================
void cpu_matmul(const vector<float>& A, const vector<float>& B, vector<float>& C,
                int M, int N, int K) {
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) {
                sum += A[i * K + k] * B[k * N + j];
            }
            C[i * N + j] = sum;
        }
    }
}

// ================= CUDA Kernel (tiled GEMM) =================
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
        // Load tile from A
        int tiled_col = t * TILE_SIZE + threadIdx.x;
        if (row < M && tiled_col < K)
            tile_A[threadIdx.y * TILE_SIZE + threadIdx.x] = A[row * K + tiled_col];
        else
            tile_A[threadIdx.y * TILE_SIZE + threadIdx.x] = 0.0f;

        // Load tile from B
        int tiled_row = t * TILE_SIZE + threadIdx.y;
        if (tiled_row < K && col < N)
            tile_B[threadIdx.y * TILE_SIZE + threadIdx.x] = B[tiled_row * N + col];
        else
            tile_B[threadIdx.y * TILE_SIZE + threadIdx.x] = 0.0f;

        __syncthreads();

        // Compute partial result
        for (int i = 0; i < TILE_SIZE; i++) {
            sum += tile_A[threadIdx.y * TILE_SIZE + i] *
                   tile_B[i * TILE_SIZE + threadIdx.x];
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}

// ================= Main =================
int main() {
    int M, N, K;
    int TILE_SIZE = 32;

    cout << "Enter dimensions (M N K): ";
    cin >> M >> N >> K;

    // Host matrices
    vector<float> A(M * K);
    vector<float> B(K * N);
    vector<float> C_cpu(M * N, 0);
    vector<float> C_gpu(M * N, 0);
    vector<float> C_cublas(M * N, 0);

    cout << "Enter matrix A (" << M << "x" << K << "):\n";
    for (int i = 0; i < M * K; i++) cin >> A[i];

    cout << "Enter matrix B (" << K << "x" << N << "):\n";
    for (int i = 0; i < K * N; i++) cin >> B[i];

    // ---- CPU multiplication ----
    cpu_matmul(A, B, C_cpu, M, N, K);

    // ---- GPU setup ----
    float *d_A, *d_B, *d_C, *d_C_cublas;
    cudaMalloc(&d_A, M * K * sizeof(float));
    cudaMalloc(&d_B, K * N * sizeof(float));
    cudaMalloc(&d_C, M * N * sizeof(float));
    cudaMalloc(&d_C_cublas, M * N * sizeof(float));

    cudaMemcpy(d_A, A.data(), M * K * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, B.data(), K * N * sizeof(float), cudaMemcpyHostToDevice);

    // ---- GPU tiled kernel ----
    dim3 block(TILE_SIZE, TILE_SIZE);
    dim3 grid((N + TILE_SIZE - 1) / TILE_SIZE, (M + TILE_SIZE - 1) / TILE_SIZE);
    size_t sharedMemSize = 2 * TILE_SIZE * TILE_SIZE * sizeof(float);

    gemm_tiled_variable_tile<<<grid, block, sharedMemSize>>>(d_A, d_B, d_C, M, N, K, TILE_SIZE);
    cudaDeviceSynchronize();

    cudaMemcpy(C_gpu.data(), d_C, M * N * sizeof(float), cudaMemcpyDeviceToHost);

    // ---- cuBLAS GEMM ----
    cublasHandle_t handle;
    cublasCreate(&handle);

    const float alpha = 1.0f, beta = 0.0f;

    // cuBLAS expects column-major, but we filled in row-major.
    // Trick: swap order of A and B in call to mimic row-major.
    cublasSgemm(handle,
                CUBLAS_OP_N, CUBLAS_OP_N,
                N, M, K,             // note the order (n, m, k)
                &alpha,
                d_B, N,              // B is KxN
                d_A, K,              // A is MxK
                &beta,
                d_C_cublas, N);      // C is MxN

    cudaMemcpy(C_cublas.data(), d_C_cublas, M * N * sizeof(float), cudaMemcpyDeviceToHost);

    cublasDestroy(handle);

    // ---- Print Results ----
    cout << "\nCPU Result:\n";
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) cout << C_cpu[i * N + j] << " ";
        cout << "\n";
    }

    cout << "\nGPU Tiled Result:\n";
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) cout << C_gpu[i * N + j] << " ";
        cout << "\n";
    }

    cout << "\ncuBLAS Result:\n";
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) cout << C_cublas[i * N + j] << " ";
        cout << "\n";
    }

    // Cleanup
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    cudaFree(d_C_cublas);

    return 0;
}
