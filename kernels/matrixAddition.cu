#include <cuda_runtime.h>
#include <cstdio>

__global__ void matrixAdd(const float *A, const float *B, float *C, int N) {
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    // int y = threadIdx.y + blockIdx.y * blockDim.y;
    int totalPos = N * N;

    // if (x < N && y < N) {
    //     C[y * N + x] = A[y * N + x] + B[y * N + x];
    // }
    if (x < totalPos) {
        C[x] = A[x] + B[x];
    }
}

int main(void) {
    float *A = nullptr;
    float *B = nullptr;
    float *C = nullptr;

    float *dA = nullptr;
    float *dB = nullptr;
    float *dC = nullptr;

    int N = 2;

    size_t bytes = N * N * sizeof(float);

    cudaMallocHost(&A, bytes);
    cudaMallocHost(&B, bytes);
    cudaMallocHost(&C, bytes);

    cudaMalloc(&dA, bytes);
    cudaMalloc(&dB, bytes);
    cudaMalloc(&dC, bytes);

    A[0] = 1;
    A[1] = 2;
    A[2] = 3;
    A[3] = 4;

    B[0] = 4;
    B[1] = 3;
    B[2] = 2;
    B[3] = 1;

    cudaMemcpy(dA, A, bytes, cudaMemcpyDefault);
    cudaMemcpy(dB, B, bytes, cudaMemcpyDefault);
    cudaMemset(dC, 0, bytes);

    // dim3 threads(16, 16);
    // dim3 blocks((N + threads.x - 1) / threads.x,
    //  (N + threads.y - 1) / threads.y);
    int threads = 256;
    int blocks = (N * N + threads - 1) / threads;
    matrixAdd<<<blocks, threads>>>(dA, dB, dC, N);
    cudaDeviceSynchronize();

    cudaMemcpy(C, dC, bytes, cudaMemcpyDefault);

    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            printf("%.1f\t", C[i * N + j]);
        }
        printf("\n");
    }

    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);
    cudaFreeHost(A);
    cudaFreeHost(B);
    cudaFreeHost(C);

    return 0;
}
