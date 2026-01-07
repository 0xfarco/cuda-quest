#include <cstdio>
#include <cuda_runtime.h>

__global__ void vecAdd(float *A, float *B, float *C, int N) {
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    if (x < N) {
        C[x] = A[x] + B[x];
    }
}

int main() {
    float *A = nullptr;
    float *B = nullptr;
    float *C = nullptr;
    int N = 3;

    cudaMallocManaged(&A, N * sizeof(float));
    cudaMallocManaged(&B, N * sizeof(float));
    cudaMallocManaged(&C, N * sizeof(float));

    A[0] = 1.0f; A[1] = 2.0f; A[2] = 3.0f;
    B[0] = 3.0f; B[1] = 2.0f; B[2] = 1.0f;

    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    vecAdd<<<blocks, threads>>>(A, B, C, N);  // Fixed: blocks first, then threads
    cudaDeviceSynchronize();

    for (int i = 0; i < N; i++) {
        printf("%.1f\t", C[i]);  // Fixed: use %.1f for floats
    }
    printf("\n");

    cudaFree(A); cudaFree(B); cudaFree(C);
    return 0;
}
