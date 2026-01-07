#include <cuda_runtime.h>
#include <cstdio>

__global__ void matrixMul(const float *A, const float *B, float *C, int M,
int N, int K) {
    int row = threadIdx.y + blockIdx.y * blockDim.y;
    int col = threadIdx.x + blockIdx.x * blockDim.x;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int l = 0; l < K; l++) {
            sum += A[row * K + l] * B[l * N + col];
        }
        C[row * N + col] = sum;
    }
}

int main(void) {
    float *A = nullptr;
    float *B = nullptr;
    float *C = nullptr;

    float *devA = nullptr;
    float *devB = nullptr;
    float *devC = nullptr;

    int M = 2;
    int N = 2;
    int K = 3;

    cudaMallocHost(&A, M * K * sizeof(float));
    cudaMallocHost(&B, K * N * sizeof(float));
    cudaMallocHost(&C, M * N * sizeof(float));

    A[0] = 1;
    A[1] = 2;
    A[2] = 3;
    A[3] = 4;
    A[4] = 5;
    A[5] = 6;

    B[0] = 6;
    B[1] = 5;
    B[2] = 4;
    B[3] = 3;
    B[4] = 2;
    B[5] = 1;

    cudaMalloc(&devA, M * K * sizeof(float));
    cudaMalloc(&devB, K * N * sizeof(float));
    cudaMalloc(&devC, M * N * sizeof(float));

    cudaMemcpy(devA, A, M * K * sizeof(float), cudaMemcpyDefault);
    cudaMemcpy(devB, B, K * N * sizeof(float), cudaMemcpyDefault);
    cudaMemset(devC, 0, M * N * sizeof(float));

    dim3 threads(8, 8);
    dim3 blocks((K + threads.x - 1) / threads.x,
    (M * threads.y - 1) / threads.y);
    matrixMul<<<blocks, threads>>>(A, B, C, M, N, K);

    cudaMemcpy(devC, C, M * N * sizeof(float), cudaMemcpyDefault);

    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            printf("%.1f\t", C[i * N + j]);
        }
        printf("\n");
    }

    cudaFree(devA);
    cudaFree(devB);
    cudaFree(devC);
    cudaFreeHost(A);
    cudaFreeHost(B);
    cudaFreeHost(C);

    return 0;
}
