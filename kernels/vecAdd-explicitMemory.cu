#include <cuda_runtime.h>
#include <cstdio>
#include <ctime>

#define CUDA_CHECK(expr_to_check) do {            \
    cudaError_t result  = expr_to_check;          \
    if(result != cudaSuccess)                     \
    {                                             \
        fprintf(stderr,                           \
                "CUDA Runtime Error: %s:%i:%d = %s\n", \
                __FILE__,                         \
                __LINE__,                         \
                result,\
                cudaGetErrorString(result));      \
    }                                             \
} while(0)

__global__ void vecAdd(float *A, float *B, float *C, int N) {
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    if (x < N) {
        C[x] = A[x] + B[x];
    }
}

void initArray(float* A, int length)
{
     std::srand(std::time({}));
    for(int i=0; i<length; i++)
    {
        A[i] = rand() / (float)RAND_MAX;
    }
}

int main(void) {
    float *A = nullptr;
    float *B = nullptr;
    float *C = nullptr;

    int N = 3;

    float *devA = nullptr;
    float *devB = nullptr;
    float *devC = nullptr;

    cudaMallocHost(&A, N * sizeof(float));
    cudaMallocHost(&B, N * sizeof(float));
    cudaMallocHost(&C, N * sizeof(float));

    initArray(A, N);
    initArray(B, N);

    cudaMalloc(&devA, N * sizeof(float));
    cudaMalloc(&devB, N * sizeof(float));
    cudaMalloc(&devC, N * sizeof(float));

    cudaMemcpy(devA, A, N * sizeof(float), cudaMemcpyDefault);
    cudaMemcpy(devB, B, N * sizeof(float), cudaMemcpyDefault);
    cudaMemset(devC, 0, N * sizeof(float));

    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    vecAdd<<<blocks, threads>>>(devA, devB, devC, N);
	CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaMemcpy(C, devC, N * sizeof(float), cudaMemcpyDefault);

    for (int i = 0; i < N; i++) {
        printf("%.1f\t", C[i]);
    }

    cudaFree(devA);
    cudaFree(devB);
    cudaFree(devC);
    cudaFree(A);
    cudaFree(B);
    cudaFree(C);

    return 0;
}
