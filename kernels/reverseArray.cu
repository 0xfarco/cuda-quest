#include <cuda_runtime.h>
#include <cstdio>

__global__ void reverse_array(float* input, int N) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;

    if (x < N / 2) {
        float temp = input[x];
        input[x] = input[N - x - 1];
        input[N - x - 1] = temp;
    }
}

int main(void) {
    float *input = nullptr;
    float *dInput = nullptr;
    int N = 4;

    cudaMallocHost(&input, N * sizeof(float));
    cudaMalloc(&dInput, N * sizeof(float));

    input[0] = 1.0f;
    input[1] = 2.0f;
    input[2] = 3.0f;
    input[3] = 4.0f;

    cudaMemcpy(dInput, input, N * sizeof(float), cudaMemcpyDefault);

    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    reverse_array<<<blocks, threads>>>(dInput, N);
    cudaDeviceSynchronize();

    cudaMemcpy(input, dInput, N * sizeof(float), cudaMemcpyDefault);

    for (int i = 0; i < N; i++) {
        printf("%.1f\t", input[i]);
    }

    cudaFree(dInput);
    cudaFreeHost(input);

    return 0;
}
