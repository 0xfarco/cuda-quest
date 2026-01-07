#include <cuda_runtime.h>
#include <cstdio>

__global__ void relu_kernel(const float* input, float* output, int N) {
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    if (x < N) {
        output[x] = max(input[x], 0.0);
    }
}

int main(void) {
    float *input = nullptr;
    float *output = nullptr;
    float *dInput = nullptr;
    float *dOutput = nullptr;
    int N = 5;

    cudaMallocHost(&input, N * sizeof(float));
    cudaMallocHost(&output, N * sizeof(float));
    cudaMalloc(&dInput, N * sizeof(float));
    cudaMalloc(&dOutput, N * sizeof(float));

    input[0] = -2.0f;
    input[1] = -1.0f;
    input[2] = 0.0f;
    input[3] = 1.0f;
    input[4] = 2.0f;

    cudaMemcpy(dInput, input, N * sizeof(float), cudaMemcpyDefault);
    cudaMemset(dOutput, 0, N * sizeof(float));

    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    relu_kernel<<<blocks, threads>>>(dInput, dOutput, N);
    cudaDeviceSynchronize();

    cudaMemcpy(output, dOutput, N * sizeof(float), cudaMemcpyDefault);

    for (int i = 0; i < N; i++) {
        printf("%.1f\t", output[i]);
    }

    cudaFree(dInput);
    cudaFree(dOutput);
    cudaFreeHost(input);
    cudaFreeHost(output);

    return 0;
}
