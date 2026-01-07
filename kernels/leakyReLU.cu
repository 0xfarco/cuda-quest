#include <cuda_runtime.h>
#include <cstdio>

__global__ void leaky_relu_kernel(const float* input, float* output, int N) {
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    if (x < N) {
        output[x] = input[x] > 0? input[x] : input[x] * 1/100;
    }
}

extern "C" void solve(const float* input, float* output, int N) {
    int threadsPerBlock = 256;
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;

    leaky_relu_kernel<<<blocksPerGrid, threadsPerBlock>>>(input, output, N);
    cudaDeviceSynchronize();
}

int main(void) {
    float *input = nullptr;
    float *output = nullptr;

    float *dInput = nullptr;
    float *dOutput = nullptr;

    int N = 4;

    cudaMallocHost(&input, N * sizeof(float));
    cudaMallocHost(&output, N * sizeof(float));
    cudaMalloc(&dInput, N * sizeof(float));
    cudaMalloc(&dOutput, N * sizeof(float));

    input[0] = 1.0f;
    input[1] = -2.0f;
    input[2] = 3.0f;
    input[3] = -4.0f;

    cudaMemcpy(dInput, input, N * sizeof(float), cudaMemcpyDefault);
    cudaMemset(dOutput, 0, N * sizeof(float));

    // int threads = 256;
    // int blocks = (N + threads - 1) / threads;
    // leaky_relu_kernel<<<blocks, threads>>>(dInput, dOutput, N);
    // cudaDeviceSynchronize();

    solve(dInput, dOutput, N);

    cudaMemcpy(output, dOutput, N * sizeof(float), cudaMemcpyDefault);

    for (int i = 0; i < N; i++) {
        output[i] < 0 ? printf("%.2f\t", output[i]) : printf("%.1f\t", output[i]);
    }

    cudaFree(dInput);
    cudaFree(dOutput);
    cudaFreeHost(input);
    cudaFreeHost(output);

    return 0;
}
