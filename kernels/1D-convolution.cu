#include <cuda_runtime.h>
#include <cstdio>

__global__ void convolution_1d_kernel(const float *input, const float *kernel,
                                      float *output, int input_size,
                                      int kernel_size) {
                                          int x = threadIdx.x + blockIdx.x * blockDim.x;
                                          if (x <= input_size - kernel_size) {
                                              float sum = 0;
                                              for (int i = 0; i < kernel_size;
                                              i++) {
                                                  sum += input[x + i] * kernel[i];
                                              }
                                              output[x] = sum;
                                          }
}

int main(void) {
    float *input = nullptr;
    float *kernel = nullptr;
    float *output = nullptr;

    float *dInput = nullptr;
    float *dKernel = nullptr;
    float *dOutput = nullptr;

    int input_size = 5;
    int kernel_size = 3;
    int output_size = input_size - kernel_size + 1;

    cudaMallocHost(&input, input_size * sizeof(float));
    cudaMallocHost(&kernel, kernel_size * sizeof(float));
    cudaMallocHost(&output, output_size * sizeof(float));

    cudaMalloc(&dInput, input_size * sizeof(float));
    cudaMalloc(&dKernel, kernel_size * sizeof(float));
    cudaMalloc(&dOutput, output_size * sizeof(float));

    input[0] = 1;
    input[1] = 2;
    input[2] = 3;
    input[3] = 4;
    input[4] = 5;

    kernel[0] = 1;
    kernel[1] = 0;
    kernel[2] = -1;

    cudaMemcpy(dInput, input, input_size * sizeof(float), cudaMemcpyDefault);
    cudaMemcpy(dKernel, kernel, kernel_size * sizeof(float), cudaMemcpyDefault);
    cudaMemset(dOutput, 0, output_size + sizeof(float));

    int threads = 256;
    int blocks = (output_size + threads - 1) / threads;
    convolution_1d_kernel<<<blocks, threads>>>(dInput, dKernel, dOutput, input_size, kernel_size);
    cudaDeviceSynchronize();

    cudaMemcpy(output, dOutput, output_size * sizeof(float), cudaMemcpyDefault);

    for (int i = 0; i < output_size; i++) {
        printf("%.1f\t", output[i]);
    }

    cudaFree(dInput);
    cudaFree(dKernel);
    cudaFree(dOutput);
    cudaFreeHost(input);
    cudaFreeHost(kernel);
    cudaFreeHost(output);

    return 0;
}
