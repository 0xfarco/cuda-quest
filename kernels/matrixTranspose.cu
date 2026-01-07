#include <cuda_runtime.h>
#include <cstdio>

__global__ void matrixTrans(float *input, float *output, int rows, int cols) {
    int row = threadIdx.y + blockIdx.y * blockDim.y;
    int col = threadIdx.x + blockIdx.x * blockDim.x;

    if (row < rows && col < cols) {
        output[col * rows + row] = input[row * cols + col];
    }
}

int main(void) {
    float *in = nullptr;
    float *out = nullptr;

    float *dIn = nullptr;
    float *dOut = nullptr;

    int rows = 3;
    int cols = 2;

    cudaMallocHost(&in, rows * cols * sizeof(float));
    cudaMallocHost(&out, cols * rows * sizeof(float));

    cudaMalloc(&dIn, rows * cols * sizeof(float));
    cudaMalloc(&dOut, cols * rows * sizeof(float));

    in[0] = 1;
    in[1] = 2;
    in[2] = 3;
    in[3] = 4;
    in[4] = 5;
    in[5] = 6;

    cudaMemcpy(dIn, in, rows * cols * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(dOut, 0, cols * rows * sizeof(float));

    dim3 threads(8, 8);
    dim3 blocks((cols + threads.x - 1) / threads.x,
    (rows + threads.y - 1) / threads.y);
    matrixTrans<<<blocks, threads>>>(dIn, dOut, rows, cols);
    cudaDeviceSynchronize();

    cudaMemcpy(out, dOut, cols * rows * sizeof(float), cudaMemcpyDeviceToHost);

    for (int i = 0; i < cols; i++) {
        for (int j = 0; j < rows; j++) {
            printf("%.1f\t", out[i * rows + j]);
        }
        printf("\n");
    }

    cudaFree(dIn);
    cudaFree(dOut);
    cudaFreeHost(in);
    cudaFreeHost(out);

    return 0;
}
