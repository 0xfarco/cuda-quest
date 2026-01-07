#include <cuda_runtime.h>
#include <cstdio>

__global__ void colorInversion(unsigned char *image,
                               int width, int height, int channels) {
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int totalPixels = width * height;

    if (x < totalPixels) {
        int base = x * channels;

        // Invert RGB, skip Alpha
        for (int c = 0; c < channels; c++) {
            if (c != 3) {
                image[base + c] = 255 - image[base + c];
            }
        }
    }
}

int main() {
    const int width = 1;
    const int height = 2;
    const int channels = 4; // RGBA

    const size_t bytes = width * height * channels * sizeof(unsigned char);

    unsigned char *image = nullptr;
    unsigned char *dImage = nullptr;

    cudaMallocHost(&image, bytes);
    cudaMalloc(&dImage, bytes);

    // Two pixels (RGBA)
    // Pixel 0: (255, 0, 128, 255)
    // Pixel 1: (0, 255, 0, 255)
    unsigned char hostData[] = {
        255, 0,   128, 255,
        0,   255, 0,   255
    };

    memcpy(image, hostData, bytes);

    cudaMemcpy(dImage, image, bytes, cudaMemcpyHostToDevice);

    int threads = 256;
    int blocks = (width * height + threads - 1) / threads;
    colorInversion<<<blocks, threads>>>(dImage, width, height, channels);
    cudaDeviceSynchronize();

    cudaMemcpy(image, dImage, bytes, cudaMemcpyDeviceToHost);

    // Print result
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            int base = (y * width + x) * channels;
            printf("Pixel (%d,%d): R=%3d G=%3d B=%3d A=%3d\n",
                   x, y,
                   image[base],
                   image[base + 1],
                   image[base + 2],
                   image[base + 3]);
        }
    }

    cudaFree(dImage);
    cudaFreeHost(image);

    return 0;
}
