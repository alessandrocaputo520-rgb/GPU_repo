#include "cuda/cuda_utils.cuh"

namespace {

__global__ void step0PingKernel(int* outValue) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *outValue = 42;
    }
}

} // namespace

// Funzione di smoke-test per Step 0: verifica esecuzione kernel CUDA compilato da nvcc.
int runCudaStep0SmokeTest() {
    int* d_val = nullptr;
    int h_val = 0;
    CUDA_CHECK(cudaMalloc(&d_val, sizeof(int)));
    step0PingKernel<<<1, 32>>>(d_val);
    CUDA_CHECK_LAST_ERROR();
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(&h_val, d_val, sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_val));
    return h_val;
}
