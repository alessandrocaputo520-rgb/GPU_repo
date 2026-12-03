#pragma once

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(call)                                                                 \
    do {                                                                                 \
        cudaError_t err__ = (call);                                                      \
        if (err__ != cudaSuccess) {                                                      \
            std::fprintf(stderr, "[CUDA ERROR] %s:%d -> %s (%d)\n",                      \
                         __FILE__, __LINE__, cudaGetErrorString(err__),                  \
                         static_cast<int>(err__));                                       \
            std::exit(EXIT_FAILURE);                                                     \
        }                                                                                \
    } while (0)

#define CUDA_CHECK_LAST_ERROR()                                                          \
    do {                                                                                 \
        cudaError_t err__ = cudaGetLastError();                                          \
        if (err__ != cudaSuccess) {                                                      \
            std::fprintf(stderr, "[CUDA KERNEL ERROR] %s:%d -> %s (%d)\n",               \
                         __FILE__, __LINE__, cudaGetErrorString(err__),                  \
                         static_cast<int>(err__));                                       \
            std::exit(EXIT_FAILURE);                                                     \
        }                                                                                \
    } while (0)

namespace erosion::cuda {

inline int divUp(int total, int blockSize) {
    return (total + blockSize - 1) / blockSize;
}

} // namespace erosion::cuda
