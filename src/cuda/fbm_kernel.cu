#include "cuda/cuda_kernels.h"
#include "cuda/cuda_utils.cuh"

#include <cmath>

namespace {

__device__ __forceinline__ float fadeQuintic(float t) {
    return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}

__device__ __forceinline__ float lerpf(float a, float b, float t) {
    return a + t * (b - a);
}

__device__ __forceinline__ float grad2D(int ix, int iy, float dx, float dy, uint32_t seed) {
    // Combina coordinate intere e seed con PCG hash per ottenere una direzione gradiente pseudo-casuale
    uint32_t h = erosion::pcg_hash(static_cast<uint32_t>(ix) * 374761393u ^
                                   static_cast<uint32_t>(iy) * 668265263u ^
                                   seed);
    // 8 direzioni gradienti uniformi sul cerchio
    switch (h & 7u) {
        case 0u: return  dx + dy;
        case 1u: return -dx + dy;
        case 2u: return  dx - dy;
        case 3u: return -dx - dy;
        case 4u: return  1.41421356f * dx;
        case 5u: return -1.41421356f * dx;
        case 6u: return  1.41421356f * dy;
        default: return -1.41421356f * dy;
    }
}

__device__ float perlin2D(float x, float y, uint32_t seed) {
    const int x0 = static_cast<int>(floorf(x));
    const int y0 = static_cast<int>(floorf(y));
    const int x1 = x0 + 1;
    const int y1 = y0 + 1;

    const float fx = x - static_cast<float>(x0);
    const float fy = y - static_cast<float>(y0);

    const float u = fadeQuintic(fx);
    const float v = fadeQuintic(fy);

    const float n00 = grad2D(x0, y0, fx,        fy,        seed);
    const float n10 = grad2D(x1, y0, fx - 1.0f, fy,        seed);
    const float n01 = grad2D(x0, y1, fx,        fy - 1.0f, seed);
    const float n11 = grad2D(x1, y1, fx - 1.0f, fy - 1.0f, seed);

    const float nx0 = lerpf(n00, n10, u);
    const float nx1 = lerpf(n01, n11, u);
    // Scala ~0.707 per riportare il range tipico approssimativamente in [-1, 1]
    return 0.70710678f * lerpf(nx0, nx1, v);
}

__global__ void fbmTerrainKernel(float* __restrict__ d_heightmap, erosion::FbmParams params) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= params.gridSize || y >= params.gridSize) {
        return;
    }

    const float invNMinus1 = 1.0f / static_cast<float>(params.gridSize - 1);
    const float wx = static_cast<float>(x) * invNMinus1 * params.worldSize;
    const float wz = static_cast<float>(y) * invNMinus1 * params.worldSize;

    // Leggera rotazione tra le ottave per eliminare allineamenti agli assi della griglia
    constexpr float cosR = 0.8f;
    constexpr float sinR = 0.6f;

    float freq = params.frequency;
    float amp = 1.0f;
    float fbmSum = 0.0f;
    float ridgeSum = 0.0f;
    float normFactor = 0.0f;

    float px = wx;
    float pz = wz;

    for (int oct = 0; oct < params.octaves; ++oct) {
        const uint32_t octSeed = erosion::pcg_hash(params.seed + static_cast<uint32_t>(oct) * 977u);
        const float n = perlin2D(px * freq, pz * freq, octSeed);

        // fBm classico rimappato in [0, 1]
        fbmSum += (0.5f * n + 0.5f) * amp;

        // Ridged multifractal per creste montuose più realistiche
        float ridge = 1.0f - fabsf(n);
        ridge = ridge * ridge;
        ridgeSum += ridge * amp;

        normFactor += amp;
        freq *= params.lacunarity;
        amp *= params.gain;

        // Ruota il dominio per l'ottava successiva
        const float rx = cosR * px - sinR * pz + 37.3f;
        const float rz = sinR * px + cosR * pz + 91.7f;
        px = rx;
        pz = rz;
    }

    const float invNorm = (normFactor > 0.0f) ? (1.0f / normFactor) : 1.0f;
    const float baseNorm = fbmSum * invNorm;
    const float ridgeNorm = ridgeSum * invNorm;
    const float blended = lerpf(baseNorm, ridgeNorm, params.ridgeWeight);

    // Leggera modellazione altimetrica (valli più morbide e cime più marcate)
    const float shaped = powf(fmaxf(blended, 0.0f), 1.35f);
    d_heightmap[y * params.gridSize + x] = shaped * params.amplitude;
}

} // namespace

namespace erosion::cuda {

float generateTerrainFbmGPU(float* d_heightmap, const FbmParams& params, cudaStream_t stream) {
    cudaEvent_t startEvent = nullptr;
    cudaEvent_t stopEvent = nullptr;
    CUDA_CHECK(cudaEventCreate(&startEvent));
    CUDA_CHECK(cudaEventCreate(&stopEvent));

    const dim3 block(16, 16);
    const dim3 grid(divUp(params.gridSize, block.x), divUp(params.gridSize, block.y));

    CUDA_CHECK(cudaEventRecord(startEvent, stream));
    fbmTerrainKernel<<<grid, block, 0, stream>>>(d_heightmap, params);
    CUDA_CHECK_LAST_ERROR();
    CUDA_CHECK(cudaEventRecord(stopEvent, stream));
    CUDA_CHECK(cudaEventSynchronize(stopEvent));

    float elapsedMs = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsedMs, startEvent, stopEvent));

    CUDA_CHECK(cudaEventDestroy(startEvent));
    CUDA_CHECK(cudaEventDestroy(stopEvent));
    return elapsedMs;
}

} // namespace erosion::cuda
