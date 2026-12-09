#include "cuda/cuda_kernels.h"
#include "cuda/cuda_utils.cuh"

#include <curand_kernel.h>
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {

constexpr int kBlockSize = 256;
constexpr float kTwoPi = 6.28318530717958647692f;

__constant__ erosion::SimParams c_simParams;
__constant__ float c_brushWeights[25];

struct HeightAndGrad {
    float height;
    float gradX;
    float gradY;
};

__device__ __forceinline__ HeightAndGrad sampleHeightAndGradGlobal(
    const float* __restrict__ d_heightmap, int gridSize, float posX, float posY) {
    const int cellX = static_cast<int>(posX);
    const int cellY = static_cast<int>(posY);
    const float u = posX - static_cast<float>(cellX);
    const float v = posY - static_cast<float>(cellY);

    const int row0 = cellY * gridSize;
    const int row1 = row0 + gridSize;

    const float h00 = d_heightmap[row0 + cellX];
    const float h10 = d_heightmap[row0 + cellX + 1];
    const float h01 = d_heightmap[row1 + cellX];
    const float h11 = d_heightmap[row1 + cellX + 1];

    HeightAndGrad out;
    out.gradX = (h10 - h00) * (1.0f - v) + (h11 - h01) * v;
    out.gradY = (h01 - h00) * (1.0f - u) + (h11 - h10) * u;
    out.height = h00 * (1.0f - u) * (1.0f - v) +
                 h10 * u * (1.0f - v) +
                 h01 * (1.0f - u) * v +
                 h11 * u * v;
    return out;
}

__device__ __forceinline__ float sampleHeightBilinearGlobal(
    const float* __restrict__ d_heightmap, int gridSize, float posX, float posY) {
    const int cellX = static_cast<int>(posX);
    const int cellY = static_cast<int>(posY);
    const float u = posX - static_cast<float>(cellX);
    const float v = posY - static_cast<float>(cellY);

    const int row0 = cellY * gridSize;
    const int row1 = row0 + gridSize;

    const float h00 = d_heightmap[row0 + cellX];
    const float h10 = d_heightmap[row0 + cellX + 1];
    const float h01 = d_heightmap[row1 + cellX];
    const float h11 = d_heightmap[row1 + cellX + 1];

    return h00 * (1.0f - u) * (1.0f - v) +
           h10 * u * (1.0f - v) +
           h01 * (1.0f - u) * v +
           h11 * u * v;
}

template <bool UsePcg>
__global__ void erosionNaiveKernel(float* __restrict__ d_heightmap,
                                   float* __restrict__ d_waterMap,
                                   unsigned long long* __restrict__ d_totalSteps,
                                   double* __restrict__ d_totalSuspendedSediment) {
    __shared__ uint32_t s_steps[kBlockSize];
    __shared__ double s_sediment[kBlockSize];

    const int dropletId = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    uint32_t stepsExecuted = 0u;
    float sediment = 0.0f;

    if (dropletId < c_simParams.numDroplets) {
        const int N = c_simParams.gridSize;
        const int radius = (c_simParams.brushRadius <= 1) ? 1 : 2;
        const int diameter = 2 * radius + 1;
        const int maxValid = N - 1 - radius;
        const float span = static_cast<float>(maxValid - radius);

        uint32_t pcgState = 0u;
        curandState curandRng;
        float r0 = 0.0f;
        float r1 = 0.0f;

        if constexpr (UsePcg) {
            pcgState = erosion::pcg_hash(
                static_cast<uint32_t>(dropletId) ^ (c_simParams.seed * 747796405u + 2891336453u));
            r0 = erosion::pcg_rand01(pcgState);
            r1 = erosion::pcg_rand01(pcgState);
        } else {
            curand_init(static_cast<unsigned long long>(c_simParams.seed) +
                            static_cast<unsigned long long>(dropletId),
                        0ULL, 0ULL, &curandRng);
            r0 = fminf(curand_uniform(&curandRng), 0.9999999f);
            r1 = fminf(curand_uniform(&curandRng), 0.9999999f);
        }

        float posX = 0.0f;
        float posY = 0.0f;
        if (c_simParams.spawnMode == erosion::WaterSpawnMode::FixedSources) {
            const int rawCount = c_simParams.numWaterSources;
            const int srcCount = (rawCount < 1) ? 1 : ((rawCount > erosion::kMaxWaterSources) ? erosion::kMaxWaterSources : rawCount);
            const erosion::WaterSource& src = c_simParams.waterSources[dropletId % srcCount];
            const float cx = src.normX * static_cast<float>(N - 1);
            const float cy = src.normY * static_cast<float>(N - 1);
            const float maxR = src.radius * static_cast<float>(N - 1);
            const float angle = kTwoPi * r0;
            const float dist = sqrtf(r1) * maxR;
            const float minBound = static_cast<float>(radius);
            const float maxBound = static_cast<float>(maxValid) - 1e-4f;
            posX = fminf(fmaxf(cx + cosf(angle) * dist, minBound), maxBound);
            posY = fminf(fmaxf(cy + sinf(angle) * dist, minBound), maxBound);
        } else {
            posX = static_cast<float>(radius) + r0 * span;
            posY = static_cast<float>(radius) + r1 * span;
        }

        float dirX = 0.0f;
        float dirY = 0.0f;
        float speed = c_simParams.initialSpeed;
        float water = c_simParams.initialWater;

        for (int step = 0; step < c_simParams.maxSteps; ++step) {
            const int cellX = static_cast<int>(posX);
            const int cellY = static_cast<int>(posY);
            if (cellX < radius || cellX >= maxValid || cellY < radius || cellY >= maxValid) {
                break;
            }

            if (d_waterMap != nullptr) {
                atomicAdd(&d_waterMap[cellY * N + cellX], water * 0.08f);
            }

            const float cellOffsetX = posX - static_cast<float>(cellX);
            const float cellOffsetY = posY - static_cast<float>(cellY);

            // Stage 1: Slope Lookup in Global Memory
            const HeightAndGrad hg = sampleHeightAndGradGlobal(d_heightmap, N, posX, posY);

            // Stage 2: Advection & Evaporation
            dirX = dirX * c_simParams.inertia - hg.gradX * (1.0f - c_simParams.inertia);
            dirY = dirY * c_simParams.inertia - hg.gradY * (1.0f - c_simParams.inertia);

            const float lenSq = dirX * dirX + dirY * dirY;
            if (lenSq > 1e-12f) {
                const float invLen = rsqrtf(lenSq);
                dirX *= invLen;
                dirY *= invLen;
            } else {
                const float uRand = UsePcg
                                        ? erosion::pcg_rand01(pcgState)
                                        : fminf(curand_uniform(&curandRng), 0.9999999f);
                const float angle = kTwoPi * uRand;
                dirX = cosf(angle);
                dirY = sinf(angle);
            }

            const float newPosX = posX + dirX;
            const float newPosY = posY + dirY;
            const int newCellX = static_cast<int>(newPosX);
            const int newCellY = static_cast<int>(newPosY);
            if (newCellX < radius || newCellX >= maxValid || newCellY < radius || newCellY >= maxValid) {
                break;
            }

            const float newHeight = sampleHeightBilinearGlobal(d_heightmap, N, newPosX, newPosY);
            const float deltaH = newHeight - hg.height;
            const float capacity = fmaxf(-deltaH, c_simParams.minSlope) * speed * water *
                                   c_simParams.sedimentCapacityFactor;

            // Stage 3: Erosion & Deposition via atomicAdd in Global Memory
            if (sediment > capacity || deltaH > 0.0f) {
                float amountToDeposit = (deltaH > 0.0f)
                                            ? fminf(deltaH, sediment)
                                            : (sediment - capacity) * c_simParams.depositSpeed;
                amountToDeposit = fmaxf(0.0f, fminf(amountToDeposit, sediment));
                sediment -= amountToDeposit;

                const float w00 = (1.0f - cellOffsetX) * (1.0f - cellOffsetY);
                const float w10 = cellOffsetX * (1.0f - cellOffsetY);
                const float w01 = (1.0f - cellOffsetX) * cellOffsetY;
                const float w11 = cellOffsetX * cellOffsetY;

                const int row0 = cellY * N;
                const int row1 = row0 + N;
                atomicAdd(&d_heightmap[row0 + cellX],     amountToDeposit * w00);
                atomicAdd(&d_heightmap[row0 + cellX + 1], amountToDeposit * w10);
                atomicAdd(&d_heightmap[row1 + cellX],     amountToDeposit * w01);
                atomicAdd(&d_heightmap[row1 + cellX + 1], amountToDeposit * w11);
            } else {
                float amountToErode = fminf((capacity - sediment) * c_simParams.erodeSpeed, -deltaH);
                amountToErode = fminf(fmaxf(0.0f, amountToErode), c_simParams.maxErodePerStep);

                float actualEroded = 0.0f;
                for (int dy = -radius; dy <= radius; ++dy) {
                    const int row = (cellY + dy) * N;
                    const int brushRow = (dy + radius) * diameter;
                    for (int dx = -radius; dx <= radius; ++dx) {
                        const int idx = row + cellX + dx;
                        const float cellH = d_heightmap[idx];
                        const float delta = fminf(amountToErode * c_brushWeights[brushRow + (dx + radius)],
                                                  fmaxf(0.0f, cellH));
                        if (delta > 0.0f) {
                            atomicAdd(&d_heightmap[idx], -delta);
                            actualEroded += delta;
                        }
                    }
                }
                sediment += actualEroded;
            }

            speed = fminf(sqrtf(fmaxf(0.0f, speed * speed + (-deltaH) * c_simParams.gravity)),
                          c_simParams.maxDropletSpeed);
            water *= (1.0f - c_simParams.evapRate);
            posX = newPosX;
            posY = newPosY;
            ++stepsExecuted;

            if (water < c_simParams.minWater) {
                break;
            }
        }
    }

    // Riduzione per blocco in __shared__ memory per conteggio esatto step e sedimento sospeso
    const unsigned int tid = threadIdx.x;
    s_steps[tid] = stepsExecuted;
    s_sediment[tid] = static_cast<double>(sediment);
    __syncthreads();

    for (unsigned int stride = blockDim.x >> 1u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            s_steps[tid] += s_steps[tid + stride];
            s_sediment[tid] += s_sediment[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0u) {
        atomicAdd(d_totalSteps, static_cast<unsigned long long>(s_steps[0]));
        atomicAdd(d_totalSuspendedSediment, s_sediment[0]);
    }
}

} // namespace

namespace erosion::cuda {

ErosionRunStats runErosionGpuNaive(float* d_heightmap,
                                   const SimParams& params,
                                   float* d_waterMap,
                                   cudaStream_t stream) {
    ErosionRunStats stats;
    const int radius = std::clamp(params.brushRadius, 1, 2);
    if (!d_heightmap || params.numDroplets <= 0 || params.gridSize <= 2 * radius + 2) {
        return stats;
    }

    SimParams normalizedParams = params;
    normalizedParams.brushRadius = radius;
    normalizedParams.numWaterSources = std::clamp(normalizedParams.numWaterSources, 1, kMaxWaterSources);

    float hostWeights[25] = {};
    erosion::computeRadialBrushWeights(radius, hostWeights);

    CUDA_CHECK(cudaMemcpyToSymbolAsync(c_simParams, &normalizedParams, sizeof(SimParams),
                                       0, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyToSymbolAsync(c_brushWeights, hostWeights, sizeof(hostWeights),
                                       0, cudaMemcpyHostToDevice, stream));

    unsigned long long* d_totalSteps = nullptr;
    double* d_totalSuspended = nullptr;
    CUDA_CHECK(cudaMalloc(&d_totalSteps, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&d_totalSuspended, sizeof(double)));
    CUDA_CHECK(cudaMemsetAsync(d_totalSteps, 0, sizeof(unsigned long long), stream));
    CUDA_CHECK(cudaMemsetAsync(d_totalSuspended, 0, sizeof(double), stream));

    cudaEvent_t startEvent = nullptr;
    cudaEvent_t stopEvent = nullptr;
    CUDA_CHECK(cudaEventCreate(&startEvent));
    CUDA_CHECK(cudaEventCreate(&stopEvent));

    const dim3 block(kBlockSize);
    const dim3 grid(divUp(normalizedParams.numDroplets, kBlockSize));

    CUDA_CHECK(cudaEventRecord(startEvent, stream));
    if (normalizedParams.useDeterministicPcgInNaive) {
        erosionNaiveKernel<true><<<grid, block, 0, stream>>>(
            d_heightmap, d_waterMap, d_totalSteps, d_totalSuspended);
    } else {
        erosionNaiveKernel<false><<<grid, block, 0, stream>>>(
            d_heightmap, d_waterMap, d_totalSteps, d_totalSuspended);
    }
    CUDA_CHECK_LAST_ERROR();
    CUDA_CHECK(cudaEventRecord(stopEvent, stream));
    CUDA_CHECK(cudaEventSynchronize(stopEvent));

    CUDA_CHECK(cudaEventElapsedTime(&stats.elapsedMs, startEvent, stopEvent));

    unsigned long long hostTotalSteps = 0ULL;
    double hostTotalSuspended = 0.0;
    CUDA_CHECK(cudaMemcpyAsync(&hostTotalSteps, d_totalSteps, sizeof(unsigned long long),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(&hostTotalSuspended, d_totalSuspended, sizeof(double),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    stats.totalSteps = static_cast<uint64_t>(hostTotalSteps);
    stats.totalSuspendedSediment = hostTotalSuspended;

    CUDA_CHECK(cudaEventDestroy(startEvent));
    CUDA_CHECK(cudaEventDestroy(stopEvent));
    CUDA_CHECK(cudaFree(d_totalSteps));
    CUDA_CHECK(cudaFree(d_totalSuspended));
    return stats;
}

} // namespace erosion::cuda
