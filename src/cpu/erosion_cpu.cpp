#include "cpu/erosion_cpu.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

constexpr float kTwoPi = 6.28318530717958647692f;

template <bool UseAtomic>
inline void addHeight(float& cell, float delta) {
    if constexpr (UseAtomic) {
#ifdef _OPENMP
        #pragma omp atomic
        cell += delta;
#else
        cell += delta;
#endif
    } else {
        cell += delta;
    }
}

struct HeightAndGrad {
    float height;
    float gradX;
    float gradY;
};

inline HeightAndGrad sampleHeightAndGrad(const float* heightmap, int gridSize, float posX, float posY) {
    const int cellX = static_cast<int>(posX);
    const int cellY = static_cast<int>(posY);
    const float u = posX - static_cast<float>(cellX);
    const float v = posY - static_cast<float>(cellY);

    const int row0 = cellY * gridSize;
    const int row1 = row0 + gridSize;

    const float h00 = heightmap[row0 + cellX];
    const float h10 = heightmap[row0 + cellX + 1];
    const float h01 = heightmap[row1 + cellX];
    const float h11 = heightmap[row1 + cellX + 1];

    HeightAndGrad out;
    out.gradX = (h10 - h00) * (1.0f - v) + (h11 - h01) * v;
    out.gradY = (h01 - h00) * (1.0f - u) + (h11 - h10) * u;
    out.height = h00 * (1.0f - u) * (1.0f - v) +
                 h10 * u * (1.0f - v) +
                 h01 * (1.0f - u) * v +
                 h11 * u * v;
    return out;
}

inline float sampleHeightBilinear(const float* heightmap, int gridSize, float posX, float posY) {
    const int cellX = static_cast<int>(posX);
    const int cellY = static_cast<int>(posY);
    const float u = posX - static_cast<float>(cellX);
    const float v = posY - static_cast<float>(cellY);

    const int row0 = cellY * gridSize;
    const int row1 = row0 + gridSize;

    const float h00 = heightmap[row0 + cellX];
    const float h10 = heightmap[row0 + cellX + 1];
    const float h01 = heightmap[row1 + cellX];
    const float h11 = heightmap[row1 + cellX + 1];

    return h00 * (1.0f - u) * (1.0f - v) +
           h10 * u * (1.0f - v) +
           h01 * (1.0f - u) * v +
           h11 * u * v;
}

template <bool UseAtomic>
void simulateDroplet(int dropletId,
                     float* heightmap,
                     float* waterMap,
                     const erosion::SimParams& params,
                     int radius,
                     const float* brushWeights,
                     long long& outSteps,
                     double& outSediment) {
    const int N = params.gridSize;
    const int maxValid = N - 1 - radius;
    const float span = static_cast<float>(maxValid - radius);

    // Stage 1: Spawn deterministico tramite PCG hash condiviso con GPU
    uint32_t rng = erosion::pcg_hash(
        static_cast<uint32_t>(dropletId) ^ (params.seed * 747796405u + 2891336453u));
    float posX = 0.0f;
    float posY = 0.0f;
    if (params.spawnMode == erosion::WaterSpawnMode::FixedSources) {
        const int srcCount = std::clamp(params.numWaterSources, 1, erosion::kMaxWaterSources);
        const auto& src = params.waterSources[dropletId % srcCount];
        const float cx = src.normX * static_cast<float>(N - 1);
        const float cy = src.normY * static_cast<float>(N - 1);
        const float maxR = src.radius * static_cast<float>(N - 1);
        const float angle = kTwoPi * erosion::pcg_rand01(rng);
        const float dist = std::sqrt(erosion::pcg_rand01(rng)) * maxR;
        const float minBound = static_cast<float>(radius);
        const float maxBound = static_cast<float>(maxValid) - 1e-4f;
        posX = std::clamp(cx + std::cos(angle) * dist, minBound, maxBound);
        posY = std::clamp(cy + std::sin(angle) * dist, minBound, maxBound);
    } else {
        posX = static_cast<float>(radius) + erosion::pcg_rand01(rng) * span;
        posY = static_cast<float>(radius) + erosion::pcg_rand01(rng) * span;
    }

    float dirX = 0.0f;
    float dirY = 0.0f;
    float speed = params.initialSpeed;
    float water = params.initialWater;
    float sediment = 0.0f;

    const int diameter = 2 * radius + 1;
    long long stepsExecuted = 0;

    for (int step = 0; step < params.maxSteps; ++step) {
        const int cellX = static_cast<int>(posX);
        const int cellY = static_cast<int>(posY);
        if (cellX < radius || cellX >= maxValid || cellY < radius || cellY >= maxValid) {
            break;
        }

        if (waterMap != nullptr) {
            addHeight<UseAtomic>(waterMap[cellY * N + cellX], water * 0.08f);
        }

        const float cellOffsetX = posX - static_cast<float>(cellX);
        const float cellOffsetY = posY - static_cast<float>(cellY);

        // Stage 1b: Slope Lookup bilineare
        const HeightAndGrad hg = sampleHeightAndGrad(heightmap, N, posX, posY);

        // Stage 2: Advection & Evaporation
        dirX = dirX * params.inertia - hg.gradX * (1.0f - params.inertia);
        dirY = dirY * params.inertia - hg.gradY * (1.0f - params.inertia);

        const float len = std::sqrt(dirX * dirX + dirY * dirY);
        if (len > 1e-6f) {
            const float invLen = 1.0f / len;
            dirX *= invLen;
            dirY *= invLen;
        } else {
            const float angle = kTwoPi * erosion::pcg_rand01(rng);
            dirX = std::cos(angle);
            dirY = std::sin(angle);
        }

        const float newPosX = posX + dirX;
        const float newPosY = posY + dirY;
        const int newCellX = static_cast<int>(newPosX);
        const int newCellY = static_cast<int>(newPosY);
        if (newCellX < radius || newCellX >= maxValid || newCellY < radius || newCellY >= maxValid) {
            break;
        }

        const float newHeight = sampleHeightBilinear(heightmap, N, newPosX, newPosY);
        const float deltaH = newHeight - hg.height;
        const float capacity = std::max(-deltaH, params.minSlope) * speed * water * params.sedimentCapacityFactor;

        // Stage 3: Erosion & Deposition
        if (sediment > capacity || deltaH > 0.0f) {
            float amountToDeposit = (deltaH > 0.0f)
                                        ? std::min(deltaH, sediment)
                                        : (sediment - capacity) * params.depositSpeed;
            amountToDeposit = std::max(0.0f, std::min(amountToDeposit, sediment));
            sediment -= amountToDeposit;

            const float w00 = (1.0f - cellOffsetX) * (1.0f - cellOffsetY);
            const float w10 = cellOffsetX * (1.0f - cellOffsetY);
            const float w01 = (1.0f - cellOffsetX) * cellOffsetY;
            const float w11 = cellOffsetX * cellOffsetY;

            const int row0 = cellY * N;
            const int row1 = row0 + N;
            addHeight<UseAtomic>(heightmap[row0 + cellX],     amountToDeposit * w00);
            addHeight<UseAtomic>(heightmap[row0 + cellX + 1], amountToDeposit * w10);
            addHeight<UseAtomic>(heightmap[row1 + cellX],     amountToDeposit * w01);
            addHeight<UseAtomic>(heightmap[row1 + cellX + 1], amountToDeposit * w11);
        } else {
            float amountToErode = std::min((capacity - sediment) * params.erodeSpeed, -deltaH);
            amountToErode = std::clamp(amountToErode, 0.0f, params.maxErodePerStep);

            float actualEroded = 0.0f;
            for (int dy = -radius; dy <= radius; ++dy) {
                const int row = (cellY + dy) * N;
                const int brushRow = (dy + radius) * diameter;
                for (int dx = -radius; dx <= radius; ++dx) {
                    const int idx = row + cellX + dx;
                    const float cellH = heightmap[idx];
                    const float delta = std::min(amountToErode * brushWeights[brushRow + (dx + radius)],
                                                 std::max(0.0f, cellH));
                    if (delta > 0.0f) {
                        addHeight<UseAtomic>(heightmap[idx], -delta);
                        actualEroded += delta;
                    }
                }
            }
            sediment += actualEroded;
        }

        speed = std::min(std::sqrt(std::max(0.0f, speed * speed + (-deltaH) * params.gravity)),
                         params.maxDropletSpeed);
        water *= (1.0f - params.evapRate);
        posX = newPosX;
        posY = newPosY;
        ++stepsExecuted;

        if (water < params.minWater) {
            break;
        }
    }

    outSteps = stepsExecuted;
    outSediment = static_cast<double>(sediment);
}

template <bool UseOpenMP>
erosion::ErosionRunStats runErosionCpuImpl(float* heightmap,
                                           const erosion::SimParams& params,
                                           float* waterMap) {
    erosion::ErosionRunStats stats;
    const int radius = std::clamp(params.brushRadius, 1, 2);
    if (!heightmap || params.numDroplets <= 0 || params.gridSize <= 2 * radius + 2) {
        return stats;
    }

    float brushWeights[25] = {};
    erosion::computeRadialBrushWeights(radius, brushWeights);

    long long totalStepsSigned = 0;
    double totalSuspended = 0.0;

    const auto t0 = std::chrono::high_resolution_clock::now();

    if constexpr (UseOpenMP) {
#ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic, 1024) reduction(+ : totalStepsSigned, totalSuspended)
#endif
        for (int i = 0; i < params.numDroplets; ++i) {
            long long s = 0;
            double sed = 0.0;
            simulateDroplet<true>(i, heightmap, waterMap, params, radius, brushWeights, s, sed);
            totalStepsSigned += s;
            totalSuspended += sed;
        }
    } else {
        for (int i = 0; i < params.numDroplets; ++i) {
            long long s = 0;
            double sed = 0.0;
            simulateDroplet<false>(i, heightmap, waterMap, params, radius, brushWeights, s, sed);
            totalStepsSigned += s;
            totalSuspended += sed;
        }
    }

    const auto t1 = std::chrono::high_resolution_clock::now();
    stats.elapsedMs = std::chrono::duration<float, std::milli>(t1 - t0).count();
    stats.totalSteps = static_cast<uint64_t>(totalStepsSigned);
    stats.totalSuspendedSediment = totalSuspended;
    return stats;
}

} // namespace

namespace erosion::cpu {

ErosionRunStats runErosionCpuSequential(float* heightmap, const SimParams& params, float* waterMap) {
    return runErosionCpuImpl<false>(heightmap, params, waterMap);
}

ErosionRunStats runErosionCpuOpenMP(float* heightmap, const SimParams& params, float* waterMap) {
    return runErosionCpuImpl<true>(heightmap, params, waterMap);
}

} // namespace erosion::cpu
