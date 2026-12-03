#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define HD_FUNC __host__ __device__
#else
#define HD_FUNC
#endif

namespace erosion {

enum class BrushSize : int {
    Brush3x3 = 1, // raggio = 1 (3x3)
    Brush5x5 = 2  // raggio = 2 (5x5)
};

enum class ErosionTier : int {
    CpuSequential = 0,
    CpuOpenMP = 1,
    GpuNaive = 2,
    GpuOptimized = 3
};

struct FbmParams {
    int gridSize = 1024;          // 1024 o 2048
    float worldSize = 1024.0f;    // Estensione XZ in world units
    float amplitude = 160.0f;     // Scala verticale (Y) massima indicativa
    float frequency = 0.0028f;    // Frequenza base in coordinate world
    float lacunarity = 2.05f;     // Moltiplicatore frequenza per ottava
    float gain = 0.48f;           // Attenuazione ampiezza per ottava
    float ridgeWeight = 0.30f;    // Miscela tra fBm standard e ridged multifractal
    int octaves = 6;              // Numero di ottave fBm
    uint32_t seed = 1337u;        // Seed deterministico
};

struct SimParams {
    int gridSize = 1024;
    int maxSteps = 64;
    int brushRadius = 1;          // 1 -> 3x3, 2 -> 5x5
    float inertia = 0.08f;
    float gravity = 4.0f;
    float evapRate = 0.02f;
    float sedimentCapacityFactor = 4.0f;
    float minSlope = 0.01f;
    float erodeSpeed = 0.30f;
    float depositSpeed = 0.30f;
    float initialWater = 1.0f;
    float initialSpeed = 1.0f;
    float minWater = 0.001f;
    uint32_t seed = 42u;
};

struct TerrainVertex {
    float px, py, pz;
    float nx, ny, nz;
};

// Stateless PCG hash (condiviso tra CPU e GPU per spawn deterministici).
HD_FUNC inline uint32_t pcg_hash(uint32_t input) {
    uint32_t state = input * 747796405u + 2891336453u;
    uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

HD_FUNC inline float uint_to_float01(uint32_t x) {
    // 24-bit mantissa uniformity in [0, 1)
    return static_cast<float>(x >> 8u) * (1.0f / 16777216.0f);
}

HD_FUNC inline float pcg_rand01(uint32_t& state) {
    state = pcg_hash(state);
    return uint_to_float01(state);
}

// Calcola i pesi radiali normalizzati per un brush (2*radius+1)x(2*radius+1),
// utilizzabile sia su CPU sia per il caricamento in __constant__ memory su GPU.
inline void computeRadialBrushWeights(int radius, float* outWeights) {
    const int diameter = 2 * radius + 1;
    double sum = 0.0;
    for (int dy = -radius; dy <= radius; ++dy) {
        for (int dx = -radius; dx <= radius; ++dx) {
            const double dist = std::sqrt(static_cast<double>(dx * dx + dy * dy));
            const double w = std::max(0.0, static_cast<double>(radius + 1) - dist);
            const int idx = (dy + radius) * diameter + (dx + radius);
            outWeights[idx] = static_cast<float>(w);
            sum += w;
        }
    }
    if (sum > 0.0) {
        const int count = diameter * diameter;
        for (int i = 0; i < count; ++i) {
            outWeights[i] = static_cast<float>(static_cast<double>(outWeights[i]) / sum);
        }
    }
}

} // namespace erosion

#undef HD_FUNC
