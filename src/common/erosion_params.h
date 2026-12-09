#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>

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

enum class TerrainPreset : int {
    SmoothHills = 0,
    AlpineRidges = 1,
    CanyonBasin = 2,
    VolcanicCrater = 3
};

enum class WaterSpawnMode : int {
    UniformRain = 0,
    FixedSources = 1
};

inline constexpr int kMaxWaterSources = 8;

struct WaterSource {
    float normX = 0.5f;   // [0, 1] coordinata normalizzata su griglia
    float normY = 0.5f;   // [0, 1] coordinata normalizzata su griglia
    float radius = 0.020f; // raggio di dispersione rispetto a gridSize
};

inline const char* terrainPresetName(TerrainPreset preset) {
    switch (preset) {
        case TerrainPreset::SmoothHills:    return "Smooth Hills";
        case TerrainPreset::AlpineRidges:   return "Alpine Ridges";
        case TerrainPreset::CanyonBasin:    return "Canyon Basin";
        case TerrainPreset::VolcanicCrater: return "Volcanic Crater";
        default:                            return "Unknown";
    }
}

struct FbmParams {
    TerrainPreset preset = TerrainPreset::AlpineRidges;
    int gridSize = 1024;          // 1024, 2048 o 4096 (headless HPC)
    float worldSize = 1024.0f;    // Scalato a static_cast<float>(gridSize) per cellSize costante
    float amplitude = 210.0f;     // Scala verticale (Y) massima indicativa
    float frequency = 0.0028f;    // Frequenza base in coordinate world
    float lacunarity = 2.08f;     // Moltiplicatore frequenza per ottava
    float gain = 0.50f;           // Attenuazione ampiezza per ottava
    float ridgeWeight = 0.72f;    // Miscela tra fBm standard e ridged multifractal
    int octaves = 6;              // Numero di ottave fBm
    uint32_t seed = 1337u;        // Seed deterministico
};

inline void syncWorldSizeToGrid(FbmParams& params) {
    params.worldSize = static_cast<float>(params.gridSize);
}

inline FbmParams makePresetFbmParams(TerrainPreset preset, int gridSize = 1024, uint32_t seed = 1337u) {
    FbmParams p;
    p.preset = preset;
    p.gridSize = gridSize;
    syncWorldSizeToGrid(p);
    p.seed = seed;

    switch (preset) {
        case TerrainPreset::SmoothHills:
            p.amplitude = 100.0f;
            p.frequency = 0.0020f;
            p.lacunarity = 2.00f;
            p.gain = 0.45f;
            p.ridgeWeight = 0.05f;
            p.octaves = 5;
            break;
        case TerrainPreset::AlpineRidges:
            p.amplitude = 210.0f;
            p.frequency = 0.0028f;
            p.lacunarity = 2.08f;
            p.gain = 0.50f;
            p.ridgeWeight = 0.72f;
            p.octaves = 6;
            break;
        case TerrainPreset::CanyonBasin:
            p.amplitude = 200.0f;
            p.frequency = 0.0024f;
            p.lacunarity = 2.05f;
            p.gain = 0.48f;
            p.ridgeWeight = 0.25f;
            p.octaves = 6;
            break;
        case TerrainPreset::VolcanicCrater:
            p.amplitude = (gridSize >= 4096) ? 320.0f : 260.0f;
            p.frequency = 0.0026f;
            p.lacunarity = 2.05f;
            p.gain = 0.50f;
            p.ridgeWeight = 0.45f;
            p.octaves = 6;
            break;
    }
    return p;
}

struct SimParams {
    int gridSize = 1024;
    int numDroplets = 250000;
    int maxSteps = 64;
    int brushRadius = 1;          // 1 -> 3x3, 2 -> 5x5
    float inertia = 0.05f;
    float gravity = 1.5f;
    float evapRate = 0.03f;
    float sedimentCapacityFactor = 1.5f;
    float minSlope = 0.005f;
    float erodeSpeed = 0.08f;
    float depositSpeed = 0.15f;
    float maxErodePerStep = 0.08f;
    float maxDropletSpeed = 4.0f;
    float initialWater = 1.0f;
    float initialSpeed = 1.0f;
    float minWater = 0.001f;
    uint32_t seed = 42u;
    // GPU Naive usa cuRAND di default per confrontare register pressure e occupancy
    // su Nsight Compute contro il PCG stateless di GPU Optimized; impostare a true
    // per forzare spawn deterministici PCG 1-a-1 nella validazione RMSE contro la CPU.
    bool useDeterministicPcgInNaive = false;

    WaterSpawnMode spawnMode = WaterSpawnMode::UniformRain;
    int numWaterSources = 4;
    WaterSource waterSources[kMaxWaterSources] = {
        {0.28f, 0.30f, 0.020f},
        {0.72f, 0.28f, 0.020f},
        {0.32f, 0.72f, 0.020f},
        {0.68f, 0.70f, 0.020f},
        {0.50f, 0.50f, 0.020f},
        {0.50f, 0.22f, 0.020f},
        {0.22f, 0.50f, 0.020f},
        {0.78f, 0.50f, 0.020f}
    };
};

struct BenchmarkConfig {
    const char* id;
    const char* label;
    TerrainPreset preset;
    int gridSize;
    int numDroplets;
    int maxSteps;
    BrushSize brushSize;
    bool headlessOnly;
};

inline constexpr int kNumBenchmarks = 6;

inline const BenchmarkConfig* getBenchmarkSuite() {
    static const BenchmarkConfig kSuite[kNumBenchmarks] = {
        {"BM-01", "Smooth Hills (1024x1024, 250k, 3x3)",
         TerrainPreset::SmoothHills, 1024, 250000, 64, BrushSize::Brush3x3, false},
        {"BM-02", "Alpine Ridges (1024x1024, 500k, 3x3)",
         TerrainPreset::AlpineRidges, 1024, 500000, 64, BrushSize::Brush3x3, false},
        {"BM-03", "Alpine Ridges (1024x1024, 500k, 5x5)",
         TerrainPreset::AlpineRidges, 1024, 500000, 64, BrushSize::Brush5x5, false},
        {"BM-04", "Canyon Basin (2048x2048, 1M, 3x3)",
         TerrainPreset::CanyonBasin, 2048, 1000000, 64, BrushSize::Brush3x3, false},
        {"BM-05", "Volcanic Crater (2048x2048, 1M, 5x5)",
         TerrainPreset::VolcanicCrater, 2048, 1000000, 64, BrushSize::Brush5x5, false},
        {"BM-06", "HPC Headless Scaling (4096x4096, 2M, 5x5)",
         TerrainPreset::VolcanicCrater, 4096, 2000000, 64, BrushSize::Brush5x5, true}
    };
    return kSuite;
}

inline const BenchmarkConfig* findBenchmarkById(const char* id) {
    if (!id) {
        return nullptr;
    }
    const BenchmarkConfig* suite = getBenchmarkSuite();
    for (int i = 0; i < kNumBenchmarks; ++i) {
        const char* a = suite[i].id;
        const char* b = id;
        bool match = true;
        while (*a != '\0' || *b != '\0') {
            if (std::tolower(static_cast<unsigned char>(*a)) !=
                std::tolower(static_cast<unsigned char>(*b))) {
                match = false;
                break;
            }
            ++a;
            ++b;
        }
        if (match) {
            return &suite[i];
        }
    }
    return nullptr;
}

inline FbmParams makeBenchmarkFbmParams(const BenchmarkConfig& bm, uint32_t seed = 1337u) {
    return makePresetFbmParams(bm.preset, bm.gridSize, seed);
}

inline SimParams makeBenchmarkSimParams(const BenchmarkConfig& bm) {
    SimParams sim;
    sim.gridSize = bm.gridSize;
    sim.numDroplets = bm.numDroplets;
    sim.maxSteps = bm.maxSteps;
    sim.brushRadius = static_cast<int>(bm.brushSize);
    return sim;
}

struct TerrainVertex {
    float px, py, pz;
    float nx, ny, nz;
    float water;
    float pad;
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
