#include <cuda_runtime.h>
#include <curand.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "common/erosion_params.h"
#include "cuda/cuda_kernels.h"
#include "cuda/cuda_utils.cuh"

namespace {

struct HeightmapStats {
    float minH = 0.0f;
    float maxH = 0.0f;
    double meanH = 0.0;
    bool allFinite = true;
};

void printEnvironmentSummary() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    int driverVer = 0;
    int runtimeVer = 0;
    CUDA_CHECK(cudaDriverGetVersion(&driverVer));
    CUDA_CHECK(cudaRuntimeGetVersion(&runtimeVer));

    int curandVer = 0;
    const curandStatus_t curandStatus = curandGetVersion(&curandVer);
    if (curandStatus != CURAND_STATUS_SUCCESS) {
        std::fprintf(stderr, "[cuRAND ERROR] curandGetVersion failed with status %d\n",
                     static_cast<int>(curandStatus));
        std::exit(EXIT_FAILURE);
    }

    const size_t vramMb = prop.totalGlobalMem / (1024ull * 1024ull);

    std::printf("=== Headless HPC Environment ===\n");
    std::printf("CUDA Device   : %s (sm_%d%d, %zu MB VRAM)\n",
                prop.name, prop.major, prop.minor, vramMb);
    std::printf("CUDA Drv / RT : %d / %d\n", driverVer, runtimeVer);
    std::printf("cuRAND Version: %d\n", curandVer);
#ifdef _OPENMP
    std::printf("OpenMP Threads: %d\n", omp_get_max_threads());
#else
    std::printf("OpenMP Threads: disabled\n");
#endif
}

void printBenchmarkList() {
    const erosion::BenchmarkConfig* suite = erosion::getBenchmarkSuite();
    std::printf("\n=== Standardized Benchmark Suite (BM-01 .. BM-06) ===\n");
    std::printf("%-6s | %-16s | %-9s | %-9s | %-8s | %-5s | %-5s | %s\n",
                "ID", "Preset", "Grid", "WorldSize", "Droplets", "Steps", "Brush", "Mode");
    std::printf("-------+------------------+-----------+-----------+----------+-------+-------+--------------\n");
    for (int i = 0; i < erosion::kNumBenchmarks; ++i) {
        const auto& bm = suite[i];
        const int brushDiam = 2 * static_cast<int>(bm.brushSize) + 1;
        std::printf("%-6s | %-16s | %4dx%-4d | %9.0f | %8d | %5d | %dx%d   | %s\n",
                    bm.id,
                    erosion::terrainPresetName(bm.preset),
                    bm.gridSize, bm.gridSize,
                    static_cast<double>(bm.gridSize),
                    bm.numDroplets,
                    bm.maxSteps,
                    brushDiam, brushDiam,
                    bm.headlessOnly ? "Headless HPC" : "GUI + Headless");
    }
}

HeightmapStats evaluateHeightmap(const float* d_heightmap, int gridSize, std::vector<float>& hostBuf) {
    const size_t total = static_cast<size_t>(gridSize) * static_cast<size_t>(gridSize);
    hostBuf.resize(total);
    CUDA_CHECK(cudaMemcpy(hostBuf.data(), d_heightmap, total * sizeof(float), cudaMemcpyDeviceToHost));

    HeightmapStats stats;
    stats.minH = hostBuf[0];
    stats.maxH = hostBuf[0];
    double sum = 0.0;

    for (size_t i = 0; i < total; ++i) {
        const float h = hostBuf[i];
        if (!std::isfinite(h)) {
            stats.allFinite = false;
            break;
        }
        if (h < stats.minH) stats.minH = h;
        if (h > stats.maxH) stats.maxH = h;
        sum += static_cast<double>(h);
    }
    stats.meanH = sum / static_cast<double>(total);
    return stats;
}

bool runSingleBenchmark(const erosion::BenchmarkConfig& bm,
                        float*& d_heightmap,
                        int& allocatedGridSize,
                        std::vector<float>& hostBuf) {
    if (allocatedGridSize != bm.gridSize) {
        if (d_heightmap != nullptr) {
            CUDA_CHECK(cudaFree(d_heightmap));
            d_heightmap = nullptr;
        }
        const size_t bytes = static_cast<size_t>(bm.gridSize) *
                             static_cast<size_t>(bm.gridSize) * sizeof(float);
        CUDA_CHECK(cudaMalloc(&d_heightmap, bytes));
        allocatedGridSize = bm.gridSize;
    }

    const erosion::FbmParams fbm = erosion::makeBenchmarkFbmParams(bm);
    const erosion::SimParams sim = erosion::makeBenchmarkSimParams(bm);
    const float fbmMs = erosion::cuda::generateTerrainFbmGPU(d_heightmap, fbm);
    const HeightmapStats stats = evaluateHeightmap(d_heightmap, bm.gridSize, hostBuf);

    const int brushDiam = 2 * sim.brushRadius + 1;
    std::printf("[%s] %-16s | %4dx%-4d (world=%.0f) | droplets=%7d (%d steps, %dx%d) | fBm=%.3f ms | H[min=%.2f, max=%.2f, mean=%.2f] | finite=%s\n",
                bm.id,
                erosion::terrainPresetName(bm.preset),
                bm.gridSize, bm.gridSize,
                fbm.worldSize,
                sim.numDroplets,
                sim.maxSteps,
                brushDiam, brushDiam,
                fbmMs,
                stats.minH, stats.maxH, stats.meanH,
                stats.allFinite ? "yes" : "NO");

    return stats.allFinite && (stats.maxH > stats.minH);
}

void printUsage(const char* exeName) {
    std::printf("Usage: %s [--check | --list | --benchmark <BM-01..BM-06>]\n", exeName);
}

} // namespace

int main(int argc, char** argv) {
    bool listOnly = false;
    bool runCheck = (argc <= 1);
    const char* benchmarkId = nullptr;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--list") == 0) {
            listOnly = true;
            runCheck = false;
        } else if (std::strcmp(argv[i], "--check") == 0) {
            runCheck = true;
        } else if (std::strcmp(argv[i], "--benchmark") == 0 && i + 1 < argc) {
            benchmarkId = argv[++i];
            runCheck = false;
        } else if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            printUsage(argv[0]);
            return EXIT_SUCCESS;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", argv[i]);
            printUsage(argv[0]);
            return EXIT_FAILURE;
        }
    }

    CUDA_CHECK(cudaSetDevice(0));
    printEnvironmentSummary();

    if (listOnly) {
        printBenchmarkList();
        return EXIT_SUCCESS;
    }

    float* d_heightmap = nullptr;
    int allocatedGridSize = 0;
    std::vector<float> hostBuf;
    bool ok = true;

    if (benchmarkId != nullptr) {
        const erosion::BenchmarkConfig* bm = erosion::findBenchmarkById(benchmarkId);
        if (!bm) {
            std::fprintf(stderr, "Unknown benchmark ID: %s\n", benchmarkId);
            printBenchmarkList();
            return EXIT_FAILURE;
        }
        std::printf("\n=== Headless Benchmark Run (%s) ===\n", bm->id);
        ok = runSingleBenchmark(*bm, d_heightmap, allocatedGridSize, hostBuf);
    } else if (runCheck) {
        std::printf("\n=== Headless Step 1 Verification (BM-01 .. BM-06) ===\n");
        const erosion::BenchmarkConfig* suite = erosion::getBenchmarkSuite();
        for (int i = 0; i < erosion::kNumBenchmarks; ++i) {
            if (!runSingleBenchmark(suite[i], d_heightmap, allocatedGridSize, hostBuf)) {
                ok = false;
            }
        }
        std::printf("Headless Step 1 Verification: %s\n", ok ? "PASSED" : "FAILED");
    }

    if (d_heightmap != nullptr) {
        CUDA_CHECK(cudaFree(d_heightmap));
        d_heightmap = nullptr;
    }

    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
