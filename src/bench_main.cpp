#include <cuda_runtime.h>
#include <curand.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "common/erosion_params.h"
#include "common/metrics.h"
#include "cpu/erosion_cpu.h"
#include "cuda/cuda_kernels.h"
#include "cuda/cuda_utils.cuh"

namespace {

constexpr double kMaxRelMassError = 1e-4;

struct HeightmapStats {
    float minH = 0.0f;
    float maxH = 0.0f;
    double meanH = 0.0;
    bool allFinite = true;
};

struct HeadlessDeviceBuffers {
    float* d_initial = nullptr;
    float* d_work = nullptr;
    int allocatedGridSize = 0;

    void ensureAllocated(int gridSize) {
        if (allocatedGridSize == gridSize) {
            return;
        }
        cleanup();
        const size_t bytes = static_cast<size_t>(gridSize) *
                             static_cast<size_t>(gridSize) * sizeof(float);
        CUDA_CHECK(cudaMalloc(&d_initial, bytes));
        CUDA_CHECK(cudaMalloc(&d_work, bytes));
        allocatedGridSize = gridSize;
    }

    void generateBaseTerrain(const erosion::FbmParams& fbm, float* outFbmMs = nullptr) {
        ensureAllocated(fbm.gridSize);
        const float ms = erosion::cuda::generateTerrainFbmGPU(d_initial, fbm);
        const size_t bytes = static_cast<size_t>(fbm.gridSize) *
                             static_cast<size_t>(fbm.gridSize) * sizeof(float);
        CUDA_CHECK(cudaMemcpy(d_work, d_initial, bytes, cudaMemcpyDeviceToDevice));
        if (outFbmMs) {
            *outFbmMs = ms;
        }
    }

    void resetWorkFromInitial() {
        if (allocatedGridSize <= 0) {
            return;
        }
        const size_t bytes = static_cast<size_t>(allocatedGridSize) *
                             static_cast<size_t>(allocatedGridSize) * sizeof(float);
        CUDA_CHECK(cudaMemcpy(d_work, d_initial, bytes, cudaMemcpyDeviceToDevice));
    }

    void cleanup() {
        if (d_work != nullptr) {
            CUDA_CHECK(cudaFree(d_work));
            d_work = nullptr;
        }
        if (d_initial != nullptr) {
            CUDA_CHECK(cudaFree(d_initial));
            d_initial = nullptr;
        }
        allocatedGridSize = 0;
    }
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

bool checkTerrainGeneration(const erosion::BenchmarkConfig& bm,
                            HeadlessDeviceBuffers& bufs,
                            std::vector<float>& hostBuf) {
    const erosion::FbmParams fbm = erosion::makeBenchmarkFbmParams(bm);
    const erosion::SimParams sim = erosion::makeBenchmarkSimParams(bm);
    float fbmMs = 0.0f;
    bufs.generateBaseTerrain(fbm, &fbmMs);
    const HeightmapStats stats = evaluateHeightmap(bufs.d_initial, bm.gridSize, hostBuf);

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

enum class BenchTierChoice {
    All,
    CpuSeq,
    CpuOmp,
    GpuNaiveCurand,
    GpuNaivePcg
};

bool parseTierChoice(const char* arg, BenchTierChoice& out) {
    if (!arg) return false;
    if (std::strcmp(arg, "all") == 0)           { out = BenchTierChoice::All; return true; }
    if (std::strcmp(arg, "cpu_seq") == 0)       { out = BenchTierChoice::CpuSeq; return true; }
    if (std::strcmp(arg, "cpu_omp") == 0)       { out = BenchTierChoice::CpuOmp; return true; }
    if (std::strcmp(arg, "gpu_naive") == 0)     { out = BenchTierChoice::GpuNaiveCurand; return true; }
    if (std::strcmp(arg, "gpu_naive_pcg") == 0) { out = BenchTierChoice::GpuNaivePcg; return true; }
    return false;
}

bool runTierBenchmark(const erosion::BenchmarkConfig& bm,
                      BenchTierChoice tierChoice,
                      int dropletsOverride,
                      HeadlessDeviceBuffers& bufs) {
    const erosion::FbmParams fbm = erosion::makeBenchmarkFbmParams(bm);
    erosion::SimParams sim = erosion::makeBenchmarkSimParams(bm);
    if (dropletsOverride > 0) {
        sim.numDroplets = dropletsOverride;
    }

    float fbmMs = 0.0f;
    bufs.generateBaseTerrain(fbm, &fbmMs);

    const size_t total = static_cast<size_t>(bm.gridSize) * static_cast<size_t>(bm.gridSize);
    const size_t bytes = total * sizeof(float);

    std::vector<float> initialHost(total);
    CUDA_CHECK(cudaMemcpy(initialHost.data(), bufs.d_initial, bytes, cudaMemcpyDeviceToHost));
    double initMeanH = 0.0;
    for (size_t i = 0; i < total; ++i) {
        initMeanH += static_cast<double>(initialHost[i]);
    }
    initMeanH /= static_cast<double>(total);

    auto computeHeightBounds = [](const std::vector<float>& buf, float& outMin, float& outMax, double& outMean) {
        outMin = buf[0];
        outMax = buf[0];
        double sum = 0.0;
        for (float h : buf) {
            if (h < outMin) outMin = h;
            if (h > outMax) outMax = h;
            sum += static_cast<double>(h);
        }
        outMean = sum / static_cast<double>(buf.size());
    };

    std::vector<float> cpuSeqRef;
    erosion::ErosionRunStats cpuSeqStats{};
    erosion::ErosionRunStats cpuOmpStats{};
    bool ok = true;

    const bool runCpuSeq = (tierChoice == BenchTierChoice::All || tierChoice == BenchTierChoice::CpuSeq);
    const bool runCpuOmp = (tierChoice == BenchTierChoice::All || tierChoice == BenchTierChoice::CpuOmp);
    const bool runGpuPcg = (tierChoice == BenchTierChoice::All || tierChoice == BenchTierChoice::GpuNaivePcg);
    const bool runGpuCurand = (tierChoice == BenchTierChoice::All || tierChoice == BenchTierChoice::GpuNaiveCurand);

    if (runCpuSeq) {
        cpuSeqRef = initialHost;
        cpuSeqStats = erosion::cpu::runErosionCpuSequential(cpuSeqRef.data(), sim);
        const auto m = erosion::metrics::computeValidationMetrics(
            initialHost.data(), cpuSeqRef.data(), nullptr, total, cpuSeqStats.totalSuspendedSediment);
        const bool pass = m.allFinite && (cpuSeqStats.totalSteps > 0) && (m.relMassError < kMaxRelMassError);
        std::printf("  %-18s | %8.3f ms | %10llu steps | %6.2f Msteps/s | %6.2f ns/step | relMassErr=%.2e | finite=%s\n",
                    "CPU Sequential",
                    cpuSeqStats.elapsedMs,
                    static_cast<unsigned long long>(cpuSeqStats.totalSteps),
                    cpuSeqStats.millionStepsPerSec(),
                    cpuSeqStats.nsPerDropletStep(),
                    m.relMassError,
                    m.allFinite ? "yes" : "NO");
        ok &= pass;
    }

    if (runCpuOmp) {
        std::vector<float> hostMap = initialHost;
        cpuOmpStats = erosion::cpu::runErosionCpuOpenMP(hostMap.data(), sim);
        const float* refPtr = cpuSeqRef.empty() ? nullptr : cpuSeqRef.data();
        const auto m = erosion::metrics::computeValidationMetrics(
            initialHost.data(), hostMap.data(), refPtr, total, cpuOmpStats.totalSuspendedSediment);
        const double spSeq = (cpuSeqStats.elapsedMs > 0.0f && cpuOmpStats.elapsedMs > 0.0f)
                                 ? (cpuSeqStats.elapsedMs / cpuOmpStats.elapsedMs)
                                 : 0.0;
        const bool pass = m.allFinite && (cpuOmpStats.totalSteps > 0) && (m.relMassError < kMaxRelMassError);
        std::printf("  %-18s | %8.3f ms | %10llu steps | %6.2f Msteps/s | %6.2f ns/step | spSeq=%5.2fx | rmse=%.4e | relMassErr=%.2e\n",
                    "CPU OpenMP",
                    cpuOmpStats.elapsedMs,
                    static_cast<unsigned long long>(cpuOmpStats.totalSteps),
                    cpuOmpStats.millionStepsPerSec(),
                    cpuOmpStats.nsPerDropletStep(),
                    spSeq,
                    m.rmse,
                    m.relMassError);
        ok &= pass;
    }

    if (runGpuPcg) {
        bufs.resetWorkFromInitial();
        erosion::SimParams pcgSim = sim;
        pcgSim.useDeterministicPcgInNaive = true;
        const auto gpuStats = erosion::cuda::runErosionGpuNaive(bufs.d_work, pcgSim);

        std::vector<float> gpuHost(total);
        CUDA_CHECK(cudaMemcpy(gpuHost.data(), bufs.d_work, bytes, cudaMemcpyDeviceToHost));
        const float* refPtr = cpuSeqRef.empty() ? nullptr : cpuSeqRef.data();
        const auto m = erosion::metrics::computeValidationMetrics(
            initialHost.data(), gpuHost.data(), refPtr, total, gpuStats.totalSuspendedSediment);
        const double spSeq = (cpuSeqStats.elapsedMs > 0.0f && gpuStats.elapsedMs > 0.0f)
                                 ? (cpuSeqStats.elapsedMs / gpuStats.elapsedMs)
                                 : 0.0;
        const double spOmp = (cpuOmpStats.elapsedMs > 0.0f && gpuStats.elapsedMs > 0.0f)
                                 ? (cpuOmpStats.elapsedMs / gpuStats.elapsedMs)
                                 : 0.0;
        const bool pass = m.allFinite && (gpuStats.totalSteps > 0) && (m.relMassError < kMaxRelMassError);
        std::printf("  %-18s | %8.3f ms | %10llu steps | %6.2f Msteps/s | %6.2f ns/step | spSeq=%6.2fx | spOmp=%5.2fx | rmse=%.4e (max=%.4e) | relMassErr=%.2e\n",
                    "GPU Naive (PCG)",
                    gpuStats.elapsedMs,
                    static_cast<unsigned long long>(gpuStats.totalSteps),
                    gpuStats.millionStepsPerSec(),
                    gpuStats.nsPerDropletStep(),
                    spSeq,
                    spOmp,
                    m.rmse,
                    m.maxAbsError,
                    m.relMassError);
        ok &= pass;
    }

    if (runGpuCurand) {
        bufs.resetWorkFromInitial();
        erosion::SimParams curandSim = sim;
        curandSim.useDeterministicPcgInNaive = false;
        const auto gpuStats = erosion::cuda::runErosionGpuNaive(bufs.d_work, curandSim);

        std::vector<float> gpuHost(total);
        CUDA_CHECK(cudaMemcpy(gpuHost.data(), bufs.d_work, bytes, cudaMemcpyDeviceToHost));
        const auto m = erosion::metrics::computeValidationMetrics(
            initialHost.data(), gpuHost.data(), nullptr, total, gpuStats.totalSuspendedSediment);
        float postMin = 0.0f, postMax = 0.0f;
        double postMean = 0.0;
        computeHeightBounds(gpuHost, postMin, postMax, postMean);
        const double spSeq = (cpuSeqStats.elapsedMs > 0.0f && gpuStats.elapsedMs > 0.0f)
                                 ? (cpuSeqStats.elapsedMs / gpuStats.elapsedMs)
                                 : 0.0;
        const double spOmp = (cpuOmpStats.elapsedMs > 0.0f && gpuStats.elapsedMs > 0.0f)
                                 ? (cpuOmpStats.elapsedMs / gpuStats.elapsedMs)
                                 : 0.0;
        const bool heightStable = (postMin >= -1.0f) && (postMean > 0.5 * initMeanH);
        const bool pass = m.allFinite && (gpuStats.totalSteps > 0) &&
                          (m.relMassError < kMaxRelMassError) && heightStable;
        std::printf("  %-18s | %8.3f ms | %10llu steps | %6.2f Msteps/s | %6.2f ns/step | spSeq=%6.2fx | spOmp=%5.2fx | H[%.2f, %.2f, %.2f] | relMassErr=%.2e\n",
                    "GPU Naive (cuRAND)",
                    gpuStats.elapsedMs,
                    static_cast<unsigned long long>(gpuStats.totalSteps),
                    gpuStats.millionStepsPerSec(),
                    gpuStats.nsPerDropletStep(),
                    spSeq,
                    spOmp,
                    postMin, postMax, postMean,
                    m.relMassError);
        ok &= pass;
    }

    return ok;
}

bool runSanitizerSmoke(HeadlessDeviceBuffers& bufs) {
    std::printf("\n=== Step 2 compute-sanitizer Smoke Test ===\n");
    const erosion::BenchmarkConfig* bm1 = erosion::findBenchmarkById("BM-01");
    const erosion::BenchmarkConfig* bm3 = erosion::findBenchmarkById("BM-03");
    if (!bm1 || !bm3) {
        return false;
    }

    bool ok = true;
    std::printf("[Smoke BM-01: 1024x1024, 50k droplets, 3x3, cuRAND + PCG]\n");
    ok &= runTierBenchmark(*bm1, BenchTierChoice::GpuNaiveCurand, 50000, bufs);
    ok &= runTierBenchmark(*bm1, BenchTierChoice::GpuNaivePcg, 50000, bufs);

    std::printf("[Smoke BM-03: 1024x1024, 50k droplets, 5x5, cuRAND]\n");
    ok &= runTierBenchmark(*bm3, BenchTierChoice::GpuNaiveCurand, 50000, bufs);

    std::printf("[Smoke BM-01: 1024x1024, 50k droplets, 3x3, FixedSources + d_waterMap]\n");
    {
        const erosion::FbmParams fbm = erosion::makeBenchmarkFbmParams(*bm1);
        erosion::SimParams sim = erosion::makeBenchmarkSimParams(*bm1);
        sim.numDroplets = 50000;
        sim.spawnMode = erosion::WaterSpawnMode::FixedSources;
        bufs.generateBaseTerrain(fbm);

        const size_t total = static_cast<size_t>(bm1->gridSize) * static_cast<size_t>(bm1->gridSize);
        const size_t bytes = total * sizeof(float);
        float* d_waterMap = nullptr;
        CUDA_CHECK(cudaMalloc(&d_waterMap, bytes));
        CUDA_CHECK(cudaMemset(d_waterMap, 0, bytes));

        const auto stats = erosion::cuda::runErosionGpuNaive(bufs.d_work, sim, d_waterMap);
        std::vector<float> waterHost(total);
        CUDA_CHECK(cudaMemcpy(waterHost.data(), d_waterMap, bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(d_waterMap));

        float maxW = 0.0f;
        bool waterFinite = true;
        for (float w : waterHost) {
            if (!std::isfinite(w)) {
                waterFinite = false;
                break;
            }
            if (w > maxW) maxW = w;
        }
        std::printf("  %-18s | %8.3f ms | %10llu steps | maxWater=%.3f | finite=%s\n",
                    "FixedSources+Water",
                    stats.elapsedMs,
                    static_cast<unsigned long long>(stats.totalSteps),
                    maxW,
                    waterFinite ? "yes" : "NO");
        ok &= waterFinite && (stats.totalSteps > 0) && (maxW > 0.0f);
    }

    std::printf("Sanitizer Smoke Test: %s\n", ok ? "PASSED" : "FAILED");
    return ok;
}

void printUsage(const char* exeName) {
    std::printf("Usage: %s [--check | --list | --sanitizer-smoke | --benchmark <BM-01..BM-06> [--tier <all|cpu_seq|cpu_omp|gpu_naive|gpu_naive_pcg>] [--droplets <N>]]\n",
                exeName);
}

} // namespace

int main(int argc, char** argv) {
    bool listOnly = false;
    bool runCheck = (argc <= 1);
    bool sanitizerSmoke = false;
    const char* benchmarkId = nullptr;
    BenchTierChoice tierChoice = BenchTierChoice::All;
    int dropletsOverride = 0;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--list") == 0) {
            listOnly = true;
            runCheck = false;
        } else if (std::strcmp(argv[i], "--check") == 0) {
            runCheck = true;
        } else if (std::strcmp(argv[i], "--sanitizer-smoke") == 0) {
            sanitizerSmoke = true;
            runCheck = false;
        } else if (std::strcmp(argv[i], "--benchmark") == 0 && i + 1 < argc) {
            benchmarkId = argv[++i];
            runCheck = false;
        } else if (std::strcmp(argv[i], "--tier") == 0 && i + 1 < argc) {
            if (!parseTierChoice(argv[++i], tierChoice)) {
                std::fprintf(stderr, "Unknown tier '%s'\n", argv[i]);
                printUsage(argv[0]);
                return EXIT_FAILURE;
            }
        } else if (std::strcmp(argv[i], "--droplets") == 0 && i + 1 < argc) {
            dropletsOverride = std::atoi(argv[++i]);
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

    HeadlessDeviceBuffers bufs;
    std::vector<float> hostBuf;
    bool ok = true;

    if (sanitizerSmoke) {
        ok = runSanitizerSmoke(bufs);
    } else if (benchmarkId != nullptr) {
        const erosion::BenchmarkConfig* bm = erosion::findBenchmarkById(benchmarkId);
        if (!bm) {
            std::fprintf(stderr, "Unknown benchmark ID: %s\n", benchmarkId);
            printBenchmarkList();
            return EXIT_FAILURE;
        }
        std::printf("\n=== Headless Benchmark Run (%s: %s) ===\n", bm->id, bm->label);
        ok = runTierBenchmark(*bm, tierChoice, dropletsOverride, bufs);
    } else if (runCheck) {
        std::printf("\n=== Headless Step 1 Verification (BM-01 .. BM-06) ===\n");
        const erosion::BenchmarkConfig* suite = erosion::getBenchmarkSuite();
        for (int i = 0; i < erosion::kNumBenchmarks; ++i) {
            if (!checkTerrainGeneration(suite[i], bufs, hostBuf)) {
                ok = false;
            }
        }
        std::printf("Headless Step 1 Verification: %s\n", ok ? "PASSED" : "FAILED");

        std::printf("\n=== Headless Step 2 Verification (CPU Baseline + GPU Naive + Mass/RMSE) ===\n");
        std::printf("[Validation BM-01: Smooth Hills 1024x1024, 250k droplets, 3x3]\n");
        ok &= runTierBenchmark(suite[0], BenchTierChoice::All, 0, bufs);

        std::printf("[Stress BM-03: Alpine Ridges 1024x1024, 500k droplets, 5x5 (25 atomics/step)]\n");
        ok &= runTierBenchmark(suite[2], BenchTierChoice::GpuNaiveCurand, 0, bufs);

        std::printf("[Stress BM-05: Volcanic Crater 2048x2048, 1M droplets, 5x5]\n");
        ok &= runTierBenchmark(suite[4], BenchTierChoice::GpuNaiveCurand, 0, bufs);

        std::printf("[Stress BM-06: HPC Headless 4096x4096, 2M droplets, 5x5]\n");
        ok &= runTierBenchmark(suite[5], BenchTierChoice::GpuNaiveCurand, 0, bufs);

        std::printf("Headless Step 2 Verification: %s\n", ok ? "PASSED" : "FAILED");
    }

    bufs.cleanup();
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
