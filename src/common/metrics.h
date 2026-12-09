#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <string>

namespace erosion {

struct ErosionRunStats {
    float elapsedMs = 0.0f;
    uint64_t totalSteps = 0;
    double totalSuspendedSediment = 0.0;

    double millionStepsPerSec() const {
        return (elapsedMs > 0.0f)
                   ? (static_cast<double>(totalSteps) / (static_cast<double>(elapsedMs) * 1e3))
                   : 0.0;
    }

    double nsPerDropletStep() const {
        return (totalSteps > 0)
                   ? (static_cast<double>(elapsedMs) * 1e6 / static_cast<double>(totalSteps))
                   : 0.0;
    }
};

struct AccuracyMetrics {
    double rmse = 0.0;
    double maxAbsError = 0.0;
    double initialMass = 0.0;
    double finalMass = 0.0;
    double suspendedSediment = 0.0;
    double absMassError = 0.0;
    double relMassError = 0.0;
    bool allFinite = true;
};

namespace metrics {

inline double computeTotalMass(const float* heightmap, size_t count) {
    double sum = 0.0;
    for (size_t i = 0; i < count; ++i) {
        sum += static_cast<double>(heightmap[i]);
    }
    return sum;
}

inline AccuracyMetrics computeValidationMetrics(const float* initialMap,
                                                const float* testMap,
                                                const float* refMap,
                                                size_t count,
                                                double suspendedSediment) {
    AccuracyMetrics m;
    m.suspendedSediment = suspendedSediment;

    double initSum = 0.0;
    double finalSum = 0.0;
    double sqDiffSum = 0.0;
    double maxErr = 0.0;

    for (size_t i = 0; i < count; ++i) {
        const float val = testMap[i];
        if (!std::isfinite(val)) {
            m.allFinite = false;
            return m;
        }
        initSum += static_cast<double>(initialMap[i]);
        finalSum += static_cast<double>(val);

        if (refMap != nullptr) {
            const double diff = std::abs(static_cast<double>(val) - static_cast<double>(refMap[i]));
            sqDiffSum += diff * diff;
            if (diff > maxErr) {
                maxErr = diff;
            }
        }
    }

    m.initialMass = initSum;
    m.finalMass = finalSum;
    m.absMassError = std::abs((finalSum + suspendedSediment) - initSum);
    m.relMassError = m.absMassError / std::max(std::abs(initSum), 1e-12);

    if (refMap != nullptr && count > 0) {
        m.rmse = std::sqrt(sqDiffSum / static_cast<double>(count));
        m.maxAbsError = maxErr;
    }
    return m;
}

struct BenchmarkCsvRow {
    std::string benchmarkId;
    std::string tierName;
    std::string presetName;
    int gridSize = 0;
    int numDroplets = 0;
    int brushDiameter = 0;
    int batchCount = 1;
    double elapsedMs = 0.0;
    uint64_t totalSteps = 0;
    double millionStepsPerSec = 0.0;
    double nsPerStep = 0.0;
    double speedupVsCpuSeq = 0.0;
    double speedupVsCpuOmp = 0.0;
    double rmse = 0.0;
    double relMassError = 0.0;
};

inline bool appendBenchmarkCsv(const std::string& path, const BenchmarkCsvRow& row) {
    bool writeHeader = false;
    {
        std::ifstream check(path, std::ios::binary | std::ios::ate);
        if (!check.is_open() || check.tellg() == 0) {
            writeHeader = true;
        }
    }

    std::ofstream out(path, std::ios::app);
    if (!out.is_open()) {
        return false;
    }

    if (writeHeader) {
        out << "benchmark_id,tier,preset,grid_size,num_droplets,brush_size,batch_count,"
               "elapsed_ms,total_steps,million_steps_per_sec,ns_per_step,"
               "speedup_vs_cpu_seq,speedup_vs_cpu_omp,rmse,rel_mass_error\n";
    }

    out << row.benchmarkId << ','
        << row.tierName << ','
        << row.presetName << ','
        << row.gridSize << ','
        << row.numDroplets << ','
        << row.brushDiameter << ','
        << row.batchCount << ','
        << std::fixed << std::setprecision(4) << row.elapsedMs << ','
        << row.totalSteps << ','
        << std::setprecision(4) << row.millionStepsPerSec << ','
        << std::setprecision(4) << row.nsPerStep << ','
        << std::setprecision(3) << row.speedupVsCpuSeq << ','
        << std::setprecision(3) << row.speedupVsCpuOmp << ','
        << std::scientific << std::setprecision(6) << row.rmse << ','
        << std::scientific << std::setprecision(6) << row.relMassError << '\n';

    return out.good();
}

} // namespace metrics
} // namespace erosion
