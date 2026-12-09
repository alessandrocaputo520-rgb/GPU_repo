#pragma once

#include "common/erosion_params.h"
#include "common/metrics.h"

namespace erosion::cpu {

ErosionRunStats runErosionCpuSequential(float* heightmap,
                                         const SimParams& params,
                                         float* waterMap = nullptr);

ErosionRunStats runErosionCpuOpenMP(float* heightmap,
                                    const SimParams& params,
                                    float* waterMap = nullptr);

} // namespace erosion::cpu
