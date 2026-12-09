#pragma once

#include <cuda_runtime.h>
#include "common/erosion_params.h"
#include "common/metrics.h"

namespace erosion::cuda {

// Genera una heightmap N x N su GPU tramite fBm multi-ottava.
// Ritorna il tempo di esecuzione puro del kernel in millisecondi (via cudaEvent_t).
float generateTerrainFbmGPU(float* d_heightmap, const FbmParams& params, cudaStream_t stream = nullptr);

// Esegue l'erosione idraulica su GPU (Tier 2: Global Memory + atomicAdd + cuRAND/PCG).
// Se d_waterMap != nullptr accumula il passaggio idrico per la visualizzazione nello shader.
ErosionRunStats runErosionGpuNaive(float* d_heightmap,
                                   const SimParams& params,
                                   float* d_waterMap = nullptr,
                                   cudaStream_t stream = nullptr);

// Aggiorna in zero-copy il VBO OpenGL mappato in VRAM (posizioni Y, normali e campo water).
// Ritorna il tempo di esecuzione puro in millisecondi (via cudaEvent_t).
float updateTerrainMeshFromHeightmap(cudaGraphicsResource_t vboResource,
                                     const float* d_heightmap,
                                     int gridSize,
                                     float worldSize,
                                     const float* d_waterMap = nullptr,
                                     cudaStream_t stream = nullptr);

// Applica un decadimento esponenziale alla mappa d'acqua (d_waterMap[i] *= decayFactor).
void decayWaterMapGPU(float* d_waterMap,
                      int gridSize,
                      float decayFactor,
                      cudaStream_t stream = nullptr);

} // namespace erosion::cuda
