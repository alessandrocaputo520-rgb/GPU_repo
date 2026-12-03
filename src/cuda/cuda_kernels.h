#pragma once

#include <cuda_runtime.h>
#include "common/erosion_params.h"

namespace erosion::cuda {

// Genera una heightmap N x N su GPU tramite fBm multi-ottava.
// Ritorna il tempo di esecuzione puro del kernel in millisecondi (via cudaEvent_t).
float generateTerrainFbmGPU(float* d_heightmap, const FbmParams& params, cudaStream_t stream = nullptr);

// Aggiorna in zero-copy il VBO OpenGL mappato in VRAM (posizioni Y e normali alle differenze finite).
// Ritorna il tempo di esecuzione puro in millisecondi (via cudaEvent_t).
float updateTerrainMeshFromHeightmap(cudaGraphicsResource_t vboResource,
                                     const float* d_heightmap,
                                     int gridSize,
                                     float worldSize,
                                     cudaStream_t stream = nullptr);

} // namespace erosion::cuda
