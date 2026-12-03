#include "cuda/cuda_kernels.h"
#include "cuda/cuda_utils.cuh"

#include <cmath>

namespace {

__global__ void updateTerrainMeshKernel(erosion::TerrainVertex* __restrict__ vertices,
                                        const float* __restrict__ d_heightmap,
                                        int gridSize,
                                        float worldSize) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= gridSize || y >= gridSize) {
        return;
    }

    const int idx = y * gridSize + x;
    const float h = d_heightmap[idx];

    const float invNMinus1 = 1.0f / static_cast<float>(gridSize - 1);
    const float cellSize = worldSize * invNMinus1;

    const float px = (static_cast<float>(x) * invNMinus1 - 0.5f) * worldSize;
    const float pz = (static_cast<float>(y) * invNMinus1 - 0.5f) * worldSize;

    // Differenze finite centrali con clamping ai bordi della griglia
    const int xm = (x > 0) ? (x - 1) : 0;
    const int xp = (x < gridSize - 1) ? (x + 1) : (gridSize - 1);
    const int ym = (y > 0) ? (y - 1) : 0;
    const int yp = (y < gridSize - 1) ? (y + 1) : (gridSize - 1);

    const float hL = d_heightmap[y * gridSize + xm];
    const float hR = d_heightmap[y * gridSize + xp];
    const float hD = d_heightmap[ym * gridSize + x];
    const float hU = d_heightmap[yp * gridSize + x];

    const float dx = static_cast<float>(xp - xm) * cellSize;
    const float dz = static_cast<float>(yp - ym) * cellSize;

    const float nxRaw = (hL - hR) / dx;
    const float nzRaw = (hD - hU) / dz;
    const float nyRaw = 1.0f;

    const float invLen = rsqrtf(nxRaw * nxRaw + nyRaw * nyRaw + nzRaw * nzRaw);

    erosion::TerrainVertex v;
    v.px = px;
    v.py = h;
    v.pz = pz;
    v.nx = nxRaw * invLen;
    v.ny = nyRaw * invLen;
    v.nz = nzRaw * invLen;
    vertices[idx] = v;
}

} // namespace

namespace erosion::cuda {

float updateTerrainMeshFromHeightmap(cudaGraphicsResource_t vboResource,
                                     const float* d_heightmap,
                                     int gridSize,
                                     float worldSize,
                                     cudaStream_t stream) {
    cudaEvent_t startEvent = nullptr;
    cudaEvent_t stopEvent = nullptr;
    CUDA_CHECK(cudaEventCreate(&startEvent));
    CUDA_CHECK(cudaEventCreate(&stopEvent));

    CUDA_CHECK(cudaEventRecord(startEvent, stream));

    CUDA_CHECK(cudaGraphicsMapResources(1, &vboResource, stream));

    TerrainVertex* d_vertices = nullptr;
    size_t numBytes = 0;
    CUDA_CHECK(cudaGraphicsResourceGetMappedPointer(reinterpret_cast<void**>(&d_vertices),
                                                  &numBytes,
                                                  vboResource));

    // Block 32x8: warp da 32 thread allineato lungo X per letture/scritture coalescenti
    const dim3 block(32, 8);
    const dim3 grid(divUp(gridSize, block.x), divUp(gridSize, block.y));

    updateTerrainMeshKernel<<<grid, block, 0, stream>>>(d_vertices, d_heightmap, gridSize, worldSize);
    CUDA_CHECK_LAST_ERROR();

    CUDA_CHECK(cudaGraphicsUnmapResources(1, &vboResource, stream));

    CUDA_CHECK(cudaEventRecord(stopEvent, stream));
    CUDA_CHECK(cudaEventSynchronize(stopEvent));

    float elapsedMs = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsedMs, startEvent, stopEvent));

    CUDA_CHECK(cudaEventDestroy(startEvent));
    CUDA_CHECK(cudaEventDestroy(stopEvent));
    return elapsedMs;
}

} // namespace erosion::cuda
