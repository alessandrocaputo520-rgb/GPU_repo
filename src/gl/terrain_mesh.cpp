#include "gl/terrain_mesh.h"
#include "common/erosion_params.h"
#include "cuda/cuda_utils.cuh"

#include <cstddef>
#include <vector>

namespace erosion::gl {

TerrainMesh::~TerrainMesh() {
    destroy();
}

void TerrainMesh::init(int gridSize) {
    destroy();

    gridSize_ = gridSize;
    const uint64_t vCount64 = static_cast<uint64_t>(gridSize) * static_cast<uint64_t>(gridSize);
    const uint64_t quads64 = static_cast<uint64_t>(gridSize - 1) * static_cast<uint64_t>(gridSize - 1);
    vertexCount_ = static_cast<uint32_t>(vCount64);
    indexCount_ = static_cast<uint32_t>(quads64 * 6ull);

    // Genera gli indici uint32_t con winding antiorario (CCW) rispetto all'asse +Y
    std::vector<uint32_t> indices;
    indices.reserve(indexCount_);
    for (int y = 0; y < gridSize - 1; ++y) {
        const uint32_t row0 = static_cast<uint32_t>(y) * static_cast<uint32_t>(gridSize);
        const uint32_t row1 = static_cast<uint32_t>(y + 1) * static_cast<uint32_t>(gridSize);
        for (int x = 0; x < gridSize - 1; ++x) {
            const uint32_t ux = static_cast<uint32_t>(x);
            const uint32_t i0 = row0 + ux;
            const uint32_t i1 = row0 + ux + 1u;
            const uint32_t i2 = row1 + ux;
            const uint32_t i3 = row1 + ux + 1u;

            indices.push_back(i0);
            indices.push_back(i2);
            indices.push_back(i1);

            indices.push_back(i1);
            indices.push_back(i2);
            indices.push_back(i3);
        }
    }

    glGenVertexArrays(1, &vao_);
    glGenBuffers(1, &vbo_);
    glGenBuffers(1, &ebo_);

    glBindVertexArray(vao_);

    // VBO allocato in VRAM (popolato in zero-copy direttamente da mesh_interop.cu)
    glBindBuffer(GL_ARRAY_BUFFER, vbo_);
    glBufferData(GL_ARRAY_BUFFER,
                 static_cast<GLsizeiptr>(vCount64 * sizeof(TerrainVertex)),
                 nullptr,
                 GL_DYNAMIC_DRAW);

    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo_);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER,
                 static_cast<GLsizeiptr>(indices.size() * sizeof(uint32_t)),
                 indices.data(),
                 GL_STATIC_DRAW);

    // Attributo 0: posizione (px, py, pz)
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(TerrainVertex),
                          reinterpret_cast<void*>(offsetof(TerrainVertex, px)));

    // Attributo 1: normale (nx, ny, nz)
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, sizeof(TerrainVertex),
                          reinterpret_cast<void*>(offsetof(TerrainVertex, nx)));

    // Attributo 2: accumulo d'acqua (water)
    glEnableVertexAttribArray(2);
    glVertexAttribPointer(2, 1, GL_FLOAT, GL_FALSE, sizeof(TerrainVertex),
                          reinterpret_cast<void*>(offsetof(TerrainVertex, water)));

    glBindVertexArray(0);
    glBindBuffer(GL_ARRAY_BUFFER, 0);

    // Registrazione zero-copy del VBO OpenGL come risorsa CUDA
    CUDA_CHECK(cudaGraphicsGLRegisterBuffer(&cudaVboResource_, vbo_, cudaGraphicsMapFlagsWriteDiscard));
}

void TerrainMesh::destroy() {
    if (cudaVboResource_ != nullptr) {
        CUDA_CHECK(cudaGraphicsUnregisterResource(cudaVboResource_));
        cudaVboResource_ = nullptr;
    }
    if (ebo_ != 0) {
        glDeleteBuffers(1, &ebo_);
        ebo_ = 0;
    }
    if (vbo_ != 0) {
        glDeleteBuffers(1, &vbo_);
        vbo_ = 0;
    }
    if (vao_ != 0) {
        glDeleteVertexArrays(1, &vao_);
        vao_ = 0;
    }
    gridSize_ = 0;
    vertexCount_ = 0;
    indexCount_ = 0;
}

void TerrainMesh::draw() const {
    if (vao_ == 0 || indexCount_ == 0) {
        return;
    }
    glBindVertexArray(vao_);
    glDrawElements(GL_TRIANGLES, static_cast<GLsizei>(indexCount_), GL_UNSIGNED_INT, nullptr);
    glBindVertexArray(0);
}

} // namespace erosion::gl
