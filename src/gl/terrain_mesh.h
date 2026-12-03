#pragma once

#include <glad/glad.h>
#include <cuda_runtime.h>
#include <cuda_gl_interop.h>
#include <cstdint>

namespace erosion::gl {

class TerrainMesh {
public:
    TerrainMesh() = default;
    ~TerrainMesh();

    TerrainMesh(const TerrainMesh&) = delete;
    TerrainMesh& operator=(const TerrainMesh&) = delete;

    // Alloca VAO/VBO/EBO per una griglia gridSize x gridSize e registra il VBO in CUDA.
    void init(int gridSize);
    void destroy();

    void draw() const;

    cudaGraphicsResource_t cudaVboResource() const { return cudaVboResource_; }
    int gridSize() const { return gridSize_; }
    uint32_t vertexCount() const { return vertexCount_; }
    uint32_t triangleCount() const { return indexCount_ / 3u; }

private:
    int gridSize_ = 0;
    uint32_t vertexCount_ = 0;
    uint32_t indexCount_ = 0;

    GLuint vao_ = 0;
    GLuint vbo_ = 0;
    GLuint ebo_ = 0;
    cudaGraphicsResource_t cudaVboResource_ = nullptr;
};

} // namespace erosion::gl
