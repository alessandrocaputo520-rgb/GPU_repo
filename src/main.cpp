#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include <cuda_runtime.h>
#include <cuda_gl_interop.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>

#include <algorithm>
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
#include "gl/camera.h"
#include "gl/shader.h"
#include "gl/terrain_mesh.h"

// Forza l'uso della GPU NVIDIA dedicata su laptop Windows (Optimus) per garantire
// che il contesto OpenGL e il contesto CUDA condividano la stessa GPU fisica.
#ifdef _WIN32
extern "C" {
__declspec(dllexport) unsigned long NvOptimusEnablement = 0x00000001;
}
#endif

namespace {

void glfwErrorCallback(int error, const char* description) {
    std::fprintf(stderr, "[GLFW ERROR] (%d): %s\n", error, description);
}

struct InputState {
    bool leftDragging = false;
    bool rightDragging = false;
    bool middleDragging = false;
    double lastX = 0.0;
    double lastY = 0.0;
    erosion::gl::Camera* camera = nullptr;
};

void mouseButtonCallback(GLFWwindow* window, int button, int action, int /*mods*/) {
    auto* input = static_cast<InputState*>(glfwGetWindowUserPointer(window));
    if (!input) return;

    if (ImGui::GetCurrentContext() != nullptr && ImGui::GetIO().WantCaptureMouse) {
        input->leftDragging = false;
        input->rightDragging = false;
        input->middleDragging = false;
        return;
    }

    double x = 0.0, y = 0.0;
    glfwGetCursorPos(window, &x, &y);
    input->lastX = x;
    input->lastY = y;

    const bool pressed = (action == GLFW_PRESS);
    if (button == GLFW_MOUSE_BUTTON_LEFT)   input->leftDragging = pressed;
    if (button == GLFW_MOUSE_BUTTON_RIGHT)  input->rightDragging = pressed;
    if (button == GLFW_MOUSE_BUTTON_MIDDLE) input->middleDragging = pressed;
}

void cursorPosCallback(GLFWwindow* window, double xpos, double ypos) {
    auto* input = static_cast<InputState*>(glfwGetWindowUserPointer(window));
    if (!input || !input->camera) return;

    const float dx = static_cast<float>(xpos - input->lastX);
    const float dy = static_cast<float>(ypos - input->lastY);
    input->lastX = xpos;
    input->lastY = ypos;

    if (ImGui::GetCurrentContext() != nullptr && ImGui::GetIO().WantCaptureMouse) {
        return;
    }

    if (input->camera->mode() == erosion::gl::CameraMode::Orbit) {
        if (input->leftDragging) {
            input->camera->processOrbitDrag(dx, dy);
        } else if (input->rightDragging || input->middleDragging) {
            input->camera->processPanDrag(dx, dy);
        }
    } else {
        if (input->rightDragging || input->leftDragging) {
            input->camera->processLookDrag(dx, dy);
        }
    }
}

void scrollCallback(GLFWwindow* window, double /*xoffset*/, double yoffset) {
    if (ImGui::GetCurrentContext() != nullptr && ImGui::GetIO().WantCaptureMouse) {
        return;
    }
    auto* input = static_cast<InputState*>(glfwGetWindowUserPointer(window));
    if (input && input->camera) {
        input->camera->processScroll(static_cast<float>(yoffset));
    }
}

struct TerrainGpuState {
    float* d_heightmap = nullptr;
    float* d_initialHeightmap = nullptr;
    float* d_waterMap = nullptr;
    int allocatedGridSize = 0;
    erosion::gl::TerrainMesh mesh;
    float lastFbmMs = 0.0f;
    float lastInteropMs = 0.0f;

    uint64_t totalDropletsSimulated = 0;
    erosion::ErosionRunStats lastErosionStats{};
    erosion::ErosionRunStats lastCpuValidationStats{};
    erosion::ErosionRunStats lastGpuValidationStats{};
    erosion::AccuracyMetrics lastValidation{};
    bool hasValidation = false;

    void allocateAndGenerate(const erosion::FbmParams& params) {
        if (allocatedGridSize != params.gridSize) {
            if (d_heightmap != nullptr) {
                CUDA_CHECK(cudaFree(d_heightmap));
                d_heightmap = nullptr;
            }
            if (d_initialHeightmap != nullptr) {
                CUDA_CHECK(cudaFree(d_initialHeightmap));
                d_initialHeightmap = nullptr;
            }
            if (d_waterMap != nullptr) {
                CUDA_CHECK(cudaFree(d_waterMap));
                d_waterMap = nullptr;
            }
            const size_t bytes = static_cast<size_t>(params.gridSize) *
                                 static_cast<size_t>(params.gridSize) * sizeof(float);
            CUDA_CHECK(cudaMalloc(&d_heightmap, bytes));
            CUDA_CHECK(cudaMalloc(&d_initialHeightmap, bytes));
            CUDA_CHECK(cudaMalloc(&d_waterMap, bytes));
            allocatedGridSize = params.gridSize;
            mesh.init(params.gridSize);
        }
        lastFbmMs = erosion::cuda::generateTerrainFbmGPU(d_heightmap, params);
        const size_t bytes = static_cast<size_t>(params.gridSize) *
                             static_cast<size_t>(params.gridSize) * sizeof(float);
        CUDA_CHECK(cudaMemcpy(d_initialHeightmap, d_heightmap, bytes, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemset(d_waterMap, 0, bytes));
        totalDropletsSimulated = 0;
        lastErosionStats = {};
        hasValidation = false;
        lastValidation = {};
        lastInteropMs = erosion::cuda::updateTerrainMeshFromHeightmap(
            mesh.cudaVboResource(), d_heightmap, params.gridSize, params.worldSize, d_waterMap);
    }

    void resetTerrainFromInitial(const erosion::FbmParams& params) {
        if (!d_heightmap || !d_initialHeightmap || !d_waterMap || allocatedGridSize != params.gridSize) {
            return;
        }
        const size_t bytes = static_cast<size_t>(params.gridSize) *
                             static_cast<size_t>(params.gridSize) * sizeof(float);
        CUDA_CHECK(cudaMemcpy(d_heightmap, d_initialHeightmap, bytes, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemset(d_waterMap, 0, bytes));
        totalDropletsSimulated = 0;
        lastErosionStats = {};
        hasValidation = false;
        lastValidation = {};
        syncMeshOnly(params);
    }

    void clearWaterMap(const erosion::FbmParams& params) {
        if (!d_waterMap || allocatedGridSize != params.gridSize) {
            return;
        }
        const size_t bytes = static_cast<size_t>(params.gridSize) *
                             static_cast<size_t>(params.gridSize) * sizeof(float);
        CUDA_CHECK(cudaMemset(d_waterMap, 0, bytes));
        syncMeshOnly(params);
    }

    void decayWaterMap(float factor) {
        if (!d_waterMap || allocatedGridSize <= 0) {
            return;
        }
        erosion::cuda::decayWaterMapGPU(d_waterMap, allocatedGridSize, factor);
    }

    void autoPlaceWaterSourcesOnPeaks(erosion::SimParams& simParams) const {
        if (!d_initialHeightmap || allocatedGridSize <= 0) {
            return;
        }
        const int N = allocatedGridSize;
        const size_t total = static_cast<size_t>(N) * static_cast<size_t>(N);
        std::vector<float> hostMap(total);
        CUDA_CHECK(cudaMemcpy(hostMap.data(), d_initialHeightmap, total * sizeof(float), cudaMemcpyDeviceToHost));

        const int count = std::clamp(simParams.numWaterSources, 1, erosion::kMaxWaterSources);
        const int cols = (count <= 1) ? 1 : ((count <= 4) ? 2 : 4);
        const int rows = (count + cols - 1) / cols;

        const int minIdx = static_cast<int>(0.10f * static_cast<float>(N - 1));
        const int maxIdx = static_cast<int>(0.90f * static_cast<float>(N - 1));
        const int span = std::max(1, maxIdx - minIdx);

        for (int k = 0; k < count; ++k) {
            const int r = k / cols;
            const int c = k % cols;
            const int xStart = minIdx + (c * span) / cols;
            const int xEnd   = minIdx + ((c + 1) * span) / cols;
            const int yStart = minIdx + (r * span) / rows;
            const int yEnd   = minIdx + ((r + 1) * span) / rows;

            int bestX = (xStart + xEnd) / 2;
            int bestY = (yStart + yEnd) / 2;
            float bestH = -1e30f;

            for (int y = yStart; y < yEnd; ++y) {
                const size_t rowOff = static_cast<size_t>(y) * static_cast<size_t>(N);
                for (int x = xStart; x < xEnd; ++x) {
                    const float h = hostMap[rowOff + static_cast<size_t>(x)];
                    if (h > bestH) {
                        bestH = h;
                        bestX = x;
                        bestY = y;
                    }
                }
            }

            simParams.waterSources[k].normX = static_cast<float>(bestX) / static_cast<float>(N - 1);
            simParams.waterSources[k].normY = static_cast<float>(bestY) / static_cast<float>(N - 1);
        }
    }

    void runErosionBatch(erosion::ErosionTier tier,
                         const erosion::SimParams& simParams,
                         const erosion::FbmParams& fbmParams) {
        if (!d_heightmap || allocatedGridSize != fbmParams.gridSize || simParams.numDroplets <= 0) {
            return;
        }
        if (tier == erosion::ErosionTier::CpuSequential || tier == erosion::ErosionTier::CpuOpenMP) {
            const size_t total = static_cast<size_t>(fbmParams.gridSize) *
                                 static_cast<size_t>(fbmParams.gridSize);
            const size_t bytes = total * sizeof(float);
            std::vector<float> hostMap(total);
            std::vector<float> hostWater(total);
            CUDA_CHECK(cudaMemcpy(hostMap.data(), d_heightmap, bytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hostWater.data(), d_waterMap, bytes, cudaMemcpyDeviceToHost));
            lastErosionStats = (tier == erosion::ErosionTier::CpuSequential)
                                   ? erosion::cpu::runErosionCpuSequential(hostMap.data(), simParams, hostWater.data())
                                   : erosion::cpu::runErosionCpuOpenMP(hostMap.data(), simParams, hostWater.data());
            CUDA_CHECK(cudaMemcpy(d_heightmap, hostMap.data(), bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_waterMap, hostWater.data(), bytes, cudaMemcpyHostToDevice));
        } else {
            lastErosionStats = erosion::cuda::runErosionGpuNaive(d_heightmap, simParams, d_waterMap);
        }
        totalDropletsSimulated += static_cast<uint64_t>(simParams.numDroplets);
        syncMeshOnly(fbmParams);
    }

    void runRmseValidationAgainstCpu(const erosion::SimParams& baseSim,
                                     const erosion::FbmParams& fbmParams,
                                     int validationDroplets = 50000) {
        if (!d_initialHeightmap || allocatedGridSize != fbmParams.gridSize) {
            return;
        }
        const size_t total = static_cast<size_t>(fbmParams.gridSize) *
                             static_cast<size_t>(fbmParams.gridSize);
        const size_t bytes = total * sizeof(float);

        std::vector<float> initMap(total);
        CUDA_CHECK(cudaMemcpy(initMap.data(), d_initialHeightmap, bytes, cudaMemcpyDeviceToHost));
        std::vector<float> cpuMap = initMap;

        erosion::SimParams valSim = baseSim;
        valSim.gridSize = fbmParams.gridSize;
        valSim.numDroplets = validationDroplets;
        valSim.useDeterministicPcgInNaive = true;

        lastCpuValidationStats = erosion::cpu::runErosionCpuSequential(cpuMap.data(), valSim);

        float* d_tmp = nullptr;
        CUDA_CHECK(cudaMalloc(&d_tmp, bytes));
        CUDA_CHECK(cudaMemcpy(d_tmp, d_initialHeightmap, bytes, cudaMemcpyDeviceToDevice));
        lastGpuValidationStats = erosion::cuda::runErosionGpuNaive(d_tmp, valSim);

        std::vector<float> gpuMap(total);
        CUDA_CHECK(cudaMemcpy(gpuMap.data(), d_tmp, bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(d_tmp));

        lastValidation = erosion::metrics::computeValidationMetrics(
            initMap.data(), gpuMap.data(), cpuMap.data(), total,
            lastGpuValidationStats.totalSuspendedSediment);
        hasValidation = true;
    }

    void syncMeshOnly(const erosion::FbmParams& params) {
        lastInteropMs = erosion::cuda::updateTerrainMeshFromHeightmap(
            mesh.cudaVboResource(), d_heightmap, params.gridSize, params.worldSize, d_waterMap);
    }

    void cleanup() {
        mesh.destroy();
        if (d_waterMap != nullptr) {
            CUDA_CHECK(cudaFree(d_waterMap));
            d_waterMap = nullptr;
        }
        if (d_heightmap != nullptr) {
            CUDA_CHECK(cudaFree(d_heightmap));
            d_heightmap = nullptr;
        }
        if (d_initialHeightmap != nullptr) {
            CUDA_CHECK(cudaFree(d_initialHeightmap));
            d_initialHeightmap = nullptr;
        }
        allocatedGridSize = 0;
    }
};

int runAutomatedStep1Check(TerrainGpuState& gpu, const erosion::gl::Shader& shader) {
    std::printf("=== Step 1 + Step 2 Automated Verification (Presets + GPU Naive + Water + Interop) ===\n");
    const char* checkBenchIds[4] = {"BM-01", "BM-02", "BM-04", "BM-05"};

    auto renderAndCheckGl = [&](const erosion::FbmParams& params) -> GLenum {
        glClearColor(0.1f, 0.1f, 0.1f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        shader.use();
        const float camDist = params.worldSize * 0.72f;
        const glm::vec3 camPos(camDist, params.worldSize * 0.40f, camDist);
        glm::mat4 model(1.0f);
        glm::mat4 view = glm::lookAt(camPos,
                                     glm::vec3(0.0f, params.amplitude * 0.25f, 0.0f),
                                     glm::vec3(0.0f, 1.0f, 0.0f));
        glm::mat4 proj = glm::perspective(glm::radians(48.0f), 16.0f / 9.0f, 1.0f,
                                          std::max(6000.0f, params.worldSize * 4.5f));
        shader.setMat4("uModel", model);
        shader.setMat4("uView", view);
        shader.setMat4("uProj", proj);
        shader.setVec3("uCameraPos", camPos);
        shader.setVec3("uSunDir", glm::normalize(glm::vec3(0.6f, 0.7f, 0.4f)));
        shader.setFloat("uMaxHeight", params.amplitude);
        shader.setFloat("uFogDensity", 0.35f / params.worldSize);
        shader.setInt("uShowNormals", 0);
        shader.setInt("uShowWater", 1);
        shader.setFloat("uWaterIntensity", 1.5f);
        gpu.mesh.draw();
        glFinish();
        return glGetError();
    };

    for (const char* bmId : checkBenchIds) {
        const erosion::BenchmarkConfig* bm = erosion::findBenchmarkById(bmId);
        if (!bm) {
            return EXIT_FAILURE;
        }
        const erosion::FbmParams params = erosion::makeBenchmarkFbmParams(*bm);
        const int N = params.gridSize;
        gpu.allocateAndGenerate(params);

        const size_t total = static_cast<size_t>(N) * static_cast<size_t>(N);
        std::vector<float> hostMap(total);
        CUDA_CHECK(cudaMemcpy(hostMap.data(), gpu.d_heightmap, total * sizeof(float), cudaMemcpyDeviceToHost));
        float minH = hostMap[0], maxH = hostMap[0];
        bool allFinite = true;
        for (float h : hostMap) {
            if (!std::isfinite(h)) {
                allFinite = false;
                break;
            }
            if (h < minH) minH = h;
            if (h > maxH) maxH = h;
        }

        const GLenum glErr = renderAndCheckGl(params);
        std::printf("[%s] %-15s | %dx%d (world=%.0f, %zu verts, %u tris) | fBm: %.3f ms | Interop: %.3f ms | H [%.2f, %.2f] | GL err: 0x%x\n",
                    bm->id, erosion::terrainPresetName(params.preset),
                    N, N, params.worldSize, total, gpu.mesh.triangleCount(),
                    gpu.lastFbmMs, gpu.lastInteropMs, minH, maxH, glErr);

        if (glErr != GL_NO_ERROR || !allFinite || maxH <= minH) {
            return EXIT_FAILURE;
        }
    }

    // Step 2: verifica GPU Naive (cuRAND 3x3 e PCG 5x5) + zero-copy interop + mass conservation
    const char* erosionCheckIds[2] = {"BM-01", "BM-03"};
    for (int idx = 0; idx < 2; ++idx) {
        const erosion::BenchmarkConfig* bm = erosion::findBenchmarkById(erosionCheckIds[idx]);
        if (!bm) {
            return EXIT_FAILURE;
        }
        const erosion::FbmParams fbm = erosion::makeBenchmarkFbmParams(*bm);
        erosion::SimParams sim = erosion::makeBenchmarkSimParams(*bm);
        sim.numDroplets = 100000;
        sim.useDeterministicPcgInNaive = (idx == 1);

        gpu.allocateAndGenerate(fbm);
        const size_t total = static_cast<size_t>(fbm.gridSize) * static_cast<size_t>(fbm.gridSize);
        std::vector<float> initMap(total);
        CUDA_CHECK(cudaMemcpy(initMap.data(), gpu.d_initialHeightmap, total * sizeof(float), cudaMemcpyDeviceToHost));

        gpu.runErosionBatch(erosion::ErosionTier::GpuNaive, sim, fbm);

        std::vector<float> erodedMap(total);
        CUDA_CHECK(cudaMemcpy(erodedMap.data(), gpu.d_heightmap, total * sizeof(float), cudaMemcpyDeviceToHost));
        const auto m = erosion::metrics::computeValidationMetrics(
            initMap.data(), erodedMap.data(), nullptr, total, gpu.lastErosionStats.totalSuspendedSediment);

        const GLenum glErr = renderAndCheckGl(fbm);
        const int brushDiam = 2 * sim.brushRadius + 1;
        std::printf("[Step2 %s %dx%d %s] droplets=%d | erosion=%.3f ms (%.2f Msteps/s) | interop=%.3f ms | relMassErr=%.2e | GL err: 0x%x\n",
                    bm->id, brushDiam, brushDiam,
                    sim.useDeterministicPcgInNaive ? "PCG" : "cuRAND",
                    sim.numDroplets, gpu.lastErosionStats.elapsedMs,
                    gpu.lastErosionStats.millionStepsPerSec(),
                    gpu.lastInteropMs, m.relMassError, glErr);

        if (glErr != GL_NO_ERROR || !m.allFinite || m.relMassError >= 1e-4) {
            return EXIT_FAILURE;
        }
    }

    // Verifica sorgenti fisse + mappa d'acqua + decay
    {
        const erosion::BenchmarkConfig* bm = erosion::findBenchmarkById("BM-02");
        if (!bm) {
            return EXIT_FAILURE;
        }
        const erosion::FbmParams fbm = erosion::makeBenchmarkFbmParams(*bm);
        erosion::SimParams sim = erosion::makeBenchmarkSimParams(*bm);
        sim.numDroplets = 50000;
        sim.spawnMode = erosion::WaterSpawnMode::FixedSources;

        gpu.allocateAndGenerate(fbm);
        gpu.autoPlaceWaterSourcesOnPeaks(sim);
        const size_t total = static_cast<size_t>(fbm.gridSize) * static_cast<size_t>(fbm.gridSize);
        std::vector<float> initMap(total);
        CUDA_CHECK(cudaMemcpy(initMap.data(), gpu.d_initialHeightmap, total * sizeof(float), cudaMemcpyDeviceToHost));

        gpu.runErosionBatch(erosion::ErosionTier::GpuNaive, sim, fbm);
        gpu.decayWaterMap(0.90f);
        gpu.syncMeshOnly(fbm);

        std::vector<float> erodedMap(total);
        std::vector<float> waterMap(total);
        CUDA_CHECK(cudaMemcpy(erodedMap.data(), gpu.d_heightmap, total * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(waterMap.data(), gpu.d_waterMap, total * sizeof(float), cudaMemcpyDeviceToHost));
        float maxW = 0.0f;
        for (float w : waterMap) {
            if (!std::isfinite(w)) {
                return EXIT_FAILURE;
            }
            if (w > maxW) maxW = w;
        }
        const auto m = erosion::metrics::computeValidationMetrics(
            initMap.data(), erodedMap.data(), nullptr, total, gpu.lastErosionStats.totalSuspendedSediment);
        const GLenum glErr = renderAndCheckGl(fbm);
        std::printf("[Step2 Water %s FixedSources] droplets=%d | erosion=%.3f ms | maxWater=%.3f | relMassErr=%.2e | GL err: 0x%x\n",
                    bm->id, sim.numDroplets, gpu.lastErosionStats.elapsedMs, maxW, m.relMassError, glErr);
        if (glErr != GL_NO_ERROR || !m.allFinite || m.relMassError >= 1e-4 || maxW <= 0.0f) {
            return EXIT_FAILURE;
        }
    }

    std::printf("Step 1 + Step 2 Verification: PASSED\n");
    return EXIT_SUCCESS;
}

} // namespace

int main(int argc, char** argv) {
    bool headlessCheck = false;
    int initialGrid = 1024;
    const erosion::BenchmarkConfig* initialBenchmark = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--check") == 0) {
            headlessCheck = true;
        } else if (std::strcmp(argv[i], "--grid") == 0 && i + 1 < argc) {
            const int requested = std::atoi(argv[++i]);
            if (requested == 1024 || requested == 2048 || requested == 4096) {
                initialGrid = requested;
            } else {
                std::fprintf(stderr, "Risoluzione --grid %d non supportata (usa 1024, 2048 o 4096). Uso 1024.\n", requested);
                initialGrid = 1024;
            }
        } else if (std::strcmp(argv[i], "--benchmark") == 0 && i + 1 < argc) {
            const char* bmId = argv[++i];
            initialBenchmark = erosion::findBenchmarkById(bmId);
            if (!initialBenchmark) {
                std::fprintf(stderr, "Benchmark '%s' non riconosciuto (attesi BM-01..BM-06).\n", bmId);
            }
        }
    }

    glfwSetErrorCallback(glfwErrorCallback);
    if (!glfwInit()) {
        std::fprintf(stderr, "Impossibile inizializzare GLFW.\n");
        return EXIT_FAILURE;
    }

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 5);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_SAMPLES, 4);
    if (headlessCheck) {
        glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
    }

    GLFWwindow* window = glfwCreateWindow(1440, 900, "Hydraulic Erosion GPU - Step 2 (CPU + GPU Naive + Interop)", nullptr, nullptr);
    if (!window) {
        std::fprintf(stderr, "Impossibile creare la finestra GLFW (OpenGL 4.5).\n");
        glfwTerminate();
        return EXIT_FAILURE;
    }

    glfwMakeContextCurrent(window);
    glfwSwapInterval(0); // VSync disattivato per misurare gli FPS reali (>= 60 FPS)

    if (!gladLoadGLLoader(reinterpret_cast<GLADloadproc>(glfwGetProcAddress))) {
        std::fprintf(stderr, "Impossibile inizializzare GLAD.\n");
        glfwDestroyWindow(window);
        glfwTerminate();
        return EXIT_FAILURE;
    }

    CUDA_CHECK(cudaSetDevice(0));
    cudaDeviceProp gpuProp{};
    CUDA_CHECK(cudaGetDeviceProperties(&gpuProp, 0));

    erosion::gl::Shader terrainShader;
    if (!terrainShader.loadFromFiles("shaders/terrain.vert", "shaders/terrain.frag")) {
        std::fprintf(stderr, "Errore nel caricamento degli shader.\n");
        glfwDestroyWindow(window);
        glfwTerminate();
        return EXIT_FAILURE;
    }

    glEnable(GL_DEPTH_TEST);
    glEnable(GL_CULL_FACE);
    glCullFace(GL_BACK);
    glFrontFace(GL_CCW);
    glEnable(GL_MULTISAMPLE);

    TerrainGpuState gpu;
    if (headlessCheck) {
        const int result = runAutomatedStep1Check(gpu, terrainShader);
        gpu.cleanup();
        glfwDestroyWindow(window);
        glfwTerminate();
        return result;
    }

    erosion::FbmParams fbmParams = initialBenchmark
        ? erosion::makeBenchmarkFbmParams(*initialBenchmark)
        : erosion::makePresetFbmParams(erosion::TerrainPreset::AlpineRidges, initialGrid);
    erosion::SimParams simParams = initialBenchmark
        ? erosion::makeBenchmarkSimParams(*initialBenchmark)
        : erosion::SimParams{};
    simParams.gridSize = fbmParams.gridSize;
    gpu.allocateAndGenerate(fbmParams);
    gpu.autoPlaceWaterSourcesOnPeaks(simParams);

    erosion::gl::Camera camera;
    camera.reset(fbmParams.worldSize, fbmParams.amplitude * 0.25f);

    InputState inputState;
    inputState.camera = &camera;
    glfwSetWindowUserPointer(window, &inputState);
    glfwSetMouseButtonCallback(window, mouseButtonCallback);
    glfwSetCursorPosCallback(window, cursorPosCallback);
    glfwSetScrollCallback(window, scrollCallback);

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    ImGui::StyleColorsDark();

    ImGui_ImplGlfw_InitForOpenGL(window, true);
    ImGui_ImplOpenGL3_Init("#version 450");

    bool wireframe = false;
    bool showNormals = false;
    bool showWater = true;
    float waterIntensity = 1.5f;
    bool continuousInterop = false;
    bool vsync = false;
    bool liveErosion = false;
    int liveDropletsPerSec = 30000;
    float liveDropletAccumulator = 0.0f;
    int uiTierIdx = 2; // 0: CPU Seq, 1: CPU OpenMP, 2: GPU Naive (cuRAND), 3: GPU Naive (PCG)
    float sunAzimuthDeg = 38.0f;
    float sunElevationDeg = 42.0f;
    float fogDensity = 0.35f / fbmParams.worldSize;
    int selectedBenchmarkIdx = 1; // BM-02 (Alpine Ridges 1024x1024) di default
    if (initialBenchmark) {
        const erosion::BenchmarkConfig* suite = erosion::getBenchmarkSuite();
        for (int i = 0; i < erosion::kNumBenchmarks - 1; ++i) {
            if (std::strcmp(suite[i].id, initialBenchmark->id) == 0) {
                selectedBenchmarkIdx = i;
                break;
            }
        }
    }

    auto resolveSelectedTier = [&](erosion::SimParams& sim) -> erosion::ErosionTier {
        if (uiTierIdx == 0) return erosion::ErosionTier::CpuSequential;
        if (uiTierIdx == 1) return erosion::ErosionTier::CpuOpenMP;
        sim.useDeterministicPcgInNaive = (uiTierIdx == 3);
        return erosion::ErosionTier::GpuNaive;
    };

    double lastTime = glfwGetTime();

    while (!glfwWindowShouldClose(window)) {
        const double now = glfwGetTime();
        const float dt = static_cast<float>(now - lastTime);
        lastTime = now;

        glfwPollEvents();

        if (!io.WantCaptureKeyboard) {
            const bool fwd   = glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS;
            const bool back  = glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS;
            const bool left  = glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS;
            const bool right = glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS;
            const bool up    = glfwGetKey(window, GLFW_KEY_E) == GLFW_PRESS || glfwGetKey(window, GLFW_KEY_SPACE) == GLFW_PRESS;
            const bool down  = glfwGetKey(window, GLFW_KEY_Q) == GLFW_PRESS || glfwGetKey(window, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS;
            camera.processKeyboard(fwd, back, left, right, up, down, dt);
        }

        if (liveErosion) {
            const float clampedDt = std::min(std::max(dt, 0.0f), 0.05f);
            liveDropletAccumulator += static_cast<float>(liveDropletsPerSec) * clampedDt;
            gpu.decayWaterMap(std::pow(0.25f, clampedDt));

            if (liveDropletAccumulator >= 256.0f) {
                const int dropletsNow = static_cast<int>(liveDropletAccumulator);
                liveDropletAccumulator -= static_cast<float>(dropletsNow);
                erosion::SimParams liveSim = simParams;
                liveSim.gridSize = fbmParams.gridSize;
                liveSim.numDroplets = dropletsNow;
                simParams.seed = erosion::pcg_hash(simParams.seed + 1u);
                liveSim.seed = simParams.seed;
                const erosion::ErosionTier tier = resolveSelectedTier(liveSim);
                gpu.runErosionBatch(tier, liveSim, fbmParams);
            } else {
                gpu.syncMeshOnly(fbmParams);
            }
        } else if (continuousInterop) {
            gpu.syncMeshOnly(fbmParams);
        }

        int displayW = 0, displayH = 0;
        glfwGetFramebufferSize(window, &displayW, &displayH);
        glViewport(0, 0, displayW, displayH);

        glClearColor(0.55f, 0.67f, 0.80f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        glPolygonMode(GL_FRONT_AND_BACK, wireframe ? GL_LINE : GL_FILL);

        const float azRad = glm::radians(sunAzimuthDeg);
        const float elRad = glm::radians(sunElevationDeg);
        const glm::vec3 sunDir = glm::normalize(glm::vec3(
            std::cos(elRad) * std::cos(azRad),
            std::sin(elRad),
            std::cos(elRad) * std::sin(azRad)
        ));

        const float aspect = (displayH > 0) ? (static_cast<float>(displayW) / static_cast<float>(displayH)) : 1.0f;
        terrainShader.use();
        terrainShader.setMat4("uModel", glm::mat4(1.0f));
        terrainShader.setMat4("uView", camera.getViewMatrix());
        terrainShader.setMat4("uProj", camera.getProjectionMatrix(aspect));
        terrainShader.setVec3("uCameraPos", camera.getPosition());
        terrainShader.setVec3("uSunDir", sunDir);
        terrainShader.setFloat("uMaxHeight", fbmParams.amplitude);
        terrainShader.setFloat("uFogDensity", fogDensity);
        terrainShader.setInt("uShowNormals", showNormals ? 1 : 0);
        terrainShader.setInt("uShowWater", showWater ? 1 : 0);
        terrainShader.setFloat("uWaterIntensity", waterIntensity);

        gpu.mesh.draw();

        // Ripristina GL_FILL prima del rendering UI ImGui
        glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);

        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();

        ImGui::Begin("Hydraulic Erosion GPU - Step 2");
        ImGui::Text("GPU: %s (sm_%d%d)", gpuProp.name, gpuProp.major, gpuProp.minor);
        ImGui::Text("FPS: %.1f (%.2f ms/frame)", io.Framerate, 1000.0f / (io.Framerate > 0.0f ? io.Framerate : 1.0f));
        const float cellSize = fbmParams.worldSize / static_cast<float>(fbmParams.gridSize - 1);
        ImGui::Text("Risoluzione: %dx%d (%u triangoli)", fbmParams.gridSize, fbmParams.gridSize, gpu.mesh.triangleCount());
        ImGui::Text("World: %.0fx%.0f (cell: %.2f)", fbmParams.worldSize, fbmParams.worldSize, cellSize);
        ImGui::Text("fBm Kernel: %.3f ms | Interop VBO: %.3f ms", gpu.lastFbmMs, gpu.lastInteropMs);
        ImGui::Separator();

        if (ImGui::CollapsingHeader("Terreno fBm (GPU)", ImGuiTreeNodeFlags_DefaultOpen)) {
            int presetIdx = static_cast<int>(fbmParams.preset);
            const char* presetItems[] = {"Smooth Hills", "Alpine Ridges", "Canyon Basin", "Volcanic Crater"};
            if (ImGui::Combo("Preset Terreno", &presetIdx, presetItems, 4)) {
                fbmParams = erosion::makePresetFbmParams(
                    static_cast<erosion::TerrainPreset>(presetIdx), fbmParams.gridSize, fbmParams.seed);
                liveDropletAccumulator = 0.0f;
                gpu.allocateAndGenerate(fbmParams);
                gpu.autoPlaceWaterSourcesOnPeaks(simParams);
            }

            const erosion::BenchmarkConfig* suite = erosion::getBenchmarkSuite();
            const char* bmItems[] = {
                "BM-01: Smooth Hills (1024, 250k, 3x3)",
                "BM-02: Alpine Ridges (1024, 500k, 3x3)",
                "BM-03: Alpine Ridges (1024, 500k, 5x5)",
                "BM-04: Canyon Basin (2048, 1M, 3x3)",
                "BM-05: Volcanic Crater (2048, 1M, 5x5)"
            };
            if (ImGui::Combo("Benchmark Quick-Load", &selectedBenchmarkIdx, bmItems, 5)) {
                const auto& bm = suite[selectedBenchmarkIdx];
                fbmParams = erosion::makeBenchmarkFbmParams(bm, fbmParams.seed);
                const bool preservePcg = simParams.useDeterministicPcgInNaive;
                const auto preserveSpawnMode = simParams.spawnMode;
                const int preserveNumSrc = simParams.numWaterSources;
                const float preserveRadius = simParams.waterSources[0].radius;
                simParams = erosion::makeBenchmarkSimParams(bm);
                simParams.useDeterministicPcgInNaive = preservePcg;
                simParams.spawnMode = preserveSpawnMode;
                simParams.numWaterSources = preserveNumSrc;
                for (int s = 0; s < erosion::kMaxWaterSources; ++s) {
                    simParams.waterSources[s].radius = preserveRadius;
                }
                fogDensity = 0.35f / fbmParams.worldSize;
                camera.reset(fbmParams.worldSize, fbmParams.amplitude * 0.25f);
                liveDropletAccumulator = 0.0f;
                gpu.allocateAndGenerate(fbmParams);
                gpu.autoPlaceWaterSourcesOnPeaks(simParams);
            }
            ImGui::TextDisabled("BM-06 (4096x4096): usare hydraulic_erosion_bench o --grid 4096");

            int gridChoice = (fbmParams.gridSize == 4096) ? 2 : ((fbmParams.gridSize == 2048) ? 1 : 0);
            const char* gridItems[] = {"1024 x 1024", "2048 x 2048", "4096 x 4096 (CLI)"};
            const int gridItemCount = (fbmParams.gridSize == 4096) ? 3 : 2;
            if (ImGui::Combo("Risoluzione Griglia", &gridChoice, gridItems, gridItemCount)) {
                fbmParams.gridSize = (gridChoice == 2) ? 4096 : ((gridChoice == 1) ? 2048 : 1024);
                erosion::syncWorldSizeToGrid(fbmParams);
                simParams.gridSize = fbmParams.gridSize;
                fogDensity = 0.35f / fbmParams.worldSize;
                camera.reset(fbmParams.worldSize, fbmParams.amplitude * 0.25f);
                liveDropletAccumulator = 0.0f;
                gpu.allocateAndGenerate(fbmParams);
                gpu.autoPlaceWaterSourcesOnPeaks(simParams);
            }

            bool regen = false;
            int seedInt = static_cast<int>(fbmParams.seed);
            if (ImGui::InputInt("Seed", &seedInt)) {
                fbmParams.seed = static_cast<uint32_t>(seedInt < 0 ? 0 : seedInt);
                regen = true;
            }
            regen |= ImGui::SliderInt("Ottave", &fbmParams.octaves, 1, 8);
            regen |= ImGui::SliderFloat("Frequenza", &fbmParams.frequency, 0.0008f, 0.0080f, "%.4f");
            regen |= ImGui::SliderFloat("Ampiezza (Y)", &fbmParams.amplitude, 40.0f, 380.0f, "%.1f");
            regen |= ImGui::SliderFloat("Lacunarity", &fbmParams.lacunarity, 1.5f, 2.6f, "%.2f");
            regen |= ImGui::SliderFloat("Gain", &fbmParams.gain, 0.25f, 0.65f, "%.2f");
            regen |= ImGui::SliderFloat("Ridge Weight", &fbmParams.ridgeWeight, 0.0f, 1.0f, "%.2f");

            if (ImGui::Button("Rigenera Terreno fBm")) {
                regen = true;
            }
            ImGui::SameLine();
            if (ImGui::Button("Seed Casuale")) {
                fbmParams.seed = erosion::pcg_hash(fbmParams.seed + 1u);
                regen = true;
            }

            if (regen) {
                liveDropletAccumulator = 0.0f;
                gpu.allocateAndGenerate(fbmParams);
                gpu.autoPlaceWaterSourcesOnPeaks(simParams);
            }
        }

        if (ImGui::CollapsingHeader("Erosione Idraulica (Step 2)", ImGuiTreeNodeFlags_DefaultOpen)) {
            const char* tierItems[] = {
                "CPU Sequential",
                "CPU OpenMP",
                "GPU Naive (cuRAND)",
                "GPU Naive (PCG)"
            };
            ImGui::Combo("Tier Implementativo", &uiTierIdx, tierItems, 4);

            int brushChoice = (simParams.brushRadius >= 2) ? 1 : 0;
            const char* brushItems[] = {"3x3 (9 celle)", "5x5 (25 celle)"};
            if (ImGui::Combo("Brush Erosione", &brushChoice, brushItems, 2)) {
                simParams.brushRadius = (brushChoice == 1) ? 2 : 1;
            }

            int spawnChoice = static_cast<int>(simParams.spawnMode);
            const char* spawnItems[] = {"Pioggia Uniforme (Beyer 2015)", "Sorgenti Fisse"};
            if (ImGui::Combo("Sorgente Acqua", &spawnChoice, spawnItems, 2)) {
                simParams.spawnMode = static_cast<erosion::WaterSpawnMode>(spawnChoice);
            }

            if (simParams.spawnMode == erosion::WaterSpawnMode::FixedSources) {
                if (ImGui::SliderInt("Numero Sorgenti", &simParams.numWaterSources, 1, erosion::kMaxWaterSources)) {
                    gpu.autoPlaceWaterSourcesOnPeaks(simParams);
                }
                float srcRadius = simParams.waterSources[0].radius;
                if (ImGui::SliderFloat("Raggio Sorgente", &srcRadius, 0.005f, 0.060f, "%.3f")) {
                    for (int s = 0; s < erosion::kMaxWaterSources; ++s) {
                        simParams.waterSources[s].radius = srcRadius;
                    }
                }
                if (ImGui::Button("Posiziona sulle Cime")) {
                    gpu.autoPlaceWaterSourcesOnPeaks(simParams);
                }
                if (ImGui::TreeNode("Coordinate Sorgenti")) {
                    for (int s = 0; s < simParams.numWaterSources; ++s) {
                        ImGui::PushID(s);
                        ImGui::SliderFloat("X", &simParams.waterSources[s].normX, 0.06f, 0.94f, "%.2f");
                        ImGui::SameLine();
                        ImGui::SetNextItemWidth(100.0f);
                        ImGui::SliderFloat("Y", &simParams.waterSources[s].normY, 0.06f, 0.94f, "%.2f");
                        ImGui::PopID();
                    }
                    ImGui::TreePop();
                }
            }

            ImGui::Checkbox("Visualizza Acqua", &showWater);
            if (showWater) {
                ImGui::SliderFloat("Intensita Acqua", &waterIntensity, 0.2f, 5.0f, "%.2f");
                ImGui::SameLine();
                if (ImGui::Button("Pulisci Acqua")) {
                    gpu.clearWaterMap(fbmParams);
                }
            }

            ImGui::SliderInt("Gocce per Batch", &simParams.numDroplets, 10000, 1000000);

            if (ImGui::Button("Esegui Batch")) {
                erosion::SimParams batchSim = simParams;
                batchSim.gridSize = fbmParams.gridSize;
                simParams.seed = erosion::pcg_hash(simParams.seed + 1u);
                batchSim.seed = simParams.seed;
                const erosion::ErosionTier tier = resolveSelectedTier(batchSim);
                gpu.runErosionBatch(tier, batchSim, fbmParams);
            }
            ImGui::SameLine();
            if (ImGui::Button("Reset Terreno (fBm)")) {
                liveDropletAccumulator = 0.0f;
                gpu.resetTerrainFromInitial(fbmParams);
            }

            if (ImGui::Button("Valida RMSE vs CPU (50k)")) {
                gpu.runRmseValidationAgainstCpu(simParams, fbmParams, 50000);
            }

            if (ImGui::Checkbox("Live Erosion", &liveErosion)) {
                liveDropletAccumulator = 0.0f;
            }
            if (liveErosion) {
                ImGui::SliderInt("Gocce / Secondo", &liveDropletsPerSec, 2000, 500000);
            }

            if (ImGui::TreeNode("Parametri Fisici")) {
                ImGui::SliderInt("Max Steps", &simParams.maxSteps, 16, 128);
                ImGui::SliderFloat("Inertia", &simParams.inertia, 0.0f, 0.5f, "%.3f");
                ImGui::SliderFloat("Gravity", &simParams.gravity, 0.5f, 12.0f, "%.2f");
                ImGui::SliderFloat("Evap Rate", &simParams.evapRate, 0.002f, 0.10f, "%.3f");
                ImGui::SliderFloat("Capacity Factor", &simParams.sedimentCapacityFactor, 0.5f, 12.0f, "%.2f");
                ImGui::SliderFloat("Min Slope", &simParams.minSlope, 0.001f, 0.05f, "%.3f");
                ImGui::SliderFloat("Erode Speed", &simParams.erodeSpeed, 0.01f, 0.50f, "%.2f");
                ImGui::SliderFloat("Deposit Speed", &simParams.depositSpeed, 0.01f, 0.50f, "%.2f");
                ImGui::SliderFloat("Max Erode / Step", &simParams.maxErodePerStep, 0.01f, 0.50f, "%.2f");
                ImGui::SliderFloat("Max Speed", &simParams.maxDropletSpeed, 1.0f, 15.0f, "%.1f");
                ImGui::TreePop();
            }

            ImGui::Separator();
            ImGui::Text("Gocce accumulate: %llu", static_cast<unsigned long long>(gpu.totalDropletsSimulated));
            ImGui::Text("Ultimo batch: %.3f ms | %.2f Msteps/s | %.2f ns/step",
                        gpu.lastErosionStats.elapsedMs,
                        gpu.lastErosionStats.millionStepsPerSec(),
                        gpu.lastErosionStats.nsPerDropletStep());

            if (gpu.hasValidation) {
                const double speedup = (gpu.lastGpuValidationStats.elapsedMs > 0.0f)
                                           ? (gpu.lastCpuValidationStats.elapsedMs / gpu.lastGpuValidationStats.elapsedMs)
                                           : 0.0;
                ImGui::Text("Val (50k): CPU %.2f ms | GPU PCG %.2f ms (%.2fx)",
                            gpu.lastCpuValidationStats.elapsedMs,
                            gpu.lastGpuValidationStats.elapsedMs,
                            speedup);
                ImGui::Text("RMSE: %.4e | Max Err: %.4e | Rel Mass Err: %.2e",
                            gpu.lastValidation.rmse,
                            gpu.lastValidation.maxAbsError,
                            gpu.lastValidation.relMassError);
            }
        }

        if (ImGui::CollapsingHeader("Rendering & Camera", ImGuiTreeNodeFlags_DefaultOpen)) {
            int camMode = static_cast<int>(camera.mode());
            const char* camModes[] = {"Orbit (Drag SX / Pan DX)", "Free-Fly (WASD + Drag)"};
            if (ImGui::Combo("Modalita Camera", &camMode, camModes, 2)) {
                camera.setMode(static_cast<erosion::gl::CameraMode>(camMode));
            }
            if (ImGui::Button("Reset Camera")) {
                camera.reset(fbmParams.worldSize, fbmParams.amplitude * 0.25f);
            }
            ImGui::Checkbox("Wireframe", &wireframe);
            ImGui::SameLine();
            ImGui::Checkbox("Visualizza Normali", &showNormals);
            ImGui::Checkbox("Continuous CUDA-GL Interop (stress test)", &continuousInterop);
            if (ImGui::Checkbox("VSync", &vsync)) {
                glfwSwapInterval(vsync ? 1 : 0);
            }
            ImGui::SliderFloat("Azimuth Sole", &sunAzimuthDeg, 0.0f, 360.0f);
            ImGui::SliderFloat("Elevazione Sole", &sunElevationDeg, 5.0f, 85.0f);
            ImGui::SliderFloat("Densita Nebbia", &fogDensity, 0.0f, 0.0012f, "%.5f");
        }

        ImGui::End();

        ImGui::Render();
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());

        glfwSwapBuffers(window);
    }

    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();

    gpu.cleanup();
    glfwDestroyWindow(window);
    glfwTerminate();
    return EXIT_SUCCESS;
}
