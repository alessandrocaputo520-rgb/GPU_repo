#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include <cuda_runtime.h>
#include <cuda_gl_interop.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "common/erosion_params.h"
#include "cuda/cuda_kernels.h"
#include "cuda/cuda_utils.cuh"
#include "gl/camera.h"
#include "gl/shader.h"
#include "gl/terrain_mesh.h"

// Forza l'uso della GPU NVIDIA dedicata su laptop Windows (Optimus) per garantire
// che il contesto OpenGL e il contesto CUDA condividano la stessa GPU fisica.
extern "C" {
__declspec(dllexport) unsigned long NvOptimusEnablement = 0x00000001;
}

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
    int allocatedGridSize = 0;
    erosion::gl::TerrainMesh mesh;
    float lastFbmMs = 0.0f;
    float lastInteropMs = 0.0f;

    void allocateAndGenerate(const erosion::FbmParams& params) {
        if (allocatedGridSize != params.gridSize) {
            if (d_heightmap != nullptr) {
                CUDA_CHECK(cudaFree(d_heightmap));
                d_heightmap = nullptr;
            }
            const size_t bytes = static_cast<size_t>(params.gridSize) *
                                 static_cast<size_t>(params.gridSize) * sizeof(float);
            CUDA_CHECK(cudaMalloc(&d_heightmap, bytes));
            allocatedGridSize = params.gridSize;
            mesh.init(params.gridSize);
        }
        lastFbmMs = erosion::cuda::generateTerrainFbmGPU(d_heightmap, params);
        lastInteropMs = erosion::cuda::updateTerrainMeshFromHeightmap(
            mesh.cudaVboResource(), d_heightmap, params.gridSize, params.worldSize);
    }

    void syncMeshOnly(const erosion::FbmParams& params) {
        lastInteropMs = erosion::cuda::updateTerrainMeshFromHeightmap(
            mesh.cudaVboResource(), d_heightmap, params.gridSize, params.worldSize);
    }

    void cleanup() {
        mesh.destroy();
        if (d_heightmap != nullptr) {
            CUDA_CHECK(cudaFree(d_heightmap));
            d_heightmap = nullptr;
        }
        allocatedGridSize = 0;
    }
};

int runAutomatedStep1Check(TerrainGpuState& gpu, const erosion::gl::Shader& shader) {
    std::printf("=== Step 1 Automated Verification ===\n");
    const int resolutions[2] = {1024, 2048};

    for (int N : resolutions) {
        erosion::FbmParams params;
        params.gridSize = N;
        gpu.allocateAndGenerate(params);

        // Verifica alcuni valori della heightmap in RAM host
        const size_t total = static_cast<size_t>(N) * static_cast<size_t>(N);
        std::vector<float> sample(1024);
        CUDA_CHECK(cudaMemcpy(sample.data(), gpu.d_heightmap, sample.size() * sizeof(float), cudaMemcpyDeviceToHost));
        float minH = sample[0], maxH = sample[0];
        for (float h : sample) {
            if (h < minH) minH = h;
            if (h > maxH) maxH = h;
        }

        // Esegui 1 draw call offscreen per verificare VAO/VBO/EBO + shader
        glClearColor(0.1f, 0.1f, 0.1f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        shader.use();
        glm::mat4 model(1.0f);
        glm::mat4 view = glm::lookAt(glm::vec3(700.0f, 400.0f, 700.0f),
                                     glm::vec3(0.0f, 40.0f, 0.0f),
                                     glm::vec3(0.0f, 1.0f, 0.0f));
        glm::mat4 proj = glm::perspective(glm::radians(48.0f), 16.0f / 9.0f, 1.0f, 6000.0f);
        shader.setMat4("uModel", model);
        shader.setMat4("uView", view);
        shader.setMat4("uProj", proj);
        shader.setVec3("uCameraPos", glm::vec3(700.0f, 400.0f, 700.0f));
        shader.setVec3("uSunDir", glm::normalize(glm::vec3(0.6f, 0.7f, 0.4f)));
        shader.setFloat("uMaxHeight", params.amplitude);
        shader.setFloat("uFogDensity", 0.00035f);
        shader.setInt("uShowNormals", 0);
        gpu.mesh.draw();
        glFinish();

        const GLenum glErr = glGetError();
        std::printf("Grid %dx%d (%zu vertices, %u tris) | fBm: %.3f ms | Interop: %.3f ms | H sample [%.2f, %.2f] | GL err: 0x%x\n",
                    N, N, total, gpu.mesh.triangleCount(), gpu.lastFbmMs, gpu.lastInteropMs, minH, maxH, glErr);

        if (glErr != GL_NO_ERROR || maxH <= minH) {
            return EXIT_FAILURE;
        }
    }

    std::printf("Step 1 Verification: PASSED\n");
    return EXIT_SUCCESS;
}

} // namespace

int main(int argc, char** argv) {
    bool headlessCheck = false;
    int initialGrid = 1024;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--check") == 0) {
            headlessCheck = true;
        } else if (std::strcmp(argv[i], "--grid") == 0 && i + 1 < argc) {
            initialGrid = std::atoi(argv[++i]);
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

    GLFWwindow* window = glfwCreateWindow(1440, 900, "Hydraulic Erosion GPU - Step 1 (fBm + Zero-Copy OpenGL)", nullptr, nullptr);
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

    erosion::FbmParams fbmParams;
    fbmParams.gridSize = (initialGrid == 2048) ? 2048 : 1024;
    gpu.allocateAndGenerate(fbmParams);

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
    bool continuousInterop = false;
    bool vsync = false;
    float sunAzimuthDeg = 38.0f;
    float sunElevationDeg = 42.0f;
    float fogDensity = 0.00035f;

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

        if (continuousInterop) {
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

        gpu.mesh.draw();

        // Ripristina GL_FILL prima del rendering UI ImGui
        glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);

        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();

        ImGui::Begin("Hydraulic Erosion GPU - Step 1");
        ImGui::Text("GPU: %s (sm_%d%d)", gpuProp.name, gpuProp.major, gpuProp.minor);
        ImGui::Text("FPS: %.1f (%.2f ms/frame)", io.Framerate, 1000.0f / (io.Framerate > 0.0f ? io.Framerate : 1.0f));
        ImGui::Text("Risoluzione: %dx%d (%u triangoli)", fbmParams.gridSize, fbmParams.gridSize, gpu.mesh.triangleCount());
        ImGui::Text("fBm Kernel: %.3f ms | Interop VBO: %.3f ms", gpu.lastFbmMs, gpu.lastInteropMs);
        ImGui::Separator();

        if (ImGui::CollapsingHeader("Terreno fBm (GPU)", ImGuiTreeNodeFlags_DefaultOpen)) {
            int gridChoice = (fbmParams.gridSize == 2048) ? 1 : 0;
            const char* gridItems[] = {"1024 x 1024", "2048 x 2048"};
            if (ImGui::Combo("Risoluzione Griglia", &gridChoice, gridItems, 2)) {
                fbmParams.gridSize = (gridChoice == 1) ? 2048 : 1024;
                gpu.allocateAndGenerate(fbmParams);
            }

            bool regen = false;
            int seedInt = static_cast<int>(fbmParams.seed);
            if (ImGui::InputInt("Seed", &seedInt)) {
                fbmParams.seed = static_cast<uint32_t>(seedInt < 0 ? 0 : seedInt);
                regen = true;
            }
            regen |= ImGui::SliderInt("Ottave", &fbmParams.octaves, 1, 8);
            regen |= ImGui::SliderFloat("Frequenza", &fbmParams.frequency, 0.0008f, 0.0080f, "%.4f");
            regen |= ImGui::SliderFloat("Ampiezza (Y)", &fbmParams.amplitude, 40.0f, 280.0f, "%.1f");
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
                gpu.allocateAndGenerate(fbmParams);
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
